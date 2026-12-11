"""FastAPI entry point for SparkDeck."""
import asyncio
import ipaddress
import json
import logging
import os
import re
import secrets
import sys
import time
import uuid
from urllib.parse import urlsplit
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from http import HTTPStatus

from fastapi import (
    FastAPI, HTTPException, Query, Request, Response, WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
import httpx
import jwt
import docker

from disk_manager import DiskScanJobs, browse_directories, delete_entries
from manager import (
    Manager, ClientAbort, ClusterReplicaUnavailable, FanSettingsConflict,
    SourceRoutingUnavailable,
)
from cluster import (
    AGENT_PROTOCOL_VERSION,
    CONTROLLER_TRANSFER_CAPABILITY,
    COORDINATOR_ID_HEADER,
    LOCAL_NODE_ID,
    normalize_agent_url,
)
from mcp_server import ControllerClient, build_server
from sparkdeck import SparkDeckService
from sparkdeck.benchmark_runner import BenchmarkRunnerError, BenchmarkRunnerService
from sparkdeck.download_throttle import parse_bandwidth_mbps
from sparkdeck.http_transport import cancellation_safe_client
from sparkdeck.service import (
    _COMMUNITY_MAX_RESPONSE_BYTES,
    _public_community_aggregates,
)
from sparkdeck.embeddings import (
    EmbeddingError,
    normalize_embedding_inputs,
    parse_embedding_request,
)
from sparkdeck.stream_cleanup import close_async_stream
from sparkdeck.responses import to_chat_request, from_chat_response, stream_chat_response
from sparkdeck.startup_benchmark import StartupBenchmarkMonitor
from sparkdeck.live_metrics import (
    DEFAULT_HISTORY_ENABLED,
    DEFAULT_HISTORY_SAMPLE_SECONDS,
    clamp_sample_seconds,
)
from sparkdeck.request_limits import (
    MAX_CLUSTER_ROUTING_ENVELOPE_BYTES,
    MAX_INFERENCE_REQUEST_BYTES,
    RequestBodyTooLarge,
    read_limited_json,
)
from sparkdeck.storage import COMMUNITY_API_URL, COMMUNITY_EVIDENCE_POLICY
from sparkdeck.virtual_nas import FILE_STREAM_CONTENT_TYPE, TransferCanceled
from sparkdeck.onboarding import (
    FORWARD_CLIENT_HEADER,
    FORWARD_HEADERS,
    FORWARD_SCHEME_HEADER,
    OnboardingService,
    forward_management_request,
    is_forwardable_path,
)
from sparkdeck.updater import CONFIRMATION, UpdateService
from sparkdeck.controller_transfer import TransferService
from sparkdeck.image_patch_jobs import ImagePatchJobs
from sparkdeck.image_patches import valid_base_image_identity
from sparkdeck.web import configure_static_asset_mime_types, register_spa_routes

ROOT = Path(__file__).parent
manager = Manager(data_dir=ROOT / "data")
sparkdeck = SparkDeckService(manager, data_dir=ROOT / "data")
benchmark_runner = BenchmarkRunnerService(manager, sparkdeck, data_dir=ROOT / "data")
sparkdeck._startup_benchmark_busy = lambda: benchmark_runner.active_run() is not None
onboarding = OnboardingService(
    manager, data_dir=ROOT / "data", port=7878,
    revoke_community_consent=sparkdeck.revoke_community_membership,
)
updater = UpdateService(manager, root=ROOT, data_dir=ROOT / "data")
controller_transfer = TransferService(
    manager, onboarding, root=ROOT, data_dir=ROOT / "data"
)
# Automatic cluster actors (interrupted-launch resume, crash retry) hold off
# while a promoted controller waits for the cluster to re-bind to it.
manager._controller_transfer_gate = controller_transfer.defers_cluster_actions
# The staged bundle is a point-in-time capture; in-flight deployment launches
# could still commit to the live store after it. Wait for them to settle.
controller_transfer.set_launch_drain_hook(
    lambda: (
        not getattr(sparkdeck, "_deployment_launches", None)
        and not getattr(sparkdeck, "_deployment_launch_tasks", None)
    )
)
image_patch_jobs = ImagePatchJobs(manager, ROOT / "data")
disk_scan_jobs = DiskScanJobs()
mcp_control = build_server(
    ControllerClient("http://127.0.0.1:7878"),
    token=(
        os.environ.get("SPARKDECK_MCP_TOKEN")
        or os.environ.get("VLLM_MCP_TOKEN")
    ),
    public_url=(
        os.environ.get("SPARKDECK_MCP_PUBLIC_URL")
        or os.environ.get("VLLM_MCP_PUBLIC_URL")
        or "http://127.0.0.1:7878/mcp"
    ),
)
mcp_http_app = mcp_control.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
)


def _watch_disconnect(req: Request, event: asyncio.Event) -> asyncio.Task:
    """Set `event` once the HTTP client goes away. uvicorn does not cancel
    running handlers on disconnect, so without this an aborted client leaves
    the upstream inference request running to its full token budget."""
    async def run():
        try:
            while not event.is_set():
                if await req.is_disconnected():
                    event.set()
                    return
                await asyncio.sleep(0.5)
        except Exception:
            pass
    return asyncio.create_task(run())


def _normalized_caller_ip(value: object) -> str:
    try:
        return str(ipaddress.ip_address(str(value).split("%", 1)[0]))
    except ValueError:
        return "unknown"


def _inference_caller_ip(req: Request) -> str:
    """Return a normalized caller host, trusting only authenticated forwarding."""
    value = req.client.host if req.client else "unknown"
    if req.headers.get(FORWARD_CLIENT_HEADER):
        valid, _ = onboarding.validate_forward_headers(req.headers)
        if valid:
            value = req.headers[FORWARD_CLIENT_HEADER]
    return _normalized_caller_ip(value)


async def _guard_stream(stream, watcher: asyncio.Task):
    """Keep the disconnect watcher alive for the whole SSE stream; the
    endpoint returns before the generator is consumed, so the watcher must
    only be cancelled once iteration ends."""
    try:
        async for chunk in stream:
            yield chunk
    finally:
        try:
            await close_async_stream(stream)
        finally:
            watcher.cancel()

# ---------- in-memory server log buffer ----------
MAX_LOG_LINES = 5000
_log_buffer: deque[str] = deque(maxlen=MAX_LOG_LINES)
# Activity entries can carry up to 16 KiB of response body each, so a count
# bound alone would let an unauthenticated caller inflate controller memory.
# Retain by a total-byte budget in addition to an entry-count cap.
MAX_ACTIVITY_BYTES = 4 * 1024 * 1024
_activity_buffer: deque[dict] = deque()
_activity_sizes: deque[int] = deque()
_activity_bytes = 0


def _push_activity(entry: dict) -> None:
    """Append to the activity buffer honoring both count and byte budgets."""
    global _activity_bytes
    size = len(json.dumps(entry, default=str))
    _activity_buffer.append(entry)
    _activity_sizes.append(size)
    _activity_bytes += size
    while _activity_buffer and (
        _activity_bytes > MAX_ACTIVITY_BYTES or len(_activity_buffer) > MAX_LOG_LINES
    ):
        _activity_buffer.popleft()
        _activity_bytes -= _activity_sizes.popleft()


class _DequeHandler(logging.Handler):
    """Appends formatted log records to the in-memory deque."""
    def emit(self, record: logging.LogRecord) -> None:
        try:
            # Uvicorn records may reach this handler directly and through root.
            if getattr(record, "_sparkdeck_captured", False):
                return
            record._sparkdeck_captured = True
            msg = _redact_log(self.format(record))
            _log_buffer.append(msg)
            event = getattr(record, "deployment_event", None)
            if record.levelno >= logging.ERROR or event in {
                "launched", "stopped", "crashed",
            }:
                # Keep a separate buffer so routine traffic cannot evict events.
                formatter = self.formatter or logging.Formatter()
                entry = {
                    "timestamp": formatter.formatTime(record, "%Y-%m-%d %H:%M:%S"),
                    "level": record.levelname.lower(),
                    "source": record.name,
                    "message": _redact_log(record.getMessage()),
                }
                if record.levelno >= logging.ERROR:
                    details = dict(getattr(record, "error_details", None) or {
                        "kind": "error", "message": record.getMessage(),
                    })
                    if record.exc_info:
                        details["exception"] = {
                            "type": record.exc_info[0].__name__,
                            "message": str(record.exc_info[1]),
                            "traceback": formatter.formatException(record.exc_info),
                        }
                    entry["details"] = _redact_log_value(details)
                if event in {"launched", "stopped", "crashed"}:
                    entry["event"] = event
                _push_activity(entry)
        except Exception:
            pass


_LOG_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s,;]+"),
    re.compile(
        r'''(?ix)
        ((?:["']?(?:api[_-]?key|access[_-]?token|hf[_-]?token|
        hugging[_-]?face[_-]?hub[_-]?token|password|secret)["']?)\s*[:=]\s*["']?)
        [^"'\s,;}]+
        ''',
    ),
    re.compile(r"(?i)([?&](?:token|key|api_key|access_token)=)[^&\s]+"),
)


def _redact_log(message: str) -> str:
    redacted = str(message)
    for pattern in _LOG_SECRET_PATTERNS:
        redacted = pattern.sub(r"\1[REDACTED]", redacted)
    configured_token = manager._resolved_hf_token()
    if configured_token:
        redacted = redacted.replace(configured_token, "[REDACTED]")
    return redacted


_LOG_PRIVATE_KEYS = {
    "authorization", "proxyauthorization", "cookie", "setcookie", "token",
    "apikey", "accesstoken", "refreshtoken", "idtoken", "hftoken", "agenttoken",
    "huggingfacehubtoken", "password", "secret", "clientsecret", "input",
}


def _redact_log_value(value, depth=0):
    """Preserve JSON structure without credentials or echoed validation input."""
    if depth >= 12:
        return "[Nested details omitted]"
    if isinstance(value, dict):
        return {
            _redact_log(str(key)): (
                "[REDACTED]" if re.sub(r"[^a-z0-9]", "", str(key).lower()) in _LOG_PRIVATE_KEYS
                else _redact_log_value(item, depth + 1)
            ) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_log_value(item, depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact_log(str(value))


class _ErrorResponseLogMiddleware:
    """Observe failed ASGI responses without consuming or buffering their streams."""
    MAX_BODY_BYTES = 16 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        status = None
        body = bytearray()
        total = 0
        complete = False
        content_type = ""
        exception = None

        async def capture(message):
            nonlocal status, total, complete, content_type
            if message["type"] == "http.response.start":
                status = message["status"]
                content_type = dict(message.get("headers", [])).get(b"content-type", b"").decode("latin-1")
            elif message["type"] == "http.response.body" and status is not None and status >= 400:
                chunk = message.get("body", b"")
                total += len(chunk)
                body.extend(chunk[:max(0, self.MAX_BODY_BYTES - len(body))])
                complete = not message.get("more_body", False)
            await send(message)

        try:
            await self.app(scope, receive, capture)
        except Exception:
            exception = sys.exc_info()
            if status is None:
                status = 500
            raise
        finally:
            if status is not None and (status >= 400 or exception):
                response = None
                if body:
                    if total > self.MAX_BODY_BYTES or not complete:
                        # Partial JSON can split credentials before redaction can
                        # recognize them. Report the omission rather than a prefix.
                        response = "[Response body omitted: truncated or incomplete]"
                    elif "json" in content_type or content_type.startswith("text/"):
                        response = body.decode("utf-8", errors="replace")
                        try:
                            response = json.loads(response)
                        except (ValueError, RecursionError):
                            pass
                    else:
                        response = "[Non-text response body omitted]"
                elif exception and status == 500:
                    response = "Internal Server Error"
                try:
                    reason = HTTPStatus(status).phrase
                except ValueError:
                    reason = "HTTP error"
                details = {
                    "kind": "http_error", "method": scope.get("method", ""),
                    "path": scope.get("path", ""), "status": status,
                    "reason": reason, "response": response,
                    "response_truncated": total > self.MAX_BODY_BYTES,
                }
                if isinstance(response, dict):
                    details["detail"] = response.get("detail", response.get("error"))
                logging.getLogger("sparkdeck.http").error(
                    "%s %s returned %s %s", details["method"], details["path"], status, reason,
                    extra={"error_details": details}, exc_info=exception,
                )


def _install_log_capture():
    """Route Python logging + uvicorn access logs into the in-memory buffer."""
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    root_logger = logging.getLogger()
    handler = next((item for item in root_logger.handlers if isinstance(item, _DequeHandler)), None)
    if handler is None:
        handler = _DequeHandler()
    handler.setFormatter(fmt)
    # Capture all loggers
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    # Also capture uvicorn access logs
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.addHandler(handler)
        lg.setLevel(logging.INFO)

_install_log_capture()


async def _deployment_log_loop():
    """Observe lifecycle changes even when no dashboard or Logs tab is open."""
    last_error = None
    while True:
        try:
            await sparkdeck.deployments(observe_events=True)
            last_error = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A repeated discovery outage should produce one actionable error.
            message = str(exc)
            if message != last_error:
                logging.getLogger("sparkdeck.lifecycle").error(
                    "Could not refresh deployment activity: %s", message,
                )
                last_error = message
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp_control.session_manager.run():
        await manager.start()
        controller_transfer.reconcile()
        uploader = asyncio.create_task(community_upload_loop())
        deployment_logs = asyncio.create_task(_deployment_log_loop())
        startup_benchmark_monitor = StartupBenchmarkMonitor(sparkdeck)
        sparkdeck.register_consent_canceller(startup_benchmark_monitor.cancel_active)
        startup_benchmarks = asyncio.create_task(startup_benchmark_monitor.run())
        try:
            yield
        finally:
            uploader.cancel()
            deployment_logs.cancel()
            startup_benchmarks.cancel()
            await asyncio.gather(startup_benchmarks, return_exceptions=True)
            await manager.virtual_nas.stop_dispatcher()
            await updater.close()
            await controller_transfer.close()
            await asyncio.gather(deployment_logs, return_exceptions=True)
            await sparkdeck.close()
            await manager.stop()


app = FastAPI(
    title="SparkDeck",
    description="Run, compare, and benchmark open models across local inference runtimes.",
    version="1.0.0",
    lifespan=lifespan,
)

# Community account pairing is anchored on the Cognito user pool that hosts
# native email/password sign-in (see infra/cognito-community.yml). These
# identifiers are not secret; the env overrides keep forks pointed at their
# own pool.
COGNITO_USER_POOL_ID = os.environ.get(
    "SPARKDECK_COGNITO_USER_POOL_ID", "us-east-2_TjntedtdI")
COGNITO_CLIENT_ID = os.environ.get(
    "SPARKDECK_COGNITO_CLIENT_ID", "30ihrkeg4k1rn95d4mmkq00fvl")
COGNITO_ISSUER = os.environ.get(
    "SPARKDECK_COGNITO_ISSUER",
    f"https://cognito-idp.us-east-2.amazonaws.com/{COGNITO_USER_POOL_ID}")
# The browser calls the Cognito IDP API at the issuer's origin; the CSP must
# permit that connection when SparkDeck serves the app.
COGNITO_IDP_ORIGIN = urlsplit(COGNITO_ISSUER)._replace(path="", query="", fragment="").geturl()
_COMMUNITY_SESSION_COOKIE = "sparkdeck_community_session"
_COMMUNITY_SESSION_MAX_AGE = 3600
_COMMUNITY_SESSION_LIMIT = 256
_community_browser_sessions: dict[str, tuple[str, float]] = {}


class _SecurityHeadersMiddleware:
    """Route worker-forwarded requests and add security headers.

    This is deliberately a pure ASGI middleware, not ``@app.middleware("http")``.
    Starlette's BaseHTTPMiddleware answers ``Request.is_disconnected()`` with
    False for as long as a route is running, so ``_watch_disconnect`` never
    set the inference cancel event. The admission reaper and the prompt gate
    treat that event as the only proof a client left, so an abandoned stream
    kept its admission slot and live-session record forever (shown on the
    dashboard as an ever-growing "Prefilling" age).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        response = await self._management_response(request)
        host = request.headers.get("host", "")
        # Some browsers do not match ws:/wss: against 'self'; permit the
        # dashboard socket on the same host the page was served from.
        websocket_sources = f" ws://{host} wss://{host}" if host else ""
        defaults = (
            (
                "Content-Security-Policy",
                f"default-src 'self'; connect-src 'self' {COGNITO_IDP_ORIGIN}{websocket_sources}; img-src 'self' data:; "
                "style-src 'self' 'unsafe-inline'; font-src 'self'; object-src 'none'; "
                "base-uri 'self'; frame-ancestors 'none'",
            ),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
        )

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in defaults:
                    headers.setdefault(name, value)
            await send(message)

        if response is None:
            await self.app(scope, receive, send_with_headers)
        else:
            await response(scope, receive, send_with_headers)

    @staticmethod
    async def _management_response(request: Request) -> Response | None:
        """Return the forwarded or rejected response, or None to route locally."""
        path = request.url.path
        # A running controller transfer freezes controller-owned state from
        # the bundle snapshot onward: acknowledged writes would live only on
        # the outgoing machine and silently vanish when it archives its
        # store. Inference (/v1), agent traffic, and the transfer's own
        # endpoints keep working. Onboarding stays open only on the incoming
        # (promoted) controller, which adopts a lost node through the
        # standard join flow (/api/v1/onboarding/register); on the outgoing
        # controller a join would be acknowledged after the snapshot and
        # silently lost when its registry is archived.
        if (
            request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and path.startswith("/api/")
            and not path.startswith("/api/agent/")
            and not path.startswith("/api/v1/controller-transfer")
            and not (
                path.startswith("/api/v1/onboarding/")
                and controller_transfer.onboarding_writes_open()
            )
            and controller_transfer.blocks_management_writes()
        ):
            return JSONResponse(
                {"detail": "cluster management is read-only during a controller transfer"},
                status_code=503,
            )
        forwarded = any(request.headers.get(name) for name in FORWARD_HEADERS)
        forgotten_unregister = (
            forwarded
            and request.method == "POST"
            and path == "/api/v1/onboarding/unregister"
            and onboarding.is_already_unregistered_worker(request.headers)
        )
        if forgotten_unregister:
            # The route turns this exact already-absent state into the 404
            # that a force-forgotten worker recognizes as a successful local
            # recovery.
            return None
        if not is_forwardable_path(path):
            return None
        assignment = onboarding.assignment.load()
        if assignment:
            return await forward_management_request(request, manager, assignment)
        if forwarded:
            valid, detail = onboarding.validate_forward_headers(request.headers)
            if not valid:
                return Response(
                    json.dumps({"detail": detail}), status_code=401,
                    media_type="application/json",
                )
        return None


app.add_middleware(_SecurityHeadersMiddleware)
# Wrap forwarding and security middleware so their errors are captured too.
app.add_middleware(_ErrorResponseLogMiddleware)

def _require_agent(request: Request) -> None:
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    controller_id = request.headers.get(COORDINATOR_ID_HEADER, "")
    if scheme.lower() != "bearer" or not manager.agent_credentials.authorize_controller(
        token, controller_id
    ):
        raise HTTPException(401, "invalid node-agent token")


async def _require_managed_agent_container(name: str, request: Request) -> None:
    _require_agent(request)
    if not await manager.is_managed_container(name):
        raise HTTPException(404, "managed container not found")


_STORAGE_PRIVATE_KEYS = {
    "path", "cache_path", "snapshot_path", "blob_path", "agent_url",
    "agent_token", "token", "hf_token", "authorization",
}
_STORAGE_INSTRUCTIONS = [
    "Pair SparkDeck nodes over a cluster-private network such as Tailscale.",
    "Partial Hugging Face caches are marked with a warning; only complete caches are transferable.",
    "ComfyUI weights can be deleted in place; recognized complete bundles can also be transferred.",
    "Choose an online source and one or more online targets with enough free space.",
    "Independent node pairs copy at the same time; a node that is already reading or receiving a model waits for that copy to finish.",
]


def _public_storage_payload(value):
    """Defense-in-depth redaction for every virtual NAS HTTP response."""
    if isinstance(value, dict):
        return {
            key: _public_storage_payload(item)
            for key, item in value.items()
            if str(key).casefold() not in _STORAGE_PRIVATE_KEYS
            and not str(key).casefold().endswith(("_path", "_token"))
        }
    if isinstance(value, list):
        return [_public_storage_payload(item) for item in value]
    return value


def _require_virtual_nas_enabled() -> None:
    if not manager.virtual_nas_enabled():
        raise HTTPException(
            409,
            "Virtual NAS is disabled. Enable it in Storage settings before using it.",
        )


def _storage_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileExistsError):
        return HTTPException(409, str(exc))
    if isinstance(exc, LookupError):
        return HTTPException(404, str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(409, str(exc))
    return HTTPException(400, str(exc))


def _requested_node_ids(body: dict) -> list[str] | None:
    """Accept the versioned list field plus a scalar compatibility field."""
    raw = body.get("node_ids")
    scalar = body.get("node_id")
    if raw is None and scalar is None:
        return None
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError("node_ids must be an array")
    if scalar is not None:
        raw = [*raw, scalar]
    result = []
    for value in raw:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("node_ids must contain non-empty node IDs")
        node_id = value.strip()
        if node_id not in result:
            result.append(node_id)
    if not result:
        raise ValueError("node_ids must contain at least one node ID")
    return result


# ---------- shared controller onboarding ----------
@app.get("/api/v1/onboarding")
async def onboarding_status(req: Request):
    return await onboarding.status(str(req.base_url))


@app.post("/api/v1/onboarding/join")
async def onboarding_join(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        return await onboarding.join(body, str(req.base_url))
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/v1/onboarding/register")
async def onboarding_register(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        client_id = req.client.host if req.client else "unknown"
        return await onboarding.register(body, str(req.base_url), client_id)
    except (ValueError, json.JSONDecodeError) as exc:
        status = 429 if "too many join attempts" in str(exc) else 400
        raise HTTPException(status, str(exc)) from exc


@app.post("/api/v1/onboarding/leave")
async def onboarding_leave(req: Request):
    return await onboarding.leave(str(req.base_url))


@app.post("/api/v1/onboarding/unregister")
async def onboarding_unregister(req: Request):
    try:
        return onboarding.unregister(req.headers)
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc
    except ValueError as exc:
        status = 409 if "still used by" in str(exc) else 404
        raise HTTPException(status, str(exc)) from exc


# ---------- aggregate state ----------
@app.get("/healthz", include_in_schema=False, status_code=204)
async def healthz():
    """Return local process liveness without touching Docker or cluster nodes."""
    return Response(status_code=204)


def _public_legacy_recipe(recipe: dict) -> dict:
    """Remove embedded credentials without changing the legacy recipe shape."""
    public = dict(recipe)
    if "extra_args" in public:
        public["extra_args"] = manager._without_hf_cli_credentials(
            public.get("extra_args") or []
        )
    return public


def _public_container(container: dict) -> dict:
    """Strip host-internal lifecycle fields from container inventory payloads.

    The raw start/stop command strings and the settings env-file path are
    internal dispatch/editing inputs only; they may embed paths or tokens and
    must never appear in the unauthenticated /api/containers or /api/state
    responses.
    """
    return {
        key: value for key, value in container.items()
        if key not in ("start_command", "stop_command", "settings_env_file")
    }


@app.get("/api/state")
async def get_state():
    state = await manager.get_state()
    state["containers"] = [
        _public_container(container)
        for container in state.get("containers") or []
    ]
    for node in state.get("nodes") or []:
        if isinstance(node.get("containers"), list):
            node["containers"] = [
                _public_container(container) for container in node["containers"]
            ]
    # The MCP compatibility client still discovers recipes through this
    # aggregate endpoint. Keep these durable recipe records available while
    # the new SparkDeck UI uses the versioned application API.
    state["recipes"] = [_public_legacy_recipe(recipe) for recipe in manager.recipes]
    state["recipe_launches"] = dict(manager.recipe_launches)
    state["supported_runtimes"] = list(sparkdeck.registry.kinds)
    return state


@app.get("/api/stats")
async def get_stats():
    return await manager.get_stats()


@app.get("/api/inference-queue")
async def get_inference_queue():
    """Controller-side vLLM admission state, keyed by deployment/container."""
    return manager.inference_admission()


@app.post("/api/inference-queue/reset")
async def reset_inference_queue():
    """Clear all admission slots to recover a queue stuck on ghost slots."""
    return manager.reset_inference_admission()


DASHBOARD_STREAM_INTERVAL_SECONDS = 2.0
# Stats and admission stream every tick; the slower inventories (deployments,
# community sync, nodes) only refresh every Nth tick and repeat in between.
DASHBOARD_STREAM_SLOW_TICKS = 5
# Bound each source read (a couple of ticks) so one hung await, e.g. a Docker
# API call that never resolves, cannot stall the whole stream.
DASHBOARD_SOURCE_TIMEOUT_SECONDS = 5.0


async def _dashboard_source(source):
    """Evaluate one dashboard source; a failure must not kill the stream."""
    try:
        result = source()
        if not asyncio.iscoroutine(result):
            return result
        return await asyncio.wait_for(result, DASHBOARD_SOURCE_TIMEOUT_SECONDS)
    except Exception:
        return None


async def _dashboard_nodes() -> list[dict]:
    nodes = await manager.cluster_nodes()
    return [manager.public_target_node(node) for node in nodes]


@app.websocket("/api/ws/dashboard")
async def dashboard_stream(websocket: WebSocket):
    """Push the dashboard's five data sources as periodic full snapshots."""
    # Websockets bypass same-origin policy, so check Origin the same way
    # _require_same_origin_or_forwarded does; clients without an Origin
    # header (non-browser) are allowed.
    origin = websocket.headers.get("origin")
    if origin:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.netloc.casefold()
            != websocket.headers.get("host", "").casefold()
        ):
            await websocket.close(code=1008)
            return
    # Joined workers forward dashboard REST calls to the controller; refuse
    # the socket so the UI stays on that forwarded polling fallback.
    if onboarding.assignment.load():
        await websocket.close(code=1008)
        return
    await websocket.accept()
    deployments = community_sync = nodes = None
    tick = 0
    try:
        while True:
            stats, admission = await asyncio.gather(
                _dashboard_source(manager.get_stats),
                _dashboard_source(manager.inference_admission),
            )
            if tick % DASHBOARD_STREAM_SLOW_TICKS == 0:
                deployments, community_sync, nodes = await asyncio.gather(
                    _dashboard_source(sparkdeck.deployments),
                    _dashboard_source(_community_sync_status),
                    _dashboard_source(_dashboard_nodes),
                )
            await websocket.send_json({
                "type": "snapshot",
                "stats": stats,
                "admission": admission,
                "deployments": (
                    None if deployments is None else {"items": deployments}
                ),
                "community_sync": community_sync,
                "nodes": None if nodes is None else {"items": nodes},
            })
            tick += 1
            await asyncio.sleep(DASHBOARD_STREAM_INTERVAL_SECONDS)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/api/temperature-history")
async def get_temperature_history(node_id: str = LOCAL_NODE_ID):
    try:
        return await manager.temperature_history_for_node(node_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/temperature-runs")
async def get_temperature_runs():
    return manager.temperature_runs_state()


@app.get("/api/temperature-runs/{run_id}")
async def get_temperature_run(run_id: str):
    try:
        return manager.temperature_run(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/temperature-runs")
async def arm_temperature_run(req: Request):
    body = await req.json()
    try:
        return await manager.arm_temperature_recording(
            body.get("node_id"),
            body.get("target_temp_c"),
            body.get("trigger_margin_pct", 5),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.post("/api/temperature-runs/cancel")
async def cancel_temperature_run():
    try:
        return await manager.cancel_temperature_recording()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/temperature-runs/{run_id}")
async def rename_temperature_run(run_id: str, req: Request):
    body = await req.json()
    try:
        return manager.rename_temperature_run(run_id, body.get("name"))
    except ValueError as exc:
        status = 404 if "not found" in str(exc) else 400
        raise HTTPException(status, str(exc)) from exc


@app.get("/api/active-request-rates")
async def get_active_request_rates():
    """Small endpoint polled by the token widget at a fixed cadence."""
    return manager.active_requests()


@app.get("/api/v1/live-history")
async def get_live_history():
    """Trailing per-serving-unit throughput history for the History panel.

    The sampler is started on the first request and then runs for the life of
    the process, at whatever cadence the history settings currently say.  While
    recording is switched off it idles and returns no series.
    """
    sparkdeck.history.ensure_sampler()
    return sparkdeck.history.snapshot()


@app.put("/api/v1/live-history/settings")
async def update_live_history_settings(req: Request):
    """Turn history recording on or off and set its sampling cadence.

    Kept separate from the full settings update so the panel can flip its own
    switch without round-tripping every unrelated app setting.
    """
    body = await req.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "history settings must be an object")
    if "enabled" in body:
        if not isinstance(body["enabled"], bool):
            raise HTTPException(400, "enabled must be a boolean")
        sparkdeck.store.set_setting("history_enabled", body["enabled"])
    if "sample_seconds" in body:
        raw_seconds = body["sample_seconds"]
        if isinstance(raw_seconds, bool) or not isinstance(raw_seconds, (int, float, str)):
            raise HTTPException(400, "sample_seconds must be a number of seconds")
        try:
            # Reject junk instead of silently recording the default cadence.
            float(raw_seconds)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "sample_seconds must be a number of seconds") from exc
        sparkdeck.store.set_setting("history_sample_seconds", clamp_sample_seconds(raw_seconds))
    if "enabled" in body and not body["enabled"]:
        # A disabled panel should not keep a trailing hour in memory.
        sparkdeck.history.forget()
    sparkdeck.history.ensure_sampler()
    return sparkdeck.history.snapshot()


# ---------- cluster nodes / node agent ----------
@app.get("/api/agent/info")
async def agent_info():
    """Non-secret metadata used before pairing."""
    return {
        "node_id": manager.agent_credentials.node_id,
        "name": manager.settings.get("cluster_node_name"),
        "protocol_version": AGENT_PROTOCOL_VERSION,
        "pairing_required": True,
        "app_revision": updater.runtime_revision,
        # Feature gates the controller checks before orchestrating a
        # controller-role transfer across the cluster.
        "capabilities": [CONTROLLER_TRANSFER_CAPABILITY],
    }


@app.post("/api/agent/pair")
async def agent_pair(req: Request):
    body = await req.json()
    try:
        pairing_code = body.get("pairing_code") or ""
        result = manager.agent_credentials.pair(
            pairing_code, body.get("controller_id") or ""
        )
    except ValueError as exc:
        raise HTTPException(403, str(exc)) from exc
    result["name"] = manager.settings.get("cluster_node_name")
    return result


@app.get("/api/agent/status")
async def agent_status(req: Request):
    _require_agent(req)
    return await manager.agent_status()


@app.get("/api/agent/health")
async def agent_health(req: Request):
    _require_agent(req)
    return manager.agent_health()


@app.get("/api/agent/system-update")
async def agent_system_update(req: Request):
    _require_agent(req)
    # agent_status runs the local launcher preflight. On Windows that launcher
    # probes this API's /healthz route, so it cannot run on the event loop that
    # must answer the probe.
    return await asyncio.to_thread(updater.agent_status)


@app.post("/api/agent/system-update", status_code=202)
async def agent_start_system_update(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"branch", "revision"}:
            raise ValueError("request must contain only branch and revision")
        return await updater.start_local(str(body["branch"]), str(body["revision"]))
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/agent/system-update/preflight")
async def agent_preflight_system_update(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"branch", "revision"}:
            raise ValueError("request must contain only branch and revision")
        return await updater.preflight_local(str(body["branch"]), str(body["revision"]))
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


# ---------- controller transfer (agent side; never forwarded) ----------

@app.get("/api/agent/controller-transfer")
async def agent_controller_transfer(req: Request):
    _require_agent(req)
    return controller_transfer.agent_status()


@app.post("/api/agent/controller-transfer/preflight")
async def agent_controller_transfer_preflight(req: Request):
    _require_agent(req)
    return controller_transfer.agent_preflight()


@app.post("/api/agent/controller-transfer/receive")
async def agent_controller_transfer_receive(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        return await controller_transfer.agent_receive(body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/agent/controller-transfer/promote", status_code=202)
async def agent_controller_transfer_promote(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        return await controller_transfer.agent_promote(body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/agent/controller-transfer/discard")
async def agent_controller_transfer_discard(req: Request):
    _require_agent(req)
    return controller_transfer.agent_discard()


@app.post("/api/agent/onboarding/rebind")
async def agent_onboarding_rebind(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        # _require_agent just verified this id against the durable pairing;
        # rebind uses it to recognize (and adopt) an un-assigned worker.
        return await onboarding.rebind(
            body, req.headers.get(COORDINATOR_ID_HEADER, ""),
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.patch("/api/agent/node")
async def agent_rename_node(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        if set(body) != {"name"}:
            raise ValueError("request body must contain only name")
        return await manager.rename_cluster_node(LOCAL_NODE_ID, body.get("name"))
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/agent/onboarding/detach")
async def agent_detach_from_controller(req: Request):
    _require_agent(req)
    try:
        return await onboarding.detach()
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/agent/temperature-history")
async def agent_temperature_history(req: Request):
    _require_agent(req)
    return manager.temperature_history()


@app.get("/api/agent/stats")
async def agent_stats(req: Request):
    _require_agent(req)
    return await manager.get_stats()


@app.get("/api/agent/fan-control")
async def agent_fan_control(req: Request):
    _require_agent(req)
    try:
        return manager.local_fan_control_overview()
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.patch("/api/agent/fan-control/max-speed")
async def agent_set_fan_max_speed(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"enabled"}:
            raise ValueError("request body must contain only enabled")
        if not isinstance(body["enabled"], bool):
            raise ValueError("enabled must be a boolean")
        return manager.set_fan_max_speed(body["enabled"])
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not update FanController: {exc}") from exc


@app.patch("/api/agent/fan-control/temperature-override")
async def agent_set_fan_temperature_override(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"temperature_override"}:
            raise ValueError("request body must contain only temperature_override")
        return manager.set_fan_temperature_override(body["temperature_override"])
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not update FanController: {exc}") from exc


@app.patch("/api/agent/fan-control/settings")
async def agent_update_fan_settings(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {
            "mode", "active_settings", "expected_mode",
        }:
            raise ValueError(
                "request body must contain only mode, active_settings, and expected_mode"
            )
        if not isinstance(body["expected_mode"], str):
            raise ValueError("expected_mode must be a string")
        return manager.update_fan_settings(
            body["mode"], body["active_settings"], body["expected_mode"],
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not save FanController settings: {exc}") from exc


@app.get("/api/agent/routeros")
async def agent_routeros(req: Request):
    _require_agent(req)
    return await manager.routeros.overview()


@app.put("/api/agent/routeros/connection")
async def agent_connect_routeros(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        return await manager.routeros.connect(body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.delete("/api/agent/routeros/connection")
async def agent_disconnect_routeros(req: Request):
    _require_agent(req)
    try:
        return manager.routeros.disconnect()
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.patch("/api/agent/routeros/fan-settings")
async def agent_update_routeros_fan(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        return await manager.routeros.update_fan_settings(body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


async def _image_patch_body(req: Request):
    try:
        # JSON can escape each UTF-8 text byte into six bytes.
        body = await read_limited_json(req, 25 * 1024 * 1024)
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        return body
    except RequestBodyTooLarge as exc:
        raise HTTPException(413, "Patch upload is too large") from exc
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/agent/images/patch-builds", status_code=202)
async def agent_start_image_patch(req: Request):
    _require_agent(req)
    try:
        return await image_patch_jobs.start(await _image_patch_body(req), agent=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/agent/images/patch-builds/{job_id}")
async def agent_image_patch_status(job_id: str, req: Request):
    _require_agent(req)
    try:
        return image_patch_jobs.get(job_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/agent/images/pull")
async def agent_pull_image(req: Request):
    _require_agent(req)
    body = await req.json()
    image = str(body.get("image") or "").strip()
    if not image:
        raise HTTPException(400, "image is required")
    # Older controllers omit the field, which keeps the node-local cap.
    # An explicit 0 from the controller means "unlimited", overriding a
    # node that still has a stale cap persisted.
    raw_bandwidth = body.get("max_download_bandwidth_mbps")
    try:
        bandwidth_mbps = (
            parse_bandwidth_mbps(raw_bandwidth)
            if raw_bandwidth is not None else None
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    # Controller's full cap: the re-rate anchor for this dispatched share.
    raw_cluster = body.get("cluster_bandwidth_mbps")
    try:
        cluster_bandwidth_mbps = (
            parse_bandwidth_mbps(raw_cluster)
            if raw_cluster is not None else None
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        return await manager.pull_image_result(
            image, bandwidth_mbps, cluster_bandwidth_mbps,
        )
    except Exception as exc:
        raise HTTPException(502, str(exc)[:500]) from exc


@app.post("/api/agent/bandwidth")
async def agent_apply_bandwidth_cap(req: Request):
    """Re-rate the transfers in flight on this node after a cap change.

    The controller pushes this when its max download bandwidth setting moves,
    so capped workers and pulls here pick up the new value mid-transfer
    instead of finishing at their dispatched rate.
    """
    _require_agent(req)
    body = await req.json()
    try:
        bandwidth_mbps = parse_bandwidth_mbps(
            body.get("max_download_bandwidth_mbps"),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    manager.apply_bandwidth_cap_live(bandwidth_mbps)
    if bandwidth_mbps > 0:
        # Accepting a cap here means this node will run capped pulls, whose
        # proxy/Skopeo helper bootstrap cannot itself be rate limited. Do the
        # one-time uncapped preinstall now, at settings-accept time, instead
        # of mid-pull at the first capped request.
        manager._prefetch_pull_helper_images()
    return {"max_download_bandwidth_mbps": bandwidth_mbps}


@app.post("/api/agent/images/identity")
async def agent_image_identity(req: Request):
    _require_agent(req)
    body = await req.json()
    image = str(body.get("image") or "").strip()
    if not image:
        raise HTTPException(400, "image is required")
    try:
        return {"id": await manager.resolve_image_identity(image)}
    except Exception as exc:
        raise HTTPException(404, str(exc)[:500]) from exc


@app.get("/api/agent/images")
async def agent_images(req: Request):
    _require_agent(req)
    images, containers = await asyncio.gather(
        manager.list_images(), manager.list_containers(),
    )
    return {"images": images, "containers": containers}


@app.delete("/api/agent/images/{image_id:path}")
async def agent_remove_image(image_id: str, req: Request):
    _require_agent(req)
    try:
        return await manager.remove_image(image_id)
    except Exception as exc:
        raise HTTPException(500, str(exc)[:500]) from exc


@app.get("/api/agent/local-path")
async def agent_local_path(path: str, req: Request):
    """Report whether an absolute model directory exists on this node.

    This route lives under ``/api/agent`` so a joined worker executes it
    locally instead of forwarding it to the controller; a controller-only
    filesystem check would misreport shared NAS mounts on every worker.
    """
    _require_agent(req)
    if not isinstance(path, str) or not path.strip():
        raise HTTPException(400, "path is required")

    def check() -> dict:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            raise ValueError("path must be absolute")
        # A stale NFS mount can block a stat indefinitely; keep it off the
        # agent's event loop so health and management routes stay responsive.
        resolved = candidate.resolve()
        return {"path": str(resolved), "exists": resolved.is_dir()}

    try:
        return await asyncio.to_thread(check)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc)[:500]) from exc


@app.get("/api/agent/storage/disks")
async def agent_storage_disks(req: Request):
    _require_agent(req)
    disks, drives = await asyncio.gather(
        asyncio.to_thread(manager.local_discover_disks),
        asyncio.to_thread(manager.local_storage_drives),
    )
    return {"disks": disks, "drives": drives}


@app.get("/api/agent/storage/drives")
async def agent_storage_drives(req: Request):
    _require_agent(req)
    return {"drives": await asyncio.to_thread(manager.local_storage_drives)}


@app.post("/api/agent/storage/drives", status_code=201)
async def agent_add_storage_drive(req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {"label", "path", "id"}:
            raise ValueError("request may contain only label, path, and optional id")
        return await manager.add_local_storage_drive(
            label=body.get("label"),
            path=body.get("path"),
            drive_id=body.get("id"),
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/agent/storage/drives/{drive_id}")
async def agent_remove_storage_drive(drive_id: str, req: Request):
    _require_agent(req)
    try:
        return await manager.remove_local_storage_drive(drive_id)
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/inventory")
async def agent_virtual_nas_inventory(req: Request):
    _require_agent(req)
    models = await asyncio.to_thread(manager.virtual_nas.inventory)
    free_size = await asyncio.to_thread(manager.virtual_nas.free_bytes)
    payload: dict[str, Any] = {"models": models, "free_size": free_size}
    drives_fn = getattr(manager.virtual_nas, "drives_inventory", None)
    if callable(drives_fn):
        payload["drives"] = await asyncio.to_thread(drives_fn)
    return _public_storage_payload(payload)


@app.post("/api/agent/virtual-nas/models/{model_id:path}/files/check")
async def agent_virtual_nas_files_check(model_id: str, req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {"revision", "files", "drive_id"}:
            raise ValueError("request may contain only revision, files, and drive_id")
        revision = body.get("revision")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("revision must be a non-empty string")
        files = body.get("files")
        if (
            not isinstance(files, list)
            or not files
            or any(not isinstance(item, str) or not item.strip() for item in files)
        ):
            raise ValueError("files must contain at least one repository file")
        drive_id = body.get("drive_id")
        if drive_id is not None and not isinstance(drive_id, str):
            raise ValueError("drive_id must be a string")
        check_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        result = await asyncio.to_thread(
            manager.virtual_nas.has_model_files,
            model_id, revision.strip(), files, **check_kwargs,
        )
        return _public_storage_payload(result)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/virtual-nas/models/{model_id:path}/download")
async def agent_virtual_nas_download(model_id: str, req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {
            "revision", "requested_revision", "hf_token",
            "download_cache_baseline_bytes", "files", "operation_id",
            "max_download_bandwidth_mbps", "cluster_bandwidth_mbps", "drive_id",
        }:
            raise ValueError(
                "request may contain only revision, requested_revision, hf_token, "
                "download_cache_baseline_bytes, files, operation_id, "
                "max_download_bandwidth_mbps, cluster_bandwidth_mbps, and drive_id"
            )
        revision = body.get("revision")
        requested_revision = body.get("requested_revision")
        token = body.get("hf_token")
        files = body.get("files")
        operation_id = body.get("operation_id")
        drive_id = body.get("drive_id")
        if drive_id is not None and not isinstance(drive_id, str):
            raise ValueError("drive_id must be a string")
        bandwidth_mbps: float | None = None
        if "max_download_bandwidth_mbps" in body:
            try:
                bandwidth_mbps = parse_bandwidth_mbps(
                    body["max_download_bandwidth_mbps"],
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        # The controller's own cap, dispatched alongside the share so a
        # live settings re-rate scales this transfer by its share of the
        # cluster value instead of a stale node-local setting.
        cluster_bandwidth_mbps: float | None = None
        if "cluster_bandwidth_mbps" in body:
            try:
                cluster_bandwidth_mbps = parse_bandwidth_mbps(
                    body["cluster_bandwidth_mbps"],
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        if operation_id is not None:
            operation_id = _download_operation_id(operation_id)
        if revision is not None and not isinstance(revision, str):
            raise ValueError("revision must be a string")
        if token is not None and not isinstance(token, str):
            raise ValueError("hf_token must be a string")
        if requested_revision is not None and not isinstance(requested_revision, str):
            raise ValueError("requested_revision must be a string")
        if files is not None and (
            not isinstance(files, list)
            or not files
            or any(not isinstance(item, str) or not item.strip() for item in files)
        ):
            raise ValueError("files must contain at least one repository file")
        baseline = body.get("download_cache_baseline_bytes")
        if baseline is not None and (
            isinstance(baseline, bool) or not isinstance(baseline, int) or baseline < 0
        ):
            raise ValueError("download_cache_baseline_bytes must be a non-negative integer")
        if files is not None:
            if operation_id is not None:
                raise ValueError("operation_id cannot be combined with files")
            if baseline is not None:
                raise ValueError(
                    "download_cache_baseline_bytes cannot be combined with files"
                )
            bandwidth_kwargs = (
                {"bandwidth_mbps": bandwidth_mbps} if bandwidth_mbps is not None else {}
            )
            if cluster_bandwidth_mbps is not None:
                bandwidth_kwargs["cluster_bandwidth_mbps"] = cluster_bandwidth_mbps
            if drive_id is not None:
                bandwidth_kwargs["drive_id"] = drive_id
            result = await manager.virtual_nas.download_model_files_checked(
                model_id, revision or "main",
                [item.strip() for item in files],
                explicit_token=token if token is not None else None,
                requested_revision=requested_revision or revision or "main",
                **bandwidth_kwargs,
            )
            return _public_storage_payload(result)
        download_args = [
            model_id, revision or "main", token if token is not None else "",
            requested_revision or revision or "main",
        ]
        if baseline is not None:
            download_args.append(baseline)
        operation_kwargs = {"operation_id": operation_id} if operation_id is not None else {}
        if bandwidth_mbps is not None:
            operation_kwargs["bandwidth_mbps"] = bandwidth_mbps
        if cluster_bandwidth_mbps is not None:
            operation_kwargs["cluster_bandwidth_mbps"] = cluster_bandwidth_mbps
        if drive_id is not None:
            operation_kwargs["drive_id"] = drive_id
        result = await manager.virtual_nas.download_model_checked(*download_args, **operation_kwargs)
        return _public_storage_payload(result)
    except TransferCanceled:
        return {"operation_id": operation_id, "status": "canceled"}
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


def _download_operation_id(value: object) -> str:
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError("operation_id must be a UUID")
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise ValueError("operation_id must be a UUID") from exc


@app.post("/api/agent/virtual-nas/downloads/{operation_id}/cancel")
async def agent_virtual_nas_cancel_download(operation_id: str, req: Request):
    _require_agent(req)
    try:
        operation_id = _download_operation_id(operation_id)
        return _public_storage_payload(
            await manager.virtual_nas.cancel_download_operation(operation_id)
        )
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/models/{model_id:path}/files/size")
async def agent_virtual_nas_files_size(
    req: Request,
    model_id: str,
    revision: str,
    files: list[str] = Query(min_length=1),
    drive_id: str | None = None,
):
    _require_agent(req)
    size_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
    result = await asyncio.to_thread(
        manager.virtual_nas.estimate_model_files_bytes,
        model_id, revision, files, **size_kwargs,
    )
    return _public_storage_payload(result)


@app.get("/api/agent/virtual-nas/models/{model_id:path}/files/export")
async def agent_virtual_nas_files_export(
    req: Request,
    model_id: str,
    revision: str,
    requested_revision: str | None = None,
    files: list[str] = Query(min_length=1),
    drive_id: str | None = None,
):
    _require_agent(req)
    try:
        export_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        stream = manager.virtual_nas.export_model_files(
            model_id, revision, files, requested_revision, **export_kwargs,
        )
        return StreamingResponse(stream, media_type=FILE_STREAM_CONTENT_TYPE)
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.put("/api/agent/virtual-nas/models/{model_id:path}/files/import")
async def agent_virtual_nas_files_import(
    model_id: str, req: Request, drive_id: str | None = None,
):
    _require_agent(req)
    expected_header = req.headers.get("x-sparkdeck-expected-bytes")
    model_bytes_header = req.headers.get("x-sparkdeck-model-bytes")
    try:
        expected_bytes = int(expected_header) if expected_header is not None else None
        model_bytes = int(model_bytes_header) if model_bytes_header is not None else None
        if expected_bytes is not None and expected_bytes < 0:
            raise ValueError("X-SparkDeck-Expected-Bytes must not be negative")
        if model_bytes is not None and model_bytes <= 0:
            raise ValueError("X-SparkDeck-Model-Bytes must be positive")
        import_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        result = await manager.virtual_nas.import_model_files(
            model_id, req.stream(), expected_bytes=expected_bytes,
            required_model_bytes=model_bytes, **import_kwargs,
        )
        return _public_storage_payload(result)
    except (TypeError, ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/models/{model_id:path}/export")
async def agent_virtual_nas_export(
    model_id: str, req: Request, drive_id: str | None = None,
):
    _require_agent(req)
    try:
        stream = (
            manager.virtual_nas.export_model(model_id, drive_id=drive_id)
            if drive_id is not None
            else manager.virtual_nas.export_model(model_id)
        )
        return StreamingResponse(stream, media_type=FILE_STREAM_CONTENT_TYPE)
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.put("/api/agent/virtual-nas/models/{model_id:path}/import")
async def agent_virtual_nas_import(
    model_id: str, req: Request, drive_id: str | None = None,
):
    _require_agent(req)
    expected_header = req.headers.get("x-sparkdeck-expected-bytes")
    model_bytes_header = req.headers.get("x-sparkdeck-model-bytes")
    try:
        expected_bytes = int(expected_header) if expected_header is not None else None
        model_bytes = int(model_bytes_header) if model_bytes_header is not None else None
        if expected_bytes is not None and expected_bytes < 0:
            raise ValueError("X-SparkDeck-Expected-Bytes must not be negative")
        if model_bytes is not None and model_bytes <= 0:
            raise ValueError("X-SparkDeck-Model-Bytes must be positive")
        import_kwargs: dict[str, Any] = {
            "expected_bytes": expected_bytes,
            "required_model_bytes": model_bytes,
        }
        if drive_id is not None:
            import_kwargs["drive_id"] = drive_id
        result = await manager.virtual_nas.import_model(
            model_id, req.stream(), **import_kwargs,
        )
        return _public_storage_payload(result)
    except (TypeError, ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/virtual-nas/models/{model_id:path}/export-capability")
async def agent_virtual_nas_export_capability(model_id: str, req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if (
            not isinstance(body, dict)
            or "revision" not in body
            or set(body) - {"revision", "drive_id"}
            or (body["revision"] is not None and not isinstance(body["revision"], str))
            or (body.get("drive_id") is not None and not isinstance(body.get("drive_id"), str))
        ):
            raise ValueError("direct transfer capability request requires a revision")
        drive_id = body.get("drive_id")
        capability = await asyncio.to_thread(
            manager.virtual_nas.issue_direct_export_capability,
            model_id, body["revision"], drive_id,
        )
        return {"capability": capability}
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (TypeError, ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/models/{model_id:path}/export-direct")
async def agent_virtual_nas_export_direct(model_id: str, req: Request):
    try:
        stream = manager.virtual_nas.export_model_with_capability(
            model_id, req.headers.get("X-SparkDeck-Direct-Transfer-Capability", ""),
        )
        return StreamingResponse(stream, media_type=FILE_STREAM_CONTENT_TYPE)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/virtual-nas/models/{model_id:path}/import-from-peer")
async def agent_virtual_nas_import_from_peer(model_id: str, req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        required_keys = {
            "source_agent_url", "source_capability", "model_bytes", "transfer_id",
        }
        if (
            not isinstance(body, dict)
            or not required_keys.issubset(set(body))
            or set(body) - (required_keys | {"target_drive_id"})
        ):
            raise ValueError("direct transfer request has invalid fields")
        source_agent_url = normalize_agent_url(body["source_agent_url"])
        if urlsplit(source_agent_url).scheme != "http":
            raise ValueError("direct transfer source must use HTTP on the fabric")
        ipaddress.ip_address(urlsplit(source_agent_url).hostname or "")
        source_capability = body["source_capability"]
        model_bytes = body["model_bytes"]
        transfer_id = body["transfer_id"]
        target_drive_id = body.get("target_drive_id")
        if (
            not isinstance(source_capability, str)
            or isinstance(model_bytes, bool) or not isinstance(model_bytes, int) or model_bytes <= 0
            or not isinstance(transfer_id, str) or not transfer_id
            or (target_drive_id is not None and not isinstance(target_drive_id, str))
        ):
            raise ValueError("direct transfer request has invalid values")
        peer_kwargs: dict[str, Any] = {}
        if target_drive_id is not None:
            peer_kwargs["target_drive_id"] = target_drive_id
        result = await manager.virtual_nas.import_model_from_peer(
            model_id, source_agent_url, source_capability,
            req.headers.get(COORDINATOR_ID_HEADER, ""), model_bytes, transfer_id,
            **peer_kwargs,
        )
        return _public_storage_payload(result)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (TypeError, ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/virtual-nas/models/{model_id:path}/local-transfer")
async def agent_virtual_nas_local_transfer(model_id: str, req: Request):
    _require_agent(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {
            "source_drive_id", "target_drive_id", "mode",
            "revision", "requested_revision", "transfer_id",
        }:
            raise ValueError("local transfer request has invalid fields")
        result = await manager.virtual_nas.copy_model_between_drives(
            model_id,
            body.get("source_drive_id") or "default",
            body.get("target_drive_id") or "",
            mode=body.get("mode") or "copy",
            revision=body.get("revision"),
            requested_revision=body.get("requested_revision"),
            transfer_id=body.get("transfer_id"),
        )
        return _public_storage_payload(result)
    except TransferCanceled:
        return {"status": "canceled"}
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (TypeError, ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/models/{model_id:path}/local-transfers/{transfer_id}")
async def agent_virtual_nas_local_transfer_status(
    model_id: str, transfer_id: str, req: Request,
):
    _require_agent(req)
    try:
        return manager.virtual_nas.local_transfer_status(transfer_id)
    except LookupError as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/agent/virtual-nas/models/{model_id:path}/local-transfers/{transfer_id}")
async def agent_virtual_nas_cancel_local_transfer(
    model_id: str, transfer_id: str, req: Request,
):
    _require_agent(req)
    try:
        return await manager.virtual_nas.cancel_local_transfer(transfer_id)
    except (LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/agent/virtual-nas/models/{model_id:path}/peer-imports/{transfer_id}")
async def agent_virtual_nas_peer_import_status(model_id: str, transfer_id: str, req: Request):
    _require_agent(req)
    try:
        return manager.virtual_nas.peer_import_status(transfer_id)
    except LookupError as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/agent/virtual-nas/models/{model_id:path}/peer-imports/{transfer_id}")
async def agent_virtual_nas_cancel_peer_import(
    model_id: str, transfer_id: str, req: Request, drive_id: str | None = None,
):
    _require_agent(req)
    try:
        cancel_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        return await manager.virtual_nas.cancel_peer_import(
            model_id, transfer_id, **cancel_kwargs,
        )
    except (LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/agent/virtual-nas/models/{model_id:path}")
async def agent_virtual_nas_delete(
    model_id: str, req: Request, drive_id: str | None = None,
):
    _require_agent(req)
    try:
        delete_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        return _public_storage_payload(
            await manager.delete_virtual_nas_model(
                LOCAL_NODE_ID, model_id, **delete_kwargs,
            )
        )
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/embeddings")
async def agent_embeddings(req: Request):
    """Serve one embedding request from this node's own model cache."""
    _require_agent(req)
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    if not isinstance(body, dict) or set(body) - {
        "model_id", "revision", "inputs", "normalize",
    }:
        raise HTTPException(
            400,
            "request may contain only model_id, revision, inputs, and normalize",
        )
    revision = body.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise HTTPException(400, "revision must be a string")
    normalize = body.get("normalize", True)
    if not isinstance(normalize, bool):
        raise HTTPException(400, "normalize must be a boolean")
    try:
        inputs = normalize_embedding_inputs(body.get("inputs"))
    except EmbeddingError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        return await manager.embed_local(
            str(body.get("model_id") or ""), revision, inputs, normalize=normalize,
        )
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/agent/inference/health")
async def agent_inference_health(req: Request):
    _require_agent(req)
    body = await _inference_json(
        req, MAX_INFERENCE_REQUEST_BYTES + MAX_CLUSTER_ROUTING_ENVELOPE_BYTES,
    )
    model = str(body.get("model") or "").strip()
    if not model:
        raise HTTPException(400, "model is required")
    container_name = body.pop("_sparkdeck_container_name", None)
    deployment_id = body.pop("_sparkdeck_deployment_id", None)
    strict_health = body.get("strict_health") is True
    single_target = body.get("single_target") is True
    try:
        ready = await manager.inference_target_health(
            model, container_name=container_name, deployment_id=deployment_id,
            **({"strict_health": True} if strict_health else {}),
            **({"single_target": True} if single_target else {}),
        )
        return {
            "ready": ready, "model": model,
            **({"health_status": 200 if ready else None} if strict_health else {}),
        }
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/agent/inference/{endpoint:path}")
async def agent_inference(endpoint: str, req: Request):
    _require_agent(req)
    if endpoint not in {"chat/completions", "completions"}:
        raise HTTPException(404, "inference endpoint not found")
    body = await _inference_json(
        req, MAX_INFERENCE_REQUEST_BYTES + MAX_CLUSTER_ROUTING_ENVELOPE_BYTES,
    )
    model = str(body.get("model") or "").strip()
    if not model:
        raise HTTPException(400, "model is required")
    container_name = body.pop("_sparkdeck_container_name", None)
    deployment_id = body.pop("_sparkdeck_deployment_id", None)
    caller_ip = _normalized_caller_ip(body.pop("_sparkdeck_caller_ip", None))
    startup_benchmark = bool(body.pop("_sparkdeck_startup_benchmark", False))
    cancel = asyncio.Event()
    watcher = _watch_disconnect(req, cancel)
    stream = False
    try:
        result = (
            await manager._vllm_chat(
                model, body, bool(body.get("stream")), cancel,
                container_name=container_name, deployment_id=deployment_id,
                caller_ip=caller_ip, startup_benchmark=startup_benchmark,
            )
            if endpoint == "chat/completions"
            else await manager._vllm_completions(
                model, body, bool(body.get("stream")), cancel,
                container_name=container_name, deployment_id=deployment_id,
                caller_ip=caller_ip, startup_benchmark=startup_benchmark,
            )
        )
        stream = hasattr(result, "__aiter__")
    except ClientAbort:
        return Response(status_code=499)
    except LookupError as exc:
        raise HTTPException(404, {
            "type": "replica_unavailable", "message": str(exc),
        }) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, {
            "type": "upstream_error", "message": exc.response.text[:500],
        }) from exc
    finally:
        if not stream:
            watcher.cancel()
    if stream:
        return StreamingResponse(
            _guard_stream(result, watcher), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return result


@app.get("/api/agent/token-usage")
async def agent_token_usage(req: Request):
    _require_agent(req)
    return manager.token_usage_sync_snapshot()


@app.post("/api/agent/token-usage")
async def agent_merge_token_usage(req: Request):
    _require_agent(req)
    try:
        changed = manager.merge_token_usage_sync(await req.json())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"enabled": True, "changed": changed}


@app.put("/api/agent/community-pairing")
async def agent_apply_community_pairing(req: Request):
    """Apply a controller-pushed community sign-in without overriding others."""
    _require_agent(req)
    body = await req.json()
    sub = body.get("sub") if isinstance(body, dict) else None
    email = body.get("email") if isinstance(body, dict) else None
    refresh_token = body.get("refresh_token") if isinstance(body, dict) else None
    if not isinstance(sub, str) or not sub:
        raise HTTPException(400, "sub is required")
    if refresh_token is not None and not isinstance(refresh_token, str):
        raise HTTPException(400, "refresh_token must be a string")
    with sparkdeck.store.locked():
        existing = sparkdeck.store.get_setting(
            "device_pairing", {"status": "not_paired"})
        if existing.get("status") == "paired":
            if existing.get("sub") == sub:
                if refresh_token and refresh_token != existing.get("refresh_token"):
                    # Merge a rotated token into the existing pairing; a fresh
                    # token also clears a stale token_invalid flag.
                    sparkdeck.store.set_setting("device_pairing", {
                        "status": "paired",
                        "sub": sub,
                        "email": email or existing.get("email"),
                        "refresh_token": refresh_token,
                    })
                sparkdeck.store.promote_outbox_for_pairing()
                return {"applied": True, "already": True}
            return {"applied": False, "existing": {"email": existing.get("email")}}
        pairing = {"status": "paired", "sub": sub, "email": email}
        if refresh_token:
            # Stored locally (never echoed back) so this node's uploader can
            # mint ID tokens for consented telemetry uploads.
            pairing["refresh_token"] = refresh_token
        sparkdeck.store.bind_community_contributor(sub)
        sparkdeck.store.set_setting("device_pairing", pairing)
        sparkdeck.store.promote_outbox_for_pairing()
    return {"applied": True}


@app.delete("/api/agent/community-pairing")
async def agent_apply_community_unpairing(req: Request):
    """Unpair only when the local pairing belongs to the same account."""
    _require_agent(req)
    try:
        body = await req.json()
    except json.JSONDecodeError:
        body = {}
    sub = body.get("sub") if isinstance(body, dict) else None
    if not isinstance(sub, str) or not sub:
        # A missing sub would act as a wildcard; refuse it outright.
        raise HTTPException(400, "sub is required")
    result, existing = await sparkdeck.unpair_community_device(sub)
    if result == "already":
        return {"applied": True, "already": True}
    if result == "conflict":
        return {"applied": False, "existing": {"email": existing.get("email")}}
    _clear_community_browser_sessions(sub)
    return {"applied": True}


@app.put("/api/agent/community-consent")
async def agent_apply_community_consent(req: Request):
    """Apply controller-owned sharing consent on this worker."""
    _require_agent(req)
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    enabled = body.get("enabled") if isinstance(body, dict) else None
    telemetry_cluster_id = (
        body.get("telemetry_cluster_id") if isinstance(body, dict) else None
    )
    if not isinstance(enabled, bool):
        raise HTTPException(400, "enabled must be a boolean")
    if telemetry_cluster_id is not None and not isinstance(telemetry_cluster_id, str):
        raise HTTPException(400, "telemetry_cluster_id must be a string")
    if telemetry_cluster_id is None:
        await sparkdeck.set_community_consent(enabled)
    else:
        await sparkdeck.set_community_consent(enabled, telemetry_cluster_id)
    return {"applied": True, "enabled": enabled}


@app.get("/api/agent/llama-rpc")
async def agent_llama_rpc_status(req: Request):
    _require_agent(req)
    return manager.llama_rpc_status()


@app.post("/api/agent/llama-rpc")
async def agent_start_llama_rpc(req: Request):
    _require_agent(req)
    body = await req.json()
    try:
        return await manager.start_llama_rpc_worker(
            body.get("host") or "", body.get("port")
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/agent/llama-rpc")
async def agent_stop_llama_rpc(req: Request):
    _require_agent(req)
    return await manager.stop_llama_rpc_worker()


@app.post("/api/agent/containers")
async def agent_create_container(req: Request):
    _require_agent(req)
    body = await req.json()
    if not body.get("model") or not body.get("cluster_member"):
        raise HTTPException(400, "model and cluster_member are required")
    try:
        return await manager.create_container(
            model=body["model"],
            port=body.get("port"),
            engine=body.get("engine", "vllm"),
            gpu_memory_utilization=body.get("gpu_memory_utilization"),
            gpu_memory_gb=body.get("gpu_memory_gb"),
            environment=body.get("environment"),
            runtime_file_mounts=body.get("runtime_file_mounts"),
            extra_args=body.get("extra_args") or [],
            name=body.get("name"),
            image=body.get("image"),
            sg_tp_size=body.get("sg_tp_size"),
            sg_context_length=body.get("sg_context_length"),
            sg_max_running_requests=body.get("sg_max_running_requests"),
            sg_mem_fraction=body.get("sg_mem_fraction"),
            sg_image=body.get("sg_image"),
            sg_cpu_affinity=body.get("sg_cpu_affinity"),
            cluster_member=body.get("cluster_member"),
            hf_token=body.get("hf_token"),
            sparkdeck_deployment_id=body.get("sparkdeck_deployment_id"),
            llama_artifact=body.get("llama_artifact"),
            llama_context_length=body.get("llama_context_length"),
            llama_parallel_slots=body.get("llama_parallel_slots"),
            llama_gpu_layers=body.get("llama_gpu_layers"),
            ninfer_artifact=body.get("ninfer_artifact"),
            shm_size=body.get("shm_size"),
            infiniband_device=body.get("infiniband_device"),
        )
    except Exception as exc:
        detail = str(exc)
        credential = body.get("hf_token")
        if isinstance(credential, str) and credential:
            detail = detail.replace(credential, "[REDACTED]")
        detail = _redact_log(detail)
        raise HTTPException(500, detail) from exc


@app.post("/api/agent/containers/{name}/start")
async def agent_start_container(name: str, req: Request):
    await _require_managed_agent_container(name, req)
    return await manager.start_container(name, explicit=True)


@app.post("/api/agent/containers/{name}/stop")
async def agent_stop_container(name: str, req: Request, explicit: bool = False):
    try:
        await _require_managed_agent_container(name, req)
    except HTTPException as exc:
        if exc.status_code != 404 or name not in getattr(manager, "cluster_member_launches", {}):
            raise
        # A tracked launch can outlive its Docker container. Permit cleanup
        # only after Docker confirms absence, never for an existing unmanaged
        # container with the same name. Authentication above still applies.
        try:
            await asyncio.to_thread(manager.client.containers.get, name)
        except docker.errors.NotFound:
            pass
        else:
            raise exc
    return await manager.stop_container(name, explicit=explicit)


@app.post("/api/agent/containers/{name}/environment/check")
async def agent_check_container_environment(name: str, req: Request):
    await _require_managed_agent_container(name, req)
    body = await req.json()
    try:
        return await manager.container_environment_drift(
            name, body.get("environment"),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/agent/containers/{name}")
async def agent_remove_container(
    name: str, req: Request, preserve_strata_volumes: bool = False,
):
    _require_agent(req)
    try:
        return await manager.remove_cluster_member(
            name, preserve_strata_volumes=preserve_strata_volumes,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/agent/volumes/strata/prune")
async def agent_prune_strata_volumes(req: Request):
    """Reclaim prepared Strata /data volumes by deployment key.

    The controller reaches this when a Strata record's volumes outlive every
    container that carried their key (a failed replacement after the old
    members were already removed).
    """
    _require_agent(req)
    body = await req.json()
    keys = body.get("deployment_keys")
    if (
        not isinstance(keys, list)
        or not keys
        or any(not isinstance(item, str) or not item.strip() for item in keys)
    ):
        raise HTTPException(400, "deployment_keys must contain non-empty strings")
    await asyncio.to_thread(
        manager._drop_strata_data_volumes, [item.strip() for item in keys],
    )
    return {"ok": True}


@app.get("/api/agent/containers/{name}/state")
async def agent_container_state(name: str, req: Request, check_ready: bool = False):
    await _require_managed_agent_container(name, req)
    container = await manager._container_by_name(name)
    if container is None:
        raise HTTPException(404, "managed container not found")
    ready = None
    if check_ready:
        ready = container.get("status") == "running" and await manager._check_ready(
            container, strict_health=True,
        )
    state = {"name": name, "status": container.get("status"), "ready": ready}
    # Report the names observed on this container, not pending launch settings.
    # Targeted routing needs these to address the currently running engine.
    if isinstance(container.get("served_models"), list):
        state["served_models"] = list(container["served_models"])
    if container.get("served_model"):
        state["served_model"] = container["served_model"]
    return state


@app.get("/api/agent/containers/{name}/logs")
async def agent_container_logs(name: str, req: Request, tail: int = 300):
    _require_agent(req)
    try:
        return {
            "logs": await manager.get_cluster_member_logs(
                name, max(1, min(tail, 100_000))
            )
        }
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/nodes")
async def pair_cluster_node(req: Request):
    try:
        return await manager.pair_node(await req.json())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.patch("/api/nodes/{node_id}")
async def update_cluster_node(node_id: str, req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        if set(body) == {"name"}:
            return await manager.rename_cluster_node(node_id, body["name"])
        if set(body) == {"hidden_from_dashboard"}:
            return await manager.set_cluster_node_dashboard_hidden(
                node_id, body["hidden_from_dashboard"],
            )
        # Preserve the legacy general registry editor for enabled/network
        # configuration. Only its exact name-only form gains propagation.
        try:
            return manager.node_registry.update(node_id, body)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/nodes/{node_id}/refresh")
async def refresh_cluster_node(node_id: str):
    try:
        return await manager.refresh_node(node_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/nodes/{node_id}")
async def remove_cluster_node(node_id: str):
    try:
        removed = await manager.detach_cluster_node(node_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not removed:
        raise HTTPException(404, "node not found")
    return {"ok": True}


@app.post("/api/deployments/{deployment_id}/{action}")
async def deployment_action(deployment_id: str, action: str):
    try:
        result = await manager.deployment_action(deployment_id, action)
        if action == "remove" and result.get("ok"):
            sparkdeck.remove_manager_deployment_registration(deployment_id)
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/deployments/{deployment_id}/settings")
async def update_deployment_settings(deployment_id: str, req: Request):
    try:
        return manager.update_deployment_settings(deployment_id, await req.json())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/deployments/{deployment_id}/alias")
async def update_deployment_alias(deployment_id: str, req: Request):
    try:
        body = await req.json()
        return manager.update_deployment_alias(deployment_id, body.get("alias"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/deployments/{deployment_id}/pricing")
async def update_deployment_pricing(deployment_id: str, req: Request):
    try:
        return await manager.update_deployment_pricing(
            deployment_id, await req.json()
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/deployments/{deployment_id}/logs")
async def deployment_logs(deployment_id: str):
    try:
        return await manager.deployment_logs(deployment_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/disk")
async def get_disk():
    return await manager.get_disk()


@app.get("/api/disk-manager/browse")
async def browse_disk_manager(path: str = "/"):
    try:
        return await asyncio.to_thread(browse_directories, path)
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/disk-manager/scan")
async def scan_disk_manager(payload: dict):
    try:
        return disk_scan_jobs.start(payload.get("path"))
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/disk-manager/scan/{scan_id}")
async def poll_disk_manager_scan(scan_id: str, since: int = 0):
    try:
        return disk_scan_jobs.poll(scan_id, since)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/disk-manager/scan/{scan_id}/cancel")
async def cancel_disk_manager_scan(scan_id: str):
    try:
        return disk_scan_jobs.cancel(scan_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/disk-manager/delete")
async def delete_disk_manager_entries(payload: dict):
    try:
        return await asyncio.to_thread(
            delete_entries, payload.get("root"), payload.get("paths"),
        )
    except (ValueError, FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------- lifetime token stats ----------
@app.get("/api/token-stats")
async def get_token_stats():
    return manager.get_token_stats()


@app.post("/api/token-stats/sync")
async def sync_token_stats():
    """Synchronize paired-node counters before returning a final reading."""
    status = await manager.sync_token_usage_once()
    # Pull/merge failures make this reading incomplete. A fan-out failure does
    # not: the controller has already incorporated every peer's counters.
    if status.get("pull_error"):
        raise HTTPException(
            503, f"Could not synchronize token usage: {status['pull_error']}",
        )
    return manager.get_token_stats()


@app.post("/api/token-stats/reset")
async def reset_token_stats():
    return manager.reset_token_stats()


@app.post("/api/token-stats/session-reset")
async def reset_session_token_stats():
    """Clear only the session counters, not the persisted lifetime stats."""
    return manager.reset_session_token_stats()


@app.put("/api/token-stats/alias")
async def update_usage_alias(req: Request):
    try:
        body = await req.json()
        return manager.update_usage_alias(
            body.get("model"),
            body.get("alias"),
            merge_group=body.get("merge_group"),
            update_merge_group="merge_group" in body,
        )
    except ValueError as exc:
        status = 404 if str(exc) == "usage model not found" else 400
        raise HTTPException(status, str(exc)) from exc


@app.put("/api/token-stats/pricing")
async def update_usage_pricing(req: Request):
    """Record rates for a usage identity that no deployment owns."""
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return manager.update_usage_pricing(body.get("model"), body)
    except ValueError as exc:
        status = 404 if str(exc) == "usage model not found" else 400
        raise HTTPException(status, str(exc)) from exc


@app.put("/api/token-stats/rules")
async def update_usage_routing_rule(req: Request):
    try:
        body = await req.json()
        return manager.update_usage_routing_rule(
            body.get("source"), body.get("destination")
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/token-stats/rules/{source:path}")
async def delete_usage_routing_rule(source: str):
    try:
        return manager.delete_usage_routing_rule(source)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.delete("/api/token-stats/{model_path:path}")
async def erase_usage_model(model_path: str):
    try:
        return manager.erase_usage_model(model_path)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/token-cost/{model_path:path}")
async def get_token_cost(model_path: str, session: bool = False):
    stats = manager.session_token_stats.get(model_path) if session else None
    return manager.calculate_cost(model_path, stats)


# ---------- hourly / daily token stats (Usage → Analysis) ----------
@app.get("/api/token-stats/hourly")
async def get_hourly_token_stats(start: str | None = None,
                                 end: str | None = None):
    return manager.get_hourly_token_stats(start, end)


@app.get("/api/token-stats/daily")
async def get_daily_token_stats(start: str | None = None,
                                end: str | None = None,
                                weeks: int = 12):
    return manager.get_daily_token_stats(start, end, weeks)


# ---------- fan control ----------
@app.get("/api/fan/max-speed")
async def get_fan_max_speed():
    return manager.get_fan_max_speed()


@app.post("/api/fan/max-speed")
async def set_fan_max_speed(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"enabled"}:
            raise ValueError("request body must contain only enabled")
        if not isinstance(body["enabled"], bool):
            raise ValueError("enabled must be a boolean")
        return manager.set_fan_max_speed(body["enabled"])
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not update FanController: {exc}") from exc


@app.get("/api/fan/settings")
async def get_fan_settings():
    try:
        return manager.get_fan_settings()
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/fan/settings")
async def update_fan_settings(req: Request):
    try:
        body = await req.json()
    except Exception as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    try:
        return manager.update_fan_settings(
            body.get("mode"),
            body.get("active_settings"),
            body.get("expected_mode"),
        )
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not save FanController settings: {exc}") from exc


# ---------- settings ----------
@app.get("/api/settings")
async def get_settings():
    return manager.public_settings()


@app.post("/api/settings")
async def update_settings(req: Request):
    try:
        return await manager.update_settings(await req.json())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------- containers ----------
@app.get("/api/containers")
async def list_containers():
    containers = await manager.list_containers()
    return [_public_container(container) for container in containers]


@app.post("/api/containers")
async def create_container(req: Request):
    body = await req.json()
    if not body.get("model"):
        raise HTTPException(400, "model is required")
    try:
        # New clients send a deployment mode even for single-node launches.
        # Old clients omit it and retain the original local-container path.
        if body.get("deployment_mode") or body.get("node_ids"):
            cluster = await manager.create_deployment(body)
            try:
                await sparkdeck.register_manager_deployment(cluster)
            except Exception as registration_error:
                try:
                    rollback = await manager.deployment_action(
                        cluster["id"], "remove",
                    )
                    if not rollback.get("ok"):
                        errors = "; ".join(
                            str(item) for item in rollback.get("errors") or []
                        ) or "Manager did not confirm removal"
                        raise RuntimeError(errors)
                except Exception as rollback_error:
                    raise RuntimeError(
                        f"deployment {cluster['id']} was created but catalog "
                        f"registration failed ({registration_error}); rollback "
                        f"failed: {rollback_error}"
                    ) from registration_error
                raise
            return cluster
        return await manager.create_container(
            model=body["model"],
            port=body.get("port"),
            engine=body.get("engine", "vllm"),
            gpu_memory_utilization=body.get("gpu_memory_utilization"),
            gpu_memory_gb=body.get("gpu_memory_gb"),
            environment=body.get("environment"),
            extra_args=body.get("extra_args") or [],
            name=body.get("name"),
            image=body.get("image"),
            # SGLang-specific fields
            sg_tp_size=body.get("sg_tp_size"),
            sg_context_length=body.get("sg_context_length"),
            sg_max_running_requests=body.get("sg_max_running_requests"),
            sg_mem_fraction=body.get("sg_mem_fraction"),
            sg_image=body.get("sg_image"),
            sg_cpu_affinity=body.get("sg_cpu_affinity"),
            ninfer_artifact=body.get("ninfer_artifact"),
        )
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/containers/{name}/start")
async def start_container(name: str):
    try:
        return await manager.start_container(name, explicit=True)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/containers/{name}/stop")
async def stop_container(name: str):
    try:
        return await manager.stop_container(name, explicit=True)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.put("/api/containers/{name}/settings")
async def update_container_settings(name: str, req: Request):
    body = await req.json()
    try:
        return await manager.update_container_settings(name, body.get("settings") or {})
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.put("/api/containers/{name}/alias")
async def update_container_alias(name: str, req: Request):
    body = await req.json()
    try:
        return await manager.update_container_alias(name, body.get("alias"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.delete("/api/containers/{name}")
async def remove_container(name: str):
    try:
        return await manager.remove_container(name)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/containers/{name}/logs")
async def get_logs(name: str, tail: int = 200):
    try:
        return {"logs": await manager.get_logs(name, tail)}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/containers/{name}/recipe", status_code=201)
async def save_container_recipe(name: str):
    """Import a running container's launch command into a saved recipe."""
    try:
        recipe = await manager.container_to_recipe(name)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _recipe_detail(recipe)


# ---------- images ----------
@app.get("/api/images")
async def list_images():
    return await manager.list_images()


@app.post("/api/images/pull")
async def pull_image(req: Request):
    body = await req.json()
    image = body.get("image")
    if not image:
        raise HTTPException(400, "image is required")
    try:
        node_ids = _requested_node_ids(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if node_ids is not None:
        async def selected_pull_events():
            try:
                result = await manager.pull_image_on_nodes(image, node_ids)
                yield f"data: {json.dumps(result)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: {\"done\": true}\n\n"
        return StreamingResponse(
            selected_pull_events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return StreamingResponse(
        manager.pull_image_stream(image),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _v1_image_item(raw: dict, containers: list[dict]) -> dict:
    used_images = {str(item.get("image") or "") for item in containers}
    tags = raw.get("tags") or []
    first_tag = tags[0] if tags else None
    repository = first_tag
    tag = None
    if first_tag and ":" in first_tag.rsplit("/", 1)[-1]:
        repository, tag = first_tag.rsplit(":", 1)
    folded = " ".join(tags).casefold()
    runtimes = []
    if raw.get("is_vllm") or "vllm" in folded:
        runtimes.append("vllm")
    if "sglang" in folded:
        runtimes.append("sglang")
    if "llama.cpp" in folded or "ggml-org/llama" in folded:
        runtimes.append("llama.cpp")
    return {
        **raw,
        "repository": repository,
        "tag": tag,
        "created_at": raw.get("created"),
        "runtimes": runtimes,
        "in_use": raw.get("id") in used_images or raw.get("full_id") in used_images or any(
            image in used_images for image in tags
        ),
    }


async def _v1_image_inventory() -> dict:
    inventory = await manager.cluster_image_inventory()
    # Independent builds can have different Docker creation metadata and IDs.
    # Only group actual immutable IDs verified by the same completed build;
    # a tag alone never establishes identity after retagging/rebuilding.
    verified = {}
    for job in image_patch_jobs.verified_images():
        if job.get("status") != "succeeded" or not job.get("files"):
            continue
        nodes = job.get("nodes") or []
        base_ids = {node.get("base_id") for node in nodes}
        identities = [node.get("base_identity") for node in nodes]
        same_base = (
            all(valid_base_image_identity(identity) for identity in identities) and len(set(identities)) == 1
            if any(identity is not None for identity in identities) else len(base_ids) == 1
        )
        if not same_base or not all(
            node.get("status") == "succeeded"
            and re.fullmatch(r"sha256:[0-9a-f]{64}", str(node.get("image_id") or ""))
            and re.fullmatch(r"sha256:[0-9a-f]{64}", str(node.get("base_id") or ""))
            for node in nodes
        ):
            continue
        for node in nodes:
            verified.setdefault((node["node_id"], node["image_id"], job["image"]), job)
    merged: dict[str, dict] = {}
    for result in inventory["results"]:
        node = result["node"]
        for raw in result["images"]:
            item = _v1_image_item(raw, result["containers"])
            patch_job = next((verified[(node["id"], raw.get("full_id"), tag)]
                              for tag in raw.get("tags") or []
                              if (node["id"], raw.get("full_id"), tag) in verified), None)
            if patch_job:
                item = _v1_image_item({**raw, "id": "patch-build:" + patch_job["id"],
                                       "tags": [patch_job["image"]]}, result["containers"]) | {
                    "in_use": item["in_use"], "full_id": None,
                    "patch_build_id": patch_job["id"], "node_image_ids": {},
                }
            key = str(item.get("id") or (item.get("tags") or [""])[0])
            if not key:
                continue
            current = merged.setdefault(key, {
                **item, "node_ids": [], "selected_nodes": [],
            })
            current["in_use"] = bool(current.get("in_use") or item.get("in_use"))
            current["node_ids"].append(node["id"])
            current["selected_nodes"].append(node)
            if patch_job:
                current["node_image_ids"][node["id"]] = raw["full_id"]
    return {
        "items": list(merged.values()),
        "partial": inventory["partial"],
        "errors": inventory["errors"],
    }


async def _v1_image_items() -> list[dict]:
    return (await _v1_image_inventory())["items"]


@app.get("/api/v1/images/patch-builds")
async def v1_image_patch_builds():
    return image_patch_jobs.list()


@app.post("/api/v1/images/patch-builds", status_code=202)
async def v1_start_image_patch_build(req: Request):
    try:
        return await image_patch_jobs.start(await _image_patch_body(req))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/v1/images")
async def v1_list_images():
    return await _v1_image_inventory()


@app.get("/api/v1/nodes")
async def v1_nodes():
    nodes = await manager.cluster_nodes()
    return {"items": [manager.public_target_node(node) for node in nodes]}


@app.patch("/api/v1/nodes/{node_id}")
async def v1_update_node(node_id: str, req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        if set(body) == {"name"}:
            return await manager.rename_cluster_node(node_id, body.get("name"))
        if set(body) == {"hidden_from_dashboard"}:
            return await manager.set_cluster_node_dashboard_hidden(
                node_id, body.get("hidden_from_dashboard"),
            )
        raise ValueError(
            "request body must contain only name or hidden_from_dashboard"
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/v1/nodes/{node_id}")
async def v1_remove_node(node_id: str, force: bool = False):
    try:
        removed = await manager.detach_cluster_node(node_id, force=force)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not removed:
        raise HTTPException(404, "node not found")
    return {"ok": True, "node_id": node_id, "forced": force}


# ---------- controller transfer (management side) ----------

@app.get("/api/v1/controller-transfer")
async def v1_controller_transfer():
    return controller_transfer.status()


@app.post("/api/v1/controller-transfer/preflight")
async def v1_controller_transfer_preflight(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"target_node_id"}:
            raise ValueError("request body must contain only target_node_id")
        return await controller_transfer.preflight(str(body.get("target_node_id")))
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/v1/controller-transfer")
async def v1_controller_transfer_start(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        return await controller_transfer.start(
            str(body.get("target_node_id") or ""),
            str(body.get("confirm") or ""),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/v1/controller-transfer/cancel")
async def v1_controller_transfer_cancel():
    try:
        return await controller_transfer.cancel()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/v1/controller-transfer/resume")
async def v1_controller_transfer_resume():
    try:
        return await controller_transfer.resume()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/v1/images/pull", status_code=201)
async def v1_pull_image(req: Request):
    body = await req.json()
    image = str(body.get("image") or "").strip()
    if not image:
        raise HTTPException(400, "image is required")
    try:
        return await manager.pull_image_on_nodes(image, _requested_node_ids(body))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, str(exc)[:500]) from exc


@app.delete("/api/v1/images/{image_id:path}")
async def v1_remove_image(image_id: str):
    selected = next(
        (item for item in await _v1_image_items() if item["id"] == image_id), None
    )
    if not selected:
        raise HTTPException(404, "image not found in cluster inventory")
    if selected.get("in_use"):
        raise HTTPException(409, "image is used by a deployment")
    try:
        if selected.get("node_image_ids"):
            return await manager.remove_image_on_nodes(
                image_id, selected.get("node_ids") or [],
                node_image_ids=selected["node_image_ids"],
            )
        return await manager.remove_image_on_nodes(image_id, selected.get("node_ids") or [])
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e))


@app.delete("/api/images/{image_id:path}")
async def remove_image(image_id: str):
    try:
        return await manager.remove_image(image_id)
    except Exception as e:
        raise HTTPException(500, str(e))


# ---------- inference / queue ----------
@app.post("/api/inference")
async def submit_inference(req: Request):
    body = await req.json()
    if not body.get("model") and not body.get("container"):
        raise HTTPException(400, "model or container is required")
    if not body.get("messages"):
        raise HTTPException(400, "messages is required")
    return await manager.submit_job(
        model=body.get("model") or "",
        messages=body["messages"],
        params=body.get("params") or {},
        container=body.get("container"),
    )


@app.get("/api/inference/{job_id}")
async def get_job(job_id: str):
    job = await manager.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return manager._public_job(job)


@app.post("/api/queue/{job_id}/run")
async def force_run(job_id: str):
    return await manager.force_run(job_id)


@app.delete("/api/queue/{job_id}")
async def cancel_job(job_id: str):
    return await manager.cancel_job(job_id)


@app.post("/api/queue/clear")
async def clear_finished():
    return await manager.clear_finished()


# ---------- recipe compatibility API ----------
def _merge_recipe_launch_settings(body: dict) -> dict:
    """Translate structured ``launch_settings`` into recipe fields.

    Uses the same key names as the cluster launch settings, so callers that
    describe a launch (MCP controller, importers) do not silently lose flags
    the recipe contract spells differently.
    """
    settings = body.get("launch_settings")
    if settings is None:
        return body
    if not isinstance(settings, dict):
        raise HTTPException(400, "launch_settings must be an object")

    payload = {key: value for key, value in body.items() if key != "launch_settings"}
    engine = payload.get("engine") or "vllm"
    if engine not in {"vllm", "sglang", "tensorfold"}:
        raise HTTPException(400, "engine must be vllm, sglang, or tensorfold")
    raw_controls = payload.get("launch_controls")
    if raw_controls is not None and not isinstance(raw_controls, dict):
        raise HTTPException(400, "launch_controls must be an object")
    controls = dict(raw_controls or {})

    extra_args = (
        payload["extra_args"]
        if payload.get("extra_args") is not None
        else settings.get("extra_args")
    )
    if extra_args is not None:
        if not isinstance(extra_args, list) or any(
            not isinstance(value, str) for value in extra_args
        ):
            raise HTTPException(400, "extra_args must be an array of strings")
        payload["extra_args"] = extra_args
    if settings.get("kv_cache_dtype") and controls.get("kv_cache_dtype") is None:
        controls["kv_cache_dtype"] = settings["kv_cache_dtype"]

    if engine == "sglang":
        for key in ("sg_tp_size", "sg_context_length", "sg_max_running_requests", "sg_mem_fraction"):
            source = {
                "sg_tp_size": "tensor_parallel_size",
                "sg_context_length": "context_length",
                "sg_max_running_requests": "max_running_requests",
                "sg_mem_fraction": "mem_fraction_static",
            }[key]
            if payload.get(key) is None and settings.get(source) is not None:
                payload[key] = settings[source]
        if payload.get("sg_image") is None and settings.get("image"):
            payload["sg_image"] = settings["image"]
        if payload.get("sg_cpu_affinity") is None and settings.get("sg_cpu_affinity") is not None:
            payload["sg_cpu_affinity"] = settings["sg_cpu_affinity"]
    else:
        context_length = settings.get("max_model_len") or settings.get("context_length")
        if context_length is not None and controls.get("context_window") is None:
            controls["context_window"] = context_length
        max_running = settings.get("max_running_requests")
        if max_running is not None and controls.get("max_concurrency") is None:
            controls["max_concurrency"] = max_running
        if engine == "tensorfold":
            # TensorFold's launch contract is a plain `serve MODEL` argv: only
            # the context window maps to a flag, so refuse the memory and
            # concurrency knobs instead of dropping them silently.
            unsupported = sorted(
                label for label, value in (
                    ("gpu_memory_utilization", settings.get("gpu_memory_utilization")),
                    ("max_running_requests", max_running),
                ) if value is not None
            )
            if unsupported:
                raise HTTPException(
                    400,
                    f"{', '.join(unsupported)} not supported for tensorfold recipes",
                )
        elif (
            payload.get("gpu_memory_utilization") is None
            and settings.get("gpu_memory_utilization") is not None
        ):
            payload["gpu_memory_utilization"] = settings["gpu_memory_utilization"]
    if payload.get("environment") is None and settings.get("environment") is not None:
        payload["environment"] = settings["environment"]

    payload["launch_controls"] = controls or None
    if payload.get("image") is None and settings.get("image"):
        payload["image"] = settings["image"]
    return payload


@app.post("/api/recipes")
async def create_recipe(req: Request):
    body = await req.json()
    if not body.get("model"):
        raise HTTPException(400, "model is required")
    body = _merge_recipe_launch_settings(body)
    try:
        return await manager.add_recipe(
            model=body["model"],
            name=body.get("name"),
            image=body.get("image"),
            extra_args=body.get("extra_args"),
            gpu_memory_utilization=body.get("gpu_memory_utilization"),
            gpu_memory_gb=body.get("gpu_memory_gb"),
            environment=body.get("environment"),
            engine=body.get("engine", "vllm"),
            sg_tp_size=body.get("sg_tp_size"),
            sg_context_length=body.get("sg_context_length"),
            sg_max_running_requests=body.get("sg_max_running_requests"),
            sg_mem_fraction=body.get("sg_mem_fraction"),
            sg_image=body.get("sg_image"),
            sg_cpu_affinity=body.get("sg_cpu_affinity"),
            deployment_mode=body.get("deployment_mode", "single"),
            node_ids=body.get("node_ids"),
            launch_controls=body.get("launch_controls"),
            force_new=bool(body.get("force_new")),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/recipes/{rid}")
async def update_recipe(rid: str, req: Request):
    try:
        return await manager.update_recipe(rid, await req.json())
    except ValueError as exc:
        status = 404 if str(exc) == "recipe not found" else 400
        raise HTTPException(status, str(exc)) from exc


@app.delete("/api/recipes/{rid}")
async def delete_recipe(rid: str):
    """Preserve the legacy recipe deletion contract for existing clients."""
    if not await manager.delete_recipe(rid):
        raise HTTPException(404, "recipe not found")
    return {"ok": True}


# ---------- versioned SparkDeck application API ----------
@app.get("/api/v1/catalog/models")
async def catalog_models(q: str = "", runtime: str | None = None, limit: int = 24):
    try:
        return await sparkdeck.catalog_search(q, limit, runtime)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(e.response.status_code, "model catalog request failed")
    except httpx.HTTPError as e:
        raise HTTPException(502, f"model catalog unavailable: {e}")


@app.get("/api/v1/catalog/models/{model_id:path}")
async def catalog_model_details(model_id: str):
    try:
        return await sparkdeck.catalog_details(model_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        status = 404 if exc.response.status_code == 404 else 502
        raise HTTPException(status, "model metadata is unavailable") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "model metadata is unavailable") from exc


@app.get("/api/v1/deployments")
async def v1_deployments():
    return {"items": await sparkdeck.deployments()}


@app.get("/api/v1/inference-routing-rules")
async def v1_inference_routing_rules():
    try:
        return {"items": sparkdeck.source_ip_routing_rules()}
    except SourceRoutingUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@app.put("/api/v1/inference-routing-rules")
async def v1_upsert_inference_routing_rule(req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    allowed = {
        "source_ip", "requested_model", "enabled", "deployment_id",
        "instance_id", "node_ids",
    }
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise HTTPException(400, f"unsupported field(s): {', '.join(unknown)}")
    try:
        return await sparkdeck.upsert_source_ip_routing_rule(body)
    except SourceRoutingUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/v1/inference-routing-rules")
async def v1_delete_inference_routing_rule(
    source_ip: str = Query(...), requested_model: str = Query(...),
):
    try:
        deleted = sparkdeck.delete_source_ip_routing_rule(
            source_ip, requested_model,
        )
    except SourceRoutingUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "source-IP routing rule was not found")
    return {"ok": True}


@app.get("/api/v1/model-routing-policies")
async def v1_model_routing_policies():
    return {"items": await sparkdeck.model_routing_policies()}


@app.put("/api/v1/model-routing-policies")
async def v1_upsert_model_routing_policy(req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    try:
        return await sparkdeck.upsert_model_routing_policy(body)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/v1/model-routing-policies")
async def v1_delete_model_routing_policy(model: str = Query(...)):
    # Idempotent on purpose: the dashboard editor's remove-all must land on
    # default balancing whether or not a policy was ever saved, so an absent
    # policy is success, not a 404 the caller has to special-case.
    removed = sparkdeck.delete_model_routing_policy(model)
    return {"ok": True, "removed": removed}


@app.post("/api/v1/runtime-flags/preview")
async def v1_runtime_flags_preview(req: Request):
    """Preview the exact editable argv after backend normalization."""
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    allowed = {
        "runtime", "extra_args", "launch_controls", "environment",
        "gpu_memory_utilization", "sg_tp_size", "sg_mem_fraction", "managed",
        "model_revision", "quantization", "dtype",
    }
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise HTTPException(400, f"unsupported field(s): {', '.join(unknown)}")
    try:
        return manager.preview_runtime_flags(
            body.get("extra_args", []),
            str(body.get("runtime") or ""),
            body.get("launch_controls", {}),
            body.get("environment"),
            body.get("gpu_memory_utilization"),
            body.get("sg_tp_size"),
            body.get("sg_mem_fraction"),
            body.get("managed") is True,
            body.get("model_revision"),
            body.get("quantization"),
            body.get("dtype"),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/v1/deployments/{deployment_id}")
async def v1_deployment_detail(deployment_id: str):
    try:
        return await sparkdeck.deployment_detail(deployment_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/v1/deployments/{deployment_id}/settings")
async def v1_update_deployment_settings(deployment_id: str, req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    allowed = {
        "extra_args", "command_flags", "launch_controls",
        "environment", "runtime_file_mounts",
        "gpu_memory_utilization", "gpu_memory_gb",
        "sg_tp_size", "sg_mem_fraction", "sg_cpu_affinity",
        # Hook-backed env-file cards accept their file-backed contract; which
        # keys apply is decided per container in the service.
        "served_model_name", "env_file_mtime",
        # Saved-deployment bookmarks (never launched) accept the creator-form
        # contract; which keys apply is decided per record in the service.
        "alias", "context_length", "tensor_parallel_size", "instances", "parallel_slots",
        "gpu_layers", "quantization", "artifact", "image", "node_ids", "deployment_mode",
        "model",
    }
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise HTTPException(400, f"unsupported field(s): {', '.join(unknown)}")
    try:
        return await sparkdeck.update_deployment_settings(deployment_id, body)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        message = str(exc)
        status = 409 if (
            "stop the cluster" in message.lower()
            or "editable saved launch settings" in message.lower()
        ) else 400
        raise HTTPException(status, message) from exc


@app.get("/api/v1/deployments/{deployment_id}/logs")
async def v1_deployment_logs(deployment_id: str, tail: int = 300):
    try:
        return await sparkdeck.deployment_logs(deployment_id, tail)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, str(exc))


def _public_recipe(recipe: dict) -> dict:
    """Return the safe saved-configuration contract used by the Models UI."""
    safe_recipe = {
        **recipe,
        "extra_args": manager._without_hf_cli_credentials(
            recipe.get("extra_args") or []
        ),
    }
    contract = manager.recipe_deployment_contract(safe_recipe)
    supported = recipe.get("supported", True) is not False and contract["supported"]
    # The card count must reflect everything the recipe would launch with:
    # SGLang keeps context/concurrency/memory as scalar fields rather than
    # flags in extra_args, so those count too.
    saved_count = len(safe_recipe.get("extra_args") or [])
    if (recipe.get("engine") or "vllm") == "sglang":
        saved_count += sum(
            1 for key in (
                "sg_tp_size", "sg_context_length",
                "sg_max_running_requests", "sg_mem_fraction",
            )
            if recipe.get(key) is not None
        )
    return {
        "id": recipe.get("id"),
        "name": recipe.get("name") or recipe.get("model"),
        "model": recipe.get("model"),
        "engine": recipe.get("engine") or "vllm",
        "image": recipe.get("image"),
        "gpu_memory_utilization": recipe.get("gpu_memory_utilization"),
        "gpu_memory_gb": recipe.get("gpu_memory_gb"),
        "sg_tp_size": recipe.get("sg_tp_size"),
        "sg_context_length": recipe.get("sg_context_length"),
        "sg_max_running_requests": recipe.get("sg_max_running_requests"),
        "sg_mem_fraction": recipe.get("sg_mem_fraction"),
        "sg_image": recipe.get("sg_image"),
        "sg_cpu_affinity": recipe.get("sg_cpu_affinity"),
        **contract,
        "node_ids": list(recipe.get("node_ids") or [LOCAL_NODE_ID]),
        "extra_args_count": saved_count,
        "supported": supported,
        "error": recipe.get("error") or contract.get("error"),
        "launch": dict(manager.recipe_launches.get(recipe.get("id")) or {}),
    }


@app.get("/api/v1/recipes")
async def v1_recipes():
    """Expose durable legacy recipes in the SparkDeck Models UI."""
    return {"items": [_public_recipe(recipe) for recipe in manager.recipes]}


def _recipe_detail(recipe: dict) -> dict:
    """Public saved-configuration contract plus its editable launch inputs."""
    detail = _public_recipe(recipe)
    detail["extra_args"] = manager._without_hf_cli_credentials(
        recipe.get("extra_args") or []
    )
    detail["launch_controls"] = manager._deployment_launch_controls(
        manager._deployment_launch_settings(recipe)
    )
    return detail


@app.get("/api/v1/recipes/{recipe_id}")
async def v1_recipe_detail(recipe_id: str):
    """Return one saved configuration with its editable launch controls."""
    recipe = await manager.get_recipe(recipe_id)
    if not recipe:
        raise HTTPException(404, "saved configuration not found")
    return _recipe_detail(recipe)


@app.put("/api/v1/recipes/{recipe_id}")
async def v1_update_recipe(recipe_id: str, req: Request):
    """Update the editable fields of a saved configuration."""
    try:
        body = await req.json()
    except json.JSONDecodeError:
        raise HTTPException(400, "request body must be valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    allowed = {
        "name", "extra_args", "launch_controls",
        "environment",
        "gpu_memory_utilization", "gpu_memory_gb",
        "sg_tp_size", "sg_context_length",
        "sg_max_running_requests", "sg_mem_fraction", "sg_image", "sg_cpu_affinity",
    }
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise HTTPException(400, f"unsupported field(s): {', '.join(unknown)}")
    try:
        updated = await manager.update_recipe(recipe_id, body)
    except ValueError as exc:
        status = 404 if str(exc) == "recipe not found" else 400
        raise HTTPException(status, str(exc)) from exc
    return _recipe_detail(updated)


@app.delete("/api/v1/recipes/{recipe_id}", status_code=204)
async def v1_delete_recipe(recipe_id: str):
    """Delete a saved launch recipe without changing existing deployments."""
    if not await manager.delete_recipe(recipe_id):
        raise HTTPException(404, "saved configuration not found")
    return Response(status_code=204)


@app.post("/api/v1/recipes/{recipe_id}/deploy", status_code=201)
async def v1_deploy_recipe(recipe_id: str, req: Request):
    recipe = await manager.get_recipe(recipe_id)
    if not recipe:
        raise HTTPException(404, "saved configuration not found")
    contract = manager.recipe_deployment_contract(recipe)
    if recipe.get("supported") is False or contract["supported"] is False:
        raise HTTPException(
            400,
            recipe.get("error") or contract.get("error") or "saved runtime is unsupported",
        )
    raw_body = await req.body()
    if raw_body.strip():
        try:
            body = json.loads(raw_body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "request body must be valid JSON") from exc
    else:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    try:
        selected_node_ids = _requested_node_ids(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    selected_node_ids = list(selected_node_ids or recipe.get("node_ids") or [LOCAL_NODE_ID])
    if len(selected_node_ids) != contract["required_node_count"]:
        raise HTTPException(
            400,
            f"this saved configuration requires exactly {contract['required_node_count']} node(s)",
        )
    try:
        await manager.selected_cluster_nodes(selected_node_ids)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    local_model_path = manager._resolve_local_path(str(recipe.get("model") or ""))
    if local_model_path:
        nodes_with_weights = {LOCAL_NODE_ID}
    else:
        try:
            readiness = await manager.recipe_model_revision_readiness(
                str(recipe.get("model") or ""),
                contract.get("model_revision"), selected_node_ids,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        nodes_with_weights = set(selected_node_ids) - set(
            readiness["missing_node_ids"]
        )
    missing_weights = [
        node_id for node_id in selected_node_ids if node_id not in nodes_with_weights
    ]
    if missing_weights:
        raise HTTPException(
            409,
            "model weights are not available on selected node(s): "
            + ", ".join(missing_weights),
        )
    settings = {
        "extra_args": manager._without_hf_cli_credentials(
            recipe.get("extra_args") or []
        ),
        "image": recipe.get("image"),
        "gpu_memory_utilization": recipe.get("gpu_memory_utilization"),
        "gpu_memory_gb": recipe.get("gpu_memory_gb"),
        "environment": recipe.get("environment"),
    }
    if str(recipe.get("engine") or "vllm") == "sglang":
        settings.update({
            "tensor_parallel_size": contract["tensor_parallel_size"],
            "context_length": recipe.get("sg_context_length"),
            "max_running_requests": recipe.get("sg_max_running_requests"),
            "mem_fraction_static": recipe.get("sg_mem_fraction"),
            "image": recipe.get("sg_image") or recipe.get("image"),
            "sg_cpu_affinity": recipe.get("sg_cpu_affinity"),
        })
    if contract["deployment_mode"] == "grouped_sharded":
        # The grouped topology is per group, not a whole-world argv flag: the
        # launch body must carry both scalars so preflight can partition the
        # selected nodes into instance groups.
        settings.update({
            "tensor_parallel_size": contract["tensor_parallel_size"],
            "instances": contract["instances"],
        })
    try:
        return await sparkdeck.create_deployment({
            "model": recipe.get("model"),
            "alias": recipe.get("name") or recipe.get("model"),
            "runtime": recipe.get("engine") or "vllm",
            "kind": "managed",
            "settings": {key: value for key, value in settings.items() if value is not None},
            "node_ids": selected_node_ids,
            "deployment_mode": contract["deployment_mode"],
            "recipe_id": recipe_id,
        }, launch=True, background=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


_APP_SETTING_DEFAULTS = {
    "max_concurrent_prompt_processing": 1,
    "theme": "system",
    "default_runtime": "vllm",
    "default_context_length": 8192,
    "history_enabled": DEFAULT_HISTORY_ENABLED,
    "history_sample_seconds": DEFAULT_HISTORY_SAMPLE_SECONDS,
    "default_model": "",
    "ip_aliases": {},
}

MAX_IP_ALIASES = 100
MAX_IP_ALIAS_LENGTH = 60


def _normalize_ip_aliases(value: object) -> dict[str, str]:
    """Canonicalize the cluster-wide ip_aliases map: IP keys are validated and
    rewritten to canonical form so caller IPs recorded from sockets match, and
    blank aliases drop their entry. Raises ValueError."""
    if not isinstance(value, dict):
        raise ValueError("ip_aliases must be an object")
    if len(value) > MAX_IP_ALIASES:
        raise ValueError(
            f"ip_aliases supports at most {MAX_IP_ALIASES} entries",
        )
    aliases: dict[str, str] = {}
    for raw_ip, raw_alias in value.items():
        try:
            address = ipaddress.ip_address(str(raw_ip).strip())
        except ValueError:
            raise ValueError(
                f"ip_aliases key {raw_ip!r} is not a valid IP address",
            ) from None
        if not isinstance(raw_alias, str):
            raise ValueError(f"alias for {address} must be a string")
        alias = raw_alias.strip()
        if len(alias) > MAX_IP_ALIAS_LENGTH:
            raise ValueError(
                "ip_aliases values must be "
                f"{MAX_IP_ALIAS_LENGTH} characters or fewer",
            )
        if alias:
            aliases[str(address)] = alias
    return aliases


@app.get("/api/v1/settings")
async def v1_settings():
    values = {
        key: sparkdeck.store.get_setting(key, default)
        for key, default in _APP_SETTING_DEFAULTS.items()
    }
    values["vllm_image"] = manager.settings.get("vllm_image")
    values["max_download_bandwidth_mbps"] = manager.settings.get(
        "max_download_bandwidth_mbps", 0,
    )
    values["hf_token_configured"] = bool(manager._resolved_hf_token())
    # cluster_node_name is deliberately absent: this response is forwarded to
    # the controller on joined workers, so it would name the controller rather
    # than the node serving the browser. Clients read the unforwarded
    # /api/v1/onboarding status, which every node answers for itself.
    return values


@app.put("/api/v1/settings")
async def v1_update_settings(req: Request):
    body = await req.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "settings must be an object")
    theme = body.get("theme", _APP_SETTING_DEFAULTS["theme"])
    if theme not in ("system", "light", "dark"):
        raise HTTPException(400, "theme must be system, light, or dark")
    default_runtime = str(body.get("default_runtime", _APP_SETTING_DEFAULTS["default_runtime"]))
    if default_runtime not in (
        "vllm", "llama.cpp", "sglang", "laya", "tensorfold", "ninfer",
        "strata",
    ):
        raise HTTPException(
            400,
            "default_runtime must be vllm, llama.cpp, sglang, laya, "
            "tensorfold, ninfer, or strata",
        )
    raw_context_length = body.get(
        "default_context_length", _APP_SETTING_DEFAULTS["default_context_length"]
    )
    try:
        default_context_length = int(raw_context_length)
    except (TypeError, ValueError) as e:
        raise HTTPException(400, "default_context_length must be an integer") from e
    if not 256 <= default_context_length <= 10_000_000:
        raise HTTPException(400, "default_context_length must be between 256 and 10000000")
    prompt_limit = body.get(
        "max_concurrent_prompt_processing",
        sparkdeck.store.get_setting("max_concurrent_prompt_processing", 1),
    )
    if type(prompt_limit) is not int or prompt_limit < 1:
        raise HTTPException(400, "max_concurrent_prompt_processing must be a positive integer")
    raw_history_enabled = body.get(
        "history_enabled",
        sparkdeck.store.get_setting("history_enabled", DEFAULT_HISTORY_ENABLED),
    )
    if not isinstance(raw_history_enabled, bool):
        raise HTTPException(400, "history_enabled must be a boolean")
    # An out-of-range interval is clamped rather than rejected, so a stale saved
    # value or a slightly different client bound can never break recording.
    history_sample_seconds = clamp_sample_seconds(body.get(
        "history_sample_seconds",
        sparkdeck.store.get_setting(
            "history_sample_seconds", DEFAULT_HISTORY_SAMPLE_SECONDS,
        ),
    ))
    raw_default_model = body.get(
        "default_model", sparkdeck.store.get_setting("default_model", ""),
    )
    if raw_default_model is None:
        raw_default_model = ""
    if not isinstance(raw_default_model, str):
        raise HTTPException(400, "default_model must be a string")
    default_model = raw_default_model.strip()
    if len(default_model) > 512:
        raise HTTPException(400, "default_model must be 512 characters or fewer")
    # "default" is the reserved request alias this setting redirects from, so
    # it can never name its own target.
    if default_model.casefold() == "default":
        raise HTTPException(400, "default_model cannot be the reserved name default")
    # Aliases are a cluster-wide controller setting, not node-local: a joined
    # worker forwards this route to the controller, so storing per-node would
    # either silently edit the controller's copy or be unreachable.
    if "ip_aliases" in body:
        try:
            ip_aliases = _normalize_ip_aliases(body["ip_aliases"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        ip_aliases = sparkdeck.store.get_setting("ip_aliases", {})
    values = {
        "max_concurrent_prompt_processing": prompt_limit,
        "theme": theme,
        "default_runtime": default_runtime,
        "default_context_length": default_context_length,
        "history_enabled": raw_history_enabled,
        "history_sample_seconds": history_sample_seconds,
        "default_model": default_model,
        "ip_aliases": ip_aliases,
    }
    credential = body.get("hf_token")
    if credential is not None:
        if not isinstance(credential, str):
            raise HTTPException(400, "hf_token must be a string")
        credential = credential.strip()
        if credential:
            if len(credential) > 4096 or any(char.isspace() for char in credential):
                raise HTTPException(400, "hf_token is not valid")
    forwarded_settings: dict = {}
    if "max_download_bandwidth_mbps" in body:
        # The cap is authoritative in manager settings (download workers read
        # it there), so the v1 route validates and forwards it like hf_token.
        try:
            forwarded_settings["max_download_bandwidth_mbps"] = parse_bandwidth_mbps(
                body["max_download_bandwidth_mbps"],
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    for key, value in values.items():
        sparkdeck.store.set_setting(key, value)
    sparkdeck.prompt_gate.refresh()
    if credential:
        forwarded_settings["hf_token"] = credential
    if forwarded_settings:
        await manager.update_settings(forwarded_settings)
    values["vllm_image"] = manager.settings.get("vllm_image")
    values["max_download_bandwidth_mbps"] = manager.settings.get(
        "max_download_bandwidth_mbps", 0,
    )
    values["hf_token_configured"] = bool(manager._resolved_hf_token())
    return values


@app.delete("/api/v1/settings/hf-token")
async def v1_clear_hf_token():
    await manager.clear_hf_token()
    values = {
        key: sparkdeck.store.get_setting(key, default)
        for key, default in _APP_SETTING_DEFAULTS.items()
    }
    values["vllm_image"] = manager.settings.get("vllm_image")
    values["max_download_bandwidth_mbps"] = manager.settings.get(
        "max_download_bandwidth_mbps", 0,
    )
    values["hf_token_configured"] = bool(manager._resolved_hf_token())
    return values


def _require_same_origin_or_forwarded(req: Request, action: str = "system updates") -> None:
    if any(req.headers.get(name) for name in FORWARD_HEADERS):
        return
    origin = req.headers.get("origin")
    if not origin:
        return
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or parsed.netloc.casefold() != req.headers.get("host", "").casefold():
        raise HTTPException(403, f"{action} require a same-origin request")


@app.get("/api/v1/fan-control")
async def fan_control_overview():
    return await manager.fan_control_cluster_overview()


@app.patch("/api/v1/fan-control/nodes/{node_id}/max-speed")
async def update_fan_control_max_speed(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req, "FanController changes")
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"enabled"}:
            raise ValueError("request body must contain only enabled")
        if not isinstance(body["enabled"], bool):
            raise ValueError("enabled must be a boolean")
        return await manager.set_node_fan_max_speed(node_id, body["enabled"])
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.patch("/api/v1/fan-control/nodes/{node_id}/settings")
async def update_fan_control_settings(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req, "FanController changes")
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {
            "mode", "active_settings", "expected_mode",
        }:
            raise ValueError(
                "request body must contain only mode, active_settings, and expected_mode"
            )
        if not isinstance(body["expected_mode"], str):
            raise ValueError("expected_mode must be a string")
        return await manager.update_node_fan_settings(
            node_id, body["mode"], body["active_settings"], body["expected_mode"],
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except FanSettingsConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not save FanController settings: {exc}") from exc


@app.get("/api/v1/routeros/presence")
async def routeros_presence():
    return await manager.routeros_cluster_presence()


@app.get("/api/v1/routeros")
async def routeros_overview():
    return await manager.routeros_cluster_overview()


@app.put("/api/v1/routeros/nodes/{node_id}/connection")
async def connect_routeros(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req, "RouterOS changes")
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("connection settings must be an object")
        return await manager.connect_routeros(node_id, body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.delete("/api/v1/routeros/nodes/{node_id}/connection")
async def disconnect_routeros(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req, "RouterOS changes")
    try:
        return await manager.disconnect_routeros(node_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.patch("/api/v1/routeros/nodes/{node_id}/fan-settings")
async def update_routeros_fan(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req, "RouterOS changes")
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("fan settings must be an object")
        return await manager.update_routeros_fan_settings(node_id, body)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/v1/system-update")
async def system_update_overview(refresh: bool = False):
    return await updater.overview(refresh=refresh)


@app.post("/api/v1/system-update", status_code=202)
async def start_system_update(req: Request):
    _require_same_origin_or_forwarded(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) != {"confirm", "revision"}:
            raise ValueError("request must contain only confirm and revision")
        return await updater.start_cluster(
            str(body.get("confirm") or ""), str(body.get("revision") or ""),
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/v1/storage")
async def v1_storage():
    try:
        state = await manager.virtual_nas_inventory()
        return _public_storage_payload({
            "enabled": bool(state.get("enabled")),
            "nodes": state.get("nodes", []),
            "jobs": state.get("jobs", []),
            "instructions": list(_STORAGE_INSTRUCTIONS),
        })
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/v1/model-cache")
async def v1_model_cache():
    """Read-only per-node model disk usage; independent of Virtual NAS."""
    try:
        return _public_storage_payload({
            "nodes": await manager.model_cache_inventory(),
        })
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.put("/api/v1/storage/settings")
async def v1_storage_settings(req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
        raise HTTPException(400, "enabled must be a boolean")
    await manager.update_settings({"virtual_nas_enabled": body["enabled"]})
    return await v1_storage()


def _parse_target_drive_ids(raw: Any) -> dict[str, str] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("target_drive_ids must be an object mapping node_id to drive_id")
    parsed: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("target_drive_ids keys must be non-empty node IDs")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("target_drive_ids values must be non-empty drive IDs")
        parsed[key.strip()] = value.strip()
    return parsed


@app.get("/api/v1/storage/nodes/{node_id}/disks")
async def v1_storage_node_disks(node_id: str):
    if not node_id.strip():
        raise HTTPException(400, "node_id must not be empty")
    try:
        return await manager.node_storage_disks(node_id.strip())
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.get("/api/v1/storage/nodes/{node_id}/drives")
async def v1_storage_node_drives(node_id: str):
    if not node_id.strip():
        raise HTTPException(400, "node_id must not be empty")
    try:
        return await manager.node_storage_drives(node_id.strip())
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/storage/nodes/{node_id}/drives", status_code=201)
async def v1_storage_add_node_drive(node_id: str, req: Request):
    _require_same_origin_or_forwarded(req)
    if not node_id.strip():
        raise HTTPException(400, "node_id must not be empty")
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {"label", "path", "id"}:
            raise ValueError("request may contain only label, path, and optional id")
        return await manager.add_node_storage_drive(
            node_id.strip(),
            label=body.get("label"),
            path=body.get("path"),
            drive_id=body.get("id"),
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/v1/storage/nodes/{node_id}/drives/{drive_id}")
async def v1_storage_remove_node_drive(node_id: str, drive_id: str, req: Request):
    _require_same_origin_or_forwarded(req)
    if not node_id.strip() or not drive_id.strip():
        raise HTTPException(400, "node_id and drive_id must not be empty")
    try:
        return await manager.remove_node_storage_drive(node_id.strip(), drive_id.strip())
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/storage/transfers/preflight")
async def v1_storage_transfer_preflight(req: Request):
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        if set(body) - {"model_id", "revision", "artifact", "target_drive_ids"}:
            raise ValueError("request may contain only model_id, revision, artifact, and target_drive_ids")
        model_id = body.get("model_id")
        revision = body.get("revision")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty model ID")
        if revision is not None and not isinstance(revision, str):
            raise ValueError("revision must be a string")
        artifact = body.get("artifact")
        if artifact is not None and (
            not isinstance(artifact, str) or not artifact.strip()
        ):
            raise ValueError("artifact must be a non-empty repo-relative filename")
        target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
        files = (
            sparkdeck.public_gguf_pull_files(model_id.strip(), artifact.strip())
            if isinstance(artifact, str) else None
        )
        preflight_kwargs: dict[str, Any] = {"files": files}
        if target_drive_ids is not None:
            preflight_kwargs["target_drive_ids"] = target_drive_ids
        return _public_storage_payload(
            await manager.virtual_nas_transfer_preflight(
                model_id.strip(), revision, **preflight_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/storage/transfers", status_code=202)
async def v1_storage_transfer(req: Request):
    _require_virtual_nas_enabled()
    _require_same_origin_or_forwarded(req)
    try:
        body = await req.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        if set(body) - {
            "model_id", "source_node_id", "source_drive_id",
            "target_node_ids", "target_drive_id", "target_drive_ids",
            "targets", "mode", "revision",
        }:
            raise ValueError("request contains unsupported fields")
        model_id = body.get("model_id")
        source_node_id = body.get("source_node_id")
        source_drive_id = body.get("source_drive_id")
        target_node_ids = body.get("target_node_ids")
        target_drive_id = body.get("target_drive_id")
        target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
        raw_targets = body.get("targets")
        mode = body.get("mode") or "copy"
        revision = body.get("revision")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty model ID")
        if not isinstance(source_node_id, str) or not source_node_id.strip():
            raise ValueError("source_node_id must be a non-empty node ID")
        if source_drive_id is not None and (
            not isinstance(source_drive_id, str) or not source_drive_id.strip()
        ):
            raise ValueError("source_drive_id must be a non-empty drive ID")
        if target_drive_id is not None and (
            not isinstance(target_drive_id, str) or not target_drive_id.strip()
        ):
            raise ValueError("target_drive_id must be a non-empty drive ID")
        if not isinstance(mode, str) or mode.strip().lower() not in {"copy", "move"}:
            raise ValueError("mode must be 'copy' or 'move'")
        if revision is not None and not isinstance(revision, str):
            raise ValueError("revision must be a string")
        transfer_targets: list[dict[str, str]] | None = None
        targets: list[str] = []
        if raw_targets is not None:
            if not isinstance(raw_targets, list) or not raw_targets:
                raise ValueError("targets must contain at least one target")
            transfer_targets = []
            seen_pairs: set[tuple[str, str]] = set()
            for item in raw_targets:
                if not isinstance(item, dict) or set(item) - {"node_id", "drive_id"}:
                    raise ValueError("each target must contain node_id and optional drive_id")
                t_node = item.get("node_id")
                t_drive = item.get("drive_id")
                if not isinstance(t_node, str) or not t_node.strip():
                    raise ValueError("target node_id must be a non-empty string")
                if t_drive is not None and (not isinstance(t_drive, str) or not t_drive.strip()):
                    raise ValueError("target drive_id must be a non-empty string")
                pair = (t_node.strip(), (t_drive.strip() if isinstance(t_drive, str) else "default"))
                if pair in seen_pairs:
                    raise ValueError("targets must not contain duplicates")
                seen_pairs.add(pair)
                transfer_targets.append({"node_id": pair[0], "drive_id": pair[1]})
        else:
            if (
                not isinstance(target_node_ids, list)
                or not target_node_ids
                or any(not isinstance(item, str) or not item.strip() for item in target_node_ids)
            ):
                raise ValueError("target_node_ids must contain at least one node ID")
            targets = [item.strip() for item in target_node_ids]
            if len(set(targets)) != len(targets):
                raise ValueError("target_node_ids must not contain duplicates")
        transfer_kwargs: dict[str, Any] = {}
        if isinstance(source_drive_id, str):
            transfer_kwargs["source_drive_id"] = source_drive_id.strip()
        if isinstance(target_drive_id, str):
            transfer_kwargs["target_drive_id"] = target_drive_id.strip()
        if target_drive_ids is not None:
            transfer_kwargs["target_drive_ids"] = target_drive_ids
        if transfer_targets is not None:
            transfer_kwargs["transfer_targets"] = transfer_targets
        normalized_mode = mode.strip().lower()
        if normalized_mode != "copy":
            transfer_kwargs["mode"] = normalized_mode
        result = await manager.queue_virtual_nas_transfer(
            model_id.strip(), source_node_id.strip(),
            targets, revision, **transfer_kwargs,
        )
        return _public_storage_payload(result)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


async def _recipe_preparation_request(
    recipe_id: str, req: Request,
) -> tuple[dict, dict, list[str], str | None, dict[str, str] | None]:
    recipe = await manager.get_recipe(recipe_id)
    if not recipe:
        raise LookupError("saved configuration not found")
    contract = manager.recipe_deployment_contract(recipe)
    if recipe.get("supported") is False or contract.get("supported") is False:
        raise ValueError(recipe.get("error") or contract.get("error") or "saved runtime is unsupported")
    if manager._resolve_local_path(str(recipe.get("model") or "")):
        raise ValueError("local-path recipes do not use model preparation")
    body = await req.json()
    if not isinstance(body, dict) or set(body) - {
        "node_ids", "download_node_id", "target_drive_ids",
    }:
        raise ValueError("request may contain only node_ids, download_node_id, and target_drive_ids")
    node_ids = body.get("node_ids")
    if not isinstance(node_ids, list) or not node_ids or any(
        not isinstance(item, str) or not item.strip() for item in node_ids
    ):
        raise ValueError("node_ids must contain at least one node ID")
    selected = [item.strip() for item in node_ids]
    if len(set(selected)) != len(selected):
        raise ValueError("node_ids must not contain duplicates")
    raw_seed = body.get("download_node_id")
    if raw_seed is not None and (not isinstance(raw_seed, str) or not raw_seed.strip()):
        raise ValueError("download_node_id must be a non-empty node ID")
    download_node_id = raw_seed.strip() if isinstance(raw_seed, str) else None
    if download_node_id and download_node_id not in selected:
        raise ValueError("download_node_id must be one of the selected nodes")
    target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
    if len(selected) != contract["required_node_count"]:
        raise ValueError(
            f"this saved configuration requires exactly {contract['required_node_count']} node(s)"
        )
    await manager.selected_cluster_nodes(selected)
    return recipe, contract, selected, download_node_id, target_drive_ids


async def _async_model_preparation_request(
    req: Request,
) -> tuple[str, str | None, list[str], str | None, str | None, dict[str, str] | None]:
    """Parse a generic model preparation request body.

    ``artifact`` selects one repo-relative GGUF quantization: the pull then
    covers only that artifact's files instead of every quantization in the
    repository.
    """
    body = await req.json()
    if not isinstance(body, dict) or set(body) - {
        "model_id", "revision", "node_ids", "download_node_id", "artifact",
        "target_drive_ids",
    }:
        raise ValueError(
            "request may contain only model_id, revision, node_ids, "
            "download_node_id, artifact, and target_drive_ids"
        )
    model_id = body.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty model ID")
    revision = body.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("revision must be a string")
    node_ids = body.get("node_ids")
    if not isinstance(node_ids, list) or not node_ids or any(
        not isinstance(item, str) or not item.strip() for item in node_ids
    ):
        raise ValueError("node_ids must contain at least one node ID")
    selected = [item.strip() for item in node_ids]
    if len(set(selected)) != len(selected):
        raise ValueError("node_ids must not contain duplicates")
    raw_seed = body.get("download_node_id")
    if raw_seed is not None and (not isinstance(raw_seed, str) or not raw_seed.strip()):
        raise ValueError("download_node_id must be a non-empty node ID")
    download_node_id = raw_seed.strip() if isinstance(raw_seed, str) else None
    if download_node_id and download_node_id not in selected:
        raise ValueError("download_node_id must be one of the selected nodes")
    artifact = body.get("artifact")
    if artifact is not None and (
        not isinstance(artifact, str) or not artifact.strip()
    ):
        raise ValueError("artifact must be a non-empty repo-relative filename")
    target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
    await manager.selected_cluster_nodes(selected)
    return (
        model_id.strip(), revision, selected, download_node_id,
        artifact.strip() if isinstance(artifact, str) else None,
        target_drive_ids,
    )


def _spawn_artifact_pull(coro) -> None:
    """Run a detached artifact pull, logging instead of failing silently."""
    async def _run():
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            logging.getLogger("sparkdeck").exception(
                "artifact pull failed"
            )
    asyncio.create_task(_run())


@app.post("/api/v1/storage/preparations/preflight")
async def v1_model_preparation_preflight(req: Request):
    try:
        model_id, revision, node_ids, download_node_id, artifact, target_drive_ids = (
            await _async_model_preparation_request(req)
        )
        files = (
            sparkdeck.public_gguf_pull_files(model_id, artifact)
            if artifact else None
        )
        preflight_kwargs: dict[str, Any] = {
            "download_node_id": download_node_id,
            "files": files,
        }
        if target_drive_ids is not None:
            preflight_kwargs["target_drive_ids"] = target_drive_ids
        return _public_storage_payload(
            await manager.recipe_model_preparation_preflight(
                model_id, revision, node_ids, **preflight_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/storage/preparations", status_code=202)
async def v1_model_preparation(req: Request):
    _require_virtual_nas_enabled()
    _require_same_origin_or_forwarded(req)
    try:
        model_id, revision, node_ids, download_node_id, artifact, target_drive_ids = (
            await _async_model_preparation_request(req)
        )
        if artifact:
            # A selected GGUF quantization pulls file-scoped: gate on the
            # artifact's own size, then seed and fan out without queuing
            # whole-repository transfer jobs.
            files = sparkdeck.public_gguf_pull_files(model_id, artifact)
            plan_kwargs: dict[str, Any] = {
                "download_node_id": download_node_id,
                "files": files,
            }
            if target_drive_ids is not None:
                plan_kwargs["target_drive_ids"] = target_drive_ids
            plan = await manager.recipe_model_preparation_preflight(
                model_id, revision, node_ids, **plan_kwargs,
            )
            if not plan.get("eligible"):
                raise RuntimeError(
                    str(plan.get("reason") or "model preparation is not eligible")
                )
            seed = download_node_id or node_ids[0]
            resolved_drive_map: dict[str, str] = {}
            for item in plan.get("targets") or []:
                nid = item.get("node_id")
                did = item.get("drive_id")
                if nid in node_ids and did:
                    resolved_drive_map[str(nid)] = str(did)
            if target_drive_ids:
                for nid, did in target_drive_ids.items():
                    if nid in node_ids and did:
                        resolved_drive_map[str(nid)] = str(did)
            if len(set(node_ids)) == 1:
                seed_drive = resolved_drive_map.get(seed)
                sel_kwargs = (
                    {"drive_id": seed_drive}
                    if seed_drive and seed_drive != "default"
                    else {}
                )
                result = await manager.queue_selected_model_files(
                    plan, seed, files, **sel_kwargs,
                )
                return _public_storage_payload({
                    **result,
                    "artifact_pull": {
                        "model_id": model_id, "artifact": artifact,
                        "files": files, "node_ids": list(node_ids),
                        "download_node_id": seed, "status": "queued",
                    },
                })
            # Multiple destinations seed once from the Hub, then fan out
            # file-scoped Virtual NAS streams between nodes.
            dist_kwargs = (
                {"target_drive_ids": resolved_drive_map}
                if any(v != "default" for v in resolved_drive_map.values())
                else {}
            )
            _spawn_artifact_pull(sparkdeck.distribute_gguf_pull(
                model_id, artifact, revision or "main", node_ids, seed,
                **dist_kwargs,
            ))
            return _public_storage_payload({
                "job_ids": [], "jobs": [],
                "artifact_pull": {
                    "model_id": model_id, "artifact": artifact,
                    "files": files, "node_ids": list(node_ids),
                    "download_node_id": seed, "status": "queued",
                },
            })
        prep_kwargs = (
            {"target_drive_ids": target_drive_ids}
            if target_drive_ids is not None else {}
        )
        return _public_storage_payload(
            await manager.queue_recipe_model_preparation(
                model_id, revision, node_ids, download_node_id, **prep_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/recipes/{recipe_id}/prepare/preflight")
async def v1_recipe_preparation_preflight(recipe_id: str, req: Request):
    try:
        recipe, contract, node_ids, download_node_id, target_drive_ids = (
            await _recipe_preparation_request(recipe_id, req)
        )
        preflight_kwargs: dict[str, Any] = {"download_node_id": download_node_id}
        if target_drive_ids is not None:
            preflight_kwargs["target_drive_ids"] = target_drive_ids
        return _public_storage_payload(
            await manager.recipe_model_preparation_preflight(
                str(recipe.get("model") or ""), contract.get("model_revision"), node_ids,
                **preflight_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/recipes/{recipe_id}/prepare", status_code=202)
async def v1_recipe_preparation(recipe_id: str, req: Request):
    _require_virtual_nas_enabled()
    _require_same_origin_or_forwarded(req)
    try:
        recipe, contract, node_ids, download_node_id, target_drive_ids = (
            await _recipe_preparation_request(recipe_id, req)
        )
        prep_kwargs = (
            {"target_drive_ids": target_drive_ids}
            if target_drive_ids is not None else {}
        )
        return _public_storage_payload(
            await manager.queue_recipe_model_preparation(
                str(recipe.get("model") or ""), contract.get("model_revision"),
                node_ids, download_node_id, **prep_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/v1/storage/transfers/{job_id}")
async def v1_storage_cancel(job_id: str):
    _require_virtual_nas_enabled()
    if not job_id.strip():
        raise HTTPException(400, "job_id must not be empty")
    try:
        return _public_storage_payload(
            await manager.cancel_virtual_nas_transfer(job_id)
        )
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.delete("/api/v1/storage/nodes/{node_id}/models/{model_id:path}")
async def v1_storage_delete_model(
    node_id: str, model_id: str, drive_id: str | None = None,
):
    _require_virtual_nas_enabled()
    if not node_id.strip() or not model_id.strip():
        raise HTTPException(400, "node_id and model_id must not be empty")
    try:
        delete_kwargs = {"drive_id": drive_id} if drive_id is not None else {}
        return _public_storage_payload(
            await manager.delete_virtual_nas_model(
                node_id.strip(), model_id, **delete_kwargs,
            )
        )
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post(
    "/api/v1/storage/nodes/{node_id}/models/{model_id:path}/download",
    status_code=202,
)
async def v1_storage_finish_model_download(node_id: str, model_id: str, req: Request):
    _require_virtual_nas_enabled()
    _require_same_origin_or_forwarded(req)
    try:
        body = await req.json()
        if not isinstance(body, dict) or set(body) - {"revision", "drive_id", "allow_fresh"}:
            raise ValueError("request may contain only revision, drive_id, and allow_fresh")
        revision = body.get("revision")
        if revision is not None and not isinstance(revision, str):
            raise ValueError("revision must be a string")
        drive_id = body.get("drive_id")
        if drive_id is not None and (not isinstance(drive_id, str) or not drive_id.strip()):
            raise ValueError("drive_id must be a non-empty string")
        allow_fresh = bool(body.get("allow_fresh", False))
        dl_kwargs: dict[str, Any] = {}
        if isinstance(drive_id, str):
            dl_kwargs["drive_id"] = drive_id.strip()
        if allow_fresh:
            dl_kwargs["allow_fresh"] = True
        return _public_storage_payload(
            await manager.queue_virtual_nas_download(
                model_id.strip(), node_id.strip(), revision, **dl_kwargs,
            )
        )
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc
    except (ValueError, LookupError, RuntimeError, FileExistsError) as exc:
        raise _storage_error(exc) from exc


@app.post("/api/v1/deployments", status_code=201)
async def v1_create_deployment(req: Request):
    try:
        return await sparkdeck.create_deployment(await req.json())
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


# The prepare routes must be declared before the generic /{action} route so
# FastAPI does not capture "prepare" as an action name.
@app.post("/api/v1/deployments/{deployment_id}/prepare/preflight")
async def v1_deployment_prepare_preflight(deployment_id: str, req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError:
        raise HTTPException(400, "request body must be valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be a JSON object")
    node_ids = body.get("node_ids")
    if (
        not isinstance(node_ids, list)
        or not node_ids
        or any(not isinstance(item, str) or not item.strip() for item in node_ids)
    ):
        raise HTTPException(400, "node_ids must contain non-empty node IDs")
    try:
        target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
        preflight_kwargs = (
            {"target_drive_ids": target_drive_ids}
            if target_drive_ids is not None else {}
        )
        return await sparkdeck.deployment_preparation_preflight(
            deployment_id, [item.strip() for item in node_ids],
            **preflight_kwargs,
        )
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/v1/deployments/{deployment_id}/prepare")
async def v1_deployment_prepare(deployment_id: str, req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError:
        raise HTTPException(400, "request body must be valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be a JSON object")
    node_ids = body.get("node_ids")
    if (
        not isinstance(node_ids, list)
        or not node_ids
        or any(not isinstance(item, str) or not item.strip() for item in node_ids)
    ):
        raise HTTPException(400, "node_ids must contain non-empty node IDs")
    download_node_id = body.get("download_node_id")
    if download_node_id is not None and (
        not isinstance(download_node_id, str) or not download_node_id.strip()
    ):
        raise HTTPException(400, "download_node_id must be a non-empty node ID")
    try:
        target_drive_ids = _parse_target_drive_ids(body.get("target_drive_ids"))
        prep_kwargs: dict[str, Any] = {
            "download_node_id": (
                download_node_id.strip() if download_node_id else None
            ),
        }
        if target_drive_ids is not None:
            prep_kwargs["target_drive_ids"] = target_drive_ids
        return await sparkdeck.deployment_prepare(
            deployment_id, [item.strip() for item in node_ids],
            **prep_kwargs,
        )
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/v1/deployments/{deployment_id}/clone", status_code=201)
async def v1_clone_deployment(deployment_id: str):
    try:
        return await sparkdeck.clone_deployment(deployment_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/v1/deployments/{deployment_id}/{action}")
async def v1_deployment_action(deployment_id: str, action: str, req: Request):
    try:
        raw = await req.body()
        body = json.loads(raw) if raw else {}
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        node_ids = body.get("node_ids")
        if node_ids is not None:
            if (
                not isinstance(node_ids, list)
                or not node_ids
                or any(not isinstance(item, str) or not item.strip() for item in node_ids)
            ):
                raise ValueError("node_ids must contain non-empty node IDs")
            node_ids = [item.strip() for item in node_ids]
        additional_node_ids = body.get("additional_node_ids")
        if additional_node_ids is not None:
            if (
                not isinstance(additional_node_ids, list)
                or not additional_node_ids
                or any(not isinstance(item, str) or not item.strip() for item in additional_node_ids)
            ):
                raise ValueError("additional_node_ids must contain non-empty node IDs")
            additional_node_ids = [item.strip() for item in additional_node_ids]
        promote = body.get("promote", False)
        if not isinstance(promote, bool):
            raise ValueError("promote must be a boolean")
        instance = body.get("instance")
        if instance is not None and (
            not isinstance(instance, int) or isinstance(instance, bool)
        ):
            raise ValueError("instance must be an integer")
        return await sparkdeck.deployment_action(
            deployment_id, action, node_ids, additional_node_ids, promote,
            instance,
        )
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(400, "request body must be valid JSON")
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.delete("/api/v1/deployments/{deployment_id}")
async def v1_delete_deployment(deployment_id: str):
    try:
        return await sparkdeck.delete_deployment(deployment_id)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.patch("/api/v1/deployments/{deployment_id}")
async def v1_rename_deployment(deployment_id: str, req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError:
        raise HTTPException(400, "request body must be valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    try:
        return await sparkdeck.rename_deployment(deployment_id, body.get("alias"))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/v1/benchmarks")
async def v1_benchmarks(limit: int = 100, offset: int = 0):
    items, total = sparkdeck.store.benchmarks(limit, offset)
    return {"items": items, "total": total, "limit": min(500, max(1, limit)),
            "offset": max(0, offset)}


@app.get("/api/v1/benchmark-history/models")
async def v1_benchmark_history_models():
    return {"items": await sparkdeck.benchmark_history_models()}


@app.delete("/api/v1/benchmark-history/models/{model_id:path}")
async def v1_delete_benchmark_history_model(model_id: str):
    deleted = await sparkdeck.delete_benchmark_model(model_id)
    if not deleted:
        raise HTTPException(404, "benchmark model history not found")
    return {"ok": True, "model_id": model_id, "deleted": deleted}


@app.post("/api/v1/benchmark-runs", status_code=201)
async def v1_record_benchmark_run(req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    allowed = {
        "deployment_id", "concurrency", "request_count", "prompt_tokens",
        "generation_tokens", "prompt_seconds", "wall_seconds",
    }
    if not isinstance(body, dict):
        raise HTTPException(400, "request body must be an object")
    unknown = set(body) - allowed
    if unknown:
        raise HTTPException(400, f"unsupported benchmark fields: {', '.join(sorted(unknown))}")
    try:
        return await sparkdeck.record_benchmark_series_point(body)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/v1/benchmark-models")
async def v1_benchmark_models():
    return {"items": sparkdeck.store.benchmark_model_summaries()}


@app.get("/api/v1/benchmark-models/{model_id:path}")
async def v1_benchmark_model(model_id: str):
    detail = sparkdeck.store.benchmark_model_detail(model_id)
    if detail is None:
        raise HTTPException(404, "benchmark model not found")
    return detail


@app.delete("/api/v1/benchmarks/{sample_id}")
async def v1_delete_benchmark(sample_id: str):
    if not await sparkdeck.delete_benchmark(sample_id):
        raise HTTPException(404, "benchmark sample not found")
    return {"ok": True, "id": sample_id}


# ---------- cached embedding models ----------

@app.get("/api/v1/embeddings/status")
async def v1_embeddings_status():
    """Report cache-discovered embedding models and the runtime's state."""
    return await manager.embedding_status()


@app.post("/api/v1/embeddings/install")
async def v1_embeddings_install():
    """Install the embedding runtime ahead of the first inference request."""
    try:
        return await manager.install_embedding_runtime()
    except EmbeddingError as exc:
        raise HTTPException(502, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


# ---------- llama-benchy powered benchmark runner ----------

@app.get("/api/v1/benchmark-runner/status")
async def v1_benchmark_runner_status():
    status = await benchmark_runner.detect()
    status["active_run_id"] = (benchmark_runner.active_run() or {}).get("id")
    return status


@app.post("/api/v1/benchmark-runner/install")
async def v1_benchmark_runner_install():
    try:
        return await benchmark_runner.install()
    except BenchmarkRunnerError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/v1/benchmark-runner/models")
async def v1_benchmark_runner_models():
    items = [
        {key: value for key, value in model.items() if not key.startswith("_")}
        for model in await benchmark_runner.served_models()
    ]
    return {"items": items}


@app.post("/api/v1/benchmark-runner/runs", status_code=202)
async def v1_benchmark_runner_start_run(req: Request):
    try:
        body = await req.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "request body must be valid JSON") from exc
    try:
        return await benchmark_runner.start_run(body if isinstance(body, dict) else {})
    except BenchmarkRunnerError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/v1/benchmark-runner/runs")
async def v1_benchmark_runner_runs():
    return {"items": benchmark_runner.list_runs()}


@app.get("/api/v1/benchmark-runner/runs/{run_id}")
async def v1_benchmark_runner_run(run_id: str):
    try:
        return benchmark_runner.get_run(run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/v1/benchmark-runner/runs/{run_id}/cancel")
async def v1_benchmark_runner_cancel_run(run_id: str):
    try:
        return await benchmark_runner.cancel_run(run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except BenchmarkRunnerError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/v1/benchmark-runner/runs/{run_id}")
async def v1_benchmark_runner_delete_run(run_id: str):
    try:
        benchmark_runner.delete_run(run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except BenchmarkRunnerError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"could not delete benchmark run files: {exc}") from exc
    return {"ok": True, "id": run_id}


@app.get("/api/v1/benchmark-runner/runs/{run_id}/csv")
async def v1_benchmark_runner_run_csv(run_id: str):
    try:
        path = benchmark_runner.csv_path(run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type="text/csv", filename=f"benchmark-run-{run_id}.csv")


_cognito_jwks_client = None


def _cognito_jwks():
    global _cognito_jwks_client
    if _cognito_jwks_client is None:
        _cognito_jwks_client = jwt.PyJWKClient(
            f"{COGNITO_ISSUER}/.well-known/jwks.json")
    return _cognito_jwks_client


def _verify_cognito_id_token(id_token: str) -> dict:
    signing_key = _cognito_jwks().get_signing_key_from_jwt(id_token)
    claims = jwt.decode(
        id_token,
        signing_key.key,
        algorithms=["RS256"],
        audience=COGNITO_CLIENT_ID,
        issuer=COGNITO_ISSUER,
    )
    if claims.get("token_use") != "id" or not claims.get("sub"):
        raise jwt.InvalidTokenError("token is not a Cognito ID token")
    return claims


async def _verified_community_claims(req: Request) -> dict:
    authorization = req.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.casefold() != "bearer" or not token:
        raise HTTPException(401, "a Cognito ID token is required")
    try:
        return await asyncio.to_thread(_verify_cognito_id_token, token)
    except Exception as exc:
        raise HTTPException(401, "id_token could not be verified") from exc


def _prune_community_browser_sessions() -> None:
    now = time.time()
    expired = [
        token for token, (_, expires_at) in _community_browser_sessions.items()
        if expires_at <= now
    ]
    for token in expired:
        _community_browser_sessions.pop(token, None)


def _clear_community_browser_sessions(sub: str) -> None:
    for token, (session_sub, _) in list(_community_browser_sessions.items()):
        if session_sub == sub:
            _community_browser_sessions.pop(token, None)


def _community_session_response(
    req: Request, body: dict, sub: str | None = None,
) -> JSONResponse:
    response = JSONResponse(body, headers={"Cache-Control": "no-store"})
    if sub:
        _prune_community_browser_sessions()
        token = req.cookies.get(_COMMUNITY_SESSION_COOKIE)
        session = _community_browser_sessions.get(token or "")
        if not session or session[0] != sub:
            while len(_community_browser_sessions) >= _COMMUNITY_SESSION_LIMIT:
                oldest = min(
                    _community_browser_sessions,
                    key=lambda candidate: _community_browser_sessions[candidate][1],
                )
                _community_browser_sessions.pop(oldest, None)
            token = secrets.token_urlsafe(32)
        _community_browser_sessions[token] = (
            sub, time.time() + _COMMUNITY_SESSION_MAX_AGE,
        )
        forwarded_scheme = (
            req.headers.get(FORWARD_SCHEME_HEADER) or ""
        ).casefold()
        browser_scheme = (
            forwarded_scheme
            if forwarded_scheme in {"http", "https"}
            else req.url.scheme
        )
        response.set_cookie(
            _COMMUNITY_SESSION_COOKIE,
            token,
            max_age=_COMMUNITY_SESSION_MAX_AGE,
            httponly=True,
            secure=browser_scheme == "https",
            samesite="strict",
            path="/api/v1/community",
        )
    else:
        response.delete_cookie(
            _COMMUNITY_SESSION_COOKIE, path="/api/v1/community")
    return response


def _require_community_browser_session(req: Request, sub: str) -> None:
    _require_same_origin_or_forwarded(req, "Community account changes")
    _prune_community_browser_sessions()
    token = req.cookies.get(_COMMUNITY_SESSION_COOKIE)
    session = _community_browser_sessions.get(token or "")
    if not session or session[0] != sub:
        raise HTTPException(401, "a current node community session is required")


@app.get("/api/v1/community/auth-config")
async def v1_community_auth_config():
    return {
        "idp_endpoint": f"{COGNITO_IDP_ORIGIN.rstrip('/')}/",
        "client_id": COGNITO_CLIENT_ID,
    }


@app.get("/api/v1/community/session")
async def v1_community_session(req: Request):
    """Restore the sanitized account session held by this SparkDeck node.

    Cluster pairing keeps the reusable Cognito credential in the backend.
    Browsers receive display state only, never the subject, refresh token, or
    a short-lived hosted-service bearer.
    """
    pairing = sparkdeck.store.get_setting(
        "device_pairing", {"status": "not_paired"})
    if not isinstance(pairing, dict) or pairing.get("status") != "paired":
        return _community_session_response(req, {"status": "signed-out"})
    public = {
        "status": "reauth-required",
        "token_invalid": bool(pairing.get("token_invalid")),
    }
    email = pairing.get("email")
    if isinstance(email, str) and email:
        public["email"] = email
    refresh_token = pairing.get("refresh_token")
    if (
        public["token_invalid"]
        or not isinstance(refresh_token, str)
        or not refresh_token
    ):
        return _community_session_response(req, public)
    id_token = await _community_id_token(refresh_token)
    if not id_token:
        current = sparkdeck.store.get_setting(
            "device_pairing", {"status": "not_paired"})
        if isinstance(current, dict) and current.get("token_invalid"):
            public["token_invalid"] = True
            return _community_session_response(req, public)
        raise HTTPException(503, "community sign-in could not be restored")
    try:
        claims = await asyncio.to_thread(_verify_cognito_id_token, id_token)
    except Exception as exc:
        raise HTTPException(503, "community sign-in could not be verified") from exc
    if claims.get("sub") != pairing.get("sub"):
        _mark_community_token_invalid(refresh_token)
        public["token_invalid"] = True
        return _community_session_response(req, public)
    public["status"] = "signed-in"
    return _community_session_response(req, public, pairing["sub"])


@app.get("/api/v1/community/sync")
async def v1_community_sync():
    return _community_sync_status()


def _community_sync_status() -> dict:
    status = sparkdeck.store.sync_status()
    pairing = sparkdeck.store.get_setting(
        "device_pairing", {"status": "not_paired"})
    status["upload_configured"] = bool(
        _validated_community_api_url()
        and isinstance(pairing, dict)
        and pairing.get("refresh_token")
    )
    return status


@app.put("/api/v1/community/consent")
async def v1_community_consent(req: Request):
    body = await req.json()
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(400, "enabled must be a boolean")
    snapshot = await sparkdeck.set_community_consent(enabled)
    cluster_id = (
        snapshot.get("telemetry_cluster_id")
        if isinstance(snapshot, dict) else None
    )
    cluster = (
        await manager.push_community_consent(enabled, cluster_id)
        if cluster_id
        else await manager.push_community_consent(enabled)
    )
    status = _community_sync_status()
    status["cluster"] = cluster
    return status


@app.post("/api/v1/community/retry")
async def v1_community_retry():
    return {"retried": sparkdeck.store.retry_outbox(),
            "sync": _community_sync_status()}


@app.post("/api/v1/community/pair")
async def v1_community_pair(req: Request):
    _require_same_origin_or_forwarded(req, "Community sign-in")
    body = await req.json()
    id_token = body.get("id_token") if isinstance(body, dict) else None
    if not isinstance(id_token, str) or not id_token:
        raise HTTPException(400, "id_token is required")
    refresh_token = body.get("refresh_token") if isinstance(body, dict) else None
    if refresh_token is not None and not isinstance(refresh_token, str):
        raise HTTPException(400, "refresh_token must be a string")
    try:
        claims = await asyncio.to_thread(_verify_cognito_id_token, id_token)
    except Exception as e:
        raise HTTPException(401, "id_token could not be verified") from e
    if refresh_token:
        refresh_id_token = await _community_id_token(refresh_token, force=True)
        if not refresh_id_token:
            raise HTTPException(401, "refresh_token could not be verified")
        try:
            refresh_claims = await asyncio.to_thread(
                _verify_cognito_id_token, refresh_id_token)
        except Exception as exc:
            raise HTTPException(401, "refresh_token could not be verified") from exc
        if refresh_claims.get("sub") != claims.get("sub"):
            if _community_token_cache.get("refresh_token") == refresh_token:
                _community_token_cache.update({
                    "refresh_token": None,
                    "id_token": None,
                    "expires_at": 0.0,
                })
            raise HTTPException(401, "refresh_token belongs to another account")
    with sparkdeck.store.locked():
        existing = sparkdeck.store.get_setting(
            "device_pairing", {"status": "not_paired"})
        if existing.get("status") == "paired" and existing.get("sub") != claims.get("sub"):
            # Never overwrite a different account's pairing on this node.
            return JSONResponse(
                {"error": "already_paired", "existing": {"email": existing.get("email")}},
                status_code=409,
            )
        retained = (
            existing.get("refresh_token")
            if existing.get("status") == "paired"
            and existing.get("sub") == claims.get("sub")
            else None
        )
        # Stored locally (never echoed back) so the uploader can mint ID
        # tokens for consented telemetry uploads. A re-pair that omits the
        # token keeps the stored one.
        effective_refresh_token = refresh_token or retained
        pairing = {
            "status": "paired",
            "sub": claims.get("sub"),
            "email": claims.get("email"),
        }
        if effective_refresh_token:
            pairing["refresh_token"] = effective_refresh_token
        sparkdeck.store.bind_community_contributor(pairing["sub"])
        sparkdeck.store.set_setting("device_pairing", pairing)
        sparkdeck.store.promote_outbox_for_pairing()
    # Best-effort cluster propagation; failures are reported, never raised.
    cluster = await manager.push_community_pairing(
        pairing["sub"], pairing["email"], effective_refresh_token)
    public_pairing = {k: v for k, v in pairing.items() if k != "refresh_token"}
    return _community_session_response(req, {
        "pairing": public_pairing,
        "cluster": cluster,
    }, pairing["sub"])


@app.delete("/api/v1/community/pair")
async def v1_community_unpair(req: Request):
    _require_same_origin_or_forwarded(req, "Community sign-out")
    claims = await _verified_community_claims(req)
    current = sparkdeck.store.get_setting(
        "device_pairing", {"status": "not_paired"})
    sub = current.get("sub") if isinstance(current, dict) else None
    if (
        isinstance(current, dict)
        and current.get("status") == "paired"
        and not isinstance(sub, str)
    ):
        raise HTTPException(409, "the paired account identity is invalid")
    if isinstance(sub, str) and sub != claims.get("sub"):
        raise HTTPException(403, "this account is not paired with the node")
    result, existing = await sparkdeck.unpair_community_device(claims["sub"])
    if result == "conflict":
        raise HTTPException(409, "the paired account changed; retry sign out")
    unpaired_sub = existing.get("sub") if result == "unpaired" else None
    pairing = {"status": "not_paired"}
    if unpaired_sub:
        cluster = await manager.push_community_unpair(unpaired_sub)
    else:
        # Nothing was paired locally, so there is nothing to propagate.
        cluster = {"applied": [], "conflicts": [], "errors": []}
    refresh_token = existing.get("refresh_token") if result == "unpaired" else None
    if isinstance(refresh_token, str) and refresh_token:
        await _revoke_community_refresh_token(refresh_token)
    if unpaired_sub:
        _clear_community_browser_sessions(unpaired_sub)
    return _community_session_response(req, {
        "pairing": pairing,
        "cluster": cluster,
    })


@app.get("/api/v1/community/aggregates")
async def v1_community_aggregates(req: Request):
    pairing = sparkdeck.store.get_setting(
        "device_pairing", {"status": "not_paired"})
    if not isinstance(pairing, dict) or pairing.get("status") != "paired":
        raise HTTPException(401, "community aggregates require sign-in")
    sub = pairing.get("sub")
    if not isinstance(sub, str) or not sub:
        raise HTTPException(401, "the paired account identity is invalid")
    _require_community_browser_session(req, sub)
    if pairing.get("token_invalid"):
        raise HTTPException(401, "community sign-in expired; sign in again")
    if not sparkdeck.store.get_setting("community_consent", False):
        raise HTTPException(403, "community sharing consent is required")
    api_url = _validated_community_api_url()
    if not api_url:
        try:
            return await sparkdeck.community_aggregates()
        except RuntimeError as exc:
            raise HTTPException(502, str(exc)) from exc
    refresh_token = pairing.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise HTTPException(401, "community sign-in must be refreshed")
    id_token = await _community_id_token(refresh_token)
    if not id_token:
        current = sparkdeck.store.get_setting(
            "device_pairing", {"status": "not_paired"})
        if isinstance(current, dict) and current.get("token_invalid"):
            raise HTTPException(401, "community sign-in expired; sign in again")
        return _community_aggregates_unavailable()
    try:
        upstream = await _community_http.get(
            f"{api_url}/v4/aggregates",
            headers={
                "Authorization": f"Bearer {id_token}",
            },
        )
    except httpx.HTTPError:
        return _community_aggregates_unavailable()
    if upstream.status_code == 401:
        raise HTTPException(401, "community aggregates require sign-in")
    if upstream.status_code != 200:
        return _community_aggregates_unavailable()
    # Never pass an unvalidated or oversized upstream payload to the UI.
    if len(upstream.content) > _COMMUNITY_MAX_RESPONSE_BYTES:
        return _community_aggregates_unavailable()
    try:
        body = upstream.json()
        items = _public_community_aggregates(body)
        items = await sparkdeck.enrich_community_aggregates(items)
    except (TypeError, ValueError):
        return _community_aggregates_unavailable()
    evidence_policy = body.get("evidence_policy")
    return {
        "items": items,
        "availability": str(body.get("availability") or "ok"),
        "evidence_policy": (
            evidence_policy
            if isinstance(evidence_policy, dict)
            else COMMUNITY_EVIDENCE_POLICY
        ),
    }


def _community_aggregates_unavailable() -> dict:
    return {
        "items": [],
        "availability": "unavailable",
        "evidence_policy": COMMUNITY_EVIDENCE_POLICY,
    }


# ---------- Community telemetry uploader ----------
# Shared client for the community API and Cognito token minting. Tests swap in
# a MockTransport-backed client.
_community_http = cancellation_safe_client(timeout=5)

COMMUNITY_UPLOAD_BATCH_SIZE = 50
COMMUNITY_UPLOAD_INTERVAL_SECONDS = 60
_COMMUNITY_UPLOAD_PACING_SECONDS = 0.15

logger = logging.getLogger(__name__)

_community_token_cache: dict = {
    "refresh_token": None, "id_token": None, "expires_at": 0.0,
}
# Rate limiting: skip uploads until this timestamp after a 429.
_community_upload_not_before = 0.0


def _validated_community_api_url() -> str | None:
    """Return the built-in community API base, or None when misconfigured.

    The URL is server-side configuration; an invalid override (non-HTTPS,
    missing host, embedded credentials) must not receive account tokens.
    """
    try:
        url = httpx.URL(COMMUNITY_API_URL.strip())
    except (TypeError, httpx.InvalidURL):
        return None
    if url.scheme != "https" or not url.host or url.userinfo:
        return None
    return str(url).rstrip("/")


def _mark_community_token_invalid(refresh_token: str) -> None:
    """Flag the stored pairing when Cognito rejects its refresh token for good."""
    pairing = sparkdeck.store.get_setting(
        "device_pairing", {"status": "not_paired"})
    if (
        isinstance(pairing, dict)
        and pairing.get("refresh_token") == refresh_token
        and not pairing.get("token_invalid")
    ):
        sparkdeck.store.set_setting(
            "device_pairing", {**pairing, "token_invalid": True})
    _community_token_cache.update({
        "refresh_token": None, "id_token": None, "expires_at": 0.0,
    })


async def _community_id_token(refresh_token: str, force: bool = False) -> str | None:
    """Mint (and cache) a Cognito ID token from the stored refresh token."""
    cache = _community_token_cache
    if (
        not force
        and cache["id_token"]
        and cache["refresh_token"] == refresh_token
        and cache["expires_at"] > time.time() + 60
    ):
        return cache["id_token"]
    try:
        response = await _community_http.post(
            f"{COGNITO_IDP_ORIGIN}/",
            headers={
                "Content-Type": "application/x-amz-json-1.1",
                "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth",
            },
            json={
                "ClientId": COGNITO_CLIENT_ID,
                "AuthFlow": "REFRESH_TOKEN_AUTH",
                "AuthParameters": {"REFRESH_TOKEN": refresh_token},
            },
        )
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        error_code = ""
        try:
            body = response.json()
            error_code = str(body.get("__type") or body.get("error") or "")
        except (ValueError, AttributeError):
            pass
        if "NotAuthorizedException" in error_code or "invalid_grant" in error_code:
            # The refresh token is revoked or expired; retrying is pointless
            # until the account pairs again.
            _mark_community_token_invalid(refresh_token)
        return None
    result = response.json().get("AuthenticationResult") or {}
    id_token = result.get("IdToken")
    if not id_token:
        return None
    cache.update({
        "refresh_token": refresh_token,
        "id_token": id_token,
        "expires_at": time.time() + float(result.get("ExpiresIn", 3600)),
    })
    return id_token


async def _revoke_community_refresh_token(refresh_token: str) -> bool:
    """Best-effort single-session revocation without exposing the token."""
    if _community_token_cache.get("refresh_token") == refresh_token:
        _community_token_cache.update({
            "refresh_token": None, "id_token": None, "expires_at": 0.0,
        })
    try:
        response = await _community_http.post(
            f"{COGNITO_IDP_ORIGIN}/",
            headers={
                "Content-Type": "application/x-amz-json-1.1",
                "X-Amz-Target": "AWSCognitoIdentityProviderService.RevokeToken",
            },
            json={"ClientId": COGNITO_CLIENT_ID, "Token": refresh_token},
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


async def _post_community_sample(
    api_url: str, id_token: str, payload: dict, sample_id: str,
) -> httpx.Response | None:
    try:
        return await _community_http.post(
            f"{api_url}/v4/samples",
            json=payload,
            headers={
                "Authorization": f"Bearer {id_token}",
                "Idempotency-Key": f"v4-{sample_id}",
            },
        )
    except httpx.HTTPError:
        return None


async def community_upload_once() -> dict:
    """Upload one batch of pending consented samples; transient errors stay pending."""
    global _community_upload_not_before
    # Joined workers never contact the hosted service. Cluster inference is
    # observed and uploaded by the authoritative controller, which also makes
    # a controller-side opt-out fail closed even if a worker is unreachable.
    if manager.is_joined_worker():
        return {"uploaded": 0, "failed": 0, "reason": "controller_owned"}
    if time.time() < _community_upload_not_before:
        return {"uploaded": 0, "failed": 0, "reason": "rate_limited"}
    store = sparkdeck.store
    if not store.get_setting("community_consent", False):
        return {"uploaded": 0, "failed": 0, "reason": "consent_off"}
    pairing = store.get_setting("device_pairing", {"status": "not_paired"})
    if isinstance(pairing, dict) and pairing.get("token_invalid"):
        # The stored refresh token was rejected for good; wait for re-pairing.
        return {"uploaded": 0, "failed": 0, "reason": "token_invalid"}
    refresh_token = (
        pairing.get("refresh_token")
        if isinstance(pairing, dict) and pairing.get("status") == "paired"
        else None
    )
    api_url = _validated_community_api_url()
    if not refresh_token or not api_url:
        return {"uploaded": 0, "failed": 0, "reason": "not_configured"}
    batch = store.outbox_entries(COMMUNITY_UPLOAD_BATCH_SIZE)
    if not batch:
        return {"uploaded": 0, "failed": 0, "reason": "idle"}
    batch_sub = pairing.get("sub")
    id_token = await _community_id_token(refresh_token)
    if not id_token:
        return {"uploaded": 0, "failed": 0, "reason": "token_unavailable"}

    synced: list[str] = []
    failed: list[str] = []
    for entry in batch:
        sample_id = entry["sample_id"]
        # Hold the same mutation lock used by opt-out across the final consent
        # check and POST. Once disabling returns, no older upload can still be
        # in flight or begin from a stale batch snapshot.
        async with sparkdeck._community_upload_lock:
            if not store.get_setting("community_consent", False):
                break
            current_pairing = store.get_setting(
                "device_pairing", {"status": "not_paired"})
            if (
                not isinstance(current_pairing, dict)
                or current_pairing.get("status") != "paired"
                or current_pairing.get("sub") != batch_sub
                or current_pairing.get("refresh_token") != refresh_token
            ):
                break
            # The batch is only a scheduling snapshot. Recompute the cohort
            # average inside the same mutation lock used by deletion so every
            # measurement folded into this payload still exists when POST begins.
            current = store.outbox_entry(sample_id)
            if current is None:
                continue
            response = await _post_community_sample(
                api_url, id_token, current["payload"], sample_id)
            if response is not None and response.status_code == 401:
                # The cached token expired early; mint once and retry this sample.
                id_token = await _community_id_token(refresh_token, force=True)
                if not id_token:
                    break
                response = await _post_community_sample(
                    api_url, id_token, current["payload"], sample_id)
        if response is None:
            continue  # transient transport error: leave pending
        if response.is_success:
            synced.append(sample_id)
        elif response.status_code == 401:
            break  # still unauthorized after one refresh: stop the batch
        elif response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            delay = (
                float(retry_after)
                if retry_after and retry_after.isdigit()
                else float(COMMUNITY_UPLOAD_INTERVAL_SECONDS)
            )
            _community_upload_not_before = time.time() + delay
            break  # rate limited: everything stays pending until the next tick
        elif 400 <= response.status_code < 500:
            # Definitive rejection (e.g. schema validation): retryable via the
            # existing retry button, not hot-looped.
            failed.append(sample_id)
        # 5xx: leave pending for the next tick.
        await asyncio.sleep(_COMMUNITY_UPLOAD_PACING_SECONDS)
    store.mark_outbox_synced(synced)
    if failed:
        store.mark_outbox_failed(failed, "community API rejected the sample")
    return {"uploaded": len(synced), "failed": len(failed)}


async def community_upload_loop() -> None:
    while True:
        try:
            await community_upload_once()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("community sample upload failed")
        await asyncio.sleep(COMMUNITY_UPLOAD_INTERVAL_SECONDS)


# ---------- OpenAI-compatible /v1 proxy ----------
async def _inference_json(
    req: Request, max_bytes: int | None = None,
):
    try:
        return await read_limited_json(
            req,
            MAX_INFERENCE_REQUEST_BYTES if max_bytes is None else max_bytes,
        )
    except RequestBodyTooLarge as exc:
        raise HTTPException(413, "inference request exceeds the 32 MB limit") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(400, "request body is not valid JSON") from exc


@app.get("/v1/models")
async def v1_models():
    return await sparkdeck.models()


@app.post("/v1/embeddings")
async def v1_embeddings(req: Request):
    """Embed text with a SentenceTransformers model cached on a cluster node.

    The first request for a model also installs the embedding runtime, which
    downloads `torch` and friends, so it can take minutes; later requests reuse
    the installed environment and a warm worker.
    """
    body = await _inference_json(req)
    try:
        request = parse_embedding_request(body)
    except EmbeddingError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        return await sparkdeck.embeddings(
            request.model, request.inputs,
            normalize=request.normalize,
            encoding_format=request.encoding_format,
        )
    except TimeoutError as exc:
        # Caught before the generic mapping, which would report a timeout as a
        # malformed request rather than an unavailable upstream.
        raise HTTPException(504, str(exc)) from exc
    except (ValueError, LookupError, RuntimeError) as exc:
        raise _storage_error(exc) from exc


@app.post("/v1/chat/completions")
async def v1_chat_completions(req: Request):
    body = await _inference_json(req)
    if not isinstance(body, dict) or not body.get("model"):
        raise HTTPException(400, "model is required")
    cancel = asyncio.Event()
    watcher = _watch_disconnect(req, cancel)
    stream = False
    try:
        result = await sparkdeck.proxy(
            body, "chat/completions", cancel,
            caller_ip=_inference_caller_ip(req),
        )
        stream = hasattr(result, "__aiter__")
    except ClientAbort:
        # Client left; upstream request was aborted too. Nothing to send.
        return Response(status_code=499)
    except (SourceRoutingUnavailable, ClusterReplicaUnavailable) as e:
        raise HTTPException(503, str(e))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(e.response.status_code, e.response.text[:500])
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        if not stream:
            watcher.cancel()
    # If result is an async generator (streaming), wrap in SSE
    if stream:
        return StreamingResponse(
            _guard_stream(result, watcher),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return result


CHAT_WS_MAX_STREAMS = 64
CHAT_WS_MAX_ID_LENGTH = 64


def _chat_ws_caller_ip(websocket: WebSocket) -> str:
    value = websocket.client.host if websocket.client else "unknown"
    if websocket.headers.get(FORWARD_CLIENT_HEADER):
        valid, _ = onboarding.validate_forward_headers(websocket.headers)
        if valid:
            value = websocket.headers[FORWARD_CLIENT_HEADER]
    return _normalized_caller_ip(value)


@app.websocket("/api/v1/chat/ws")
async def chat_stream_mux(websocket: WebSocket):
    """Run many chat streams concurrently over one socket.

    The browser caps HTTP/1.1 connections to an origin at six, so a chat
    fan-out larger than that queues the surplus streams invisibly in the
    socket pool. WebSocket connections are not in that pool, so the chat
    page sends every session through this socket instead. Protocol: the
    client sends {"op": "start", "id": ..., "body": <openai chat body>} and
    {"op": "stop", "id": ...}; the server replies with {"id": ..., "chunk":
    ...} per upstream SSE chunk followed by {"id": ..., "done": true}, or
    with {"id": ..., "error": ...} / {"id": ..., "cancelled": true} instead.
    """
    # Same-origin rules as the dashboard socket: browsers do not apply
    # same-origin policy to WebSockets, and header-less (non-browser)
    # clients are allowed.
    origin = websocket.headers.get("origin")
    if origin:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.netloc.casefold()
            != websocket.headers.get("host", "").casefold()
        ):
            await websocket.close(code=1008)
            return
    # Joined workers forward chat REST calls to the controller; refuse the
    # socket so the UI keeps using that forwarded polling fallback.
    if onboarding.assignment.load():
        await websocket.close(code=1008)
        return
    await websocket.accept()
    caller_ip = _chat_ws_caller_ip(websocket)
    sends = asyncio.Lock()
    active: dict[str, asyncio.Event] = {}
    tasks: set[asyncio.Task] = set()

    async def send_frame(payload: dict):
        async with sends:
            await websocket.send_json(payload)

    async def run_stream(stream_id: str, body: dict):
        cancel = active[stream_id]
        try:
            result = await sparkdeck.proxy(
                body, "chat/completions", cancel, caller_ip=caller_ip)
            if hasattr(result, "__aiter__"):
                try:
                    async for chunk in result:
                        await send_frame({"id": stream_id, "chunk": chunk})
                finally:
                    await close_async_stream(result)
                await send_frame({"id": stream_id, "done": True})
            else:
                # The chat page always requests streaming; a non-stream body
                # still gets a terminal frame rather than silence.
                await send_frame({"id": stream_id, "result": result})
        except ClientAbort:
            # Same contract as the HTTP route's 499: the client asked to
            # stop (or the socket died) and the upstream was aborted too.
            await send_frame({"id": stream_id, "cancelled": True})
        except (SourceRoutingUnavailable, ClusterReplicaUnavailable,
                LookupError, TimeoutError) as exc:
            await send_frame({"id": stream_id, "error": str(exc)})
        except httpx.HTTPStatusError as exc:
            await send_frame({"id": stream_id, "error": exc.response.text[:500]})
        except Exception as exc:
            await send_frame({"id": stream_id, "error": str(exc)})
        finally:
            active.pop(stream_id, None)

    def discard(task: asyncio.Task):
        tasks.discard(task)
        if not task.cancelled():
            task.exception()  # retrieve so a closed socket is not reported

    try:
        while True:
            message = await websocket.receive_json()
            op = message.get("op") if isinstance(message, dict) else None
            stream_id = message.get("id") if isinstance(message, dict) else None
            if op == "start" and isinstance(stream_id, str) and stream_id:
                body = message.get("body")
                if (
                    len(stream_id) > CHAT_WS_MAX_ID_LENGTH
                    or not isinstance(body, dict)
                    or not body.get("model")
                    or stream_id in active
                    or len(active) >= CHAT_WS_MAX_STREAMS
                ):
                    await send_frame({"id": stream_id, "error": "invalid start frame"})
                    continue
                active[stream_id] = asyncio.Event()
                task = asyncio.create_task(run_stream(stream_id, body))
                tasks.add(task)
                task.add_done_callback(discard)
            elif op == "stop" and isinstance(stream_id, str):
                cancel = active.get(stream_id)
                if cancel:
                    cancel.set()
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        for cancel in active.values():
            cancel.set()
        for task in tasks:
            task.cancel()


@app.post("/v1/responses")
async def v1_responses(req: Request):
    body = await _inference_json(req)
    # Resolve the reserved default alias before conversion: the Responses
    # adapters build response metadata from the original request, so the
    # resolved target must replace it here for the response to report the
    # model that actually served the request, as the chat surface does.
    if isinstance(body, dict) and isinstance(body.get("model"), str):
        body = {**body, "model": sparkdeck.resolve_default_model(body["model"])}
    try:
        chat_body = to_chat_request(body)
    except (ValueError, TypeError) as exc:
        return JSONResponse(status_code=400, content={"error": {
            "message": str(exc), "type": "invalid_request_error", "code": None,
        }})
    cancel = asyncio.Event()
    watcher = _watch_disconnect(req, cancel)
    streaming = False
    try:
        result = await sparkdeck.proxy(
            chat_body, "chat/completions", cancel,
            caller_ip=_inference_caller_ip(req),
        )
        if hasattr(result, "__aiter__"):
            streaming = True
            return StreamingResponse(
                _guard_stream(stream_chat_response(result, body), watcher),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            return from_chat_response(result, body)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(502, "invalid upstream chat response") from exc
    except ClientAbort:
        return Response(status_code=499)
    except (SourceRoutingUnavailable, ClusterReplicaUnavailable) as exc:
        raise HTTPException(503, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(504, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, exc.response.text[:500]) from exc
    finally:
        if not streaming:
            watcher.cancel()


@app.post("/v1/completions")
async def v1_completions(req: Request):
    body = await _inference_json(req)
    if not isinstance(body, dict) or not body.get("model"):
        raise HTTPException(400, "model is required")
    cancel = asyncio.Event()
    watcher = _watch_disconnect(req, cancel)
    stream = False
    try:
        result = await sparkdeck.proxy(
            body, "completions", cancel,
            caller_ip=_inference_caller_ip(req),
        )
        stream = hasattr(result, "__aiter__")
    except ClientAbort:
        return Response(status_code=499)
    except (SourceRoutingUnavailable, ClusterReplicaUnavailable) as e:
        raise HTTPException(503, str(e))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(e.response.status_code, e.response.text[:500])
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        if not stream:
            watcher.cancel()
    if stream:
        return StreamingResponse(
            _guard_stream(result, watcher),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return result


# ---------- server logs ----------
@app.get("/api/v1/logs")
async def get_activity_logs(tail: int = 500):
    """Deployment lifecycle events and errors, without routine server traffic."""
    return {"entries": list(_activity_buffer)[-max(1, min(tail, MAX_LOG_LINES)):]}


@app.get("/api/server-logs")
async def get_server_logs(tail: int = 500):
    """Return the most recent server log lines from the in-memory buffer."""
    lines = list(_log_buffer)
    if tail and tail < len(lines):
        lines = lines[-tail:]
    return {"logs": lines, "total": len(_log_buffer)}


# ---------- static frontend ----------
FRONTEND_DIST = ROOT / "frontend" / "dist"
configure_static_asset_mime_types()
if FRONTEND_DIST.exists():
    app.mount("/static/app", StaticFiles(directory=FRONTEND_DIST), name="sparkdeck-app")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
register_spa_routes(app, FRONTEND_DIST)


@app.get("/disk-manager")
async def disk_manager_page():
    return FileResponse(ROOT / "static" / "disk-manager.html")


# Keep MCP on the exact /mcp path without Starlette's trailing-slash redirect.
# This catch-all mount must remain after the controller's own routes.
app.mount("", mcp_http_app, name="mcp")


_SHUTDOWN_REQUEST_PATTERN = re.compile(r"[1-9][0-9]*")


def _shutdown_request_process_ids() -> frozenset[int]:
    """Return process IDs that identify this server invocation.

    On Windows, a virtualenv ``python.exe`` redirector remains as the process
    recorded by ``Start-Process`` while the base interpreter runs this module
    as its child. Accept that redirector PID only for this specific venv case;
    other platforms and non-venv launches accept the server PID alone.
    """
    process_ids = {os.getpid()}
    if os.name == "nt" and sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        parent_pid = os.getppid()
        if parent_pid > 0:
            process_ids.add(parent_pid)
    return frozenset(process_ids)


def _discard_shutdown_request(shutdown_file: Path) -> None:
    """Remove a request left behind by an earlier server invocation."""
    try:
        shutdown_file.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Could not remove stale shutdown request %s: %s",
            shutdown_file,
            exc,
        )


def _consume_shutdown_request(
    shutdown_file: Path,
    process_ids: frozenset[int],
) -> bool:
    """Consume and validate a launcher request for this server invocation."""
    try:
        requested_pid = shutdown_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return False
    except OSError:
        # The launcher may still be replacing/writing the file. Retry on the
        # next watcher tick rather than losing a valid stop request.
        return False

    valid = bool(_SHUTDOWN_REQUEST_PATTERN.fullmatch(requested_pid))
    matches = valid and int(requested_pid) in process_ids
    _discard_shutdown_request(shutdown_file)
    return matches


DEFAULT_NOFILE_TARGET = 65536
DEFAULT_UVICORN_MAX_CONCURRENCY = 2048
MIN_UVICORN_MAX_CONCURRENCY = 64
UVICORN_NOFILE_HEADROOM = 256


def _raise_nofile_limit(target: int = DEFAULT_NOFILE_TARGET) -> int | None:
    """Raise POSIX soft RLIMIT_NOFILE up to ``min(target, hard)`` on startup.

    Systemd user services and manual shell launches default to 1024 open file
    descriptors on Linux, which is far too small for a reverse proxy managing
    streaming inference clients, upstream pools, and cluster node connections.
    """
    try:
        import resource
    except ImportError:
        return None
    if not hasattr(resource, "RLIMIT_NOFILE"):
        return None
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return None
    desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if desired > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
            soft = desired
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning(
                "Could not raise RLIMIT_NOFILE from %s to %s (hard=%s): %s",
                soft,
                desired,
                hard,
                exc,
            )
    return int(soft)


def _resolve_uvicorn_concurrency_limit(nofile_soft: int | None) -> int:
    """Pick a safe Uvicorn concurrency cap so overload sheds with 503 before EMFILE."""
    raw = os.environ.get("SPARKDECK_MAX_CONCURRENT_REQUESTS", "").strip()
    if raw:
        try:
            override = int(raw)
            if override > 0:
                return override
        except ValueError:
            logging.getLogger(__name__).warning(
                "Ignoring invalid SPARKDECK_MAX_CONCURRENT_REQUESTS=%r", raw,
            )
    if nofile_soft is None or nofile_soft <= 0:
        return 512
    # Reserve file descriptors for upstream pools, Docker sockets, SQLite,
    # pipes, and telemetry subprocesses, assuming up to ~2 FDs per active request.
    fd_budget = max(
        MIN_UVICORN_MAX_CONCURRENCY,
        (nofile_soft - UVICORN_NOFILE_HEADROOM) // 2,
    )
    return min(DEFAULT_UVICORN_MAX_CONCURRENCY, fd_budget)


async def _serve_application() -> None:
    """Serve one application instance and honor the Windows launcher stop file."""
    import uvicorn

    nofile_soft = _raise_nofile_limit()
    limit_concurrency = _resolve_uvicorn_concurrency_limit(nofile_soft)
    shutdown_file = ROOT / "data" / "run" / "shutdown.request"
    # A prior launcher/machine interruption can leave this persistent marker
    # behind. Clear it before serving; any subsequent request must name this
    # invocation so a foreground or Linux start cannot consume stale state.
    _discard_shutdown_request(shutdown_file)
    shutdown_process_ids = _shutdown_request_process_ids()
    instance = uvicorn.Server(uvicorn.Config(
        # Passing the application object avoids importing this module a second
        # time and constructing duplicate managers/background resources.
        app,
        host="0.0.0.0",
        port=7878,
        log_level="info",
        timeout_graceful_shutdown=10,
        limit_concurrency=limit_concurrency,
        # uvicorn's default 64 KiB WebSocket frame limit is far below the
        # chat mux's largest start frame (base64 image attachments), so
        # oversized sessions would be refused instead of falling back.
        ws_max_size=16 * 1024 * 1024,
    ))

    # Config applies Uvicorn logging and replaces its logger handlers.
    _install_log_capture()

    async def watch_launcher_shutdown() -> None:
        while not instance.should_exit:
            if _consume_shutdown_request(shutdown_file, shutdown_process_ids):
                instance.should_exit = True
                return
            await asyncio.sleep(0.25)

    watcher = asyncio.create_task(watch_launcher_shutdown())
    try:
        await instance.serve()
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
        shutdown_file.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(_serve_application())
