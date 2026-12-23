"""Application service joining runtime adapters, persistence and proxy metrics."""

from __future__ import annotations

import asyncio
import copy
import contextvars
import hashlib
import inspect
import ipaddress
import json
import logging
import math
import os
import platform
import re
import shlex
import signal
import socket
import subprocess
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import anyio
import httpx

from .catalog import (
    HuggingFaceCatalog,
    canonical_quantization,
    quantization_from_text,
)
from .codex_models import codex_model
from .benchmark_hardware import benchmark_hardware
from .embeddings import embeddings_response
from .envfile_settings import (
    EnvFileConflictError,
    apply_env_updates,
    field_mapping,
    is_secret_entry,
    parse_env_file,
    resolve_control_updates,
)
from .models import BenchmarkSample, Deployment, DeploymentKind, ModelIdentity, RuntimeKind
from .private_json import atomic_private_json_write
from .prefix_affinity import PrefixAffinity
from .runtime_file_mounts import normalize_runtime_file_mounts
from .stream_cleanup import close_async_stream
from .prompt_gate import PromptGates
from .live_metrics import (
    DEFAULT_HISTORY_ENABLED,
    DEFAULT_HISTORY_SAMPLE_SECONDS,
    LiveHistory,
)
from .runtime_environment import normalize_runtime_environment
from .runtimes import (
    apply_strata_launch_controls,
    strata_launch_environment,
    validate_strata_served_model_name,
    RuntimeRegistry,
    launch_managed_container,
    normalize_openai_base_url,
    safe_container_name,
)
from .storage import (
    COMMUNITY_API_URL,
    COMMUNITY_EVIDENCE_POLICY,
    SparkDeckStore,
    community_context_window,
    community_tensor_parallel_size,
)
from .virtual_nas import LOCAL_NODE_ID, download_required_free_bytes


logger = logging.getLogger(__name__)

# External endpoint health probes run from ``deployments()``, which sits on
# the hot path of ``/v1/chat/completions`` and ``/v1/models``. Caching probe
# verdicts with stale-while-revalidate keeps a single unreachable external
# endpoint from burning its full timeout on every request while still
# refreshing health in the background.
EXTERNAL_PROBE_TIMEOUT_SECONDS = 3.0
EXTERNAL_PROBE_TTL_SECONDS = 15.0
EXTERNAL_PROBE_STALE_SECONDS = 60.0
_EXTERNAL_PROBE_CACHE_MAX = 256

# Deployment layouts accepted wherever a saved ``deployment_mode`` is
# validated. Manager owns the launch-side checks; this copy keeps the saved
# bookmark validation dependency-free from Manager's import graph.
_MODE_ALLOWLIST = frozenset({"single", "replicated", "sharded", "grouped_sharded"})

# Runtimes whose weights never resolve from the cluster Hugging Face cache:
# llama.cpp verifies a selective GGUF snapshot per node at container create,
# NInfer resolves a selective .ninfer artifact the same way, and TensorFold
# and Strata download their own pinned checkpoints inside the container. The
# whole-repository cache inventory is the wrong readiness signal for all of
# them at first launch.
_CACHE_EXTERNAL_RUNTIMES = frozenset((
    RuntimeKind.LLAMA_CPP.value, RuntimeKind.TENSORFOLD.value,
    RuntimeKind.NINFER.value, RuntimeKind.STRATA.value,
))

# The subset above whose relaunch needs no selection revalidation: only the
# runtimes that resolve their weights entirely inside the container, so no
# cluster-cache readiness check exists to run. NInfer and llama.cpp are
# excluded on purpose: their selective per-file artifact checks are
# selective-aware and must gate a relocation before Manager removes the
# existing ranks, because the per-node verification only runs when each
# container is created.
_RELAUNCH_UNVALIDATED_RUNTIMES = frozenset((
    RuntimeKind.TENSORFOLD.value, RuntimeKind.STRATA.value,
))


def _is_path_reference(model: str) -> bool:
    """True when *model* looks like a filesystem path rather than a repo id.

    Container-internal cache paths such as ``/cache/models/...`` also match;
    callers decide whether a path reference is actually host-backed by
    probing the selected nodes.
    """
    if not isinstance(model, str) or not model:
        return False
    return model.startswith(("/", "~")) or bool(re.match(r"[A-Za-z]:[\\/]", model))


# Only this many trailing bytes per stream of a lifecycle hook's output are
# retained for the completion log; the rest is drained and discarded.
_EXTERNAL_HOOK_OUTPUT_TAIL = 65536
_EXTERNAL_HOOK_TERM_TIMEOUT = 10.0
_EXTERNAL_HOOK_KILL_TIMEOUT = 5.0
_EXTERNAL_HOOK_KILL_SIGNAL = getattr(
    signal, "SIGKILL", getattr(signal, "SIGBREAK", signal.SIGTERM),
)


_SAFE_CONFIGURATION_KEYS = {
    "context_size", "context_window", "context_length", "max_model_len", "parallel", "parallel_slots",
    "gpu_layers", "split_mode", "tensor_split", "gpu_split", "tensor_parallel_size",
    "pipeline_parallel_size", "data_parallel_size", "quantization", "dtype",
    "kv_cache_dtype",
    "max_concurrency", "max_running_requests", "mem_fraction_static", "gpu_memory_utilization",
    # Laya launch inputs carried through a durable SparkDeck record.
    "device", "served_model",
    "runtime_version",
}
_LOCAL_ROUTING_KEYS = {
    "deployment_mode", "node_ids", "manager_deployment_id", "model_source",
    "managed_by", "automation_run_id", "source_container_name",
    # Saved deployments relaunch from the persisted record, so their extra
    # argv must survive persistence alongside the routing keys above.
    "extra_args",
    # Manager consumes these launch inputs at relaunch; dropping them would
    # silently substitute default ports, images, and memory policies.
    "port", "image", "sg_image", "gpu_memory_gb",
    "sg_tp_size", "sg_context_length", "sg_max_running_requests",
    "sg_mem_fraction", "sg_cpu_affinity",
    # The immutable revision weight preparation resolved, so the launch uses
    # exactly the prepared snapshot instead of re-resolving a mutable name.
    "prepared_revision",
    # Preferred Hub seed node for distributing a saved GGUF artifact.
    "download_node_id",
    # Structured launch controls Manager merges into argv at launch.
    "launch_controls",
    # Non-secret vLLM environment variables are local launch inputs and must
    # never be included in community benchmark configuration.
    "environment", "runtime_file_mounts",
}
_COMMUNITY_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_COMMUNITY_MAX_REDIRECTS = 5
_COMMUNITY_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_COMMUNITY_SAMPLE_MAX_INPUT_TOKENS = 10_000
_STREAM_OBSERVATION_QUEUE_SIZE = 256
_PUBLIC_GGUF_SHARD_PATTERN = re.compile(
    r"^(?P<stem>.+)-(?P<index>\d{5})(?P<separator>-of-)"
    r"(?P<count>\d{5})(?P<suffix>\.gguf)$",
    re.IGNORECASE,
)


def _container_last_deployed_at(container: dict[str, Any]) -> str | float | None:
    """Return a usable Docker launch timestamp for deployment recency."""
    # Docker reports the zero RFC3339 timestamp for containers that were
    # created but have never started.  Do not let that truthy placeholder hide
    # the real creation time: the card still needs to sort by and display the
    # latest launch/configuration attempt.
    for value in (container.get("started_at"), container.get("created")):
        if isinstance(value, (int, float)):
            if value > 0:
                return value
            continue
        if isinstance(value, str) and value and not value.startswith("0001-"):
            return value
    return None


def _repo_relative_ninfer_artifact(artifact_path: Any) -> str | None:
    """Return the repo-relative path from an in-container artifact path.

    The inspected command holds
    ``<cache>/hub/models--owner--repo/snapshots/<rev>/<repo-relative>``, so
    everything after the snapshot directory is the durable reference —
    including artifacts that live below a repository subdirectory. ``None``
    means the path is not a Hugging Face cache snapshot (an arbitrary mount)
    and cannot be turned into a launchable reference.
    """
    text = str(artifact_path or "").replace("\\", "/")
    _, marker, tail = text.partition("/snapshots/")
    if marker and tail:
        _, _, relative = tail.partition("/")
        if relative and relative.startswith("models--"):
            return relative
    return None


def _discovered_launch_controls(
    manager: Any, engine: str, settings: dict[str, Any], extra_args: list[str],
) -> dict[str, Any]:
    """Launch controls for a discovered container's parsed command.

    ``Manager._container_load_settings`` lifts the managed flags out of
    ``extra_args`` into dedicated keys, so overlay them onto the controls
    parsed from the remaining flags.
    """
    controls = manager._deployment_launch_controls({
        "engine": engine,
        "extra_args": extra_args,
        "environment": settings.get("environment") or {},
        **(
            {
                "sg_context_length": settings.get("context_window"),
                "sg_max_running_requests": settings.get("max_concurrency"),
            }
            if engine == "sglang" else {}
        ),
    })
    if engine != "sglang":
        controls["context_window"] = settings.get("context_window")
        controls["max_concurrency"] = settings.get("max_concurrency")
        for key in ("tensor_parallel_size", "pipeline_parallel_size"):
            if controls.get(key) is None and settings.get(key) is not None:
                controls[key] = settings[key]
    controls["kv_cache_dtype"] = settings.get("kv_cache_dtype")
    controls["thinking_mode"] = settings.get("thinking_mode")
    return controls


async def _public_connection_urls(
    url: httpx.URL, resolver: Any = socket.getaddrinfo,
) -> tuple[tuple[httpx.URL, ...], str, str]:
    """Resolve and pin every public destination for one outbound request.

    Each returned URL contains a validated IP address, so the HTTP transport
    cannot perform a second, attacker-controlled DNS lookup after validation.
    The caller must use the returned host header and SNI hostname so HTTPS
    authentication still applies to the configured service name.
    """
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("community aggregate URL must use HTTP or HTTPS")
    if url.userinfo:
        raise ValueError("community aggregate URL must not include credentials")

    hostname = url.raw_host.decode("ascii")
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None

    if literal is not None:
        addresses = [literal]
    else:
        try:
            answers = await asyncio.to_thread(
                resolver, hostname, port, type=socket.SOCK_STREAM,
            )
        except (OSError, UnicodeError) as exc:
            raise ValueError("community aggregate host could not be resolved") from exc
        addresses = []
        for answer in answers:
            try:
                address = ipaddress.ip_address(answer[4][0])
            except (IndexError, TypeError, ValueError):
                raise ValueError("community aggregate host returned an invalid address")
            if address not in addresses:
                addresses.append(address)

    # Reject the entire DNS answer if any address is unsafe. This prevents a
    # resolver or attacker from influencing which member of a mixed answer the
    # transport chooses, and covers loopback, private, link-local, multicast,
    # unspecified, reserved, and shared address space.
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("community aggregate host must resolve only to public addresses")

    return (
        tuple(url.copy_with(host=str(address)) for address in addresses),
        url.netloc.decode("ascii"),
        hostname,
    )


async def _read_bounded_community_response(response: httpx.Response) -> bytes:
    """Read decoded response bytes without permitting an aggregate memory bomb."""
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as exc:
            raise ValueError("community aggregate response has invalid length") from exc
        if declared_length < 0:
            raise ValueError("community aggregate response has invalid length")
        if declared_length > _COMMUNITY_MAX_RESPONSE_BYTES:
            raise ValueError("community aggregate response is too large")

    content = bytearray()
    async for chunk in response.aiter_bytes():
        if len(content) + len(chunk) > _COMMUNITY_MAX_RESPONSE_BYTES:
            raise ValueError("community aggregate response is too large")
        content.extend(chunk)
    return bytes(content)


async def _get_public_community_url(
    url: str | httpx.URL, *, transport: httpx.AsyncBaseTransport | None = None,
    resolver: Any = socket.getaddrinfo,
) -> httpx.Response:
    """GET a public URL with per-hop DNS pinning and redirect validation."""
    try:
        current = httpx.URL(url)
    except (TypeError, httpx.InvalidURL) as exc:
        raise ValueError("community aggregate URL is invalid") from exc

    for redirect_count in range(_COMMUNITY_MAX_REDIRECTS + 1):
        pinned_urls, host_header, sni_hostname = await _public_connection_urls(
            current, resolver,
        )
        response: httpx.Response | None = None
        last_connect_error: httpx.HTTPError | None = None
        for pinned in pinned_urls:
            # A fresh client for every candidate prevents IP-keyed pooled TLS
            # connections from crossing logical hosts or redirect hops.
            async with httpx.AsyncClient(
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                timeout=15,
            ) as client:
                request = client.build_request(
                    "GET",
                    pinned,
                    headers={"Host": host_header, "Connection": "close"},
                    extensions={"sni_hostname": sni_hostname},
                )
                try:
                    streamed = await client.send(request, stream=True)
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    last_connect_error = exc
                    continue
                try:
                    if (
                        streamed.status_code not in _COMMUNITY_REDIRECT_STATUSES
                        or streamed.headers.get("location") is None
                    ):
                        content = await _read_bounded_community_response(streamed)
                    else:
                        content = b""
                    response = httpx.Response(
                        streamed.status_code,
                        headers=streamed.headers,
                        content=content,
                        request=streamed.request,
                        extensions=streamed.extensions,
                    )
                finally:
                    await streamed.aclose()
                break
        if response is None:
            if last_connect_error is None:
                raise RuntimeError("community aggregate service has no connectable endpoints")
            raise last_connect_error

        if (
            response.status_code in _COMMUNITY_REDIRECT_STATUSES
            and response.headers.get("location") is not None
        ):
            if redirect_count >= _COMMUNITY_MAX_REDIRECTS:
                raise httpx.TooManyRedirects(
                    "community aggregate service redirected too many times",
                    request=response.request,
                )
            try:
                current = current.join(response.headers["location"])
            except (TypeError, httpx.InvalidURL) as exc:
                raise ValueError("community aggregate redirect is invalid") from exc
            continue
        return response

    raise AssertionError("unreachable")


def _community_aggregate_url(endpoint: str) -> httpx.URL:
    """Append the aggregate route to the URL path, never its query string."""
    try:
        url = httpx.URL(endpoint)
    except (TypeError, httpx.InvalidURL) as exc:
        raise ValueError("community aggregate URL is invalid") from exc
    path = url.path.rstrip("/")
    if not path.endswith("/aggregates"):
        path = f"{path}/aggregates"
    return url.copy_with(path=path or "/aggregates", fragment=None)


def _public_community_aggregates(payload: Any) -> list[dict[str, Any]]:
    """Validate and bound the public response from a configured aggregator."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("community aggregate response must contain an items array")
    if len(payload["items"]) > 10_000:
        raise ValueError("community aggregate response is too large")

    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int, str]] = set()
    for raw in payload["items"]:
        if not isinstance(raw, dict):
            raise ValueError("community aggregate item must be an object")
        model_id = str(raw.get("model_id") or "").strip()
        quantization = canonical_quantization(raw.get("quantization")) or "UNKNOWN"
        prompt_bucket = raw.get("prompt_tokens_bucket")
        tensor_parallel_size = raw.get("tensor_parallel_size")
        speed = raw.get("inference_tokens_per_second")
        sample_count = raw.get("sample_count")
        unique_cluster_count = raw.get("unique_cluster_count", 1)
        if (
            not model_id
            or len(model_id) > 500
            or any(ord(char) < 32 for char in model_id)
            or isinstance(prompt_bucket, bool)
            or not isinstance(prompt_bucket, int)
            or isinstance(tensor_parallel_size, bool)
            or not isinstance(tensor_parallel_size, int)
            or isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or isinstance(unique_cluster_count, bool)
            or not isinstance(unique_cluster_count, int)
            or isinstance(speed, bool)
            or not isinstance(speed, (int, float))
        ):
            raise ValueError("community aggregate item is invalid")
        speed = float(speed)
        if (
            prompt_bucket not in {400, *range(1_000, 10_000, 1_000)}
            or not 0 < tensor_parallel_size <= 1024
            or sample_count <= 0
            or sample_count > 1_000_000_000
            or unique_cluster_count <= 0
            or unique_cluster_count > sample_count
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise ValueError("community aggregate item is invalid")
        key = (
            model_id, quantization, prompt_bucket, tensor_parallel_size,
            benchmark_hardware(raw.get("hardware"))["hardware_key"],
        )
        if key in seen:
            raise ValueError("community aggregate response contains duplicate evidence")
        seen.add(key)
        result.append({
            "model_id": model_id,
            "quantization": quantization,
            "prompt_tokens_bucket": prompt_bucket,
            "tensor_parallel_size": tensor_parallel_size,
            "inference_tokens_per_second": speed,
            "sample_count": sample_count,
            "unique_cluster_count": unique_cluster_count,
            **benchmark_hardware(raw.get("hardware")),
        })
    return result


class SparkDeckService:
    def __init__(self, manager: Any, data_dir: Path):
        self.manager = manager
        self._data_dir = Path(data_dir)
        self.store = SparkDeckStore(self._data_dir / "sparkdeck.sqlite3")
        self.prompt_gate = PromptGates(
            lambda: self.store.get_setting("max_concurrent_prompt_processing", 1)
        )
        self.manager.prompt_gate = self.prompt_gate
        # Trailing throughput history for the History panel.  The manager keeps
        # owning live request tracking; this observer only reads those records.
        # Its cadence and its on/off switch are live settings, so the collector
        # asks for them on every tick rather than caching them at construction:
        # turning history off has to stop the work immediately.
        self.history = LiveHistory(
            self.manager,
            interval_provider=lambda: self.store.get_setting(
                "history_sample_seconds", DEFAULT_HISTORY_SAMPLE_SECONDS,
            ),
            enabled_provider=lambda: bool(
                self.store.get_setting("history_enabled", DEFAULT_HISTORY_ENABLED)
            ),
        )
        self.manager.live_history = self.history
        self.manager._prompt_observation_dispatch = self._activate_group_observation
        self.registry = RuntimeRegistry()
        self.catalog = HuggingFaceCatalog(
            manager.http,
            token_provider=lambda: getattr(manager, "_resolved_hf_token", lambda: "")(),
        )
        self._deployment_create_lock = asyncio.Lock()
        self._deployment_reconciliation_lock = asyncio.Lock()
        # Aliases, deployment ids, and runtime-served model ids share one
        # public selector namespace.  Renames may await inventory discovery
        # before persisting, so a per-deployment lifecycle lock cannot prevent
        # two different records from claiming the same selector concurrently.
        self._deployment_alias_lock = asyncio.Lock()
        self._deployment_launches: dict[str, asyncio.Event] = {}
        self._deployment_launch_node_ids: dict[str, list[str]] = {}
        self._deployment_launch_tasks: dict[str, asyncio.Task] = {}
        # Priority + concurrency-overflow routing for shared request ids:
        # one ordered member list per model id, plus live in-flight counts
        # keyed by deployment id. Selection and its slot reservation happen
        # in one synchronous step, so concurrent requests cannot both take
        # the last slot of a capped member.
        self._model_routing_path = self._data_dir / "model_routing_policies.json"
        self._model_routing_policies: dict[str, dict[str, Any]] = (
            self._load_model_routing_policies()
        )
        self._model_routing_inflight: dict[str, int] = {}
        # Turn state for the no-policy balancer, keyed by request id:
        # {"order": tuple[str, ...], "cursor": int}. The order is the stable
        # launch ranking the cursor indexes, so a re-ranked pool (new owner,
        # departure, re-deployment) restarts the turn with its newest owner
        # instead of resuming an offset that indexed a different list.
        self._model_routing_rotation: dict[str, dict[str, Any]] = {}
        self._deployment_log_states: dict[tuple[str, Any], tuple[str, str]] = {}
        self._deployment_log_errors: dict[tuple[str, Any], str] = {}
        # In-flight label-defined lifecycle scripts, keyed by container name:
        # {"action": str, "task": asyncio.Task, "process": subprocess | None}.
        self._external_lifecycle_tasks: dict[str, dict[str, Any]] = {}
        self._deployment_action_locks: dict[str, asyncio.Lock] = {}
        self._deployment_action_lock_users: dict[str, int] = {}
        self._deployment_action_lock_registry_lock = asyncio.Lock()
        # Serializes community state mutations (consent, unpair, deletion,
        # coordinated-benchmark insertion) into one critical section.
        self._community_upload_lock = asyncio.Lock()
        self._community_observation: contextvars.ContextVar[dict[str, Any] | None] = (
            contextvars.ContextVar("sparkdeck_community_observation", default=None)
        )
        self._community_active_observations: dict[str, dict[str, Any]] = {}
        # Callbacks invoked when community sharing is disabled so in-flight
        # background work (e.g. startup synthetic probes) can be canceled
        # promptly rather than waiting for the next polling tick.
        self._consent_cancellers: list[Any] = []
        self._source_routing_cache = {}
        self._source_routing_refresh_tasks = {}
        self._external_probe_cache: dict[
            tuple[str, str, str, str | None, Any], tuple[float, bool]
        ] = {}
        self._external_probe_tasks: dict[
            tuple[str, str, str, str | None, Any], asyncio.Task
        ] = {}

    def register_consent_canceller(self, canceller: Any) -> None:
        """Register a callable invoked immediately when sharing is disabled."""
        if canceller not in self._consent_cancellers:
            self._consent_cancellers.append(canceller)

    def _cancel_consent_work(self) -> None:
        """Cancel background work that depends on active community consent."""
        for canceller in list(self._consent_cancellers):
            try:
                canceller()
            except Exception:
                log.exception("Community consent cancellation callback failed")

    async def close(self) -> None:
        await self.history.stop()
        refreshes = list(getattr(self, "_source_routing_refresh_tasks", {}).values())
        external_probes = list(getattr(self, "_external_probe_tasks", {}).values())
        for refresh in (*refreshes, *external_probes):
            refresh.cancel()
        await asyncio.gather(*refreshes, *external_probes, return_exceptions=True)
        tasks = list(self._deployment_launch_tasks.values())
        for task in tasks:
            task.cancel()
        lifecycle_entries = list(self._external_lifecycle_tasks.values())
        for entry in lifecycle_entries:
            process = entry.get("process")
            if process is None:
                entry["task"].cancel()
                continue
            # Keep the drain task alive so inherited stdout/stderr pipes tell
            # us whether descendants survived their shell leader.
            self._signal_process_group(
                process, signal.SIGTERM, entry.get("process_group_id"),
            )
        if tasks:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=_EXTERNAL_HOOK_TERM_TIMEOUT,
                )
        lifecycle_tasks = [entry["task"] for entry in lifecycle_entries]
        if lifecycle_tasks:
            await asyncio.wait(
                lifecycle_tasks, timeout=_EXTERNAL_HOOK_TERM_TIMEOUT,
            )
        for entry in lifecycle_entries:
            process = entry.get("process")
            if process is None:
                continue
            task = entry["task"]
            if not task.done():
                # Escalate after the grace period above: a hook that ignores
                # SIGTERM must not outlive the controller either.
                self._signal_process_group(
                    process, _EXTERNAL_HOOK_KILL_SIGNAL,
                    entry.get("process_group_id"),
                )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(task),
                        timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    task.cancel()
            if process.returncode is None:
                with suppress(asyncio.TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(
                        process.wait(), timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                    )
        if lifecycle_tasks:
            await asyncio.gather(*lifecycle_tasks, return_exceptions=True)
        self.store.close()

    @staticmethod
    def _signal_process_group(
        process: Any, sig: signal.Signals, process_group_id: int | None = None,
    ) -> None:
        """Signal a hook's process group, falling back to the bare shell."""
        if os.name == "nt" and process_group_id is not None:
            if sig == signal.SIGTERM:
                ctrl_break_event = getattr(signal, "CTRL_BREAK_EVENT", None)
                if ctrl_break_event is not None:
                    try:
                        os.kill(process_group_id, ctrl_break_event)
                        return
                    except (ProcessLookupError, PermissionError, OSError, SystemError):
                        pass
            # CTRL_BREAK is the graceful tree signal. If it is unavailable or
            # this is escalation, taskkill /T prevents cmd/PowerShell children
            # from surviving their shell and racing the Stop hook.
            try:
                result = subprocess.run(
                    ["taskkill", "/PID", str(process_group_id), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode == 0:
                    return
            except (OSError, subprocess.TimeoutExpired):
                pass
        killpg = getattr(os, "killpg", None)
        getpgid = getattr(os, "getpgid", None)
        if process_group_id is not None and killpg is not None:
            try:
                killpg(process_group_id, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        elif killpg is not None and getpgid is not None:
            pid = getattr(process, "pid", None)
            if pid is not None:
                try:
                    killpg(getpgid(pid), sig)
                    return
                except (ProcessLookupError, PermissionError, OSError):
                    pass
        fallback = (
            process.terminate
            if sig == signal.SIGTERM or not hasattr(process, "kill")
            else process.kill
        )
        with suppress(ProcessLookupError, OSError):
            fallback()

    async def set_community_consent(
        self, enabled: bool, telemetry_cluster_id: str | None = None,
    ) -> dict[str, Any]:
        """Serialize consent changes with benchmark queue mutations."""
        async with self._community_upload_lock:
            result = await asyncio.to_thread(
                self.store.set_community_consent, enabled, telemetry_cluster_id
            )
            if not enabled:
                # Cancel active synthetic startup probes immediately instead of
                # waiting for the next polling tick.
                self._cancel_consent_work()
            return result

    async def revoke_community_membership(self) -> dict[str, Any]:
        """Disable sharing and forget a former controller's cluster identity."""
        async with self._community_upload_lock:
            result = await asyncio.to_thread(
                self.store.revoke_community_membership
            )
            self._cancel_consent_work()
            return result

    async def delete_benchmark(self, sample_id: str) -> bool:
        """Serialize deletion with queue mutations; the uploader re-reads the
        outbox before sending, so deleted samples cannot start later."""
        async with self._community_upload_lock:
            return await asyncio.to_thread(self.store.delete_benchmark, sample_id)

    async def delete_benchmark_model(self, model_id: str) -> int:
        """Delete a consolidated model history row and all its samples."""
        async with self._community_upload_lock:
            return await asyncio.to_thread(
                self.store.delete_benchmark_model, model_id
            )

    async def benchmark_history_models(self) -> list[dict[str, Any]]:
        """Read bounded, consolidated local history off the event loop."""
        return await asyncio.to_thread(self.store.benchmark_history_models)

    async def unpair_community_device(
        self, expected_sub: str,
    ) -> tuple[str, dict[str, Any]]:
        """Serialize account-matched unpairing with queue mutations."""
        async with self._community_upload_lock:
            with self.store.locked():
                existing = self.store.get_setting(
                    "device_pairing", {"status": "not_paired"},
                )
                if existing.get("status") != "paired":
                    return "already", existing
                if existing.get("sub") != expected_sub:
                    return "conflict", existing
                self.store.set_setting(
                    "device_pairing", {"status": "not_paired"},
                )
                return "unpaired", existing

    async def community_aggregates(self) -> dict[str, Any]:
        """Return configured community evidence or privacy-safe local evidence."""
        endpoint = COMMUNITY_API_URL.strip().rstrip("/")
        if not endpoint:
            items = await asyncio.to_thread(self.store.community_aggregates)
            items = await self.enrich_community_aggregates(items)
            return {
                "items": items,
                "availability": "local" if items else "not_configured",
                "evidence_policy": COMMUNITY_EVIDENCE_POLICY,
            }

        try:
            aggregate_url = _community_aggregate_url(endpoint)
            response = await _get_public_community_url(
                aggregate_url,
                transport=getattr(self.manager, "community_http_transport", None),
                resolver=getattr(
                    self.manager, "community_resolver", socket.getaddrinfo,
                ),
            )
            response.raise_for_status()
            items = _public_community_aggregates(response.json())
            items = await self.enrich_community_aggregates(items)
        except (httpx.HTTPError, TypeError, ValueError) as exc:
            raise RuntimeError("community aggregate service is unavailable") from exc
        return {
            "items": items,
            "availability": "available",
            "evidence_policy": COMMUNITY_EVIDENCE_POLICY,
        }

    async def enrich_community_aggregates(
        self, items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Attach authoritative Hub size metadata without trusting uploads."""
        repositories = list(dict.fromkeys(
            str(item.get("model_id") or "") for item in items
            if str(item.get("model_id") or "").count("/") == 1
        ))[:100]
        semaphore = asyncio.Semaphore(8)

        async def load(repository: str) -> tuple[str, dict[str, Any] | None]:
            async with semaphore:
                try:
                    return repository, await self.catalog.details(repository)
                except (httpx.HTTPError, TypeError, ValueError):
                    return repository, None

        tasks = [asyncio.create_task(load(value)) for value in repositories]
        metadata: dict[str, dict[str, Any] | None] = {}
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=8)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            metadata = dict(
                task.result() for task in done if not task.cancelled()
            )
        enriched: list[dict[str, Any]] = []
        for item in items:
            value = dict(item)
            detail = metadata.get(str(item.get("model_id") or ""))
            if detail:
                value["parameter_count"] = detail.get("parameter_count")
                value["weight_size_bytes"] = detail.get("weight_size_bytes")
                quantization = (
                    canonical_quantization(item.get("quantization")) or "UNKNOWN"
                )
                variant = next((
                    candidate for candidate in detail.get("quantizations") or []
                    if canonical_quantization(candidate.get("name")) == quantization
                ), None)
                if variant and variant.get("weight_size_bytes"):
                    value["weight_size_bytes"] = variant["weight_size_bytes"]
            enriched.append(value)
        return enriched

    async def record_benchmark_series_point(self, body: dict[str, Any]) -> dict[str, Any]:
        """Record aggregate benchmark counters; raw prompts and outputs are rejected upstream."""
        deployment_id = str(body.get("deployment_id") or "").strip()
        if not deployment_id:
            raise ValueError("deployment_id is required")
        deployment = await self._benchmark_deployment(deployment_id)
        settings = deployment.get("settings") or {}
        context_window = community_context_window(settings)
        if context_window is None:
            raise ValueError("deployment does not declare a context window")

        concurrency = _bounded_benchmark_integer(body.get("concurrency"), "concurrency")
        if concurrency not in {1, 2, 5, 10}:
            raise ValueError("concurrency must be one of 1, 2, 5, or 10")
        request_count = _bounded_benchmark_integer(body.get("request_count"), "request_count")
        if request_count < concurrency:
            raise ValueError("request_count must be at least the measured concurrency")
        if request_count % concurrency:
            raise ValueError("request_count must be divisible by the measured concurrency")
        prompt_tokens = _bounded_benchmark_integer(body.get("prompt_tokens"), "prompt_tokens", allow_zero=True)
        generation_tokens = _bounded_benchmark_integer(body.get("generation_tokens"), "generation_tokens", allow_zero=True)
        prompt_seconds = _positive_finite(body.get("prompt_seconds"), "prompt_seconds")
        wall_seconds = _positive_finite(body.get("wall_seconds"), "wall_seconds")
        if prompt_tokens == 0:
            raise ValueError("prompt throughput is unavailable without measured prompt tokens")

        tensor_parallel_size = 1
        raw_tp = settings.get("tensor_parallel_size")
        if raw_tp is not None:
            tensor_parallel_size = _bounded_benchmark_integer(raw_tp, "tensor_parallel_size")
        try:
            prompt_tokens_per_second = prompt_tokens / prompt_seconds
            generation_tokens_per_second = generation_tokens / wall_seconds
        except OverflowError as exc:
            raise ValueError("derived benchmark throughput is outside the supported range") from exc
        if not (
            math.isfinite(prompt_tokens_per_second)
            and math.isfinite(generation_tokens_per_second)
        ):
            raise ValueError("derived benchmark throughput is outside the supported range")
        raw_model_id = str(
            (deployment.get("model") or {}).get("repository")
            or deployment.get("alias") or deployment.get("id") or deployment_id
        ).strip()
        upload_model_id = _public_model_id(raw_model_id)
        if (
            upload_model_id != "local-model"
            and deployment.get("kind") == DeploymentKind.MANAGED.value
            and settings.get("model_source") != "public_repository"
        ):
            upload_model_id = "local-model"
        local_model_id = _local_benchmark_model_id(
            raw_model_id, deployment.get("id") or deployment_id,
            upload_model_id=upload_model_id,
        )
        deployment_model = deployment.get("model") or {}
        quantization = _weight_quantization({
            **settings,
            "quantization": (
                deployment_model.get("quantization")
                if deployment_model.get("quantization") is not None
                else settings.get("quantization")
            ),
            "artifact": (
                deployment_model.get("artifact")
                if deployment_model.get("artifact") is not None
                else settings.get("artifact")
            ),
        }, raw_model_id)
        point = {
            "id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "deployment_id": deployment.get("id"),
            "model_id": local_model_id,
            "context_window_size": context_window,
            "concurrency": concurrency,
            "tensor_parallel_size": tensor_parallel_size,
            "prompt_tokens_per_second": prompt_tokens_per_second,
            "generation_tokens_per_second": generation_tokens_per_second,
            "request_count": request_count,
        }
        runtime = RuntimeKind(str(deployment.get("runtime") or RuntimeKind.VLLM.value))
        configuration = self._safe_configuration({
            **settings,
            "context_length": context_window,
            "tensor_parallel_size": tensor_parallel_size,
        })
        # This marker is trusted run metadata, not a deployment setting. Keep
        # it out of the general configuration allowlist so ordinary proxy
        # samples cannot impersonate coordinated runs.
        configuration["benchmark_concurrency"] = concurrency
        hardware, hardware_verified = await self._managed_hardware_snapshot(deployment)
        eligible_for_community = bool(
            upload_model_id != "local-model"
            and prompt_tokens > 0
            and generation_tokens >= 16
            and runtime.value in self.registry.kinds
            and hardware_verified
        )
        sample = BenchmarkSample(
            id=str(uuid.uuid4()), created_at=point["created_at"],
            deployment_id=deployment.get("id"),
            model=ModelIdentity(
                # Preserve the resolved identity for local history. Upload
                # eligibility still uses the separately sanitized model ID.
                repository=local_model_id, quantization=quantization,
            ), runtime=runtime,
            runtime_version=_optional_string(settings.get("runtime_version")),
            hardware=hardware, configuration=configuration,
            input_tokens=prompt_tokens, output_tokens=generation_tokens,
            latency_ms=wall_seconds * 1000, ttft_ms=None,
            generation_tokens_per_second=point["generation_tokens_per_second"],
            prompt_tokens_per_second=point["prompt_tokens_per_second"],
            cold_start=False, eligible_for_community=eligible_for_community,
        )
        # Keep the consent decision and outbox insertion in the same critical
        # section as opt-in/withdrawal and outbound uploads. Otherwise a
        # consent transition can scan or clear the outbox between these two
        # operations and leave sharing state inconsistent.
        async with self._community_upload_lock:
            consent = bool(await asyncio.to_thread(
                self.store.get_setting, "community_consent", False,
            ))
            await asyncio.to_thread(
                self.store.add_coordinated_benchmark, point, sample,
                sample.eligible_for_community and consent,
            )
        return point

    async def _benchmark_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Resolve both SparkDeck records and Manager-only MCP deployments."""
        registered = self.store.deployments(include_private=True)
        deployment = next((item for item in registered if (
            item.get("id") == deployment_id
            or (item.get("settings") or {}).get("manager_deployment_id") == deployment_id
        )), None)
        manager_id = (
            (deployment.get("settings") or {}).get("manager_deployment_id")
            if deployment else deployment_id
        )
        if deployment is not None and not manager_id:
            return deployment

        lookup_manager_deployment = getattr(self.manager, "_deployment", None)
        manager_deployment = (
            lookup_manager_deployment(manager_id)
            if callable(lookup_manager_deployment) else None
        )
        if manager_deployment is None and deployment is not None:
            manager_deployment = next((item for item in getattr(self.manager, "deployments", []) if (
                isinstance(item, dict)
                and item.get("sparkdeck_record_id") == deployment.get("id")
            )), None)
        if manager_deployment is not None and not manager_deployment.get("launch_settings"):
            try:
                state = await self.manager.get_state()
                manager_deployment = next((item for item in state.get("deployments", []) if (
                    isinstance(item, dict)
                    and item.get("id") == manager_deployment.get("id")
                )), manager_deployment)
            except Exception:
                pass
        if manager_deployment is None:
            if deployment is not None:
                return deployment
            raise LookupError("deployment not found")

        launch_settings = manager_deployment.get("launch_settings") or {}
        launch_controls = self.manager._deployment_launch_controls(launch_settings)
        settings = dict((deployment or {}).get("settings") or {})
        settings["manager_deployment_id"] = manager_deployment.get("id")
        model_source = str(
            manager_deployment.get("model_source")
            or launch_settings.get("model_source")
            or settings.get("model_source")
            or "unknown"
        )
        settings["model_source"] = (
            model_source
            if model_source in {"local", "public_repository", "unknown"}
            else "unknown"
        )
        context_window = launch_controls.get("context_window") or launch_settings.get("sg_context_length")
        if context_window is not None:
            for key in ("max_model_len", "context_length", "context_size"):
                settings.pop(key, None)
            settings["context_length"] = context_window
        contract = self.manager.recipe_deployment_contract(launch_settings)
        if not contract.get("supported", True):
            raise ValueError(contract.get("error") or "deployment launch metadata is unsupported")
        tensor_parallel_size = contract.get("tensor_parallel_size")
        if tensor_parallel_size is not None:
            settings["tensor_parallel_size"] = tensor_parallel_size

        model_id = str(
            manager_deployment.get("model")
            or launch_settings.get("model")
            or ((deployment or {}).get("model") or {}).get("repository")
            or "local-model"
        ).strip()
        runtime = str(
            manager_deployment.get("engine")
            or launch_settings.get("engine")
            or (deployment or {}).get("runtime")
            or RuntimeKind.VLLM.value
        )
        return {
            **(deployment or {}),
            "id": (deployment or {}).get("id") or manager_deployment.get("id"),
            "kind": (deployment or {}).get("kind") or DeploymentKind.MANAGED.value,
            "runtime": runtime,
            "model": {**((deployment or {}).get("model") or {}), "repository": model_id},
            "settings": settings,
            "status": _deployment_status(manager_deployment.get("status")),
        }

    async def catalog_search(
        self, query: str, limit: int, runtime: str | None = None
    ) -> dict[str, Any]:
        bounded_limit = min(100, max(1, int(limit)))
        if runtime is not None:
            self.registry.get(runtime)
        deployments = await self.deployments()
        local: dict[str, list[dict[str, Any]]] = {}
        for deployment in deployments:
            repository = deployment["model"]["repository"]
            local.setdefault(repository, []).append(deployment)

        # Hugging Face enriches the catalog when online, while local models
        # remain searchable when the public catalog cannot be reached.
        try:
            remote_items = await self.catalog.search(query, bounded_limit)
        except (httpx.HTTPError, ValueError, TypeError):
            remote_items = []

        items_by_id = {
            item["id"]: copy.deepcopy(item)
            for item in remote_items if item.get("id")
        }
        folded_query = query.strip().casefold()
        matching_local_ids: list[str] = []
        for repository, matches in local.items():
            if folded_query and folded_query not in repository.casefold() and not any(
                folded_query in str(item.get("alias") or "").casefold()
                for item in matches
            ):
                continue
            matching_local_ids.append(repository)
            item = items_by_id.setdefault(
                repository,
                {
                    "id": repository,
                    "name": repository.split("/")[-1],
                    "author": repository.split("/", 1)[0] if "/" in repository else None,
                    "downloads": None,
                    "likes": None,
                    "tags": [],
                    "runtime_compatibility": [],
                    "community": None,
                },
            )
            item["local_deployment_ids"] = [match["id"] for match in matches]
            compatibility = {
                entry["runtime"]: entry
                for entry in item.get("runtime_compatibility") or []
            }
            for match in matches:
                compatibility[match["runtime"]] = {
                    "runtime": match["runtime"], "supported": True,
                }
            item["runtime_compatibility"] = list(compatibility.values())

        matching_local = set(matching_local_ids)
        items = [items_by_id[item_id] for item_id in matching_local_ids]
        items.extend(
            item for item_id, item in items_by_id.items()
            if item_id not in matching_local
        )
        if runtime:
            items = [
                item for item in items
                if any(
                    entry.get("runtime") == runtime and entry.get("supported")
                    for entry in item.get("runtime_compatibility") or []
                )
            ]
        items = items[:bounded_limit]
        return {"items": items, "total": len(items), "next_cursor": None}

    async def catalog_details(self, repository: str) -> dict[str, Any]:
        model = await self.catalog.details(repository)
        local = [
            item for item in await self.deployments()
            if (item.get("model") or {}).get("repository") == repository
        ]
        if local:
            model = copy.deepcopy(model)
            model["local_deployment_ids"] = [item["id"] for item in local]
        return {"model": model, "aggregates": []}

    async def deployments(
        self,
        *,
        observe_events: bool = False,
        wait_for_external_probes: bool = True,
    ) -> list[dict[str, Any]]:
        raw_manager_deployments = getattr(self.manager, "deployments", [])
        registered = await self._adopt_unlinked_manager_deployments(
            raw_manager_deployments, skip_if_creating=True,
        )
        by_container = {item.get("container_name"): item for item in registered}
        cluster_state: dict[str, Any] = {}
        cluster_state_failed = False
        if any(item.get("settings", {}).get("manager_deployment_id") for item in registered):
            try:
                # This runs on the hot path for every proxied inference
                # request (via _live_candidates_for_model_id). The routing
                # snapshot is safe to reuse briefly, so prefer the Manager's
                # short-lived cache with single-flight de-duplication instead
                # of paying for a full Docker inventory plus cluster fan-out
                # on each chat completion. Lighter test doubles that predate
                # cached_state keep working through the get_state fallback.
                cached_state = getattr(self.manager, "cached_state", None)
                cluster_state = (
                    await cached_state() if callable(cached_state)
                    else await self.manager.get_state()
                )
            except Exception:
                cluster_state = {}
                cluster_state_failed = True
        manager_deployments = (
            cluster_state.get("deployments")
            or raw_manager_deployments
        )
        cluster_by_id = {
            item.get("id"): item
            for item in manager_deployments
            if isinstance(item, dict) and item.get("id")
        }
        cluster_by_record = {
            item.get("sparkdeck_record_id"): item
            for item in manager_deployments
            if isinstance(item, dict) and item.get("sparkdeck_record_id")
        }
        cluster_by_container = {
            member.get("container_name"): item
            for item in manager_deployments
            if isinstance(item, dict)
            for member in (item.get("members") or [])
            if isinstance(member, dict) and member.get("container_name")
        }
        cluster_nodes: dict[str, dict[str, Any]] = {}
        if cluster_state.get("nodes"):
            # get_state already collected the authoritative node inventory.
            # Reusing it avoids a second round of local Docker and remote node
            # requests on every Models-page poll.
            cluster_nodes = {
                node["id"]: node for node in cluster_state["nodes"]
                if isinstance(node, dict) and node.get("id")
            }
        elif not cluster_state_failed and (
            any(
                item.get("settings", {}).get("manager_deployment_id") for item in registered
            ) or cluster_by_container
        ):
            try:
                cluster_nodes = {
                    node["id"]: node for node in await self.manager.cluster_nodes()
                }
            except Exception:
                cluster_nodes = {}
        if cluster_state:
            # get_state also includes the container inventory. Do not call
            # list_containers a second time; on Windows a Docker Desktop
            # request can otherwise block the polling endpoint.
            containers = cluster_state.get("containers") or []
            docker_unavailable = not bool(cluster_state.get("docker_ready"))
            # Absence is authoritative when the container snapshot itself
            # succeeded, even if the separate image inventory failed.
            container_inventory_ready = bool(cluster_state.get("containers_ready"))
        elif cluster_state_failed:
            # Do not amplify a failed single-flight state refresh into a
            # thundering herd of uncached Docker scans and node fan-outs.
            containers = []
            docker_unavailable = True
            container_inventory_ready = False
        else:
            docker_unavailable = False
            container_inventory_ready = False
            try:
                containers = await self.manager.list_containers()
            except Exception:
                containers = []
                docker_unavailable = True
            # A successful snapshot is authoritative for absence even when a
            # later inventory facet is unavailable.
            container_inventory_ready = not docker_unavailable
        seen: set[str] = set()
        local_cluster_members: dict[str, dict[str, Any]] = {}
        for stored in registered:
            manager_id = stored.get("settings", {}).get("manager_deployment_id")
            cluster = cluster_by_id.get(manager_id) or cluster_by_record.get(stored["id"])
            if not cluster:
                continue
            if not cluster.get("sparkdeck_record_id") and cluster.get("id") == manager_id:
                cluster["sparkdeck_record_id"] = stored["id"]
                durable_cluster = next(
                    (
                        item for item in raw_manager_deployments
                        if isinstance(item, dict) and item.get("id") == manager_id
                    ),
                    cluster,
                )
                durable_cluster["sparkdeck_record_id"] = stored["id"]
                launch_settings = durable_cluster.get("launch_settings")
                if isinstance(launch_settings, dict):
                    launch_settings["sparkdeck_record_id"] = stored["id"]
                save_deployments = getattr(self.manager, "_save_deployments", None)
                if save_deployments is not None:
                    save_deployments()
            if cluster.get("id") != manager_id:
                settings = self._local_configuration({
                    **(stored.get("settings") or {}),
                    "manager_deployment_id": cluster.get("id"),
                    "node_ids": list(cluster.get("node_ids") or []),
                })
                primary = (cluster.get("members") or [{}])[0]
                container_name = primary.get("container_name") or stored.get("container_name")
                port = cluster.get("api_port")
                self.store.update_managed_routing(
                    stored["id"], settings, container_name,
                    f"http://127.0.0.1:{int(port)}" if port else stored.get("_base_url"),
                )
                stored["settings"] = settings
                stored["container_name"] = container_name
                manager_id = cluster.get("id")
            # The routing snapshot may lag a lifecycle action, and these
            # branches persist their verdict into the store: read the
            # Manager's durable intent (Start/Stop update it synchronously)
            # instead of the cached observation, or a stale "stopped" would
            # clobber the store after an explicit start. Same durable
            # lookup the reconciliation branch below performs.
            manager_desired = _live_manager_cluster(
                raw_manager_deployments, cluster,
            ).get("desired_state")
            stored_desired = stored.get("desired_state")
            # A persisted stop is sticky until an explicit SparkDeck start.
            # This also migrates legacy SQLite rows when the Manager record is
            # already authoritative about a stopped deployment.
            if manager_desired == "stopped" and stored_desired != "stopped":
                self.store.update_desired_state(stored["id"], "stopped")
                stored["desired_state"] = "stopped"
            elif manager_desired == "running" and stored_desired != "stopped":
                if stored_desired != "running":
                    self.store.update_desired_state(stored["id"], "running")
                stored["desired_state"] = "running"
            elif _reconcile_stale_running_intent(
                _live_manager_cluster(raw_manager_deployments, cluster),
                stored_desired,
            ):
                # The record keeps the operator's stop, so the Manager intent is
                # the stale half of the disagreement. Correcting it releases the
                # held nodes now and stops the health monitor from re-running a
                # stop that can never complete.
                cluster["desired_state"] = "stopped"
                for member in cluster.get("members") or []:
                    if isinstance(member, dict):
                        member["desired_state"] = "stopped"
                save_deployments = getattr(self.manager, "_save_deployments", None)
                if callable(save_deployments):
                    save_deployments()
            stored["status"] = _deployment_status(cluster.get("status"))
            if cluster in (cluster_state.get("deployments") or []):
                occupied = _observed_occupied_node_ids(cluster)
                if occupied is not None:
                    stored["occupied_node_ids"] = occupied
            stored.update(_deployment_launch_progress(cluster))
            stored["last_used_at"] = cluster.get("last_used_at")
            launch_controls = cluster.get("launch_controls")
            if not isinstance(launch_controls, dict):
                controls_from_settings = getattr(
                    self.manager, "_deployment_launch_controls", None,
                )
                launch_controls = (
                    controls_from_settings(cluster.get("launch_settings") or {})
                    if callable(controls_from_settings) else {}
                )
            public_settings = dict(stored.get("settings") or {})
            if launch_controls.get("context_window") is not None:
                public_settings["context_length"] = launch_controls["context_window"]
            if launch_controls.get("max_concurrency") is not None:
                public_settings["max_concurrency"] = launch_controls["max_concurrency"]
            stored["settings"] = public_settings
            if cluster.get("error"):
                cluster_error = str(cluster["error"])
                if _stale_missing_container_error(cluster, cluster_error):
                    stored["last_error"] = None
                    # Manager skips status recalculation while a saved status is
                    # "error", so clearing only the message would leave this
                    # legacy record displayed as an error forever, now with no
                    # explanation. It is stopped and owns nothing, so report
                    # that instead of the stale failure.
                    if stored.get("status") == "error":
                        stored["status"] = "stopped"
                    # ``_deployment_launch_progress`` already copied the same
                    # Manager error into the launch phase above, and the card
                    # shows launch details for a stopped deployment, so the
                    # suppressed failure has to be cleared there too.
                    if stored.get("launch_phase") == "error":
                        stored["launch_phase"] = "stopped"
                        stored["launch_message"] = "Stopped"
                else:
                    stored["last_error"] = cluster_error
            stored.update(self._layout_contract(cluster.get("launch_settings")))
            if cluster.get("mode") == "grouped_sharded":
                stored["instances"] = _grouped_instance_summary(cluster)
            elif cluster.get("mode") == "replicated":
                stored["replicas"] = _replica_summary(cluster)
            served_models = cluster.get("served_models")
            if isinstance(served_models, list):
                stored["served_models"] = list(served_models)
            if cluster.get("served_model"):
                stored["served_model"] = cluster["served_model"]
            stored["port"] = cluster.get("api_port")
            stored["managed"] = True
            stored["managed_by"] = (
                cluster.get("managed_by")
                or stored.get("settings", {}).get("managed_by")
            )
            stored["automation_run_id"] = (
                cluster.get("automation_run_id")
                or stored.get("settings", {}).get("automation_run_id")
            )
            last_deployed_at = cluster.get("last_deployed_at")
            if (
                not last_deployed_at
                and _deployment_status(cluster.get("status")) == "running"
            ):
                # Pre-timestamp Manager records can prove a successful launch
                # by being live. Never apply this fallback to first-launch
                # errors, which retain created_at only for diagnostics.
                last_deployed_at = cluster.get("created_at")
            if isinstance(last_deployed_at, (int, float)) and last_deployed_at:
                stored["last_deployed_at"] = datetime.fromtimestamp(
                    last_deployed_at, timezone.utc
                ).isoformat()
            elif isinstance(last_deployed_at, str) and last_deployed_at:
                stored["last_deployed_at"] = last_deployed_at
            stored["node_ids"] = list(cluster.get("node_ids") or [])
            stored["selected_nodes"] = [
                self.manager.public_target_node(cluster_nodes[node_id])
                for node_id in stored["node_ids"] if node_id in cluster_nodes
            ]
            for member in cluster.get("members") or []:
                if not isinstance(member, dict) or member.get("node_id") != "local":
                    continue
                container_name = member.get("container_name")
                if container_name:
                    local_cluster_members[container_name] = stored
            seen.add(stored["id"])
        # Reconciliation can replace a local primary container name. Refresh
        # ownership before scanning Docker so the replacement is not appended
        # again as a synthetic legacy deployment.
        by_container = {item.get("container_name"): item for item in registered}
        source_container_names = {
            item.get("settings", {}).get("source_container_name")
            for item in registered
            if item.get("settings", {}).get("source_container_name")
        }
        by_container.update(local_cluster_members)
        for container in containers:
            runtime = self._container_runtime(container)
            if runtime not in self.registry.kinds:
                continue
            stored = by_container.get(container.get("name"))
            if stored:
                # A local rank is not the whole clustered deployment. Preserve
                # Manager's aggregate state while another rank is still
                # pulling, starting, or failing.
                if not stored.get("settings", {}).get("manager_deployment_id"):
                    stored["status"] = _managed_container_status(container)
                    last_deployed_at = _container_last_deployed_at(container)
                    if last_deployed_at is not None:
                        stored["last_deployed_at"] = last_deployed_at
                    served_models = container.get("served_models")
                    if isinstance(served_models, list):
                        stored["served_models"] = list(served_models)
                    if container.get("served_model"):
                        stored["served_model"] = container["served_model"]
                stored["port"] = container.get("port")
                stored["managed"] = True
                seen.add(stored["id"])
                continue
            if container.get("name") in source_container_names:
                # Promotion deliberately leaves the original unmanaged
                # container available as a fallback. Hide that source card,
                # but never let it contribute state or routing to the managed
                # replacement: only Manager's deployment and ranks own those.
                continue
            model = container.get("model") or container.get("served_model")
            if not model:
                continue
            discovered = self._discovered_deployment(container, runtime, model)
            owner = cluster_by_container.get(container.get("name"))
            if owner:
                # One rank of a multi-node cluster: the card reports the whole
                # deployment's state and layout contract, not just this node's
                # rank container.
                discovered["status"] = _deployment_status(owner.get("status"))
                if owner in (cluster_state.get("deployments") or []):
                    occupied = _observed_occupied_node_ids(owner)
                    if occupied is not None:
                        discovered["occupied_node_ids"] = occupied
                discovered.update(self._layout_contract(owner.get("launch_settings")))
                owner_node_ids = [
                    str(item) for item in owner.get("node_ids") or [] if str(item).strip()
                ]
                if owner_node_ids:
                    # Without the cluster node set the card would look like a
                    # standalone container: the running-node tooltip hides and
                    # an add-nodes picker cannot tell which nodes already run
                    # the model.
                    discovered["node_ids"] = owner_node_ids
                    discovered["selected_nodes"] = [
                        self.manager.public_target_node(cluster_nodes[node_id])
                        for node_id in owner_node_ids if node_id in cluster_nodes
                    ]
            registered.append(discovered)
        for deployment in registered:
            if (
                deployment.get("kind") == DeploymentKind.MANAGED.value
                and deployment.get("id") not in seen
                and not str(deployment.get("id") or "").startswith("container:")
            ):
                if deployment.get("id") in self._deployment_launches:
                    deployment.update({
                        "status": "starting",
                        "launch_phase": "queued",
                        "launch_message": "Preparing deployment launch",
                        "node_ids": list(self._deployment_launch_node_ids.get(
                            deployment["id"],
                            (deployment.get("settings") or {}).get("node_ids") or [],
                        )),
                    })
                    continue
                settings = deployment.get("settings") or {}
                never_launched = (
                    not deployment.get("container_name")
                    and not settings.get("manager_deployment_id")
                    and deployment.get("desired_state") == "stopped"
                )
                if never_launched:
                    # A saved deployment is a launch bookmark; it owns no
                    # containers until its first explicit start.
                    deployment["status"] = "saved"
                    deployment["node_ids"] = list(settings.get("node_ids") or [])
                    deployment.update(self._saved_layout_contract(
                        settings, str(deployment.get("runtime") or ""),
                    ))
                    continue
                deployment["status"] = "missing"
                deployment["last_error"] = (
                    "Docker is unavailable" if docker_unavailable
                    else "Managed container is missing"
                )
        await asyncio.gather(
            *(
                self._probe_external_endpoint(
                    item,
                    use_cache=True,
                    wait_if_missing=wait_for_external_probes,
                )
                for item in registered
            )
        )
        for deployment in registered:
            deployment.pop("_base_url", None)
            deployment.pop("_credential_ref", None)
        if observe_events:
            runtime_deployments = {
                str(item["id"]): (
                    cluster_by_id.get((item.get("settings") or {}).get("manager_deployment_id"))
                    or cluster_by_record.get(item["id"])
                    or cluster_by_container.get(item.get("container_name"))
                    or {}
                ) for item in registered
            }
            self._observe_deployment_events(
                registered, inventory_complete=container_inventory_ready,
                runtime_deployments=runtime_deployments,
            )
        return registered

    def _observe_deployment_events(
        self, deployments: list[dict[str, Any]], *, inventory_complete: bool = False,
        runtime_deployments: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Log actual lifecycle changes once, including independent engine groups.

        Missing inventory is not proof of a shutdown. Keep the last known state
        through discovery outages so recovery does not manufacture another launch.
        """
        states = self._deployment_log_states
        errors = self._deployment_log_errors
        event_logger = logging.getLogger("sparkdeck.lifecycle")
        if inventory_complete:
            present_ids = {str(item.get("id") or "") for item in deployments}
            for key in (states.keys() | errors.keys()):
                if key[0] in present_ids:
                    continue
                previous = states.pop(key, None)
                errors.pop(key, None)
                if previous and previous[0] in {"running", "starting", "stopping", "degraded"}:
                    name = key[0]
                    if key[1] is not None:
                        name += f" (engine group {key[1]})"
                    event_logger.info(
                        "Deployment %s stopped (removed from inventory)", name,
                        extra={"deployment_event": "stopped"},
                    )
        for deployment in deployments:
            deployment_id = str(deployment.get("id") or "")
            if not deployment_id:
                continue
            label = str(deployment.get("alias") or deployment.get("name") or deployment_id)
            groups = deployment.get("instances") or [deployment]
            if deployment.get("instances"):
                # Recovery/action failures belong to the deployment, including
                # degraded layouts whose healthy groups keep serving.
                parent_error = str(deployment.get("last_error") or deployment.get("error") or "")
                parent_key = (deployment_id, None)
                if deployment.get("status") == "running":
                    parent_error = ""
                if parent_error and errors.get(parent_key) != parent_error:
                    event_logger.error("Deployment %s error: %s", label, parent_error)
                if parent_error:
                    errors[parent_key] = parent_error
                else:
                    errors.pop(parent_key, None)
            for group in groups:
                instance = group.get("instance_id")
                key = (deployment_id, instance)
                name = f"{label} (engine group {instance})" if instance is not None else label
                status = str(group.get("status") or "unknown")
                error = str(group.get("last_error") or group.get("error") or "")
                if not error and status == "error":
                    error = str(deployment.get("last_error") or deployment.get("error") or "")
                external_endpoint = (
                    deployment.get("kind") == DeploymentKind.EXTERNAL.value
                    and not deployment_id.startswith("container:")
                )
                if external_endpoint or status in {"unknown", "missing", "unreachable"}:
                    # Endpoint health and failed inventory cannot prove that a
                    # process launched or exited. Report their errors without
                    # replacing the last known process state.
                    if external_endpoint and status != "error":
                        error = ""
                    if error and errors.get(key) != error:
                        event_logger.error("Deployment %s error: %s", name, error)
                    if error:
                        errors[key] = error
                    else:
                        errors.pop(key, None)
                    continue
                # Error details on degraded/recovering states are actionable;
                # only healthy rows can carry irrelevant persisted errors.
                if status == "running":
                    error = ""
                previous = states.get(key)
                runtime = (runtime_deployments or {}).get(deployment_id) or {}
                process_lost = _deployment_process_lost(runtime, instance)
                if status != "running" and process_lost and previous and previous[0] == "running":
                    message = f"Deployment {name} crashed"
                    if error:
                        message += f": {error}"
                    event_logger.error(message, extra={"deployment_event": "crashed"})
                    states[key] = ("crashed", error)
                    if error:
                        errors[key] = error
                    continue
                if error and status != "error" and errors.get(key) != error:
                    event_logger.error("Deployment %s error: %s", name, error)
                if error:
                    errors[key] = error
                else:
                    errors.pop(key, None)
                # Readiness probes and partial group availability can wobble
                # without the process exiting. Only a terminal state ends a
                # launch; recovery from these probes is not another launch.
                # A deliberate recreation (recreate_pending) ends the prior
                # generation: let the transition record so the replacement that
                # returns to running announces a new launch.
                if previous and previous[0] == "running" and status in {
                    "starting", "degraded", "stopping",
                } and not _deployment_recreating(runtime, instance):
                    continue
                current = (status, error)
                if previous == current:
                    continue
                states[key] = current
                event = None
                level = logging.INFO
                if status == "running" and (previous is None or previous[0] != "running"):
                    event = "launched"
                elif status == "error":
                    event = "crashed" if previous and previous[0] == "running" else "error"
                    level = logging.ERROR
                elif status == "stopped" and previous and previous[0] in {
                    "running", "starting", "stopping", "degraded",
                }:
                    desired = group.get("desired_state", deployment.get("desired_state"))
                    event = "crashed" if desired == "running" else "stopped"
                    if event == "crashed":
                        level = logging.ERROR
                if event:
                    message = f"Deployment {name} {event}"
                    if error:
                        message += f": {error}"
                    event_logger.log(level, message, extra={"deployment_event": event})

    async def register_manager_deployment(
        self, cluster: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist one legacy Manager launch in the v1 deployment catalog."""
        # Match native v1 creation's mutation boundary. The fixed lock order is
        # create then reconciliation; read-side reconciliation never acquires
        # the create lock, so this cannot deadlock with catalog polling.
        async with self._deployment_create_lock:
            registered = await self._adopt_unlinked_manager_deployments([cluster])
        record_id = str(cluster.get("sparkdeck_record_id") or "")
        adopted = next(
            (item for item in registered if str(item.get("id") or "") == record_id),
            None,
        )
        if adopted is None:
            raise RuntimeError("manager deployment could not be registered")
        return adopted

    async def _adopt_unlinked_manager_deployments(
        self, manager_deployments: Any, *, skip_if_creating: bool = False,
    ) -> list[dict[str, Any]]:
        """Give legacy cluster launches durable cards in the v1 catalog.

        The legacy ``/api/containers`` path returns Manager deployment IDs and
        remains in use by MCP clients. Remote-only launches have no local
        container for normal Docker discovery, so without this reconciliation
        they can be healthy in Manager while remaining invisible in Models.
        """
        if not isinstance(manager_deployments, list):
            return self.store.deployments(include_private=True)
        # Native v1 creation intentionally holds the create lock across remote
        # launch work. Reads must keep returning the already durable catalog
        # instead of queueing behind a potentially minutes-long launch.
        if skip_if_creating and self._deployment_create_lock.locked():
            return self.store.deployments(include_private=True)
        async with self._deployment_reconciliation_lock:
            registered = self.store.deployments(include_private=True)
            # Older reconciliation could adopt a replacement while its saved
            # bookmark was still being linked, creating a second UUID5 card.
            # Only collapse that identifiable synthetic row when exactly one
            # user-created managed record owns the very same Manager launch.
            groups: dict[str, list[dict[str, Any]]] = {}
            for item in registered:
                manager_id = str(
                    (item.get("settings") or {}).get("manager_deployment_id") or ""
                )
                if manager_id and item.get("kind") == DeploymentKind.MANAGED.value:
                    groups.setdefault(manager_id, []).append(item)
            for manager_id, records in groups.items():
                synthetic_id = str(uuid.uuid5(
                    uuid.NAMESPACE_URL, f"sparkdeck:manager-deployment:{manager_id}",
                ))
                original = [item for item in records if item["id"] != synthetic_id]
                synthetic = next(
                    (item for item in records if item["id"] == synthetic_id), None,
                )
                if len(original) == 1 and synthetic is not None:
                    self.store.delete_deployment(synthetic_id)
                    registered.remove(synthetic)
            by_manager_id = {
                str((item.get("settings") or {}).get("manager_deployment_id")): item
                for item in registered
                if (item.get("settings") or {}).get("manager_deployment_id")
            }
            by_record_id = {
                str(item.get("id")): item for item in registered if item.get("id")
            }
            changed = False
            for cluster in manager_deployments:
                if not isinstance(cluster, dict) or not cluster.get("id"):
                    continue
                manager_id = str(cluster["id"])
                launch_settings = (
                    dict(cluster.get("launch_settings"))
                    if isinstance(cluster.get("launch_settings"), dict) else {}
                )
                linked = by_manager_id.get(manager_id)
                record_id = str(cluster.get("sparkdeck_record_id") or "")
                if linked is None and record_id:
                    candidate = by_record_id.get(record_id)
                    candidate_manager_id = str(
                        ((candidate or {}).get("settings") or {}).get(
                            "manager_deployment_id"
                        ) or ""
                    )
                    if candidate_manager_id in {"", manager_id}:
                        linked = candidate
                    elif candidate is not None:
                        if record_id in self._deployment_launches:
                            # Restart/relocation publishes the new Manager
                            # launch before updating the bookmark's forward
                            # link. Leave its reverse link intact until the
                            # owning operation finishes; polling must not
                            # manufacture a second card during that window.
                            continue
                        # Never let a caller-supplied reverse link steal a v1
                        # card from another Manager deployment. Allocate a new
                        # deterministic record for this cluster instead.
                        record_id = ""
                if linked is not None:
                    if cluster.get("sparkdeck_record_id") != linked["id"]:
                        cluster["sparkdeck_record_id"] = linked["id"]
                        durable_launch_settings = cluster.get("launch_settings")
                        if isinstance(durable_launch_settings, dict):
                            durable_launch_settings["sparkdeck_record_id"] = linked["id"]
                            launch_settings["sparkdeck_record_id"] = linked["id"]
                        changed = True
                    safe_args = list(launch_settings.get("extra_args") or [])
                    sanitize_args = getattr(
                        self.manager, "_without_sensitive_cli_credentials", None,
                    )
                    if callable(sanitize_args):
                        safe_args = sanitize_args(safe_args)
                    existing_settings = dict(linked.get("settings") or {})
                    existing_source = str(
                        existing_settings.get("model_source") or "unknown"
                    )
                    incoming_source = str(
                        cluster.get("model_source")
                        or launch_settings.get("model_source")
                        or "unknown"
                    )
                    if (
                        incoming_source not in {
                            "local", "public_repository", "unknown",
                        }
                        or (
                            incoming_source == "unknown"
                            and existing_source in {"local", "public_repository"}
                        )
                    ):
                        incoming_source = existing_source
                    node_ids = [
                        str(item) for item in (
                            cluster.get("node_ids")
                            or existing_settings.get("node_ids")
                            or []
                        ) if str(item).strip()
                    ]
                    settings = self._local_configuration({
                        **existing_settings,
                        **launch_settings,
                        "extra_args": safe_args,
                        "deployment_mode": (
                            cluster.get("mode")
                            or launch_settings.get("deployment_mode")
                            or existing_settings.get("deployment_mode")
                            or ("replicated" if len(node_ids) > 1 else "single")
                        ),
                        "node_ids": node_ids,
                        "manager_deployment_id": manager_id,
                        "model_source": incoming_source,
                        "managed_by": (
                            cluster.get("managed_by")
                            or existing_settings.get("managed_by")
                        ),
                        "automation_run_id": (
                            cluster.get("automation_run_id")
                            or existing_settings.get("automation_run_id")
                        ),
                    })
                    members = cluster.get("members") or []
                    primary = (
                        members[0]
                        if members and isinstance(members[0], dict) else {}
                    )
                    container_name = (
                        primary.get("container_name") or linked.get("container_name")
                    )
                    try:
                        port = int(cluster.get("api_port"))
                    except (TypeError, ValueError):
                        port = None
                    self.store.update_managed_routing(
                        linked["id"], settings, container_name,
                        f"http://127.0.0.1:{port}" if port else linked.get("_base_url"),
                    )
                    try:
                        runtime = RuntimeKind(str(
                            cluster.get("engine") or linked.get("runtime") or "vllm"
                        ))
                    except ValueError:
                        runtime = None
                    model = dict(linked.get("model") or {})
                    model["repository"] = str(
                        cluster.get("model") or model.get("repository") or ""
                    )
                    model["revision"] = (
                        self._persisted_revision(launch_settings)
                        or model.get("revision")
                    )
                    model["artifact"] = _optional_string(
                        (
                            launch_settings.get("llama_artifact")
                            if runtime is RuntimeKind.LLAMA_CPP
                            else launch_settings.get("artifact")
                        )
                        or model.get("artifact")
                    )
                    model["quantization"] = (
                        canonical_quantization(launch_settings.get("quantization"))
                        or model.get("quantization")
                    )
                    self.store.update_deployment_model(linked["id"], model)
                    refreshed = self.store.deployment(
                        linked["id"], include_private=True,
                    )
                    if refreshed is not None:
                        registered[registered.index(linked)] = refreshed
                        by_manager_id[manager_id] = refreshed
                        by_record_id[str(refreshed["id"])] = refreshed
                    continue
                model = str(cluster.get("model") or "").strip()
                try:
                    runtime = RuntimeKind(str(cluster.get("engine") or "vllm"))
                except ValueError:
                    continue
                if not model:
                    continue
                safe_args = list(launch_settings.get("extra_args") or [])
                sanitize_args = getattr(
                    self.manager, "_without_sensitive_cli_credentials", None,
                )
                if callable(sanitize_args):
                    safe_args = sanitize_args(safe_args)
                node_ids = [
                    str(item) for item in cluster.get("node_ids") or []
                    if str(item).strip()
                ]
                settings = self._local_configuration({
                    **launch_settings,
                    "extra_args": safe_args,
                    "deployment_mode": (
                        cluster.get("mode")
                        or launch_settings.get("deployment_mode")
                        or ("replicated" if len(node_ids) > 1 else "single")
                    ),
                    "node_ids": node_ids,
                    "manager_deployment_id": manager_id,
                    "model_source": (
                        cluster.get("model_source")
                        or launch_settings.get("model_source")
                        or "unknown"
                    ),
                    "managed_by": cluster.get("managed_by"),
                    "automation_run_id": cluster.get("automation_run_id"),
                })
                alias_base = str(
                    cluster.get("name")
                    or launch_settings.get("deployment_name")
                    or model
                ).strip() or model
                record_id = record_id or str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"sparkdeck:manager-deployment:{manager_id}",
                ))
                alias = alias_base
                suffix = 1
                while self.store.deployment(alias) is not None:
                    marker = manager_id[:8]
                    if suffix > 1:
                        marker = f"{marker}-{suffix}"
                    alias = f"{alias_base} ({marker})"
                    suffix += 1
                members = cluster.get("members") or []
                primary = members[0] if members and isinstance(members[0], dict) else {}
                deployment = Deployment(
                    id=record_id,
                    alias=alias,
                    runtime=runtime,
                    kind=DeploymentKind.MANAGED,
                    model=ModelIdentity(
                        repository=model,
                        revision=self._persisted_revision(launch_settings),
                        artifact=_optional_string(
                            launch_settings.get("llama_artifact")
                            if runtime is RuntimeKind.LLAMA_CPP
                            else launch_settings.get("artifact")
                        ),
                        quantization=canonical_quantization(
                            launch_settings.get("quantization")
                        ),
                    ),
                    container_name=primary.get("container_name"),
                    settings=settings,
                    desired_state=(
                        str(cluster.get("desired_state"))
                        if cluster.get("desired_state") in {"running", "stopped"}
                        else "running"
                    ),
                )
                try:
                    port = int(cluster.get("api_port"))
                except (TypeError, ValueError):
                    port = None
                self.store.add_deployment(
                    deployment,
                    f"http://127.0.0.1:{port}" if port else None,
                    None,
                )
                cluster["sparkdeck_record_id"] = record_id
                if isinstance(cluster.get("launch_settings"), dict):
                    cluster["launch_settings"]["sparkdeck_record_id"] = record_id
                adopted = self.store.deployment(record_id, include_private=True)
                if adopted is not None:
                    registered.append(adopted)
                    by_manager_id[manager_id] = adopted
                    by_record_id[record_id] = adopted
                changed = True
            if changed:
                save_deployments = getattr(self.manager, "_save_deployments", None)
                if callable(save_deployments):
                    try:
                        save_deployments()
                    except Exception:
                        # The SQLite forward link is already durable and is
                        # sufficient to prevent duplicate adoption next time.
                        pass
            return registered

    def remove_manager_deployment_registration(
        self, manager_id: str,
    ) -> str | None:
        """Delete the v1 card linked to a removed legacy Manager deployment."""
        manager_id = str(manager_id or "")
        linked = next(
            (
                item for item in self.store.deployments(include_private=True)
                if str((item.get("settings") or {}).get("manager_deployment_id") or "")
                == manager_id
            ),
            None,
        )
        if linked is None:
            return None
        record_id = str(linked["id"])
        self.store.delete_deployment(record_id)
        return record_id

    def _invalidate_external_probe_cache(
        self, deployment_id: str | None = None,
    ) -> None:
        """Drop cached external endpoint health verdicts and cancel refreshes."""
        cache = getattr(self, "_external_probe_cache", None)
        tasks = getattr(self, "_external_probe_tasks", None)
        if deployment_id is None:
            if isinstance(cache, dict):
                cache.clear()
            if isinstance(tasks, dict):
                for task in list(tasks.values()):
                    task.cancel()
                tasks.clear()
            return
        if isinstance(cache, dict):
            for key in [k for k in cache if k[0] == deployment_id]:
                cache.pop(key, None)
        if isinstance(tasks, dict):
            for key in [k for k in tasks if k[0] == deployment_id]:
                task = tasks.pop(key, None)
                if task is not None:
                    task.cancel()

    @staticmethod
    def _apply_external_probe_verdict(
        deployment: dict[str, Any], *, discovered: bool, healthy: bool,
    ) -> None:
        if healthy:
            deployment["status"] = "running"
            return
        if discovered:
            # Docker owns lifecycle truth for synthetic container cards.
            # The endpoint may still be loading or require credentials
            # that SparkDeck does not have; neither makes it startable.
            return
        deployment["status"] = "error"
        deployment["last_error"] = "Endpoint health check failed"

    async def _run_external_probe(
        self,
        key: tuple[str, str, str, str | None, Any],
        deployment_id: str,
        runtime: str,
        base_url: str,
        credential_ref: str | None,
    ) -> bool:
        current = asyncio.current_task()
        owned = False
        try:
            adapter = self.registry.get(runtime)
            await asyncio.wait_for(
                adapter.health(
                    self.manager.http,
                    base_url,
                    self._get_credential(deployment_id, credential_ref),
                ),
                timeout=EXTERNAL_PROBE_TIMEOUT_SECONDS,
            )
            healthy = True
        except asyncio.CancelledError:
            raise
        except Exception:
            healthy = False
        finally:
            tasks = getattr(self, "_external_probe_tasks", None)
            if isinstance(tasks, dict) and tasks.get(key) is current:
                tasks.pop(key, None)
                owned = True
        if owned:
            cache = getattr(self, "_external_probe_cache", None)
            if isinstance(cache, dict):
                if key not in cache and len(cache) >= _EXTERNAL_PROBE_CACHE_MAX:
                    cache.pop(next(iter(cache)))
                cache[key] = (time.monotonic(), healthy)
        return healthy

    def _ensure_external_probe_task(
        self,
        key: tuple[str, str, str, str | None, Any],
        deployment_id: str,
        runtime: str,
        base_url: str,
        credential_ref: str | None,
    ) -> asyncio.Task:
        if not isinstance(getattr(self, "_external_probe_tasks", None), dict):
            self._external_probe_tasks = {}
        task = self._external_probe_tasks.get(key)
        if task is None or task.done():
            task = asyncio.create_task(
                self._run_external_probe(
                    key, deployment_id, runtime, base_url, credential_ref,
                )
            )
            self._external_probe_tasks[key] = task
        return task

    async def _probe_external_endpoint(
        self,
        deployment: dict[str, Any],
        *,
        use_cache: bool = False,
        wait_if_missing: bool = True,
    ) -> None:
        if deployment.get("kind") != DeploymentKind.EXTERNAL.value:
            return
        deployment_id = str(deployment.get("id") or "")
        discovered = deployment_id.startswith("container:")
        if discovered and deployment.get("status") not in {"running", "starting"}:
            self._invalidate_external_probe_cache(deployment_id)
            return
        base_url = deployment.get("_base_url")
        if not base_url and discovered:
            # Discovered cards have no stored endpoint: only probe when the
            # container exposes a mappable port, and keep the Docker status
            # otherwise (host-network containers have none).
            port = deployment.get("port")
            if not port:
                return
            base_url = f"http://127.0.0.1:{int(port)}"
        if not base_url:
            return
        runtime = deployment["runtime"]
        credential_ref = deployment.get("_credential_ref")
        if not use_cache:
            try:
                adapter = self.registry.get(runtime)
                await asyncio.wait_for(
                    adapter.health(
                        self.manager.http,
                        base_url,
                        self._get_credential(deployment_id, credential_ref),
                    ),
                    timeout=EXTERNAL_PROBE_TIMEOUT_SECONDS,
                )
                healthy = True
            except Exception:
                healthy = False
            self._apply_external_probe_verdict(
                deployment, discovered=discovered, healthy=healthy,
            )
            return

        if not isinstance(getattr(self, "_external_probe_cache", None), dict):
            self._external_probe_cache = {}
        launch_generation = deployment.get("last_deployed_at") if discovered else None
        key = (
            deployment_id,
            str(base_url),
            str(runtime),
            credential_ref,
            launch_generation,
        )
        cached = self._external_probe_cache.get(key)
        if cached is not None:
            age = time.monotonic() - cached[0]
            if age < EXTERNAL_PROBE_TTL_SECONDS:
                self._apply_external_probe_verdict(
                    deployment, discovered=discovered, healthy=cached[1],
                )
                return
            if age < EXTERNAL_PROBE_STALE_SECONDS:
                self._ensure_external_probe_task(
                    key, deployment_id, runtime, base_url, credential_ref,
                )
                self._apply_external_probe_verdict(
                    deployment, discovered=discovered, healthy=cached[1],
                )
                return
        task = self._ensure_external_probe_task(
            key, deployment_id, runtime, base_url, credential_ref,
        )
        if not wait_if_missing:
            if cached is not None:
                self._apply_external_probe_verdict(
                    deployment, discovered=discovered, healthy=cached[1],
                )
            return
        try:
            healthy = await asyncio.shield(task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
            # The shared probe task was cancelled by cache invalidation (e.g.
            # deployment deletion or restart) rather than this caller being
            # cancelled. Leave the deployment untouched and let callers such as
            # ``_deployment_log_loop`` continue cleanly.
            return
        self._apply_external_probe_verdict(
            deployment, discovered=discovered, healthy=healthy,
        )

    async def deployment_detail(self, deployment_id: str) -> dict[str, Any]:
        """Return one deployment with only its safe, editable launch inputs."""
        public = next(
            (
                item for item in await self.deployments()
                if item.get("id") == deployment_id
            ),
            None,
        )
        if public is None:
            raise LookupError("deployment not found")

        stored = self.store.deployment(deployment_id, include_private=True)
        manager_deployment = None
        manager_id = None
        if stored is not None:
            manager_id = (stored.get("settings") or {}).get(
                "manager_deployment_id"
            )
            lookup = getattr(self.manager, "_deployment", None)
            if manager_id and callable(lookup):
                manager_deployment = lookup(manager_id)
            if manager_deployment is None:
                manager_deployment = next(
                    (
                        item
                        for item in getattr(self.manager, "deployments", [])
                        if isinstance(item, dict)
                        and (
                            (manager_id and item.get("id") == manager_id)
                            or item.get("sparkdeck_record_id") == deployment_id
                        )
                    ),
                    None,
                )

        launch_settings = (
            manager_deployment.get("launch_settings")
            if isinstance(manager_deployment, dict)
            and isinstance(manager_deployment.get("launch_settings"), dict)
            else None
        )
        # A saved deployment is a launch bookmark: it owns a record with the
        # model, settings, and node preferences but no launched runtime yet.
        # Local-GGUF bookmarks record their provenance up front, so ownership
        # (not model_source) decides bookmark state.
        saved_only = bool(
            stored is not None
            and stored.get("kind") == DeploymentKind.MANAGED.value
            and not manager_id
            and manager_deployment is None
            and not stored.get("container_name")
        )
        # Discovered containers have no saved launch settings, but Manager can
        # transactionally rebuild commands it knows how to parse.
        discovered_settings: dict[str, Any] | None = None
        discovered_image = None
        container: dict[str, Any] | None = None
        if launch_settings is None and str(deployment_id).startswith("container:"):
            try:
                container = await self._resolve_discovered_container(deployment_id)
            except LookupError:
                container = None
            if container:
                discovered_settings = container.get("load_settings") or {}
                discovered_image = container.get("image")

        if discovered_settings is not None:
            engine = str(public.get("runtime") or "vllm")
            extra_args = self.manager._without_sensitive_cli_credentials(
                [str(value) for value in discovered_settings.get("extra_args") or []]
            )
            launch_controls = _discovered_launch_controls(
                self.manager, engine, discovered_settings, extra_args,
            )
        else:
            saved_settings = (stored or {}).get("settings") or {}
            saved_extra_args = (
                [str(item) for item in saved_settings.get("extra_args") or []]
                if saved_only else []
            )
            extra_args = self.manager._without_sensitive_cli_credentials(
                (launch_settings or {}).get("extra_args") or saved_extra_args
            )
            launch_controls = (
                self.manager._deployment_launch_controls({
                    **launch_settings,
                    "extra_args": extra_args,
                })
                if launch_settings is not None
                else self._saved_bookmark_launch_controls(
                    str(public.get("runtime") or "vllm"), extra_args, saved_settings,
                ) if saved_only else {}
            )

        raw_status = str(
            (manager_deployment or {}).get("status") or public.get("status") or ""
        ).lower()
        repairable_error = bool(
            raw_status == "error"
            and (
                (manager_deployment or {}).get("launch_settings_error")
                or "persisted launch_settings.extra_args" in str(
                    (manager_deployment or {}).get("error") or ""
                )
            )
        )
        saved_only = bool(saved_only)
        # Runtimes whose saved launch settings an operator may repair or tune
        # once the deployment is stopped. Laya belongs here because its device,
        # concurrency, image, and extra flags are all persisted launch inputs.
        _EDITABLE_RUNTIMES = {
            "vllm", "sglang", "llama.cpp", "laya", "tensorfold", "ninfer",
            "strata",
        }
        discovered_editable = bool(
            discovered_settings is not None
            and discovered_settings.get("editable")
            and not self._owning_cluster_deployment(
                str((container or {}).get("name") or "")
            )
        )
        editable = bool(
            stored is not None
            and manager_id
            and manager_deployment is not None
            and launch_settings is not None
            and str(public.get("runtime") or "") in _EDITABLE_RUNTIMES
            and (raw_status == "stopped" or repairable_error)
        ) or saved_only or discovered_editable
        if editable:
            edit_reason = None
        elif str(deployment_id).startswith("container:"):
            edit_reason = (
                "This discovered deployment's launch command cannot be edited "
                "safely. Save it as a recipe to create editable launch settings."
            )
        elif stored is None:
            edit_reason = "Saved launch settings are unavailable for this deployment."
        elif public.get("kind") != DeploymentKind.MANAGED.value:
            edit_reason = "External deployments do not have SparkDeck-managed launch settings."
        elif not manager_id or manager_deployment is None or launch_settings is None:
            edit_reason = "Saved launch settings are unavailable for this deployment."
        elif str(public.get("runtime") or "") not in _EDITABLE_RUNTIMES:
            edit_reason = "This runtime does not support editing saved launch settings."
        else:
            edit_reason = "Stop the deployment before changing its launch settings."

        # Hook-backed containers use the same launch-settings editor as every
        # other discovered runtime. Saving takes over the stopped container
        # and removes its external lifecycle labels so a later hook cannot
        # regenerate it with stale, hard-coded settings.
        edit_mode = None
        settings_env: dict[str, Any] | None = None
        if (
            not discovered_editable
            and container
            and str(container.get("settings_env_file") or "").strip()
            and (
                str(container.get("start_command") or "").strip()
                or str(container.get("stop_command") or "").strip()
            )
        ):
            # Keep the legacy env-file fallback only for commands that cannot
            # be parsed into SparkDeck's normal launch-settings contract.
            edit_mode = "env-file"
            editable = True
            edit_reason = None
            settings_env = self._settings_env_payload(
                str(container["settings_env_file"]).strip(),
            )

        desired_state = (
            (manager_deployment or {}).get("desired_state")
            or (stored or {}).get("desired_state")
        )
        if desired_state not in {"running", "stopped"}:
            desired_state = (
                "running"
                if str(public.get("status") or "").lower() in {"running", "starting"}
                else "stopped"
            )

        # The ordinary deployment list carries controller-local routing keys
        # in ``settings`` so lifecycle actions can reconcile records. A detail
        # response is an editor contract, not a routing contract: expose only
        # safe runtime configuration and keep argv in the sanitized top-level
        # field below.
        public_settings = self._safe_configuration(public.get("settings") or {})
        public_settings.pop("extra_args", None)
        gpu_memory_utilization = (launch_settings or {}).get("gpu_memory_utilization")
        sg_tp_size = (launch_settings or {}).get("sg_tp_size")
        sg_mem_fraction = (launch_settings or {}).get("sg_mem_fraction")
        gpu_memory_gb = (launch_settings or {}).get("gpu_memory_gb")
        if saved_only:
            # Before the first launch the bookmark's own scalars are the only
            # source, so an unchanged editor save cannot erase them with null.
            sg_tp_size = saved_settings.get("tensor_parallel_size", sg_tp_size)
            sg_mem_fraction = saved_settings.get(
                "mem_fraction_static", sg_mem_fraction,
            )
            gpu_memory_gb = saved_settings.get("gpu_memory_gb", gpu_memory_gb)
        image = (launch_settings or {}).get("image")
        environment = (launch_settings or {}).get("environment")
        if saved_only:
            image = saved_settings.get("image", image)
            environment = saved_settings.get("environment", environment)
        if discovered_settings is not None:
            engine = str(public.get("runtime") or "vllm")
            if engine == "sglang":
                # The SGLang parser reports --mem-fraction-static through the
                # gpu_memory_utilization key; surface it under the sg fields.
                sg_mem_fraction = discovered_settings.get("gpu_memory_utilization")
                sg_tp_size = discovered_settings.get("tensor_parallel_size")
            else:
                gpu_memory_utilization = discovered_settings.get("gpu_memory_utilization")
            image = image or discovered_image
            environment = discovered_settings.get("environment") or environment
        detail = {
            **public,
            "settings": public_settings,
            "editable": editable,
            "edit_reason": edit_reason,
            "edit_mode": edit_mode,
            "settings_env": settings_env,
            "desired_state": desired_state,
            "extra_args": extra_args,
            "launch_controls": launch_controls,
            "gpu_memory_utilization": gpu_memory_utilization,
            "gpu_memory_gb": gpu_memory_gb,
            "sg_tp_size": sg_tp_size,
            "sg_mem_fraction": sg_mem_fraction,
            "sg_cpu_affinity": (
                saved_settings if saved_only else (launch_settings or {})
            ).get("sg_cpu_affinity"),
            "image": image,
            "environment": environment or {},
            "runtime_file_mounts": (
                saved_settings if saved_only else (launch_settings or {})
            ).get("runtime_file_mounts") or [],
        }
        if discovered_editable and isinstance(
            discovered_settings.get("command_flags"), str
        ):
            detail["command_flags"] = discovered_settings["command_flags"]
        return detail

    @staticmethod
    def _settings_env_payload(path: str) -> dict[str, Any]:
        """Read an env-file card's settings file with secrets redacted.

        Keys that look like credentials are write-only: their values are
        replaced by ``None`` so a detail response never echoes them back. The
        absolute file path likewise stays server-side; the payload carries
        only the basename as a display name.
        """
        name = Path(path).name
        try:
            stat_result = os.stat(path)
            text = Path(path).read_bytes().decode("utf-8")
        except OSError as exc:
            return {"name": name, "error": str(exc)}
        entries = parse_env_file(text)
        for entry in entries:
            if is_secret_entry(entry["key"], entry["value"]):
                entry["value"] = None
                entry["redacted"] = True
        return {
            "name": name,
            "mtime": stat_result.st_mtime,
            "entries": entries,
            "field_mapping": field_mapping(entries),
        }

    async def update_deployment_settings(
        self, deployment_id: str, changes: dict[str, Any],
    ) -> dict[str, Any]:
        """Update a stopped manager-backed deployment by its public record ID."""
        if str(deployment_id).startswith("container:"):
            # Serialize settings takeover with start/stop. The external hook
            # itself can outlive its HTTP action, so reject an active task
            # while holding the same lock used to create lifecycle tasks.
            async with self._deployment_lifecycle_lock(deployment_id):
                container = await self._resolve_discovered_container(deployment_id)
                self._reject_external_lifecycle_in_flight(
                    str(container.get("name") or "")
                )
                return await self._update_discovered_deployment(container, changes)
        # Listing first performs the normal manager/store reconciliation, so a
        # settings save cannot target a manager deployment ID that was replaced
        # by an earlier relaunch.
        await self.deployments()
        stored = self.store.deployment(deployment_id, include_private=True)
        if stored is None:
            raise LookupError("deployment not found")
        manager_id = (stored.get("settings") or {}).get(
            "manager_deployment_id"
        )
        if not manager_id:
            saved_only = bool(
                stored.get("kind") == DeploymentKind.MANAGED.value
                and not stored.get("container_name")
            )
            if not saved_only:
                # Launched standalone deployments and external endpoints have
                # a live runtime or endpoint contract; their creator-form
                # identity fields must not change behind it.
                raise ValueError(
                    "deployment does not have editable saved launch settings"
                )
            # Saved aliases and future runtime-served model ids occupy the same
            # public selector namespace as live and discovered deployments.
            # Serialize the complete read/validate/write operation with create
            # and rename, and refresh the row after acquiring the lock so a
            # concurrent saved edit cannot be overwritten from a stale copy.
            async with self._deployment_alias_lock:
                current = self.store.deployment(
                    stored["id"], include_private=True,
                )
                if current is None:
                    raise LookupError("deployment not found")
                current_settings = current.get("settings") or {}
                if (
                    current_settings.get("manager_deployment_id")
                    or current.get("container_name")
                ):
                    raise ValueError(
                        "deployment does not have editable saved launch settings"
                    )
                return await self._update_saved_deployment(current, changes)

        allowed = {
            "extra_args", "launch_controls",
            "environment", "runtime_file_mounts",
            "gpu_memory_utilization", "gpu_memory_gb",
            "sg_tp_size", "sg_mem_fraction", "sg_cpu_affinity",
            # The engine image is a durable launch input the manager already
            # persists and re-applies on rebuild.
            "image",
            "model",
        }
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(f"unsupported field(s): {', '.join(unknown)}")
        if "model" in changes:
            model_id = changes["model"]
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("model must be a non-empty string")
            changes = {**changes, "model": model_id.strip()}

        updated = self.manager.update_deployment_settings(manager_id, changes)
        launch_settings = updated.get("launch_settings") or {}
        # Manager owns the launch contract; mirror its (possibly revised)
        # model identity into the store so weight preparation and the models
        # page follow the edited repository instead of the original one.
        model = dict(stored.get("model") or {})
        persisted_model = {
            "repository": str(
                launch_settings.get("model") or model.get("repository") or ""
            ),
            "revision": self._persisted_revision(launch_settings),
            "artifact": model.get("artifact"),
            "quantization": model.get("quantization"),
        }
        if persisted_model != model:
            self.store.update_deployment_model(stored["id"], persisted_model)
        controls = self.manager._deployment_launch_controls(launch_settings)
        contract = self.manager.recipe_deployment_contract(launch_settings)
        safe_args = self.manager._without_sensitive_cli_credentials(
            launch_settings.get("extra_args") or []
        )
        current_settings = dict(stored.get("settings") or {})
        refreshed_settings = self._local_configuration({
            **current_settings,
            **launch_settings,
            "extra_args": safe_args,
            # Manager persists structured controls by folding them into argv.
            # Replace any older editor snapshot instead of letting stale
            # controls override the current Manager command on a later clone.
            "launch_controls": controls,
            "context_length": controls.get("context_window"),
            "max_concurrency": controls.get("max_concurrency"),
            "tensor_parallel_size": contract.get("tensor_parallel_size"),
            "deployment_mode": updated.get("mode")
            or launch_settings.get("deployment_mode"),
            "node_ids": list(updated.get("node_ids") or []),
            "manager_deployment_id": manager_id,
        })
        self.store.update_managed_routing(
            deployment_id,
            refreshed_settings,
            stored.get("container_name"),
            stored.get("_base_url"),
        )
        return await self.deployment_detail(deployment_id)

    async def _update_discovered_deployment(
        self, container: dict[str, Any], changes: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply the unified deployment editor contract to one Docker command."""
        external_lifecycle = bool(
            str(container.get("start_command") or "").strip()
            or str(container.get("stop_command") or "").strip()
        )
        settings = dict(container.get("load_settings") or {})
        if external_lifecycle and not settings.get("editable"):
            return await self._update_envfile_backed_deployment(container, changes)
        name = str(container.get("name") or "")
        if not name or not settings.get("editable"):
            raise ValueError("discovered deployment launch settings are not editable")
        if self._owning_cluster_deployment(name) is not None:
            raise ValueError("edit the cluster deployment instead of one member")

        allowed = {
            "extra_args", "command_flags", "launch_controls", "environment",
            "gpu_memory_utilization", "gpu_memory_gb",
            "sg_tp_size", "sg_mem_fraction",
        }
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(f"unsupported field(s): {', '.join(unknown)}")
        if changes.get("gpu_memory_gb") not in (None, ""):
            raise ValueError(
                "GPU memory reserve is not supported for discovered deployments"
            )

        engine = str(settings.get("engine") or self._container_runtime(container))
        raw_command_flags = changes.get("command_flags")
        if raw_command_flags is not None:
            if not isinstance(raw_command_flags, str):
                raise ValueError("command_flags must be a string")
            if len(raw_command_flags) > 65536:
                raise ValueError("command flags must be 65536 characters or fewer")
            try:
                raw_args = shlex.split(raw_command_flags)
            except ValueError as exc:
                raise ValueError("command flags have invalid shell quoting") from exc
            self._reject_sensitive_launch_args(raw_args)
        args = changes.get("extra_args", settings.get("extra_args") or [])
        if not isinstance(args, list) or any(not isinstance(item, str) for item in args):
            raise ValueError("extra_args must be an array of strings")
        self._reject_sensitive_launch_args(args)
        current_controls = _discovered_launch_controls(
            self.manager, engine, settings,
            [str(item) for item in settings.get("extra_args") or []],
        )
        submitted_controls = changes.get("launch_controls")
        if submitted_controls is not None and not isinstance(submitted_controls, dict):
            raise ValueError("launch_controls must be an object")
        controls = {
            **current_controls,
            **(submitted_controls or {}),
        }
        original_environment = normalize_runtime_environment(
            settings.get("environment"), engine,
        )
        environment = normalize_runtime_environment(
            changes.get("environment", original_environment), engine,
        )
        if engine == "strata":
            # Strata's structured controls are projections of the CONTEXT/KV
            # environment variables, so a submitted edit rewrites those
            # variables instead of argv flags.
            environment = apply_strata_launch_controls(
                environment, submitted_controls or {},
            )
        merged_args = self.manager._apply_deployment_launch_controls(
            list(args), engine, controls, environment,
        )
        command_args = merged_args
        if engine == "vllm":
            # Docker exec-form argv never expands ${NAME}. Persist the readable
            # reference in managed settings, but rebuild discovered containers
            # with the same resolved JSON argv used by managed vLLM launches.
            command_args = self.manager._resolve_environment_backed_speculative_args(
                merged_args, environment,
            )

        if engine == "sglang":
            sg_tp_size = self.manager._validated_sg_scalar(
                "sg_tp_size", (
                    changes.get("sg_tp_size")
                    if "sg_tp_size" in changes
                    else settings.get("tensor_parallel_size")
                )
            )
            utilization = self.manager._validated_sg_scalar(
                "sg_mem_fraction", (
                    changes.get("sg_mem_fraction")
                    if "sg_mem_fraction" in changes
                    else settings.get("gpu_memory_utilization")
                )
            )
            command_args = self.manager._with_sglang_runtime_controls(
                merged_args,
                controls.get("context_window"),
                controls.get("max_concurrency"),
                sg_tp_size,
                utilization,
            )
        else:
            utilization = (
                changes.get("gpu_memory_utilization")
                if "gpu_memory_utilization" in changes
                else settings.get("gpu_memory_utilization")
            )

        command_flags = shlex.join(command_args)
        if raw_command_flags is not None:
            # The raw field is authoritative for a shell-wrapped container.
            # Patch only controls changed in the structured editor so shell
            # arithmetic, expansion, quoting, and unrelated formatting remain
            # untouched. `merged_args` supplies the normalized value for the
            # speculative JSON option without reconstructing the whole string.
            command_flags = raw_command_flags
            submitted = submitted_controls or {}
            option_controls = (
                ("context_window", {"--max-model-len", "--max-model-length"}),
                ("max_concurrency", {"--max-num-seqs"}),
                ("tensor_parallel_size", {"--tensor-parallel-size", "-tp"}),
                ("pipeline_parallel_size", {"--pipeline-parallel-size", "-pp"}),
                ("kv_cache_dtype", {"--kv-cache-dtype"}),
                ("max_cudagraph_capture_size", {"--max-cudagraph-capture-size"}),
                ("max_num_batched_tokens", {"--max-num-batched-tokens"}),
            )
            if engine == "sglang":
                option_controls = (
                    ("context_window", {"--context-length"}),
                    ("max_concurrency", {"--max-running-requests"}),
                    ("kv_cache_dtype", {"--kv-cache-dtype"}),
                )
                if (
                    "sg_tp_size" in changes
                    and changes.get("sg_tp_size") != settings.get("tensor_parallel_size")
                ):
                    command_flags = self.manager._replace_command_option(
                        command_flags, {"--tp-size"},
                        self.manager._validated_sg_scalar(
                            "sg_tp_size", changes.get("sg_tp_size")
                        ),
                    )
            if engine == "ninfer":
                option_controls = (
                    ("context_window", {"--max-context"}),
                    ("max_concurrency", {"--max-concurrency"}),
                    ("kv_cache_dtype", {"--kv-dtype"}),
                )
            for key, names in option_controls:
                if key in submitted and submitted.get(key) != current_controls.get(key):
                    command_flags = self.manager._replace_command_option(
                        command_flags, names, controls.get(key),
                    )
            if engine == "ninfer" and any(
                key in submitted
                for key in ("speculative_method", "dspark_num_speculative_tokens")
            ):
                # The speculative pair has no vLLM/sglang patch above, so the
                # raw flags must be rewritten here or a structured edit would
                # silently keep the previous backend and draft count.
                method, draft = self.manager._validated_ninfer_speculation(
                    controls.get("speculative_method"),
                    controls.get("dspark_num_speculative_tokens"),
                )
                command_flags = self.manager._replace_command_option(
                    command_flags, {"--spec"}, method,
                )
                command_flags = self.manager._replace_command_option(
                    command_flags, {"--draft-tokens"},
                    draft if method else None,
                )
            speculative_keys = {
                "speculative_method", "draft_sample_method",
                "dspark_num_speculative_tokens",
            }
            raw_speculative = self.manager._cli_option(
                raw_args, {"--speculative-config"},
            )
            speculative_changed = any(
                key in submitted and submitted.get(key) != current_controls.get(key)
                for key in speculative_keys
            )
            if engine == "vllm" and (
                speculative_changed
                or self.manager._environment_reference(raw_speculative) is not None
            ):
                speculative_value = self.manager._cli_option(
                    command_args, {"--speculative-config"}
                )
                command_flags = self.manager._replace_command_option(
                    command_flags, {"--speculative-config"},
                    shlex.quote(speculative_value) if speculative_value else None,
                )

        replacement = {
            "command_flags": command_flags,
            "context_window": controls.get("context_window"),
            "max_concurrency": controls.get("max_concurrency"),
            "kv_cache_dtype": controls.get("kv_cache_dtype"),
            "thinking_mode": controls.get("thinking_mode"),
            "gpu_memory_utilization": utilization,
            # NInfer's command rebuild applies this pair on top of the flags
            # so a structured speculative edit cannot be lost; other engines
            # ignore the keys.
            "speculative_method": controls.get("speculative_method"),
            "dspark_num_speculative_tokens": controls.get(
                "dspark_num_speculative_tokens"
            ),
        }
        if "environment" in changes or environment != original_environment:
            replacement["environment"] = environment
        await self.manager.update_container_settings(
            name, replacement,
            detach_external_lifecycle=external_lifecycle,
        )
        return await self.deployment_detail(f"container:{name}")

    async def _update_envfile_backed_deployment(
        self, container: dict[str, Any], changes: dict[str, Any],
    ) -> dict[str, Any]:
        """Write a hook-backed card's settings into its labeled env file.

        The container itself is never recreated here; the external start
        script regenerates it from the env file on the next stop/start.
        """
        name = str(container.get("name") or "")
        env_path = str(container.get("settings_env_file") or "").strip()
        if not env_path:
            raise ValueError(
                "this deployment's lifecycle is managed by external scripts; "
                "add an io.sparkdeck.env-file label pointing at its settings "
                "env file to enable editing"
            )

        allowed = {
            "launch_controls", "environment", "env_file_mtime",
            "gpu_memory_utilization", "served_model_name",
            # Rejected below with hook-specific guidance.
            "extra_args", "gpu_memory_gb", "sg_tp_size", "sg_mem_fraction",
        }
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(f"unsupported field(s): {', '.join(unknown)}")
        if changes.get("extra_args"):
            raise ValueError(
                "launch flags are generated by the external start script; "
                "edit the backing variable in the environment section instead"
            )
        if changes.get("gpu_memory_gb") not in (None, ""):
            raise ValueError(
                "GPU memory reserve is not supported for hook-backed deployments"
            )
        if changes.get("sg_tp_size") not in (None, ""):
            raise ValueError(
                "SGLang TP size is not supported for hook-backed deployments"
            )
        if changes.get("sg_mem_fraction") not in (None, ""):
            raise ValueError(
                "SGLang mem fraction is not supported for hook-backed deployments"
            )

        try:
            entries = parse_env_file(Path(env_path).read_bytes().decode("utf-8"))
        except OSError as exc:
            raise ValueError(f"settings env file is not readable: {exc}") from exc

        launch_controls = changes.get("launch_controls")
        if launch_controls is not None and not isinstance(launch_controls, dict):
            raise ValueError("launch_controls must be an object")
        control_updates = resolve_control_updates(
            launch_controls,
            changes.get("gpu_memory_utilization"),
            changes.get("served_model_name"),
            entries,
        )
        updates: list[dict[str, Any]] = [
            {"key": key, "value": value}
            for key, value in control_updates.items()
        ]
        environment = changes.get("environment")
        if environment is not None:
            # Raw env updates merge over the structured controls; they may
            # overwrite secret keys (write-only) but never read them back.
            # The UI sends line-addressed operations so duplicate-key rows
            # edit the exact line shown; the dict form stays accepted.
            if isinstance(environment, dict):
                updates.extend(
                    {"key": key, "value": value}
                    for key, value in environment.items()
                )
            elif isinstance(environment, list):
                updates.extend(environment)
            else:
                raise ValueError("environment must be an object or a list of operations")

        expected_mtime = changes.get("env_file_mtime")
        if expected_mtime is not None and not isinstance(
            expected_mtime, (int, float),
        ):
            raise ValueError("env_file_mtime must be a number")
        try:
            apply_env_updates(env_path, updates, expected_mtime=expected_mtime)
        except EnvFileConflictError as exc:
            raise ValueError(
                "settings file changed on disk; reload and retry"
            ) from exc

        detail = await self.deployment_detail(f"container:{name}")
        detail["restart_required"] = True
        return detail

    async def _update_saved_deployment(
        self, stored: dict[str, Any], changes: dict[str, Any],
    ) -> dict[str, Any]:
        """Edit a saved deployment bookmark before its first launch."""
        # The keys the DeploymentPage editor submits on the manager-backed
        # contract are translated below so an unchanged detail form saves
        # cleanly against a bookmark that Manager has never seen.
        allowed = {
            "context_length", "tensor_parallel_size", "parallel_slots",
            "gpu_layers", "quantization", "artifact", "image", "extra_args",
            "gpu_memory_utilization", "node_ids", "deployment_mode",
            "launch_controls", "gpu_memory_gb",
            "sg_tp_size", "sg_mem_fraction", "sg_cpu_affinity", "alias",
            "environment", "runtime_file_mounts", "instances",
            "model",
        }
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ValueError(f"unsupported field(s): {', '.join(unknown)}")
        if "model" in changes and (
            not isinstance(changes.get("model"), str)
            or not changes["model"].strip()
        ):
            raise ValueError("model must be a non-empty string")
        alias = _optional_string(changes.get("alias")) or str(stored.get("alias"))
        settings = dict(stored.get("settings") or {})
        runtime_is_llama = str(stored.get("runtime")) == RuntimeKind.LLAMA_CPP.value
        runtime_is_ninfer = str(stored.get("runtime")) == RuntimeKind.NINFER.value
        if "sg_cpu_affinity" in changes:
            from manager import Manager
            affinity = Manager._normalized_sg_cpu_affinity(changes["sg_cpu_affinity"])
            if affinity and str(stored.get("runtime")) != RuntimeKind.SGLANG.value:
                raise ValueError("sg_cpu_affinity is only supported for SGLang")
            settings["sg_cpu_affinity"] = affinity
        if "environment" in changes:
            settings["environment"] = normalize_runtime_environment(
                changes.get("environment"), str(stored.get("runtime") or "vllm"),
            )
        if "runtime_file_mounts" in changes:
            settings["runtime_file_mounts"] = normalize_runtime_file_mounts(
                changes["runtime_file_mounts"], str(stored.get("runtime") or "vllm"),
            )
        if "image" in changes:
            image = _optional_string(changes.get("image"))
            # NInfer has a default image, so an explicit clear restores it
            # instead of persisting an unlaunchable bookmark.
            if not runtime_is_llama and not runtime_is_ninfer and not image:
                raise ValueError("image must be a non-empty container image")
            settings["image"] = image
        integer_fields = (
            "context_length", "tensor_parallel_size", "parallel_slots",
            "instances",
        )
        for field in integer_fields:
            if field not in changes:
                continue
            value = changes.get(field)
            if value is None:
                settings[field] = None
                continue
            settings[field] = self._validated_positive_int_setting(
                field, value, minimum=256 if field == "context_length" else 1,
            )
        if "gpu_layers" in changes:
            value = changes.get("gpu_layers")
            if value is None:
                settings["gpu_layers"] = None
            else:
                number = self._validated_number("gpu_layers", value)
                if number != int(number):
                    raise ValueError("gpu_layers must be a whole number")
                if number < 0:
                    raise ValueError(
                        "gpu_layers must be zero or a positive integer"
                    )
                settings["gpu_layers"] = int(number)
        if "gpu_memory_gb" in changes:
            value = changes.get("gpu_memory_gb")
            if value is None:
                settings["gpu_memory_gb"] = None
            else:
                # Fractional reservations are valid: DeploymentPage edits this
                # field in tenths and Manager consumes it as a float.
                number = self._validated_number("gpu_memory_gb", value)
                if number <= 0:
                    raise ValueError("gpu_memory_gb must be positive")
                settings["gpu_memory_gb"] = number
        # Stored values created through the raw API can be numeric strings or
        # other shapes; normalize them through the same validator so the
        # minimum comparisons below never raise a TypeError-shaped 500.
        for field, minimum in (
            ("context_length", 256),
            ("tensor_parallel_size", 1),
            ("parallel_slots", 1),
        ):
            stored_value = settings.get(field)
            if stored_value is None:
                continue
            if self._validated_number(field, stored_value) < minimum:
                raise ValueError(f"{field} must be at least {minimum}")
        gpu_layers = settings.get("gpu_layers")
        if gpu_layers is not None:
            normalized_layers = self._validated_number("gpu_layers", gpu_layers)
            if normalized_layers != int(normalized_layers):
                raise ValueError("gpu_layers must be a whole number")
            if normalized_layers < 0:
                raise ValueError(
                    "gpu_layers must be zero or a positive integer"
                )
        gpu_memory_gb = settings.get("gpu_memory_gb")
        if gpu_memory_gb is not None and self._validated_number(
            "gpu_memory_gb", gpu_memory_gb,
        ) <= 0:
            raise ValueError("gpu_memory_gb must be positive")
        if "gpu_memory_utilization" in changes:
            value = changes.get("gpu_memory_utilization")
            if value is None:
                settings["gpu_memory_utilization"] = None
            elif (
                isinstance(value, (int, float)) and not isinstance(value, bool)
                and 0 < float(value) <= 1
            ):
                settings["gpu_memory_utilization"] = float(value)
            else:
                raise ValueError(
                    "gpu_memory_utilization must be between 0 and 1"
                )
        if "quantization" in changes:
            settings["quantization"] = canonical_quantization(
                changes.get("quantization")
            )
        if "artifact" in changes:
            artifact = _optional_string(changes.get("artifact"))
            if runtime_is_ninfer and not artifact:
                raise ValueError("NInfer deployments require a .ninfer artifact")
            if artifact and runtime_is_llama:
                try:
                    artifact_path = Path(artifact).expanduser()
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(
                        "llama.cpp managed deployments require an existing local GGUF artifact"
                    ) from exc
                if artifact_path.is_absolute():
                    # Controller-local artifacts keep the same rule as
                    # creation: the file must already exist on the controller.
                    if not artifact_path.is_file():
                        raise ValueError(
                            "llama.cpp managed deployments require an existing local GGUF artifact"
                        )
                    artifact = str(artifact_path)
                else:
                    self._validate_public_gguf_artifact(
                        str((stored.get("model") or {}).get("repository") or ""),
                        artifact, settings.get("quantization"),
                    )
            elif artifact and runtime_is_ninfer:
                # NInfer artifacts must stay repo-relative Hub references:
                # the launch resolves them against the cluster cache, and a
                # local path can never start.
                self._validate_public_gguf_artifact(
                    str((stored.get("model") or {}).get("repository") or ""),
                    artifact, None, extensions=(".ninfer",),
                )
            settings["artifact"] = artifact
        if "launch_controls" in changes:
            controls = changes.get("launch_controls")
            if not isinstance(controls, dict):
                raise ValueError("launch_controls must be an object")
            context_window = controls.get("context_window")
            if context_window not in (None, ""):
                try:
                    settings["context_length"] = int(context_window)
                except (TypeError, ValueError) as exc:
                    raise ValueError("context_window must be an integer") from exc
            elif "context_window" in controls:
                # An explicit clear must also drop the saved scalar, or the
                # launch keeps the stale context length the editor removed.
                settings["context_length"] = None
            max_concurrency = controls.get("max_concurrency")
            if max_concurrency not in (None, ""):
                target = "parallel_slots" if runtime_is_llama else "max_running_requests"
                try:
                    settings[target] = int(max_concurrency)
                except (TypeError, ValueError) as exc:
                    raise ValueError("max_concurrency must be an integer") from exc
            elif "max_concurrency" in controls:
                settings["parallel_slots" if runtime_is_llama else "max_running_requests"] = None
            # Saved bookmarks never pass Manager's preflight until their first
            # Run, so the parallel topology controls must be validated and
            # normalized here instead of persisting an invalid layout.
            for key in ("tensor_parallel_size", "pipeline_parallel_size"):
                value = controls.get(key)
                if value in (None, ""):
                    continue
                if isinstance(value, bool) or (
                    isinstance(value, float) and not value.is_integer()
                ):
                    raise ValueError(f"{key} must be a positive integer")
                try:
                    parsed = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} must be a positive integer") from exc
                if parsed <= 0:
                    raise ValueError(f"{key} must be a positive integer")
                controls[key] = parsed
            if "served_model_name" in controls and str(
                stored.get("runtime")
            ) == RuntimeKind.STRATA.value:
                # Fail the save rather than the first Run: the launch body
                # projects this control into the environment, so a malformed
                # name must not survive into a bookmark.
                validate_strata_served_model_name(
                    controls.get("served_model_name")
                )
            # Persist the complete structured contract: Manager's preflight
            # merges every control (KV dtype, thinking, speculative tokens,
            # cudagraph size, batched tokens) into the launch argv for vLLM
            # and SGLang, including clearing a previously set value.
            settings["launch_controls"] = controls
            # Keep the saved topology scalar in sync so the launch picker's
            # node-count contract reflects the edited parallel layout.
            tp_control = controls.get("tensor_parallel_size")
            if isinstance(tp_control, int):
                settings["tensor_parallel_size"] = tp_control
            elif "tensor_parallel_size" in controls and str(
                stored.get("runtime")
            ) == RuntimeKind.VLLM.value:
                # An explicit clear drops the saved scalar too, or the layout
                # contract keeps demanding the stale topology. SGLang editors
                # always submit a null here; their scalar is sg-driven.
                settings["tensor_parallel_size"] = None
        if "sg_tp_size" in changes:
            settings["tensor_parallel_size"] = changes["sg_tp_size"]
        if "sg_mem_fraction" in changes:
            settings["mem_fraction_static"] = changes["sg_mem_fraction"]
        if "extra_args" in changes:
            extra_args = changes.get("extra_args")
            if not isinstance(extra_args, list) or any(
                not isinstance(item, str) for item in extra_args
            ):
                raise ValueError("extra_args must be an array of strings")
            self._reject_sensitive_launch_args(extra_args)
            settings["extra_args"] = extra_args
        if "node_ids" in changes:
            node_ids = changes.get("node_ids")
            if node_ids is not None:
                if (
                    not isinstance(node_ids, list) or not node_ids
                    or any(not isinstance(item, str) or not item.strip()
                           for item in node_ids)
                ):
                    raise ValueError("node_ids must contain non-empty node IDs")
                node_ids = list(dict.fromkeys(item.strip() for item in node_ids))
                await self.manager.selected_cluster_nodes(node_ids)
            settings["node_ids"] = node_ids
        if "deployment_mode" in changes:
            mode = changes.get("deployment_mode")
            if mode is not None and mode not in _MODE_ALLOWLIST:
                raise ValueError(
                    "deployment_mode must be single, sharded, replicated, "
                    "or grouped_sharded"
                )
            settings["deployment_mode"] = mode
        # Validate the effective combination: locality of the final artifact
        # against the final nodes, and the artifact/quantization pair so a
        # partial update cannot relabel a saved GGUF with a mismatching
        # precision.
        effective_nodes = [
            str(item).strip() for item in settings.get("node_ids") or []
            if str(item).strip()
        ]
        if runtime_is_llama:
            effective_artifact = _optional_string(
                settings.get("artifact")
                or (stored.get("model") or {}).get("artifact")
            )
            if effective_artifact:
                if _artifact_is_controller_local(effective_artifact):
                    if any(node_id != LOCAL_NODE_ID for node_id in effective_nodes):
                        raise ValueError(
                            "local GGUF artifact files live outside the cluster cache "
                            "and cannot be distributed; select the controller only or "
                            "use a repo-relative Hub artifact"
                        )
                else:
                    self._validate_public_gguf_artifact(
                        str((stored.get("model") or {}).get("repository") or ""),
                        effective_artifact, settings.get("quantization"),
                    )
        # Validate the effective combination: the saved mode plus the new
        # nodes (or the new mode plus the saved nodes) must stay launchable.
        if str(stored.get("runtime")) in (
            RuntimeKind.LLAMA_CPP.value,
            RuntimeKind.NINFER.value, RuntimeKind.STRATA.value,
        ) and (
            settings.get("deployment_mode") in {"sharded", "grouped_sharded"}
        ):
            raise ValueError(
                f"{stored.get('runtime')} deployments support single and "
                "replicated layouts, not sharded"
            )
        contract = self._saved_layout_contract(
            settings, str(stored.get("runtime") or ""),
        )
        if contract["deployment_mode"] == "single" and len(effective_nodes) > 1:
            raise ValueError("single deployment requires exactly one node")
        if (
            contract["deployment_mode"] == "sharded"
            and effective_nodes
            and len(effective_nodes) < 2
        ):
            raise ValueError("sharded deployment requires at least two nodes")
        if (
            contract["deployment_mode"] == "grouped_sharded"
            and effective_nodes
            and len(effective_nodes) != contract["required_node_count"]
        ):
            raise ValueError(
                "grouped_sharded deployment requires exactly "
                f"{contract['required_node_count']} node(s)"
            )
        if contract["deployment_mode"] == "grouped_sharded":
            saved_tensor = settings.get("tensor_parallel_size")
            if (
                isinstance(saved_tensor, int)
                and not isinstance(saved_tensor, bool)
                and saved_tensor < 2
            ):
                raise ValueError(
                    "grouped_sharded requires tensor_parallel_size >= 2"
                )
        await self._assert_deployment_alias_available(alias, stored["id"])
        if alias != stored.get("alias"):
            self.store.update_saved_deployment_settings(
                stored["id"], self._local_configuration(settings), alias,
            )
        else:
            self.store.update_managed_routing(
                stored["id"],
                self._local_configuration(settings),
                stored.get("container_name"),
                stored.get("_base_url"),
            )
        model = dict(stored.get("model") or {})
        if "quantization" in changes:
            model["quantization"] = settings.get("quantization")
        if "artifact" in changes:
            model["artifact"] = settings.get("artifact")
        if "model" in changes:
            new_model = str(changes.get("model") or "").strip()
            if not new_model:
                raise ValueError("model must be a non-empty string")
            if new_model != model.get("repository"):
                model["repository"] = new_model
                # A different repository invalidates the pinned revision.
                model["revision"] = None
        if model != (stored.get("model") or {}):
            self.store.update_deployment_model(stored["id"], model)
        return await self.deployment_detail(stored["id"])

    def _validate_public_gguf_artifact(
        self, repository: str, artifact: str, quantization: str | None,
        extensions: tuple[str, ...] = (".gguf",),
    ) -> PurePosixPath:
        """Validate one repo-relative model artifact without touching the cache.

        GGUF artifacts are the default contract; NInfer passes
        ``extensions=(".ninfer",)`` for its compiled artifact files.
        """
        if _public_model_id(repository) != repository:
            raise ValueError(
                "repo-relative model artifacts require a public Hugging Face "
                "repository"
            )
        relative = PurePosixPath(artifact)
        names = " or ".join(extensions)
        if (
            relative.is_absolute() or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or artifact.startswith("~")
            or "\\" in artifact
            or re.match(r"^[A-Za-z]:", artifact)
            or relative.suffix.casefold() not in extensions
        ):
            raise ValueError(
                f"artifact must be a safe repo-relative {names} filename"
            )
        inferred = quantization_from_text(artifact)
        if quantization and inferred and quantization != inferred:
            raise ValueError("artifact quantization does not match the selected quantization")
        return relative

    @staticmethod
    def _expand_gguf_shard_files(relative: PurePosixPath) -> list[str]:
        """Expand one shard reference into its complete ordered shard set."""
        shard = _PUBLIC_GGUF_SHARD_PATTERN.match(relative.name)
        if not shard:
            return [relative.as_posix()]
        shard_count = int(shard.group("count"))
        return [
            str(relative.with_name(
                f"{shard.group('stem')}-{index:05d}"
                f"{shard.group('separator')}{shard_count:05d}"
                f"{shard.group('suffix')}"
            ))
            for index in range(1, shard_count + 1)
        ]

    async def _resolved_model_revision(
        self, repository: str, revision: str | None,
    ) -> str:
        """Resolve one public repository reference to an immutable commit SHA."""
        virtual_nas = getattr(self.manager, "virtual_nas", None)
        if virtual_nas is None:
            raise RuntimeError("model preparation is unavailable")
        resolution = await virtual_nas.resolve_download_revision(
            repository, revision or "main",
        )
        resolved_revision = str(resolution.get("resolved_revision") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
            raise RuntimeError("model preparation did not resolve an immutable revision")
        return resolved_revision

    def _hub_relative_llama_artifact(
        self, repository: str, artifact: str, resolved_revision: str,
        extensions: tuple[str, ...] = (".gguf",),
    ) -> str:
        """Return the cache-relative snapshot path for one model artifact.

        Llama.cpp cluster members resolve this reference against each node's
        own Hugging Face cache, so one persisted value addresses every node;
        NInfer resolves the same form for its ``.ninfer`` artifact.
        """
        relative = self._validate_public_gguf_artifact(
            repository, artifact, None, extensions=extensions,
        )
        encoded = "models--" + repository.replace("/", "--")
        first_file = self._expand_gguf_shard_files(relative)[0]
        return f"{encoded}/snapshots/{resolved_revision}/{first_file}"

    def _llama_cpp_artifact_homes(
        self, requested_node_ids: list[str] | None, body: dict[str, Any],
    ) -> tuple[list[str] | None, str | None]:
        """Resolve GGUF home nodes and the optional Hub seed for a launch.

        Every selected node becomes a home that will hold the artifact (this
        PR generalizes llama.cpp beyond the controller, so a remote-only set
        is valid). The seed is validated here so the controller-only fast
        path cannot silently ignore a seed that names a node outside the
        selection.
        """
        requested_seed = _optional_string(body.get("download_node_id"))
        if requested_node_ids is None:
            if requested_seed is not None and requested_seed != LOCAL_NODE_ID:
                raise ValueError("download_node_id must be one of the selected nodes")
            return None, requested_seed
        if requested_seed is not None and requested_seed not in requested_node_ids:
            raise ValueError("download_node_id must be one of the selected nodes")
        return list(requested_node_ids), requested_seed

    def public_gguf_pull_files(self, repository: str, artifact: str) -> list[str]:
        """Return the expanded repo-relative file set for one GGUF artifact.

        Pure validation and shard expansion: no Hub traffic, so request
        handlers can resolve the download set before any gate runs.
        """
        relative = self._validate_public_gguf_artifact(repository, artifact, None)
        return self._expand_gguf_shard_files(relative)

    async def distribute_gguf_pull(
        self, repository: str, artifact: str, revision: str,
        node_ids: list[str], download_node_id: str | None = None,
        *, target_drive_ids: dict[str, str] | None = None,
    ) -> dict:
        """Pull one GGUF artifact: seed it from the Hub, fan out file-scoped.

        Intended for catalog pulls of a single quantization, where downloading
        every quantization in the repository is never the intent. Long-running
        by design; callers run it detached from the request.
        """
        files = self.public_gguf_pull_files(repository, artifact)
        resolved_revision = await self._resolved_model_revision(repository, revision)
        dist_kwargs = (
            {"target_drive_ids": target_drive_ids}
            if target_drive_ids else {}
        )
        await self._distribute_gguf_artifact(
            repository, resolved_revision, files,
            node_ids, download_node_id, revision,
            **dist_kwargs,
        )
        return {
            "model_id": repository, "artifact": artifact, "files": files,
            "resolved_revision": resolved_revision, "node_ids": list(node_ids),
            "download_node_id": download_node_id, "status": "complete",
        }

    async def _prepare_public_gguf_artifact(
        self, repository: str, artifact: str, revision: str,
        quantization: str | None,
        home_node_ids: list[str] | None = None,
        download_node_id: str | None = None,
        extensions: tuple[str, ...] = (".gguf",),
        resolved_revision: str | None = None,
    ) -> str:
        """Prepare one repo-relative model artifact through the existing Virtual NAS cache."""
        relative = self._validate_public_gguf_artifact(
            repository, artifact, quantization, extensions=extensions,
        )

        if resolved_revision is None:
            resolved_revision = await self._resolved_model_revision(repository, revision)
        selected_files = self._expand_gguf_shard_files(relative)
        virtual_nas = self.manager.virtual_nas
        if home_node_ids and set(home_node_ids) - {LOCAL_NODE_ID}:
            await self._distribute_gguf_artifact(
                repository, resolved_revision, selected_files,
                home_node_ids, download_node_id, revision,
            )
        else:
            # The controller-local seed bypasses the dispatch paths that
            # reserve the cluster bandwidth budget, so reserve it here: while
            # capped, this Hub download competes with every other capped
            # transfer, and the worker would otherwise re-rate against a
            # budget nobody else was told to share.
            capped = virtual_nas._download_bandwidth_mbps() > 0
            async with self.manager._dispatched_download_slot(capped):
                await virtual_nas.download_model_files_checked(
                    repository, resolved_revision, selected_files,
                    requested_revision=revision,
                )
        model_root = virtual_nas._model_path(repository).resolve()
        snapshot_root = model_root / "snapshots" / resolved_revision
        candidate = snapshot_root
        for part in relative.parts:
            candidate = candidate / part

        def validate_artifact_path(logical_path: Path, missing_message: str) -> None:
            try:
                resolved_path = logical_path.resolve(strict=True)
                allowed_root = (
                    (model_root / "blobs").resolve(strict=True)
                    if logical_path.is_symlink()
                    else snapshot_root.resolve(strict=True)
                )
                resolved_path.relative_to(allowed_root)
            except (OSError, ValueError) as exc:
                raise RuntimeError(missing_message) from exc
            if not logical_path.is_file():
                raise RuntimeError(missing_message)

        validate_artifact_path(
            candidate,
            "model preparation completed without the selected model artifact",
        )
        if _PUBLIC_GGUF_SHARD_PATTERN.match(relative.name):
            for selected_file in selected_files:
                selected_relative = PurePosixPath(selected_file)
                logical_shard = snapshot_root.joinpath(*selected_relative.parts)
                validate_artifact_path(
                    logical_shard,
                    "model preparation completed without the complete selected shard set",
                )
        # Preserve the logical snapshot filename. Hugging Face cache entries
        # are normally symlinks into blobs/, whose content-addressed targets
        # have no .gguf suffix and do not retain multi-shard names.
        return str(candidate)

    @staticmethod
    def _validated_number(field: str, value: Any) -> float:
        """Coerce editor/API numeric input to a finite float or raise 400."""
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a number")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a number") from exc
        if not math.isfinite(number):
            raise ValueError(f"{field} must be a finite number")
        return number

    def _validated_positive_int_setting(
        self, field: str, value: Any, minimum: int = 1,
    ) -> int:
        number = self._validated_number(field, value)
        if number != int(number):
            raise ValueError(f"{field} must be a whole number")
        integer = int(number)
        if integer < minimum:
            raise ValueError(f"{field} must be at least {minimum}")
        return integer

    def _saved_bookmark_launch_controls(
        self, runtime: str, extra_args: list[str],
        saved_settings: dict[str, Any],
    ) -> dict[str, Any]:
        """Round-trip controls for a saved bookmark's editor.

        Order matters: controls parsed from the saved argv are authoritative,
        the structured controls saved through this editor come next, and the
        bookmark's scalar settings only seed keys nothing else provides — an
        unconditional seed would blank parsed values like --max-model-len and
        strip them from the next launch.
        """
        controls = self.manager._deployment_launch_controls({
            "engine": runtime,
            "extra_args": extra_args,
            "environment": saved_settings.get("environment") or {},
        })
        saved_controls = saved_settings.get("launch_controls") or {}
        controls.update(saved_controls)
        scalar_seeds = {
            "context_window": saved_settings.get("context_length"),
            "max_concurrency": (
                saved_settings.get("parallel_slots")
                if runtime == RuntimeKind.LLAMA_CPP.value
                else saved_settings.get("max_concurrency")
                if runtime == RuntimeKind.NINFER.value
                else saved_settings.get("max_running_requests")
            ),
        }
        if runtime == RuntimeKind.VLLM.value:
            # The Models page saves sharded vLLM bookmarks with a bare
            # tensor_parallel_size scalar; seed the editor with it so an
            # unchanged Save cannot submit a null that strips the TP flag.
            scalar_seeds["tensor_parallel_size"] = saved_settings.get(
                "tensor_parallel_size"
            )
        for key, value in scalar_seeds.items():
            # A key present in the saved controls is an explicit editor value
            # — including an intentional clear — and must not be re-seeded.
            if key in saved_controls:
                continue
            if controls.get(key) is None and value is not None:
                controls[key] = value
        return controls

    @staticmethod
    def _saved_layout_contract(
        settings: dict[str, Any], runtime: str | None = None,
    ) -> dict[str, Any]:
        """Derive the launch layout contract persisted on a saved bookmark.

        Mirrors Manager's contract (replicated = the saved node count, sharded
        = the tensor-parallel node count) so launch pickers can enforce the
        required node count before the deployment exists in Manager.
        """
        node_ids = [
            str(item).strip() for item in settings.get("node_ids") or []
            if str(item).strip()
        ]
        mode = str(settings.get("deployment_mode") or "").strip() or (
            "replicated" if len(node_ids) > 1 else "single"
        )
        if mode == "sharded":
            controls = settings.get("launch_controls")
            if not isinstance(controls, dict):
                controls = {}

            def _positive_parallel(value: Any) -> int:
                return (
                    value
                    if isinstance(value, int) and not isinstance(value, bool)
                    and value > 0
                    else 1
                )

            tensor = _positive_parallel(controls.get("tensor_parallel_size"))
            if tensor == 1:
                tensor = _positive_parallel(settings.get("tensor_parallel_size"))
            world = tensor * _positive_parallel(
                controls.get("pipeline_parallel_size")
            )
            if world > 1:
                # Mirror Manager's launch gate: vLLM may place several ranks
                # per saved node when TP x PP divides the node count. SGLang
                # continues to require one selected host per rank.
                count = (
                    len(node_ids)
                    if runtime == RuntimeKind.VLLM.value
                    and len(node_ids) > 1 and world % len(node_ids) == 0
                    else world
                )
            else:
                count = max(2, len(node_ids))
        elif mode == "grouped_sharded":
            controls = settings.get("launch_controls")
            if not isinstance(controls, dict):
                controls = {}

            def _positive_count(value: Any) -> int:
                return (
                    value
                    if isinstance(value, int) and not isinstance(value, bool)
                    and value > 0
                    else 1
                )

            tensor = _positive_count(controls.get("tensor_parallel_size"))
            if tensor == 1:
                tensor = _positive_count(settings.get("tensor_parallel_size"))
            instances = _positive_count(settings.get("instances"))
            # The saved topology must be exactly N*T nodes: instances complete
            # tensor-parallel groups with no spare or missing hosts.
            count = max(2, tensor * instances)
        elif mode == "replicated":
            count = max(2, len(node_ids))
        else:
            mode = "single"
            count = 1
        result = {"deployment_mode": mode, "required_node_count": count}
        if mode == "sharded" and runtime in {
            RuntimeKind.VLLM.value, RuntimeKind.SGLANG.value,
            RuntimeKind.TENSORFOLD.value,
        }:
            result["parallel_rank_count"] = world
        return result

    def _reject_sensitive_launch_args(self, extra_args: Any) -> None:
        """Apply Manager's credential-argv policy before anything is saved."""
        reject = getattr(self.manager, "_reject_sensitive_cli_credentials", None)
        if callable(reject):
            reject(extra_args)

    async def _distribute_gguf_artifact(
        self, repository: str, resolved_revision: str, selected_files: list[str],
        home_node_ids: list[str], download_node_id: str | None,
        requested_revision: str,
        *, target_drive_ids: dict[str, str] | None = None,
    ) -> None:
        """Place the selected GGUF files on every home node with one Hub pull.

        Nodes that already hold the artifact act as streaming sources; when
        no node has it, exactly one home node seeds from Hugging Face and
        the rest receive file-scoped Virtual NAS streams, so the cluster
        never pays duplicate Hub bandwidth for the same artifact. The
        streams deliberately bypass the whole-repository transfer jobs:
        selective snapshots are not complete revisions, and targets may
        already cache the same repository under another quantization.
        """
        from .storage_drives import DEFAULT_DRIVE_ID, validate_drive_id
        from .virtual_nas import VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY

        await self.manager.selected_cluster_nodes(home_node_ids)
        if download_node_id is not None and download_node_id not in home_node_ids:
            raise ValueError("download_node_id must be one of the selected nodes")
        if not self.manager.virtual_nas.enabled:
            raise RuntimeError(
                "Virtual NAS is required to distribute GGUF artifacts between nodes"
            )
        normalized_drives = {
            str(k): validate_drive_id(v)
            for k, v in (target_drive_ids or {}).items()
            if k and v
        }

        def drive_for(nid: str) -> str | None:
            chosen = normalized_drives.get(nid)
            return chosen if chosen and chosen != DEFAULT_DRIVE_ID else None

        # Validate the whole set before any Hub download starts so a mixed
        # cluster fails fast instead of after creating partial side effects.
        unsupported = [
            node_id for node_id in home_node_ids
            if node_id != LOCAL_NODE_ID
            and not await self.manager.node_supports_selective_downloads(node_id)
        ]
        if unsupported:
            raise RuntimeError(
                "node(s) do not support selective model file transfers; "
                "update their SparkDeck agent: " + ", ".join(unsupported)
            )
        unsupported_drives = [
            node_id for node_id in home_node_ids
            if node_id != LOCAL_NODE_ID
            and drive_for(node_id) is not None
            and not await self.manager.node_supports_capability(
                node_id, VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY,
            )
        ]
        if unsupported_drives:
            raise RuntimeError(
                "node(s) do not support secondary storage drives; "
                "update their SparkDeck agent: " + ", ".join(unsupported_drives)
            )
        complete: dict[str, bool] = {}
        for node_id in home_node_ids:
            try:
                node_drive = drive_for(node_id)
                check_kwargs = {"drive_id": node_drive} if node_drive else {}
                complete[node_id] = await self.manager.node_has_model_files(
                    node_id, repository, resolved_revision, selected_files,
                    **check_kwargs,
                )
            except Exception:
                # A node that cannot answer the presence check (for example a
                # pre-selective-download agent) is treated as incomplete so
                # preparation falls back to copying or re-seeding instead of
                # silently assuming the artifact exists.
                complete[node_id] = False
        targets = [node_id for node_id in home_node_ids if not complete[node_id]]
        if not targets:
            return
        sources = [node_id for node_id in home_node_ids if complete[node_id]]
        if sources:
            source = download_node_id if download_node_id in sources else sources[0]
            src_drive = drive_for(source)
            for node_id in targets:
                tx_kwargs: dict[str, Any] = {}
                if src_drive:
                    tx_kwargs["source_drive_id"] = src_drive
                dst_drive = drive_for(node_id)
                if dst_drive:
                    tx_kwargs["target_drive_id"] = dst_drive
                await self.manager.node_transfer_model_files(
                    source, node_id, repository, resolved_revision,
                    selected_files, requested_revision,
                    **tx_kwargs,
                )
            return
        candidates = [download_node_id] if download_node_id else [
            node_id for node_id in home_node_ids
            if await self.manager.node_supports_selective_downloads(node_id)
        ]
        failures: list[str] = []
        for candidate in candidates:
            cand_drive = drive_for(candidate)
            dl_kwargs = {"drive_id": cand_drive} if cand_drive else {}
            try:
                await self.manager.node_download_model_files(
                    candidate, repository, resolved_revision, selected_files,
                    requested_revision,
                    **dl_kwargs,
                )
            except Exception as exc:
                failures.append(f"{candidate}: {exc}")
                continue
            for node_id in targets:
                if node_id == candidate:
                    continue
                tx_kwargs = {}
                if cand_drive:
                    tx_kwargs["source_drive_id"] = cand_drive
                dst_drive = drive_for(node_id)
                if dst_drive:
                    tx_kwargs["target_drive_id"] = dst_drive
                await self.manager.node_transfer_model_files(
                    candidate, node_id, repository, resolved_revision,
                    selected_files, requested_revision,
                    **tx_kwargs,
                )
            return
        raise RuntimeError(
            "no selected node could download the GGUF artifact: "
            + "; ".join(failures)
        )

    async def create_deployment(
        self, body: dict[str, Any], *, launch: bool = False,
        background: bool = False,
    ) -> dict[str, Any]:
        model = str(body.get("model") or "").strip()
        alias = str(body.get("alias") or model).strip()
        if not model:
            raise ValueError("model is required")
        if not alias:
            raise ValueError("alias is required")
        runtime = RuntimeKind(str(body.get("runtime") or "vllm"))
        kind = DeploymentKind(str(body.get("kind") or ("external" if body.get("base_url") else "managed")))
        settings = dict(body.get("settings") or {})
        if "sg_cpu_affinity" in settings:
            from manager import Manager
            affinity = Manager._normalized_sg_cpu_affinity(settings["sg_cpu_affinity"])
            if affinity and runtime is not RuntimeKind.SGLANG:
                raise ValueError("sg_cpu_affinity is only supported for SGLang")
            settings["sg_cpu_affinity"] = affinity
        # Runtime provenance is derived from the resolved launch input below;
        # callers cannot promote a local model to public benchmark evidence.
        settings.pop("model_source", None)
        # Saved argv persists in SQLite, so credential-bearing flags are
        # rejected at save time instead of failing (or leaking) at launch.
        self._reject_sensitive_launch_args(settings.get("extra_args"))
        environment = normalize_runtime_environment(
            settings.get("environment"), runtime.value,
        )
        if environment:
            settings["environment"] = environment
        else:
            settings.pop("environment", None)
        settings["runtime_file_mounts"] = normalize_runtime_file_mounts(
            settings.get("runtime_file_mounts"), runtime.value,
        )
        artifact = _optional_string(body.get("artifact") or settings.get("artifact"))
        quantization = canonical_quantization(
            body.get("quantization") or settings.get("quantization")
        )
        requested_node_ids = _requested_node_ids(body)
        deployment_mode = str(body.get("deployment_mode") or "").strip() or None
        if requested_node_ids is not None and kind is DeploymentKind.EXTERNAL:
            raise ValueError("node_ids are only supported for managed deployments")
        deployment_id = str(uuid.uuid4())
        # A launch can take minutes, but serializing creation is intentional:
        # alias uniqueness must be established before Docker is mutated.
        # Creation and rename both mutate the public selector namespace. Keep a
        # single lock order (create, then alias) so a long-running create cannot
        # deadlock with reconciliation and a rename cannot claim the alias while
        # creation is between its inventory check and durable persistence.
        async with self._deployment_create_lock, self._deployment_alias_lock:
            # Multiple profiles of one model are routine (TP2 and TP4, for
            # example), so records may share repository and served selectors;
            # start-time arbitration rejects conflicting live launches. Only
            # the display alias must be unique, and a taken alias is resolved
            # by suffixing instead of failing the request.
            alias = await self._next_available_deployment_alias(alias)
            await self._assert_deployment_alias_available(alias, deployment_id)
            launch_selector_warnings: list[str] = []
            if launch:
                # Create-with-launch is a start: a request id an already live
                # deployment serves is reported as a warning, not a block.
                # The collection and the launch registrations below share
                # this critical section, so a concurrent start cannot slip
                # between them.
                launch_selector_warnings = (
                    await self._deployment_selector_warnings({
                        "id": deployment_id, "alias": alias, "kind": kind.value,
                        "model": {"repository": model}, "settings": settings,
                    })
                )

            def with_selector_warnings(response: dict[str, Any]) -> dict[str, Any]:
                if launch_selector_warnings and isinstance(response, dict):
                    return {
                        **response,
                        "selector_warnings": list(launch_selector_warnings),
                    }
                return response
            artifact_is_local = False
            model_is_local_path = False
            artifact_homes: list[str] | None = None
            artifact_seed: str | None = None
            prepared_revision: str | None = None
            if (
                runtime in (RuntimeKind.LLAMA_CPP, RuntimeKind.NINFER)
                and kind is DeploymentKind.MANAGED
            ):
                artifact_homes, artifact_seed = self._llama_cpp_artifact_homes(
                    requested_node_ids, body,
                )
            if (
                runtime is RuntimeKind.NINFER
                and kind is DeploymentKind.MANAGED
                and not artifact
            ):
                # A bookmark without one is permanently unlaunchable: every
                # NInfer launch path requires the artifact reference.
                raise ValueError(
                    "NInfer managed deployments require a .ninfer artifact"
                )
            if (
                runtime in (RuntimeKind.LLAMA_CPP, RuntimeKind.NINFER)
                and kind is DeploymentKind.MANAGED
                and artifact
            ):
                # Classify the caller's raw artifact. A repo-relative Hub path
                # such as ~/quantized/model.gguf must not become controller-
                # local merely because the same path exists under its home,
                # while a genuine tilde reference is expanded and must name a
                # real file to count as controller-local.
                artifact_extensions = (
                    (".ninfer",) if runtime is RuntimeKind.NINFER
                    else (".gguf",)
                )
                artifact_label = (
                    "NInfer" if runtime is RuntimeKind.NINFER else "llama.cpp"
                )
                artifact_kind = (
                    ".ninfer" if runtime is RuntimeKind.NINFER else "GGUF"
                )
                try:
                    artifact_path = Path(artifact).expanduser()
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(
                        f"{artifact_label} managed deployments require an "
                        f"existing local {artifact_kind} artifact"
                    ) from exc
                if artifact_path.is_absolute():
                    if runtime is RuntimeKind.NINFER:
                        # NInfer launches always resolve the artifact through
                        # the cluster cache, and there is no controller-local
                        # NInfer launch path, so a local file could be saved
                        # but never started. Reject it at creation instead.
                        raise ValueError(
                            "NInfer managed deployments require a repo-relative "
                            "Hub .ninfer artifact"
                        )
                    if not artifact_path.is_file():
                        raise ValueError(
                            f"{artifact_label} managed deployments require an "
                            f"existing local {artifact_kind} artifact"
                        )
                    if artifact_homes and any(
                        node_id != LOCAL_NODE_ID for node_id in artifact_homes
                    ):
                        raise ValueError(
                            "local model artifact files live outside the cluster cache "
                            "and cannot be distributed; select the controller only or "
                            "use a repo-relative Hub artifact"
                        )
                    artifact_is_local = True
                    settings["model_source"] = "local"
                    # Persist the expanded absolute path so every later
                    # classification sees one unambiguous controller-local
                    # reference instead of a tilde shorthand.
                    artifact = str(artifact_path)
                else:
                    # A saved deployment only records the reference; the
                    # artifact is resolved (and downloaded if needed) at
                    # launch time.
                    self._validate_public_gguf_artifact(
                        model, artifact, quantization,
                        extensions=artifact_extensions,
                    )
                    if launch:
                        # Resolve the revision once: the hub-relative launch
                        # reference below must point at the exact snapshot
                        # this preparation downloads, even if the repository
                        # advances during the transfer.
                        if runtime is RuntimeKind.NINFER:
                            prepared_revision = await self._resolved_model_revision(
                                model,
                                _optional_string(body.get("revision")) or "main",
                            )
                        prepared = await self._prepare_public_gguf_artifact(
                            model, artifact,
                            _optional_string(body.get("revision")) or "main",
                            quantization,
                            home_node_ids=artifact_homes,
                            download_node_id=artifact_seed,
                            extensions=artifact_extensions,
                            resolved_revision=prepared_revision,
                        )
                        if runtime is not RuntimeKind.NINFER:
                            # NInfer keeps the repo-relative reference
                            # persisted: the prepared cache path is only
                            # meaningful on the node that downloaded it, and
                            # later launches must re-resolve the reference.
                            artifact = prepared
                        settings["model_source"] = "public_repository"
                if artifact_seed is not None:
                    settings["download_node_id"] = artifact_seed
                settings["artifact"] = artifact
                if quantization:
                    settings["quantization"] = quantization
            identity = ModelIdentity(
                repository=model, revision=_optional_string(body.get("revision")),
                artifact=artifact,
                quantization=quantization,
            )
            if (
                runtime in (RuntimeKind.TENSORFOLD, RuntimeKind.NINFER)
                and kind is DeploymentKind.MANAGED
                and identity.revision
            ):
                # TensorFold resolves its own checkpoint snapshot and has no
                # --revision flag; NInfer pins its snapshot inside the
                # prepared artifact path. Persisting a pin either engine
                # cannot honour would make the deployment claim a revision it
                # never loads. An external endpoint launches nothing here, so
                # its metadata stays untouched.
                engine_label = (
                    "TensorFold" if runtime is RuntimeKind.TENSORFOLD
                    else "NInfer"
                )
                raise ValueError(
                    f"{engine_label} deployments cannot pin a model revision"
                )
            if (
                runtime is RuntimeKind.STRATA
                and kind is DeploymentKind.MANAGED
                and identity.revision
            ):
                # Strata downloads its own pinned checkpoints inside the
                # container, so a SparkDeck revision pin cannot be honoured.
                raise ValueError(
                    "Strata deployments cannot pin a model revision"
                )
            deployment = Deployment(
                id=deployment_id, alias=alias, runtime=runtime, kind=kind,
                model=identity, settings=self._local_configuration(settings),
                base_url_set=bool(body.get("base_url")),
            )
            if kind is DeploymentKind.EXTERNAL:
                base_url = self._validate_base_url(body.get("base_url"))
                credential_ref = self._store_credential(deployment_id, body.get("api_key"))
                try:
                    self.store.add_deployment(deployment, base_url, credential_ref)
                except Exception:
                    self._delete_credential(deployment_id, credential_ref)
                    raise
                return with_selector_warnings(
                    self.store.deployment(deployment_id) or deployment.to_dict(),
                )

            if requested_node_ids is not None:
                if any(item != "local" for item in requested_node_ids):
                    # A path-backed model may live on a shared mount, so its
                    # per-node availability is verified at launch instead of
                    # rejecting remote nodes at save time.
                    if runtime is RuntimeKind.LLAMA_CPP and (
                        artifact_is_local
                        or (not artifact and _public_model_id(model) == "local-model")
                    ):
                        raise ValueError(
                            "local GGUF artifacts can only be saved for the controller node"
                        )
                selected = await self.manager.selected_cluster_nodes(requested_node_ids)
                mode = deployment_mode or (
                    "replicated" if len(requested_node_ids) > 1 else "single"
                )
                if mode not in _MODE_ALLOWLIST:
                    raise ValueError(
                        "deployment_mode must be single, sharded, replicated, "
                        "or grouped_sharded"
                    )
                if mode == "single" and len(requested_node_ids) != 1:
                    raise ValueError("single deployment requires exactly one node")
                if mode in {"sharded", "grouped_sharded"} and (
                    runtime in (
                        RuntimeKind.LLAMA_CPP,
                        RuntimeKind.NINFER, RuntimeKind.STRATA,
                    )
                ):
                    raise ValueError(
                        f"{runtime.value} deployments support single and "
                        "replicated layouts, not sharded"
                    )
                if mode == "grouped_sharded":
                    # Reject an unlaunchable topology at save time; Manager's
                    # preflight re-checks authoritatively at launch.
                    from manager import _grouped_sharded_topology

                    _, _ = _grouped_sharded_topology(
                        settings, len(requested_node_ids),
                    )
                if not launch:
                    # A saved deployment is a launch bookmark: persist the
                    # runtime, model, settings, and node preferences without
                    # mutating Docker or the cluster. Launch happens through
                    # the explicit start action.
                    deployment.desired_state = "stopped"
                    deployment.settings = self._local_configuration({
                        **settings,
                        "deployment_mode": mode,
                        "node_ids": requested_node_ids,
                    })
                    self.store.add_deployment(deployment, None, None)
                    result = self.store.deployment(deployment_id) or deployment.to_dict()
                    result.update({
                        "status": "saved",
                        "node_ids": requested_node_ids,
                        **self._saved_layout_contract({
                            "deployment_mode": mode,
                            "node_ids": requested_node_ids,
                        }, runtime.value),
                        "selected_nodes": [
                            self.manager.public_target_node(node) for node in selected
                        ],
                    })
                    return with_selector_warnings(result)
                ninfer_artifact = None
                if runtime is RuntimeKind.NINFER:
                    # Cluster members resolve the artifact from their own
                    # caches, so the immediate cluster launch carries the same
                    # cache-relative reference the saved-launch path derives —
                    # pinned to the revision preparation downloaded.
                    resolved_revision = prepared_revision or (
                        await self._resolved_model_revision(
                            model, identity.revision or "main",
                        )
                    )
                    ninfer_artifact = self._hub_relative_llama_artifact(
                        model, artifact, resolved_revision,
                        extensions=(".ninfer",),
                    )
                if any(item != LOCAL_NODE_ID for item in requested_node_ids):
                    # A container-only path (for example a snapshot below the
                    # image's HF_HOME) must keep Manager's cache bind flow;
                    # only a host-backed path is checked on the worker hosts.
                    await self._require_host_path_on_nodes(
                        model, settings, requested_node_ids,
                    )
                launch_body = self._cluster_launch_body(
                    runtime, model, alias, deployment_id, identity, settings,
                    requested_node_ids, mode, llama_artifact=None,
                    recipe_id=body.get("recipe_id"),
                    ninfer_artifact=ninfer_artifact,
                )
                if background:
                    return with_selector_warnings(
                        await self._begin_cluster_deployment(
                            deployment, settings, mode, requested_node_ids,
                            selected, launch_body,
                        ),
                    )
                try:
                    cluster = await self.manager.create_deployment(launch_body)
                except Exception:
                    await self._recover_failed_cluster_launch(
                        deployment, settings, mode, requested_node_ids,
                    )
                    raise
                manager_id = cluster.get("id")
                members = cluster.get("members") or []
                primary = members[0] if members else {}
                deployment.container_name = primary.get("container_name")
                deployment.settings = self._local_configuration({
                    **settings,
                    "deployment_mode": mode,
                    "node_ids": requested_node_ids,
                    "manager_deployment_id": manager_id,
                    "model_source": cluster.get("model_source") or "unknown",
                })
                port = cluster.get("api_port")
                if not manager_id or not deployment.container_name or not port:
                    await self._recover_failed_cluster_launch(
                        deployment, settings, mode, requested_node_ids,
                    )
                    raise RuntimeError("cluster runtime launched without a discoverable endpoint")
                try:
                    self.store.add_deployment(
                        deployment, f"http://127.0.0.1:{int(port)}", None
                    )
                except Exception:
                    await self.manager.deployment_action(manager_id, "remove")
                    raise
                result = self.store.deployment(deployment_id) or deployment.to_dict()
                result.update({
                    "status": _deployment_status(cluster.get("status")),
                    "port": int(port),
                    "node_ids": requested_node_ids,
                    "selected_nodes": [
                        self.manager.public_target_node(node) for node in selected
                    ],
                })
                return with_selector_warnings(result)

            if not launch:
                # Controller-local bookmark without saved node preferences.
                # Everything about the record stays editable until the start
                # action launches it.
                deployment.desired_state = "stopped"
                self.store.add_deployment(deployment, None, None)
                result = self.store.deployment(deployment_id) or deployment.to_dict()
                result.update({"status": "saved"})
                return with_selector_warnings(result)

            adapter = self.registry.get(runtime)
            if runtime is RuntimeKind.NINFER:
                # The NInfer bridge launches through Manager's cluster
                # container path, which resolves the artifact against the
                # node's Hugging Face cache. Forward the prepared
                # cache-relative reference instead of the raw repository
                # filename so the launch can resolve it.
                raw_artifact = _optional_string(body.get("artifact")) or ""
                resolved_revision = prepared_revision or (
                    await self._resolved_model_revision(
                        model, identity.revision or "main",
                    )
                )
                settings = {
                    **settings,
                    "ninfer_artifact": self._hub_relative_llama_artifact(
                        model, raw_artifact, resolved_revision,
                        extensions=(".ninfer",),
                    ),
                }
            cleanup_name = safe_container_name(alias, deployment_id)
            # Persist ownership before Docker is mutated. If launch succeeds,
            # the record is filled with the discovered endpoint below. If
            # launch or cleanup fails, onboarding still has a durable signal
            # that this controller may own a managed workload.
            deployment.container_name = cleanup_name
            launch_complete = asyncio.Event()
            self._deployment_launches.setdefault(deployment_id, launch_complete)
            try:
                self.store.add_deployment(deployment, None, None)
                try:
                    launched = await launch_managed_container(
                        self.manager, adapter, deployment_id, alias, model,
                        {
                            **settings,
                            "artifact": identity.artifact,
                            "revision": identity.revision,
                        },
                    )
                    deployment.container_name = launched.get("name")
                    deployment.settings = self._local_configuration({
                        **settings,
                        "model_source": (
                            settings.get("model_source")
                            or launched.get("model_source")
                            or "unknown"
                        ),
                    })
                    port = launched.get("port")
                    if not deployment.container_name or not port:
                        raise RuntimeError(
                            "runtime launched without a discoverable container endpoint"
                        )
                    cleanup_name = deployment.container_name
                    self.store.update_managed_routing(
                        deployment.id, deployment.settings, deployment.container_name,
                        f"http://127.0.0.1:{int(port)}",
                    )
                except Exception:
                    cleaned = False
                    try:
                        await self.manager.remove_container(cleanup_name)
                        cleaned = True
                    except Exception as cleanup_error:
                        cleaned = _is_missing_container_error(cleanup_error)
                    if cleaned:
                        self.store.delete_deployment(deployment_id)
                    raise
                result = self.store.deployment(deployment_id) or deployment.to_dict()
                result.update({
                    "status": launched.get("status", "running"), "port": int(port),
                })
                return with_selector_warnings(result)
            finally:
                launch_complete.set()
                self._deployment_launches.pop(deployment_id, None)

    def _cluster_launch_body(
        self, runtime: RuntimeKind, model: str, alias: str, deployment_id: str,
        identity: ModelIdentity, settings: dict[str, Any],
        node_ids: list[str], mode: str, llama_artifact: str | None,
        recipe_id: Any = None, ninfer_artifact: str | None = None,
    ) -> dict[str, Any]:
        """Translate saved launch settings into a Manager cluster launch."""
        extra_args = list(settings.get("extra_args") or [])
        if runtime is RuntimeKind.VLLM:
            for key, flag in (
                ("tensor_parallel_size", "--tensor-parallel-size"),
                ("pipeline_parallel_size", "--pipeline-parallel-size"),
                ("quantization", "--quantization"),
                ("dtype", "--dtype"),
            ):
                if settings.get(key) is not None:
                    extra_args += [flag, str(settings[key])]
            context_length = settings.get("max_model_len") or settings.get("context_length")
            if context_length is not None:
                extra_args += ["--max-model-len", str(context_length)]
        if runtime is RuntimeKind.LAYA:
            # The cluster path carries a launch as argv, so Laya's typed
            # settings have to become flags here. Without this they are saved
            # and then silently dropped: a deployment asking for ``cpu`` would
            # still let the server select CUDA on its own.
            for key, flag in (
                ("device", "--device"),
                ("max_concurrency", "--max-concurrency"),
                ("served_model", "--served-model-name"),
            ):
                value = settings.get(key)
                if value is not None and str(value).strip():
                    extra_args += [flag, str(value)]
        if runtime is RuntimeKind.TENSORFOLD:
            # The cluster path carries a launch as argv, so TensorFold's typed
            # settings have to become flags here too. Without this a saved
            # context length is silently dropped at launch.
            context_length = (
                settings.get("context_length") or settings.get("context_window")
            )
            if context_length is not None:
                extra_args += ["--context", str(context_length)]
            if settings.get("thinking") is False:
                extra_args += ["--no-thinking"]
        if runtime is RuntimeKind.NINFER:
            # The cluster path carries a launch as argv, so NInfer's typed
            # settings have to become flags here too. Without this a saved
            # context length or admission limit is silently dropped at launch.
            context_length = (
                settings.get("context_length") or settings.get("context_window")
            )
            if context_length is not None:
                extra_args += ["--max-context", str(context_length)]
            if settings.get("max_concurrency") is not None:
                extra_args += [
                    "--max-concurrency", str(settings["max_concurrency"]),
                ]
            if settings.get("thinking") is False:
                extra_args += ["--no-thinking"]
        if identity.revision and runtime not in (
            RuntimeKind.LLAMA_CPP, RuntimeKind.TENSORFOLD, RuntimeKind.NINFER,
            RuntimeKind.STRATA,
        ):
            # Llama.cpp and NInfer pin their revisions inside the cache-
            # relative artifact reference; an unknown --revision flag would
            # break their servers. TensorFold resolves the checkpoint itself
            # and has no --revision flag, so a pinned revision cannot be
            # forwarded there either.
            extra_args += ["--revision", identity.revision]
        launch_body = {
            **settings,
            "model": model,
            "deployment_name": alias,
            "engine": runtime.value,
            "deployment_mode": mode,
            "node_ids": node_ids,
            "extra_args": extra_args,
            "managed_by": "sparkdeck",
            "sparkdeck_record_id": deployment_id,
            "recipe_id": recipe_id,
        }
        if runtime is RuntimeKind.SGLANG:
            launch_body.update({
                "sg_tp_size": settings.get("tensor_parallel_size"),
                "sg_context_length": settings.get("context_length"),
                "sg_max_running_requests": settings.get("max_running_requests"),
                "sg_mem_fraction": settings.get("mem_fraction_static"),
            })
            if (
                settings.get("data_parallel_size") is not None
                and not any(
                    str(arg) == "--dp-size"
                    or str(arg).startswith("--dp-size=")
                    for arg in launch_body["extra_args"]
                )
            ):
                launch_body["extra_args"] += [
                    "--dp-size", str(settings["data_parallel_size"]),
                ]
            if settings.get("quantization") is not None:
                launch_body["extra_args"] += [
                    "--quantization", str(settings["quantization"]),
                ]
        if runtime is RuntimeKind.LLAMA_CPP:
            launch_body.update({
                "llama_artifact": llama_artifact,
                "llama_context_length": settings.get("context_length"),
                "llama_parallel_slots": settings.get("parallel_slots"),
                "llama_gpu_layers": settings.get("gpu_layers"),
            })
        if runtime is RuntimeKind.NINFER:
            launch_body["ninfer_artifact"] = ninfer_artifact
        if runtime is RuntimeKind.STRATA:
            controls = settings.get("launch_controls") or {}
            environment = settings.get("environment")
            # A never-started bookmark persists the KV dropdown and the
            # served model name under launch_controls rather than as
            # environment variables, so both must be projected here or the
            # launch silently drops them.
            if "served_model_name" in controls:
                environment = apply_strata_launch_controls(
                    environment,
                    {"served_model_name": controls.get("served_model_name")},
                )
            # Strata's cluster launch configures the engine through the
            # container environment, so the typed context length has to
            # become the CONTEXT variable here; without this a saved context
            # window would be silently dropped at launch.
            launch_body["environment"] = strata_launch_environment(
                environment,
                settings.get("context_length") or settings.get("context_window"),
                settings.get("kv_cache_dtype") or controls.get("kv_cache_dtype"),
            )
        return launch_body

    def _saved_deployment_controller_only(
        self, runtime: RuntimeKind, model: str, artifact: str | None,
    ) -> bool:
        """True when the saved model can only ever run on the controller."""
        if runtime is not RuntimeKind.LLAMA_CPP:
            return False
        resolve_local = getattr(self.manager, "_resolve_local_path", None)
        if resolve_local and resolve_local(model):
            return True
        if artifact:
            return _artifact_is_controller_local(artifact)
        return _public_model_id(model) == "local-model"

    async def _launch_saved_deployment(
        self, deployment: dict[str, Any], node_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Launch a saved deployment bookmark for the first time."""
        model = str((deployment.get("model") or {}).get("repository") or "")
        stored_model = deployment.get("model") or {}
        record = Deployment(
            id=deployment["id"],
            alias=deployment["alias"],
            runtime=RuntimeKind(str(deployment["runtime"])),
            kind=DeploymentKind(str(deployment["kind"])),
            model=ModelIdentity(
                repository=model,
                revision=_optional_string(stored_model.get("revision")),
                artifact=_optional_string(stored_model.get("artifact")),
                quantization=_optional_string(stored_model.get("quantization")),
            ),
            settings=dict(deployment.get("settings") or {}),
        )
        settings = record.settings
        artifact = str(record.model.artifact or settings.get("artifact") or "")
        if self._saved_deployment_controller_only(record.runtime, model, artifact):
            if any(item != "local" for item in node_ids or []):
                raise ValueError(
                    "controller-local model artifacts can only run on the controller node"
                )
            return await self._launch_controller_llama_deployment(
                record, settings, model, artifact,
            )
        if (
            record.runtime is RuntimeKind.LLAMA_CPP
            and not node_ids and not settings.get("node_ids")
        ):
            # No node preferences were saved: keep the llama.cpp bookmark
            # controller-local, matching deployments saved before node
            # preferences existed. Its GGUF is prepared on the controller.
            return await self._launch_controller_llama_deployment(
                record, settings, model, artifact,
            )
        return await self._launch_cluster_record(
            record, settings, model, artifact, node_ids,
        )

    async def _launch_controller_llama_deployment(
        self, record: Deployment, settings: dict[str, Any],
        model: str, artifact: str,
    ) -> dict[str, Any]:
        """Run a controller-local llama.cpp bookmark as a standalone container."""
        deployment_id = record.id
        adapter = self.registry.get(record.runtime)
        launch_settings = dict(settings)
        if artifact and not _artifact_is_controller_local(artifact):
            # Resolve (downloading if needed) the public GGUF on the controller.
            launch_settings["artifact"] = await self._prepare_public_gguf_artifact(
                model, artifact,
                record.model.revision or "main",
                record.model.quantization,
            )
        elif not artifact:
            raise ValueError("llama.cpp deployments require a GGUF artifact")
        cleanup_name = safe_container_name(record.alias, deployment_id)
        record.container_name = cleanup_name
        launch_complete = asyncio.Event()
        # deployment_action registered the in-flight marker before calling
        # this launch; reuse it so waiters hold the same event object.
        self._deployment_launches.setdefault(deployment_id, launch_complete)
        try:
            launched = await launch_managed_container(
                self.manager, adapter, deployment_id, record.alias, model,
                {
                    **launch_settings,
                    "artifact": launch_settings.get("artifact") or artifact,
                    "revision": record.model.revision,
                },
            )
            record.container_name = launched.get("name")
            record.settings = self._local_configuration({
                **settings,
                "artifact": launch_settings.get("artifact") or artifact,
                "model_source": (
                    settings.get("model_source")
                    or launched.get("model_source")
                    or "unknown"
                ),
            })
            port = launched.get("port")
            if not record.container_name or not port:
                raise RuntimeError(
                    "runtime launched without a discoverable container endpoint"
                )
            self.store.update_managed_routing(
                record.id, record.settings, record.container_name,
                f"http://127.0.0.1:{int(port)}",
            )
        except Exception:
            try:
                await self.manager.remove_container(cleanup_name)
            except Exception as cleanup_error:
                if not _is_missing_container_error(cleanup_error):
                    raise
            raise
        finally:
            launch_complete.set()
            self._deployment_launches.pop(deployment_id, None)
        self.store.update_desired_state(deployment_id, "running")
        current = self.store.deployment(deployment_id) or record.to_dict()
        current.update({
            "status": launched.get("status", "running"), "port": int(port),
        })
        return current

    async def _launch_cluster_record(
        self, record: Deployment, settings: dict[str, Any],
        model: str, artifact: str, node_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Launch a saved deployment as a Manager cluster on the given nodes."""
        saved_nodes = [
            str(item).strip() for item in settings.get("node_ids") or []
            if str(item).strip()
        ]
        selected_ids = list(node_ids) if node_ids else (saved_nodes or ["local"])
        selected_ids = list(dict.fromkeys(selected_ids))
        selected = await self.manager.selected_cluster_nodes(selected_ids)
        mode = str(settings.get("deployment_mode") or "").strip() or (
            "replicated" if len(selected_ids) > 1 else "single"
        )
        if mode == "single" and len(selected_ids) != 1:
            raise ValueError("single deployment requires exactly one node")
        if mode == "sharded" and record.runtime in (
            RuntimeKind.LLAMA_CPP, RuntimeKind.NINFER,
            RuntimeKind.STRATA,
        ):
            raise ValueError(
                f"{record.runtime.value} deployments support single and "
                "replicated layouts, not sharded"
            )
        if record.runtime.value in _CACHE_EXTERNAL_RUNTIMES:
            # TensorFold path bookmarks can now target remote nodes; their
            # weights resolve outside the cache inventory, so revalidate the
            # host directory on every member before Manager persists a
            # topology that contains an unreadable rank.
            await self._require_host_path_on_nodes(model, settings, selected_ids)
        deployment_dict = record.to_dict()
        deployment_dict["settings"] = settings
        if record.runtime.value not in _CACHE_EXTERNAL_RUNTIMES:
            cached_revision = await self._validate_start_selection(
                deployment_dict, selected_ids, settings,
            )
            if cached_revision:
                settings = {
                    **settings,
                    "extra_args": [
                        *(settings.get("extra_args") or []),
                        "--revision", cached_revision,
                    ],
                }
        llama_artifact = None
        if record.runtime is RuntimeKind.LLAMA_CPP:
            if not artifact:
                raise ValueError("llama.cpp deployments require a GGUF artifact")
            prepared = _optional_string(settings.get("prepared_revision"))
            if prepared and re.fullmatch(r"[0-9a-f]{40}", prepared):
                # Reuse the exact snapshot weight preparation resolved so a
                # repository update cannot invalidate a just-prepared launch.
                resolved_revision = prepared
            else:
                resolved_revision = await self._resolved_model_revision(
                    model, record.model.revision or "main",
                )
            llama_artifact = self._hub_relative_llama_artifact(
                model, artifact, resolved_revision,
            )
        ninfer_artifact = None
        if record.runtime is RuntimeKind.NINFER:
            if not artifact:
                raise ValueError("NInfer deployments require a .ninfer artifact")
            prepared = _optional_string(settings.get("prepared_revision"))
            if prepared and re.fullmatch(r"[0-9a-f]{40}", prepared):
                # Reuse the exact snapshot the artifact preparation resolved
                # so a repository update cannot invalidate a just-prepared
                # launch.
                resolved_revision = prepared
            else:
                resolved_revision = await self._resolved_model_revision(
                    model, record.model.revision or "main",
                )
            ninfer_artifact = self._hub_relative_llama_artifact(
                model, artifact, resolved_revision, extensions=(".ninfer",),
            )
        launch_body = self._cluster_launch_body(
            record.runtime, model, record.alias, record.id, record.model,
            settings, selected_ids, mode, llama_artifact=llama_artifact,
            ninfer_artifact=ninfer_artifact,
        )
        try:
            cluster = await self.manager.create_deployment(launch_body)
        except Exception:
            await self._recover_failed_cluster_launch(
                record, settings, mode, selected_ids,
            )
            raise
        self._link_cluster_record(record, settings, mode, selected_ids, cluster)
        self.store.update_desired_state(record.id, "running")
        current = self.store.deployment(record.id) or record.to_dict()
        current.update({
            "status": _deployment_status(cluster.get("status")),
            "port": cluster.get("api_port"),
            "node_ids": selected_ids,
            "selected_nodes": [
                self.manager.public_target_node(node) for node in selected
            ],
        })
        return current

    def _link_cluster_record(
        self, deployment: Deployment, settings: dict[str, Any], mode: str,
        node_ids: list[str], cluster: dict[str, Any],
    ) -> None:
        """Persist the public record's route to a durable Manager launch."""
        members = cluster.get("members") or []
        primary = members[0] if members else {}
        deployment.container_name = primary.get("container_name")
        deployment.settings = self._local_configuration({
            **settings,
            "deployment_mode": mode,
            "node_ids": node_ids,
            "manager_deployment_id": cluster.get("id"),
            "model_source": cluster.get("model_source") or "unknown",
        })
        port = cluster.get("api_port")
        self.store.update_managed_routing(
            deployment.id,
            deployment.settings,
            deployment.container_name,
            f"http://127.0.0.1:{int(port)}" if port else None,
        )

    async def _begin_cluster_deployment(
        self, deployment: Deployment, settings: dict[str, Any], mode: str,
        node_ids: list[str], selected: list[dict[str, Any]],
        launch_body: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist a public card, then continue the slow launch in background."""
        launch_complete = asyncio.Event()
        self.store.add_deployment(deployment, None, None)
        self._deployment_launches.setdefault(deployment.id, launch_complete)
        persisted = asyncio.get_running_loop().create_future()

        def consume_persisted_error(future: asyncio.Future) -> None:
            if not future.cancelled():
                future.exception()

        persisted.add_done_callback(consume_persisted_error)

        async def launch() -> None:
            try:
                cluster = await self.manager.create_deployment(
                    launch_body, launch_persisted=persisted,
                )
                self._link_cluster_record(
                    deployment, settings, mode, node_ids, cluster,
                )
            except BaseException as exc:
                # Manager persists node-specific launch failures. Once linked,
                # retaining the SQLite row makes that diagnostic durable and
                # visible in Deployments. A preflight failure is handled by
                # the foreground waiter below before any response is returned.
                linked = any(
                    item.get("sparkdeck_record_id") == deployment.id
                    for item in getattr(self.manager, "deployments", [])
                    if isinstance(item, dict)
                )
                if not linked:
                    self.store.delete_deployment(deployment.id)
                if not isinstance(exc, asyncio.CancelledError):
                    logger.error("Deployment %s launch failed: %s", deployment.alias, exc)
            finally:
                launch_complete.set()
                self._deployment_launches.pop(deployment.id, None)
                self._deployment_launch_tasks.pop(deployment.id, None)

        task = asyncio.create_task(
            launch(), name=f"sparkdeck-deploy-{deployment.id}",
        )
        self._deployment_launch_tasks[deployment.id] = task
        try:
            cluster = await asyncio.shield(persisted)
        except asyncio.CancelledError:
            # The accepted operation belongs to the service, not the client
            # connection. Keep the public row and retained launch task alive.
            raise
        except BaseException:
            await task
            raise

        self._link_cluster_record(
            deployment, settings, mode, node_ids, cluster,
        )
        result = self.store.deployment(deployment.id) or deployment.to_dict()
        result.update({
            "status": "starting",
            "port": cluster.get("api_port"),
            "node_ids": node_ids,
            "selected_nodes": [
                self.manager.public_target_node(node) for node in selected
            ],
            **_deployment_launch_progress(cluster),
        })
        return result

    async def _recover_failed_cluster_launch(
        self, deployment: Deployment, settings: dict[str, Any],
        mode: str, node_ids: list[str],
    ) -> None:
        """Remove, or durably adopt, a Manager record created before failure."""
        failed = next(
            (
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict)
                and item.get("sparkdeck_record_id") == deployment.id
            ),
            None,
        )
        if not failed or not failed.get("id"):
            return
        try:
            removed = await self.manager.deployment_action(failed["id"], "remove")
            if removed.get("ok"):
                return
        except Exception:
            pass

        # If cleanup cannot reach every selected node, retain an actionable
        # SparkDeck record instead of leaving an invisible Manager orphan.
        members = failed.get("members") or []
        primary = members[0] if members else {}
        deployment.container_name = primary.get("container_name")
        deployment.settings = self._local_configuration({
            **settings,
            "deployment_mode": mode,
            "node_ids": node_ids,
            "manager_deployment_id": failed["id"],
        })
        try:
            port = failed.get("api_port")
            self.store.add_deployment(
                deployment,
                f"http://127.0.0.1:{int(port)}" if port else None,
                None,
            )
        except Exception:
            # A saved deployment already owns its SQLite row; adopt the failed
            # Manager record into it so the diagnostic stays reachable.
            try:
                self.store.update_managed_routing(
                    deployment.id, deployment.settings,
                    deployment.container_name,
                    f"http://127.0.0.1:{int(port)}" if port else None,
                )
            except Exception:
                # Preserve the original launch error. Manager still retains
                # its diagnostic record if even local SQLite adoption fails.
                pass

    def _persisted_revision(self, launch_settings: Any) -> str | None:
        """Revision pinned in the persisted launch args, if any."""
        contract_fn = getattr(self.manager, "recipe_deployment_contract", None)
        if not contract_fn:
            return None
        try:
            contract = contract_fn(launch_settings or {})
        except Exception:
            return None
        if not isinstance(contract, dict):
            return None
        value = contract.get("model_revision")
        return str(value).strip() if isinstance(value, str) and value.strip() else None

    def _owning_cluster_deployment(self, container_name: str | None) -> dict[str, Any] | None:
        """Return the managed cluster deployment a container is a rank of."""
        if not container_name:
            return None
        return next(
            (
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id")
                and any(
                    isinstance(member, dict)
                    and member.get("container_name") == container_name
                    for member in (item.get("members") or [])
                )
            ),
            None,
        )

    def _layout_contract(self, launch_settings: Any) -> dict[str, Any]:
        """Best-effort persisted layout for a cluster deployment.

        Returns the layout and revision fields the Models picker must enforce
        when the manager can derive them from persisted launch settings;
        callers fall back to their own defaults when absent.
        """
        contract_fn = getattr(self.manager, "recipe_deployment_contract", None)
        if not contract_fn:
            return {}
        try:
            contract = contract_fn(launch_settings or {})
        except Exception:
            return {}
        if not isinstance(contract, dict):
            return {}
        result: dict[str, Any] = {}
        if isinstance(contract.get("deployment_mode"), str):
            result["deployment_mode"] = contract["deployment_mode"]
        count = contract.get("required_node_count")
        if isinstance(count, int) and not isinstance(count, bool):
            result["required_node_count"] = count
        # Nodes one additional engine group occupies: the per-group TP for a
        # grouped-sharded deployment, the whole saved group for sharded. The
        # start-another-deployment picker requires exactly this many free
        # nodes.
        if contract.get("deployment_mode") == "grouped_sharded":
            tensor = contract.get("tensor_parallel_size")
            if isinstance(tensor, int) and not isinstance(tensor, bool) and tensor > 0:
                result["instance_node_count"] = tensor
        elif contract.get("deployment_mode") == "sharded":
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                result["instance_node_count"] = count
            if (launch_settings or {}).get("engine", "vllm") in {"vllm", "sglang"}:
                result["parallel_rank_count"] = (
                    contract.get("tensor_parallel_size", 1)
                    * contract.get("pipeline_parallel_size", 1)
                )
        revision = contract.get("model_revision")
        if isinstance(revision, str) and revision.strip():
            result["model_revision"] = revision.strip()
        return result

    def _normalized_start_selection(
        self, launch_settings: Any, node_ids: list[str],
    ) -> list[str]:
        """Enforce the saved topology before Manager removes existing ranks."""
        selected = list(node_ids)
        if len(set(selected)) != len(selected):
            raise ValueError("node_ids must not contain duplicates")
        contract = self._layout_contract(launch_settings)
        required = contract.get("required_node_count")
        ranks = contract.get("parallel_rank_count")
        if (
            contract.get("deployment_mode") == "sharded"
            and isinstance(ranks, int) and ranks > 1
        ):
            # Saved hosts are a preference, not a cap on TP/PP placement.
            # Manager preflight checks the actual GPUs per selected host
            # before replacing any existing ranks.
            if len(selected) < 2 or ranks % len(selected):
                raise ValueError(
                    f"{ranks} parallel GPU ranks must divide evenly across "
                    "at least two selected nodes"
                )
            return selected
        if required is not None and len(selected) != required:
            raise ValueError(
                f"this deployment requires exactly {required} node(s)"
            )
        return selected

    def _resolved_local_path(self, model: str) -> str | None:
        """Resolve *model* to a host directory on the controller, if it is one.

        Container-internal cache paths such as ``/cache/models/...`` start
        with a slash but are not host paths; Manager's resolver is the
        authority that separates the two.
        """
        resolve_local = getattr(self.manager, "_resolve_local_path", None)
        if not callable(resolve_local) or not model:
            return None
        try:
            return resolve_local(model)
        except Exception:
            return None

    async def _local_path_available(self, node_id: str, model: str) -> bool:
        """Whether *model* resolves to a directory on one selected node."""
        if node_id == LOCAL_NODE_ID:
            resolved = await asyncio.to_thread(self._resolved_local_path, model)
            return resolved is not None
        check = getattr(self.manager, "node_has_local_path", None)
        if not callable(check):
            return False
        try:
            return bool(await check(node_id, model))
        except Exception:
            return False

    async def _local_path_availability(
        self, model: str, node_ids: list[str],
    ) -> dict[str, bool]:
        """Probe every selected node for one host model directory."""
        results = await asyncio.gather(
            *(self._local_path_available(node_id, model) for node_id in node_ids),
        )
        return dict(zip(node_ids, results))

    async def _require_local_path_on_nodes(
        self, model: str, node_ids: list[str],
    ) -> None:
        availability = await self._local_path_availability(model, node_ids)
        missing = [
            node_id for node_id, available in availability.items()
            if not available
        ]
        if missing:
            raise ValueError(
                "local model path is not available on selected node(s): "
                + ", ".join(missing)
            )

    async def _require_host_path_on_nodes(
        self, model: str, settings: dict[str, Any] | None,
        node_ids: list[str],
    ) -> None:
        """Reject a host-backed path model missing from a selected node.

        Container-internal cache paths are left to Manager's cache bind flow.
        """
        if not _is_path_reference(model):
            return
        availability = await self._local_path_availability(model, node_ids)
        if not self._path_is_host_backed(model, settings, availability):
            return
        missing = [
            node_id for node_id, available in availability.items()
            if not available
        ]
        if missing:
            raise ValueError(
                "local model path is not available on selected node(s): "
                + ", ".join(missing)
            )

    @staticmethod
    def _declares_local_model(settings: dict[str, Any] | None) -> bool:
        """Whether the record was persisted as a host-path model."""
        return str((settings or {}).get("model_source") or "") == "local"

    def _path_is_host_backed(
        self, model: str, settings: dict[str, Any] | None,
        availability: dict[str, bool],
    ) -> bool:
        """Whether a syntactic path names a host directory, not a cache path.

        Container-internal cache paths also look like paths, so only a
        controller mount, a persisted local classification, or a selected
        node exposing the directory promotes the model to the host-path flow.
        """
        return (
            self._resolved_local_path(model) is not None
            or self._declares_local_model(settings)
            or any(availability.values())
        )

    async def _validate_start_path_members(
        self, deployment: dict[str, Any], cluster: dict[str, Any] | None,
        instance: int | None,
    ) -> None:
        """Verify a path model on the fixed nodes an instance start will use.

        Grouped-sharded instance actions dispatch without an explicit node
        selection, so the saved members are the authoritative targets.
        """
        repository = str((deployment.get("model") or {}).get("repository") or "")
        if not _is_path_reference(repository):
            return
        node_ids: list[str] = []
        for member in (cluster or {}).get("members") or []:
            if not isinstance(member, dict) or not member.get("node_id"):
                continue
            if instance is not None:
                try:
                    member_instance = int(member.get("instance_id") or 0)
                except (TypeError, ValueError):
                    member_instance = 0
                if member_instance != instance:
                    continue
            node_ids.append(str(member["node_id"]))
        if not node_ids:
            node_ids = [
                str(item) for item in
                (deployment.get("settings") or {}).get("node_ids") or []
                if str(item).strip()
            ]
        node_ids = list(dict.fromkeys(node_ids))
        if not node_ids:
            return
        await self._require_host_path_on_nodes(
            repository, deployment.get("settings"), node_ids,
        )

    async def _validate_start_selection(
        self, deployment: dict[str, Any], node_ids: list[str],
        launch_settings: dict[str, Any] | None,
    ) -> str | None:
        """Validate weights and select an immutable cached default when unpinned."""
        repository = str((deployment.get("model") or {}).get("repository") or "")
        settings = deployment.get("settings") or {}
        is_llama = deployment.get("runtime") == RuntimeKind.LLAMA_CPP.value
        availability: dict[str, bool] | None = None
        is_local_path = False
        if _is_path_reference(repository):
            if is_llama:
                is_local_path = self._resolved_local_path(repository) is not None
            else:
                # A syntactic path is host-backed when the controller mounts
                # it, the record was already classified as local, or any
                # selected worker exposes it. A container-internal cache path
                # matches none of those and keeps the cache/artifact flow.
                availability = await self._local_path_availability(
                    repository, node_ids,
                )
                is_local_path = self._path_is_host_backed(
                    repository, settings, availability,
                )
        # llama.cpp GGUFs that live in a node's Hugging Face cache run on any
        # prepared node; only artifacts at absolute controller-local paths are
        # pinned to the controller.
        artifact = str(
            (deployment.get("model") or {}).get("artifact")
            or (deployment.get("settings") or {}).get("artifact")
            or ""
        )
        controller_artifact = (
            deployment.get("runtime") == RuntimeKind.LLAMA_CPP.value
            and (not artifact or _artifact_is_controller_local(artifact))
        )
        if controller_artifact and any(item != "local" for item in node_ids):
            raise ValueError(
                "llama.cpp model artifacts can only run on the controller node"
            )
        if is_local_path:
            if is_llama and any(item != "local" for item in node_ids):
                raise ValueError(
                    "controller-local model paths can only run on the controller node"
                )
            # A path may be a shared NAS mount present on several nodes, so
            # verify it on every selected host instead of assuming controller
            # locality. There are no cache weights or revision to resolve.
            if availability is None:
                availability = await self._local_path_availability(
                    repository, node_ids,
                )
            missing = [
                node_id for node_id, available in availability.items()
                if not available
            ]
            if missing:
                raise ValueError(
                    "local model path is not available on selected node(s): "
                    + ", ".join(missing)
                )
            return None
        if controller_artifact or not repository:
            return
        # A recipe-launched cluster pins its revision in the persisted launch
        # args, not in the deployment identity — prefer that when present.
        revision = (
            (deployment.get("model") or {}).get("revision")
            or self._persisted_revision(launch_settings)
        )
        if deployment.get("runtime") == RuntimeKind.LLAMA_CPP.value:
            # GGUF selection owns its cache-relative artifact revision and
            # llama-server has no --revision flag. Preserve that contract.
            revision = revision or "main"
        if deployment.get("runtime") == RuntimeKind.NINFER.value and artifact:
            # A selective .ninfer download leaves the repository snapshot
            # deliberately partial, so whole-repository completeness is the
            # wrong readiness signal: the selected artifact file is what the
            # launch resolves, and each node must hold it at the resolved
            # revision. The persisted launch reference is what Manager
            # relaunches with, so a mutable bookmark revision must not
            # validate a snapshot the replacement will never load.
            stored = str(
                (launch_settings or {}).get("ninfer_artifact") or artifact
            )
            relative, pinned = self._clone_llama_artifact_identity(
                repository, stored, extensions=(".ninfer",),
            )
            if relative is None:
                return None
            relative_path = self._validate_public_gguf_artifact(
                repository, relative, None, extensions=(".ninfer",),
            )
            if pinned and re.fullmatch(r"[0-9a-fA-F]{40}", pinned):
                # An already-pinned snapshot needs no Hub round-trip.
                resolved = pinned.lower()
            else:
                resolved = await self._resolved_model_revision(
                    repository, revision or "main",
                )
            presence = getattr(self.manager, "node_has_model_files", None)
            if not callable(presence):
                # Without the per-file presence endpoint the inventory check
                # below cannot see a selective snapshot; fail with the same
                # contract instead of silently starting without weights.
                raise ValueError(
                    "selected node(s) cannot verify the cached .ninfer "
                    "artifact; update their SparkDeck agent"
                )
            missing = []
            for node_id in node_ids:
                try:
                    has_files = await presence(
                        node_id, repository, resolved,
                        [relative_path.as_posix()],
                    )
                except Exception:
                    has_files = False
                if not has_files:
                    missing.append(node_id)
            if missing:
                raise ValueError(
                    "model weights are not available on selected node(s): "
                    + ", ".join(missing)
                )
            # NInfer renders no revision flag: ``ninfer-serve <artifact>``
            # receives the saved extra_args verbatim, and the artifact
            # reference is what fixes the snapshot the relaunch loads.
            # Returning the resolved revision would ask Manager to pin a
            # --revision flag this runtime cannot honour.
            return None
        if deployment.get("runtime") == RuntimeKind.LLAMA_CPP.value:
            # A selective GGUF download leaves the repository snapshot
            # deliberately partial, so whole-repository completeness is the
            # wrong readiness signal: the selected shard set is what the
            # launch resolves, and each node must hold every file. The
            # persisted artifact is a repo-relative bookmark before the first
            # launch and a hub-relative cache reference afterwards, so both
            # forms normalize to the same file set. Returning no revision
            # keeps llama-server's artifact reference authoritative (it
            # embeds the resolved snapshot path and has no --revision flag).
            # A controller-local artifact has nothing to verify here; remote
            # selections of one are already rejected above. The persisted
            # launch reference (``llama_artifact``) is what Manager actually
            # relaunches with, so it wins over the record's bookmark value:
            # a mutable ``main`` advancing must not validate a snapshot the
            # replacement will never load.
            stored = str(
                (launch_settings or {}).get("llama_artifact")
                or (deployment.get("model") or {}).get("artifact")
                or (deployment.get("settings") or {}).get("artifact")
                or ""
            )
            relative, pinned = self._clone_llama_artifact_identity(
                repository, stored,
            )
            if relative is None:
                return None
            files = self._expand_gguf_shard_files(
                self._validate_public_gguf_artifact(repository, relative, None),
            )
            # A reference that already names an immutable snapshot needs no
            # Hub round-trip: an offline controller must still be able to
            # relaunch from the exact cached artifact.
            if pinned and re.fullmatch(r"[0-9a-fA-F]{40}", pinned):
                resolved = pinned.lower()
            else:
                resolved = await self._resolved_model_revision(
                    repository, revision or "main",
                )
            presence = getattr(self.manager, "node_has_model_files", None)
            if not callable(presence):
                raise ValueError(
                    "selected node(s) cannot verify the cached GGUF "
                    "artifact; update their SparkDeck agent"
                )
            missing = []
            for node_id in node_ids:
                try:
                    has_files = await presence(
                        node_id, repository, resolved, files,
                    )
                except Exception:
                    has_files = False
                if not has_files:
                    missing.append(node_id)
            if missing:
                raise ValueError(
                    "model weights are not available on selected node(s): "
                    + ", ".join(missing)
                )
            return None
        inventory = await self.manager.model_cache_inventory()
        cached = {
            node.get("id"): next((
                model for model in node.get("models") or []
                if isinstance(model, dict) and not model.get("partial")
                and model.get("model_id") == repository
            ), None)
            for node in inventory if isinstance(node, dict)
        }
        missing = [
            node_id for node_id in node_ids if not cached.get(node_id)
            or (revision and revision not in (cached[node_id].get("revisions") or []))
        ]
        if missing:
            raise ValueError(
                "model weights are not available on selected node(s): "
                + ", ".join(missing)
            )
        if revision:
            # Explicit pins remain authoritative; do not substitute another
            # cached snapshot merely because it is complete.
            return None
        snapshots = [
            {
                value for value in cached[node_id].get("revisions") or []
                if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value)
            }
            for node_id in node_ids
        ]
        common = set.intersection(*snapshots) if snapshots else set()
        main_refs = [
            (cached[node_id].get("revision_refs") or {}).get("main")
            for node_id in node_ids
        ]
        if (
            main_refs and main_refs[0] in common
            and all(value == main_refs[0] for value in main_refs)
        ):
            return main_refs[0]
        if len(common) == 1:
            return next(iter(common))
        raise ValueError(
            "selected nodes do not have one unambiguous complete cached model revision; "
            "set --revision to a snapshot available on every selected node"
        )

    def _adopt_manager_replacement(
        self, deployment: dict[str, Any], replacement: dict[str, Any],
        launch_settings: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Create durable SparkDeck routing for a relocated Manager-only card."""
        record_id = str(
            replacement.get("sparkdeck_record_id")
            or (launch_settings or {}).get("sparkdeck_record_id")
            or uuid.uuid4()
        )
        alias = str(
            deployment.get("alias") or replacement.get("name")
            or (deployment.get("model") or {}).get("repository") or record_id
        ).strip()
        if self.store.deployment(alias):
            suffix = str(replacement["id"])[:8]
            candidate = f"{alias} ({suffix})"
            counter = 2
            while self.store.deployment(candidate):
                candidate = f"{alias} ({suffix}-{counter})"
                counter += 1
            alias = candidate

        model = deployment.get("model") or {}
        revision = (
            model.get("revision") or self._persisted_revision(launch_settings)
        )
        layout = self._layout_contract(launch_settings)
        settings = self._local_configuration({
            **(launch_settings or {}),
            **(deployment.get("settings") or {}),
            **layout,
            "manager_deployment_id": replacement["id"],
            "node_ids": list(replacement.get("node_ids") or []),
            "model_source": replacement.get("model_source") or "unknown",
            "source_container_name": (
                deployment.get("container_name")
                if str(deployment.get("id") or "").startswith("container:")
                else None
            ),
        })
        primary = (replacement.get("members") or [{}])[0]
        port = replacement.get("api_port")
        adopted = Deployment(
            id=record_id,
            alias=alias,
            runtime=RuntimeKind(str(deployment.get("runtime") or "vllm")),
            kind=DeploymentKind.MANAGED,
            model=ModelIdentity(
                # The alias remains the served/inference identity. The model
                # record must use the executable repository/path so cache and
                # locality validation remain correct on later restarts.
                repository=str(
                    (launch_settings or {}).get("model")
                    or replacement.get("model")
                    or model.get("repository")
                    or ""
                ),
                revision=_optional_string(revision),
                artifact=_optional_string(model.get("artifact")),
                quantization=_optional_string(model.get("quantization")),
            ),
            container_name=primary.get("container_name"),
            settings=settings,
        )
        self.store.add_deployment(
            adopted,
            f"http://127.0.0.1:{int(port)}" if port else None,
            None,
        )

        # The SQLite manager ID is sufficient for routing. Also persist the
        # reverse link when possible so later reconciliation can find the card
        # even if Manager replaces its own deployment ID again.
        replacement["sparkdeck_record_id"] = record_id
        persisted_launch = replacement.get("launch_settings")
        if isinstance(persisted_launch, dict):
            persisted_launch["sparkdeck_record_id"] = record_id
        save_deployments = getattr(self.manager, "_save_deployments", None)
        if callable(save_deployments):
            try:
                save_deployments()
            except Exception:
                # SQLite already has the durable forward link to this Manager
                # ID; do not report the successful relocation as failed only
                # because the optional reverse-link refresh could not flush.
                pass

        result = self.store.deployment(record_id) or adopted.to_dict()
        result.update({
            "status": _deployment_status(replacement.get("status")),
            "port": int(port) if port else None,
            "node_ids": list(replacement.get("node_ids") or []),
            **layout,
        })
        return result

    async def _rollback_manager_promotion(
        self, replacement: dict[str, Any] | None, promotion_record_id: str,
    ) -> str | None:
        """Remove a partially-created Manager deployment after promotion fails."""
        rollback_target = replacement or next((
            item for item in getattr(self.manager, "deployments", [])
            if isinstance(item, dict)
            and item.get("sparkdeck_record_id") == promotion_record_id
        ), None)
        if not isinstance(rollback_target, dict) or not rollback_target.get("id"):
            return None
        try:
            rollback = await self.manager.deployment_action(
                str(rollback_target["id"]), "remove",
            )
            if not rollback.get("ok"):
                return "; ".join(
                    rollback.get("errors") or ["cluster removal failed"]
                )
        except Exception as cleanup_exc:
            return str(cleanup_exc)
        return None

    async def deployment_action(
        self, deployment_id: str, action: str,
        node_ids: list[str] | None = None,
        additional_node_ids: list[str] | None = None,
        promote: bool = False,
        instance: int | None = None,
    ) -> dict[str, Any]:
        async with self._deployment_lifecycle_lock(deployment_id):
            self._invalidate_external_probe_cache(deployment_id)
            launch_task = self._deployment_launch_tasks.get(deployment_id)
            if launch_task is not None and not launch_task.done():
                raise RuntimeError(
                    "deployment launch is still in progress; wait for container creation"
                )
            if action != "start":
                if action != "add_instance":
                    return await self._deployment_action_locked(
                        deployment_id, action, node_ids, additional_node_ids,
                        promote, instance,
                    )
                # An add-instance launch puts another engine group live
                # under the same request id and refreshes the deployment's
                # recency, so it needs the same shared-selector warning as a
                # start. The scan shares the alias lock with starts so it
                # reads one consistent live picture.
                async with self._deployment_alias_lock:
                    selector_warnings = await self._start_action_selector_warnings(
                        deployment_id,
                    )
                result = await self._deployment_action_locked(
                    deployment_id, action, node_ids, additional_node_ids,
                    promote, instance,
                )
                if selector_warnings and isinstance(result, dict):
                    result = {**result, "selector_warnings": selector_warnings}
                return result
            # Selector arbitration and the in-flight registration are one
            # step: the scan reads other records' live selectors, so a
            # concurrent start could otherwise slip between collection and
            # registration and miss a shared request id. Sharing a request id
            # with a live deployment is allowed (routing prefers the newest
            # owner); the overlap is reported as a warning on the action. The
            # registration also lets deletion wait for the launch to settle.
            async with self._deployment_alias_lock:
                selector_warnings = await self._start_action_selector_warnings(
                    deployment_id,
                )
                self._deployment_launches.setdefault(
                    deployment_id, asyncio.Event(),
                )
                if node_ids:
                    # Publish the requested topology before slow launch work,
                    # without changing the saved bookmark on a failed start.
                    self._deployment_launch_node_ids[deployment_id] = list(node_ids)
            try:
                result = await self._deployment_action_locked(
                    deployment_id, action, node_ids, additional_node_ids,
                    promote, instance,
                )
            finally:
                self._deployment_launches.pop(deployment_id, None)
                self._deployment_launch_node_ids.pop(deployment_id, None)
            if selector_warnings and isinstance(result, dict):
                result = {**result, "selector_warnings": selector_warnings}
            return result

    @asynccontextmanager
    async def _deployment_lifecycle_lock(
        self, deployment_id: str,
    ) -> AsyncIterator[None]:
        """Serialize one record's lifecycle and retire its lock after the last user."""
        async with self._deployment_action_lock_registry_lock:
            lock = self._deployment_action_locks.setdefault(
                deployment_id, asyncio.Lock(),
            )
            self._deployment_action_lock_users[deployment_id] = (
                self._deployment_action_lock_users.get(deployment_id, 0) + 1
            )
        try:
            async with lock:
                yield
        finally:
            async with self._deployment_action_lock_registry_lock:
                remaining = self._deployment_action_lock_users[deployment_id] - 1
                if remaining:
                    self._deployment_action_lock_users[deployment_id] = remaining
                else:
                    self._deployment_action_lock_users.pop(deployment_id, None)
                    if self._deployment_action_locks.get(deployment_id) is lock:
                        self._deployment_action_locks.pop(deployment_id, None)

    async def _promote_discovered_deployment(
        self, deployment: dict[str, Any], container: dict[str, Any],
        node_ids: list[str],
    ) -> dict[str, Any]:
        """Relaunch one discovered runtime as a managed cluster deployment."""
        if container.get("start_command") or container.get("stop_command"):
            # A managed relaunch would bypass the external orchestration that
            # owns this container, and the script-wrapped argv cannot be
            # replayed outside its shell environment anyway.
            raise ValueError(
                "this deployment's lifecycle is managed by external scripts "
                "and cannot be converted to a managed deployment; edit its "
                "settings via the deployment's settings file instead"
            )
        settings = dict(container.get("load_settings") or {})
        if container.get("direct_start") and settings.get(
            "_shell_wrapper_unsupported"
        ) is True:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command uses an unsupported shell wrapper"
            )
        if container.get("direct_start") and settings.get(
            "_shell_path_expansion"
        ) is True:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command depends on shell pathname expansion"
            )
        if container.get("direct_start") and settings.get(
            "_shell_brace_expansion"
        ) is True:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command depends on Bash brace expansion"
            )
        if container.get("direct_start") and settings.get(
            "_shell_ansi_c_quoting"
        ) is True:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command depends on Bash ANSI-C quoting"
            )
        if container.get("direct_start") and settings.get(
            "_shell_locale_quoting"
        ) is True:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command depends on Bash locale-translated quoting"
            )
        runtime = str(deployment.get("runtime") or container.get("engine") or "vllm")
        direct_recovery = (
            self._direct_start_launch_contract(container, runtime, str(
                settings.get("model") or container.get("model") or ""
            ))
            if container.get("direct_start") else None
        )
        if container.get("direct_start") and direct_recovery is None:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch topology could not be recovered"
            )
        if (
            container.get("direct_start")
            and container.get("mounts_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "custom mounts cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("launch_prefix_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "executable prefix cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("environment_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "container environment overrides cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("user_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "container user override cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("working_dir_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "container working directory override cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("gpu_requests_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "GPU device request does not match Manager's all-GPU contract"
            )
        if (
            container.get("direct_start")
            and container.get("ipc_mode_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "IPC mode does not match Manager's host IPC contract"
            )
        if (
            container.get("direct_start")
            and container.get("read_only_rootfs_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "read-only root filesystem contract cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("runtime_contract_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "Docker process or security contract cannot be reproduced"
            )
        if (
            container.get("direct_start")
            and container.get("resource_constraints_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "Docker resource constraints do not match Manager's launch contract"
            )
        if (
            container.get("direct_start")
            and container.get("image_replayable") is not True
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "image reference no longer resolves to the source image"
            )
        if direct_recovery is not None:
            launch_settings, layout = direct_recovery
            required_nodes = layout["required_node_count"]
            deployment_mode = layout["deployment_mode"]
        else:
            try:
                tensor_parallel = max(
                    1, int(settings.get("tensor_parallel_size") or 1),
                )
            except (TypeError, ValueError):
                tensor_parallel = 1
            required_nodes = tensor_parallel
            deployment_mode = "sharded" if tensor_parallel > 1 else "single"
            launch_settings = None
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("node_ids must not contain duplicates")
        if (
            container.get("direct_start")
            and not self._direct_start_network_mode_is_replayable(
                container, len(node_ids),
            )
        ):
            topology = "single-host" if len(node_ids) == 1 else "distributed"
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                f"Docker network mode does not match Manager's {topology} "
                "launch contract"
            )
        if (
            container.get("direct_start")
            and not self._direct_start_host_options_are_replayable(
                container, len(node_ids),
            )
        ):
            topology = "single-host" if len(node_ids) == 1 else "distributed"
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                f"Docker device or ulimit settings do not match Manager's "
                f"{topology} launch contract"
            )
        flexible_node_count = (
            bool(layout.get("flexible_node_count")) if direct_recovery else False
        )
        parallel_rank_count = (
            layout.get("parallel_rank_count") if direct_recovery else None
        )
        if flexible_node_count and isinstance(parallel_rank_count, int):
            if not node_ids or parallel_rank_count % len(node_ids):
                raise ValueError(
                    f"{parallel_rank_count} parallel GPU ranks must divide evenly "
                    "across the selected nodes"
                )
            # A one-host parallel launch keeps every rank inside that host.
            # Multi-host selections use Manager's distributed sharded launch.
            # Manager preflight validates ranks-per-host against live GPU
            # telemetry for both vLLM and SGLang.
            deployment_mode = "single" if len(node_ids) == 1 else "sharded"
        elif len(node_ids) != required_nodes:
            if direct_recovery is None:
                raise ValueError(
                    f"tensor parallel size {required_nodes} requires exactly "
                    f"{required_nodes} node(s)"
                )
            raise ValueError(
                f"this deployment requires exactly {required_nodes} node(s)"
            )
        self._reject_sensitive_launch_args(settings.get("extra_args"))
        if settings.get("editable") is False:
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command contains credentials or unsupported arguments"
            )

        launch_model = str(settings.get("model") or container.get("model") or "")
        if (
            self._resolved_local_path(launch_model)
            or self._declares_local_model(settings)
        ):
            await self._require_local_path_on_nodes(launch_model, node_ids)

        launch_image = container.get("image")
        if direct_recovery is not None:
            pin_image = getattr(
                self.manager, "pin_container_image_on_nodes", None,
            )
            if not callable(pin_image):
                raise RuntimeError(
                    "discovered deployment cannot validate its image on selected nodes"
                )
            launch_image = await pin_image(
                str(container.get("name") or ""), str(launch_image or ""), node_ids,
            )

        if launch_settings is None:
            recover = getattr(
                self.manager, "_recovered_deployment_launch_settings", None,
            )
            if not callable(recover):
                raise RuntimeError(
                    "discovered deployment cannot be promoted on this controller"
                )
            launch_settings = recover({
                "name": deployment.get("alias"),
                "model": launch_model,
                "engine": runtime,
                "mode": deployment_mode,
                "node_ids": list(node_ids),
                "api_port": container.get("port"),
            }, container)
        if container.get("direct_start") and not self._recovered_launch_is_portable(
            launch_settings,
        ):
            raise ValueError(
                "discovered deployment cannot be promoted safely because its "
                "launch command depends on shell expansion"
            )
        promotion_record_id = str(uuid.uuid4())
        launch_settings.update({
            "deployment_name": deployment.get("alias"),
            "model": launch_model,
            "engine": runtime,
            "image": launch_image,
            "environment": settings.get("environment") or {},
            "deployment_mode": deployment_mode,
            "node_ids": list(node_ids),
            # This stable reverse link identifies a partially-created Manager
            # record if launch or SQLite adoption fails and must be rolled back.
            "sparkdeck_record_id": promotion_record_id,
        })
        if LOCAL_NODE_ID in node_ids:
            # The source Docker container still owns its controller port even
            # while stopped. Let Manager allocate a fresh port for the managed
            # replacement instead of failing preflight on that binding.
            launch_settings.pop("port", None)
        replacement = None
        try:
            replacement = await self.manager.create_deployment(launch_settings)
            adopted_launch_settings = {
                **launch_settings,
                **(replacement.get("launch_settings") or {}),
            }
            adopted_launch_settings["model"] = launch_model
            return self._adopt_manager_replacement(
                deployment, replacement, adopted_launch_settings,
            )
        except asyncio.CancelledError as exc:
            # Manager persists a recovering deployment before propagating
            # cancellation. Shield its removal so a cancelled request cannot
            # leave an untracked remote runtime consuming resources.
            rollback_error = await asyncio.shield(
                self._rollback_manager_promotion(
                    replacement, promotion_record_id,
                )
            )
            if rollback_error:
                exc.add_note(
                    f"managed promotion rollback failed: {rollback_error}"
                )
            raise
        except Exception as exc:
            rollback_error = await self._rollback_manager_promotion(
                replacement, promotion_record_id,
            )
            if rollback_error:
                raise RuntimeError(
                    f"{exc}; managed promotion rollback failed: {rollback_error}"
                ) from exc
            raise

    def _recovered_launch_is_portable(
        self, launch_settings: dict[str, Any],
    ) -> bool:
        """Whether recovered argv can be replayed by an exec-form container."""
        checker = getattr(self.manager, "_has_unresolvable_shell_tokens", None)
        if not callable(checker) or not isinstance(launch_settings, dict):
            return False
        extra_args = launch_settings.get("extra_args")
        if not isinstance(extra_args, list) or any(
            not isinstance(item, str) for item in extra_args
        ):
            return False
        model = launch_settings.get("model")
        argv = [str(model), *extra_args] if model not in (None, "") else extra_args
        environment = launch_settings.get("environment")
        if environment is None:
            environment = {}
        if not isinstance(environment, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in environment.items()
        ):
            return False
        index = 0
        while index < len(extra_args):
            token = extra_args[index]
            key, separator, inline = token.partition("=")
            if key == "--speculative-config":
                value = inline if separator else (
                    extra_args[index + 1] if index + 1 < len(extra_args) else ""
                )
                match = re.fullmatch(
                    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value.strip(),
                )
                if match is not None and match.group(1) not in environment:
                    return False
                if not separator:
                    index += 1
            index += 1
        try:
            return not checker(argv)
        except (TypeError, ValueError):
            return False

    def _direct_start_launch_contract(
        self, container: dict[str, Any], runtime: str, model: str,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Recover a direct start and infer its exec-form topology safely."""
        recover = getattr(
            self.manager, "_recovered_deployment_launch_settings", None,
        )
        contract_fn = getattr(self.manager, "recipe_deployment_contract", None)
        if not callable(recover) or not callable(contract_fn):
            return None
        settings = container.get("load_settings") or {}
        if (
            settings.get("_shell_wrapper_unsupported") is True
            or settings.get("_shell_path_expansion") is True
            or settings.get("_shell_brace_expansion") is True
            or settings.get("_shell_ansi_c_quoting") is True
            or settings.get("_shell_locale_quoting") is True
        ):
            return None
        try:
            launch_settings = recover({
                "name": container.get("alias") or container.get("served_model") or model,
                "model": settings.get("model") or model,
                "engine": runtime,
                "mode": "single",
                "node_ids": [LOCAL_NODE_ID],
                "api_port": container.get("port"),
            }, container)
            if not isinstance(launch_settings, dict):
                return None
            contract = contract_fn({
                **launch_settings,
                # Direct containers have no persisted SparkDeck topology. Let
                # Manager infer sharding from the recovered TP/PP argv.
                "deployment_mode": None,
                "node_ids": [LOCAL_NODE_ID],
            })
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(contract, dict) or contract.get("supported") is False:
            return None
        mode = contract.get("deployment_mode")
        required = contract.get("required_node_count")
        if mode not in {"single", "sharded", "replicated"} or (
            not isinstance(required, int) or isinstance(required, bool) or required < 1
        ):
            return None
        rank_count = (
            contract.get("tensor_parallel_size", 1)
            * contract.get("pipeline_parallel_size", 1)
        )
        cli_option = getattr(self.manager, "_cli_option", None)
        recovered_args = launch_settings.get("extra_args") or []
        has_explicit_hosts = any(
            str(token).partition("=")[0] == "--nnodes"
            for token in recovered_args
        )
        raw_explicit_hosts = (
            cli_option(recovered_args, {"--nnodes"})
            if callable(cli_option) and has_explicit_hosts else None
        )
        try:
            explicit_hosts = (
                int(raw_explicit_hosts) if has_explicit_hosts else None
            )
        except (TypeError, ValueError):
            return None
        if has_explicit_hosts:
            if (
                explicit_hosts is None or explicit_hosts < 1
                or rank_count % explicit_hosts
            ):
                return None
            required = explicit_hosts
            mode = "single" if explicit_hosts == 1 else "sharded"
        return launch_settings, {
            "deployment_mode": mode,
            "required_node_count": required,
            "model_revision": _optional_string(contract.get("model_revision")),
            # Without an explicit --nnodes, direct vLLM and SGLang containers
            # prove the argv's rank layout but not a SparkDeck host layout.
            # Accept any divisor whose ranks fit; Manager preflight performs
            # the authoritative per-host GPU-capacity check.
            "parallel_rank_count": rank_count,
            "flexible_node_count": (
                runtime in {RuntimeKind.VLLM.value, RuntimeKind.SGLANG.value}
                and rank_count > 1
                and not has_explicit_hosts
            ),
            # Publish only the combined, sanitized capability bits. The
            # frontend needs these to avoid offering a host count that rank
            # divisibility permits but Docker network/device replay rejects.
            "single_host_topology_replayable": (
                self._direct_start_topology_is_replayable(container, 1)
            ),
            "distributed_host_topology_replayable": (
                self._direct_start_topology_is_replayable(container, 2)
            ),
        }

    @staticmethod
    def _direct_start_network_mode_is_replayable(
        container: dict[str, Any], node_count: int,
    ) -> bool:
        """Match the source network mode to the selected managed topology."""
        capability = (
            "single_network_mode_replayable"
            if node_count == 1
            else "distributed_network_mode_replayable"
        )
        return container.get(capability) is True

    @staticmethod
    def _direct_start_host_options_are_replayable(
        container: dict[str, Any], node_count: int,
    ) -> bool:
        """Match ulimits and explicit devices to the managed topology."""
        capability = (
            "single_host_options_replayable"
            if node_count == 1
            else "distributed_host_options_replayable"
        )
        return container.get(capability) is True

    @classmethod
    def _direct_start_topology_is_replayable(
        cls, container: dict[str, Any], node_count: int,
    ) -> bool:
        return (
            cls._direct_start_network_mode_is_replayable(container, node_count)
            and cls._direct_start_host_options_are_replayable(container, node_count)
        )

    @classmethod
    def _direct_start_has_replayable_network_topology(
        cls, container: dict[str, Any], layout: dict[str, Any],
    ) -> bool:
        """Whether at least one inferred layout preserves Docker topology."""
        if layout.get("flexible_node_count") is True:
            return (
                cls._direct_start_topology_is_replayable(container, 1)
                or cls._direct_start_topology_is_replayable(container, 2)
            )
        required = layout.get("required_node_count")
        if not isinstance(required, int) or isinstance(required, bool):
            return False
        return cls._direct_start_topology_is_replayable(
            container, required,
        )

    async def _grouped_action_response(
        self, current: dict[str, Any], manager_id: str,
    ) -> dict[str, Any]:
        """Attach current group readiness rather than saved creation phases."""
        cluster = next((
            item for item in getattr(self.manager, "deployments", [])
            if isinstance(item, dict) and item.get("id") == manager_id
        ), None)
        if not cluster or cluster.get("mode") != "grouped_sharded":
            return current
        try:
            state = await self.manager.get_state()
            observed = next((
                item for item in state.get("deployments", [])
                if isinstance(item, dict) and item.get("id") == manager_id
            ), None)
            if observed is not None:
                cluster = observed
                occupied = _observed_occupied_node_ids(cluster)
                if occupied is not None:
                    current["occupied_node_ids"] = occupied
        except Exception:
            # The action already succeeded. Preserve its durable state when
            # inventory is temporarily unavailable instead of failing it.
            pass
        current.update(self._layout_contract(cluster.get("launch_settings")))
        current.update(_deployment_launch_progress(cluster))
        current.update({
            "status": _deployment_status(cluster.get("status")),
            "desired_state": cluster.get("desired_state") or current.get("desired_state"),
            "instances": _grouped_instance_summary(cluster),
            "node_ids": list(cluster.get("node_ids") or []),
            "last_error": str(cluster["error"]) if cluster.get("error") else None,
        })
        last_deployed_at = cluster.get("last_deployed_at")
        if isinstance(last_deployed_at, (int, float)) and last_deployed_at:
            current["last_deployed_at"] = datetime.fromtimestamp(
                last_deployed_at, timezone.utc,
            ).isoformat()
        elif isinstance(last_deployed_at, str) and last_deployed_at:
            current["last_deployed_at"] = last_deployed_at
        return current

    async def _deployment_action_locked(
        self, deployment_id: str, action: str,
        node_ids: list[str] | None = None,
        additional_node_ids: list[str] | None = None,
        promote: bool = False,
        instance: int | None = None,
    ) -> dict[str, Any]:
        deployment = self.store.deployment(deployment_id, include_private=True)
        discovered = None
        if not deployment and deployment_id.startswith("container:"):
            discovered = await self._resolve_discovered_container(deployment_id)
            deployment = self._discovered_deployment(
                discovered,
                self._container_runtime(discovered),
                discovered.get("model") or discovered.get("served_model"),
            )
        if not deployment:
            raise LookupError("deployment not found")
        if deployment["kind"] != DeploymentKind.MANAGED.value and discovered is None:
            raise ValueError("external endpoints cannot be started or stopped by SparkDeck")
        container = deployment.get("container_name")
        manager_id = deployment.get("settings", {}).get("manager_deployment_id")
        owner = self._owning_cluster_deployment(container)
        linked = next(
            (
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id") == manager_id
            ),
            None,
        ) if manager_id else None
        if manager_id and linked is None and discovered is None and action == "start":
            # A saved card can outlive its Manager launch. Recover the durable
            # reverse link before considering a new launch of the same model.
            recovered = owner or next((
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id")
                and item.get("sparkdeck_record_id") == deployment["id"]
            ), None)
            if recovered is not None:
                manager_id = recovered["id"]
                linked = recovered
                primary = (recovered.get("members") or [{}])[0]
                port = recovered.get("api_port")
                self.store.update_managed_routing(
                    deployment["id"], {
                        **(deployment.get("settings") or {}),
                        "manager_deployment_id": manager_id,
                        "node_ids": list(recovered.get("node_ids") or []),
                    }, primary.get("container_name") or container,
                    f"http://127.0.0.1:{int(port)}" if port else deployment.get("_base_url"),
                )
                deployment = self.store.deployment(deployment_id, include_private=True) or deployment
            else:
                if instance is not None or additional_node_ids:
                    raise ValueError(
                        "the previous deployment is missing; launch the whole saved deployment"
                    )
                # Probe both the old placement and the new selection. An offline
                # old worker or a surviving orphan must never become a duplicate
                # launch merely because the controller lost its Manager entry.
                settings = deployment.get("settings") or {}
                old_nodes = list(settings.get("node_ids") or ["local"])
                probe_ids = list(dict.fromkeys([*old_nodes, *(node_ids or [])]))
                invalidate = getattr(getattr(self.manager, "node_registry", None), "invalidate_status", None)
                if callable(invalidate):
                    for node_id in probe_ids:
                        invalidate(node_id)
                nodes = await self.manager.selected_cluster_nodes(probe_ids)
                for node in nodes:
                    if (
                        not node.get("online") or not node.get("docker_ready")
                        or node.get("inventory_available") is not True
                        or not isinstance(node.get("containers"), list)
                    ):
                        raise RuntimeError(
                            f"cannot verify the previous deployment on {node.get('name') or node['id']}; "
                            "restore its container inventory before launching"
                        )
                    if any(
                        (item.get("deployment_id") == manager_id
                         or (container and item.get("name") == container))
                        # agent_status also reports failed pre-container launch
                        # progress. Docker inventory was successful above and
                        # Docker itself has no "error" container state.
                        and item.get("status") != "error"
                        for item in node["containers"] if isinstance(item, dict)
                    ):
                        raise RuntimeError(
                            f"the previous deployment still has a container on {node.get('name') or node['id']}; "
                            "restore its deployment registration before launching"
                        )
                # Keep the old routing intact if validation or creation fails.
                # Successful launch replaces it through _link_cluster_record.
                return await self._launch_saved_deployment(deployment, node_ids)
        launch_settings = (owner or linked or {}).get("launch_settings")
        if action == "add_instance":
            # Start another engine group of the same deployment on nodes the
            # deployment does not already occupy. The deployment object, its
            # alias, and its served name all stay the same.
            target = manager_id or (owner or {}).get("id")
            if not target:
                raise ValueError(
                    "start-another-deployment is only available for cluster "
                    "deployments"
                )
            if not node_ids:
                raise ValueError(
                    "select the nodes for the additional deployment"
                )
            await self._require_host_path_on_nodes(
                str((deployment.get("model") or {}).get("repository") or ""),
                deployment.get("settings"), node_ids,
            )
            result = await self.manager.add_deployment_instance(target, node_ids)
            if not result.get("ok"):
                raise RuntimeError(
                    "; ".join(result.get("errors") or ["cluster action failed"])
                )
            current = self.store.deployment(deployment_id) or deployment
            current["status"] = str(result.get("status") or "starting")
            if result.get("node_ids"):
                current["node_ids"] = list(result["node_ids"])
            return await self._grouped_action_response(current, target)
        if (
            discovered is not None and not deployment.get("managed")
            and action == "start" and node_ids
        ):
            has_lifecycle_hook = bool(
                str(discovered.get("start_command") or "").strip()
                or str(discovered.get("stop_command") or "").strip()
            )
            if has_lifecycle_hook and not promote:
                # A hook-backed deployment always starts on the nodes owned by
                # its external script. Older clients may still send their
                # generic node-picker selection; it must not turn a normal
                # Start into a managed-conversion request.
                node_ids = None
            else:
                try:
                    required_nodes = max(
                        1, int(deployment.get("required_node_count") or 1),
                    )
                except (TypeError, ValueError):
                    required_nodes = 1
                if (
                    not discovered.get("direct_start")
                    and len(node_ids) != required_nodes
                ):
                    raise ValueError(
                        f"tensor parallel size {required_nodes} requires "
                        f"exactly {required_nodes} node(s)"
                    )
                if promote or required_nodes > 1 or node_ids != ["local"]:
                    return await self._promote_discovered_deployment(
                        deployment, discovered, node_ids,
                    )
        if (
            action == "start" and discovered is None
            and not manager_id and not owner and not container
        ):
            # A saved deployment (launch bookmark) has never been launched:
            # the start action performs the first launch using the recorded
            # runtime, model, settings, and node preferences.
            return await self._launch_saved_deployment(deployment, node_ids)
        relaunch_mode: str | None = None
        cached_start_revision: str | None = None
        if additional_node_ids and action == "start":
            # "Launch on additional nodes" grows the running node set instead
            # of relocating it: the current cluster nodes stay first in the
            # merged selection so the primary replica is preserved.
            if not manager_id and not owner:
                raise ValueError(
                    "node selection is only available for cluster deployments; "
                    "this deployment starts on its existing node"
                )
            contract = self._layout_contract(launch_settings)
            if contract.get("deployment_mode") in {"sharded", "grouped_sharded"}:
                raise ValueError(
                    f"{contract.get('deployment_mode')} deployments cannot launch "
                    "on additional nodes; their tensor-parallel layout is fixed"
                )
            current_nodes = (owner or linked or {}).get("node_ids")
            if not isinstance(current_nodes, list) or not current_nodes:
                current_nodes = (deployment.get("settings") or {}).get("node_ids") or []
            merged = list(dict.fromkeys([
                *(str(item) for item in current_nodes if str(item).strip()),
                *(str(item).strip() for item in additional_node_ids),
            ]))
            if all(item in {str(item) for item in current_nodes} for item in merged):
                # Manager treats any explicit node selection as a relocation:
                # relaunching with an unchanged set would tear down every
                # running rank for a semantic no-op.
                raise ValueError(
                    "additional_node_ids must include at least one node that "
                    "is not already running this deployment"
                )
            # The picker constrains choices in the UI, but an API client can
            # bypass it and the cache can change after the inventory loads —
            # revalidate before relaunching. Runtimes without a cache-shaped
            # readiness check skip this: their weights resolve elsewhere (or
            # are verified per node when each container is created).
            if str(deployment.get("runtime") or "") not in _RELAUNCH_UNVALIDATED_RUNTIMES:
                cached_start_revision = await self._validate_start_selection(
                    deployment, merged, launch_settings,
                )
            if len(merged) > 1 and contract.get("deployment_mode") != "replicated":
                relaunch_mode = "replicated"
            node_ids = merged
        elif node_ids and action == "start":
            node_ids = self._normalized_start_selection(launch_settings, node_ids)
            if not manager_id and not owner and any(item != "local" for item in node_ids):
                # A standalone container runs on the node that holds it; only
                # cluster deployments can be relocated by a start selection.
                raise ValueError(
                    "node selection is only available for cluster deployments; "
                    "this deployment starts on its existing node"
                )
            # The picker constrains choices in the UI, but an API client can
            # bypass it and the cache can change after the inventory loads —
            # revalidate before relaunching. Runtimes without a cache-shaped
            # readiness check skip this: their weights resolve elsewhere (or
            # are verified per node when each container is created).
            if str(deployment.get("runtime") or "") not in _RELAUNCH_UNVALIDATED_RUNTIMES:
                cached_start_revision = await self._validate_start_selection(
                    deployment, node_ids, launch_settings,
                )
        if instance is not None and (node_ids is not None or additional_node_ids):
            # A per-instance grouped-sharded action addresses one engine
            # group; a node selection relocates the whole deployment. The
            # combination is ambiguous and silently dropping either would
            # surprise the caller.
            raise ValueError(
                "instance cannot be combined with a node selection"
            )
        if action == "start" and node_ids is None and additional_node_ids is None:
            # Grouped instance starts and plain restarts dispatch without an
            # explicit selection; check a shared path on their fixed members
            # before Manager mutates any container.
            await self._validate_start_path_members(
                deployment, owner or linked, instance,
            )
        if (
            action == "start"
            and str(deployment.get("runtime") or "") in _RELAUNCH_UNVALIDATED_RUNTIMES
            and (node_ids or additional_node_ids)
        ):
            # These runtimes skip the cache-shaped start validation, so their
            # explicit relaunch/add-node selections still need the path probe.
            await self._require_host_path_on_nodes(
                str((deployment.get("model") or {}).get("repository") or ""),
                deployment.get("settings"),
                list(node_ids or additional_node_ids or []),
            )
        if discovered is None and action == "stop" and instance is None:
            # Persist intent before the first container call. A failed or
            # partially completed stop must still prevent queued inference or
            # health traffic from waking the deployment again. A per-instance
            # grouped-sharded stop does not own the deployment's intent.
            self.store.update_desired_state(deployment_id, "stopped")
        if manager_id:
            revision_kwargs = {"model_revision": cached_start_revision} if cached_start_revision else {}
            if node_ids is None:
                if instance is not None:
                    result = await self.manager.deployment_action(
                        manager_id, action, instance=instance,
                    )
                else:
                    result = await self.manager.deployment_action(manager_id, action)
            elif relaunch_mode:
                result = await self.manager.deployment_action(
                    manager_id, action, node_ids, relaunch_mode,
                    **revision_kwargs,
                )
            else:
                result = await self.manager.deployment_action(
                    manager_id, action, node_ids,
                    **revision_kwargs,
                )
            if not result.get("ok"):
                raise RuntimeError("; ".join(result.get("errors") or ["cluster action failed"]))
            replacement = result.get("deployment") if isinstance(result, dict) else None
            if isinstance(replacement, dict) and replacement.get("id"):
                primary = (replacement.get("members") or [{}])[0]
                settings = self._local_configuration({
                    **(deployment.get("settings") or {}),
                    "manager_deployment_id": replacement["id"],
                    "node_ids": list(replacement.get("node_ids") or []),
                })
                self.store.update_managed_routing(
                    deployment_id, settings,
                    primary.get("container_name") or deployment.get("container_name"),
                    f"http://127.0.0.1:{int(replacement['api_port'])}",
                )
            if action == "start":
                # A per-instance grouped-sharded start also wakes the
                # deployment's stored intent: the group serves inference, so
                # a persisted stop must not keep the alias blocked at the
                # proxy.
                self.store.update_desired_state(deployment_id, "running")
            current = self.store.deployment(deployment_id) or deployment
            if instance is not None and result.get("status"):
                # A per-instance grouped-sharded action reports the derived
                # status (running/degraded) instead of a whole-record flip.
                current["status"] = str(result["status"])
            else:
                current["status"] = "running" if action == "start" else "stopped"
            current["node_ids"] = list(current.get("settings", {}).get("node_ids") or [])
            return await self._grouped_action_response(
                current, replacement["id"] if isinstance(replacement, dict) and replacement.get("id") else manager_id,
            )
        if owner:
            revision_kwargs = {"model_revision": cached_start_revision} if cached_start_revision else {}
            # A discovered card can be one rank of a manager-only cluster.
            # Acting on the single rank leaves the remaining ranks running,
            # and the cluster health monitor restarts the whole deployment —
            # the action must address the cluster instead.
            if action == "start" and node_ids:
                if relaunch_mode:
                    result = await self.manager.deployment_action(
                        owner["id"], action, node_ids, relaunch_mode,
                        **revision_kwargs,
                    )
                else:
                    result = await self.manager.deployment_action(
                        owner["id"], action, node_ids, **revision_kwargs,
                    )
            else:
                if instance is not None:
                    result = await self.manager.deployment_action(
                        owner["id"], action, instance=instance,
                    )
                else:
                    result = await self.manager.deployment_action(owner["id"], action)
            if not result.get("ok"):
                raise RuntimeError("; ".join(result.get("errors") or ["cluster action failed"]))
            replacement = result.get("deployment") if isinstance(result, dict) else None
            if isinstance(replacement, dict) and replacement.get("id"):
                return self._adopt_manager_replacement(
                    deployment, replacement, launch_settings,
                )
            return await self._grouped_action_response(
                {**deployment, "status": "running" if action == "start" else "stopped"},
                owner["id"],
            )
        if not container:
            raise LookupError("managed container not found")
        if discovered is None:
            try:
                current = next(
                    (item for item in await self.manager.list_containers()
                     if item.get("name") == container),
                    None,
                )
            except Exception as exc:
                raise LookupError("managed container is unavailable") from exc
            if current is None:
                raise LookupError("managed container not found")
        external_discovered = discovered is not None and not deployment.get("managed")
        if external_discovered and action in ("start", "stop"):
            # Stop is authoritative: cancel an in-flight start hook before
            # running the stop hook (or Docker fallback). Other overlapping
            # lifecycle requests still conflict so two scripts never mutate
            # the same external stack concurrently.
            if action == "stop":
                await self._interrupt_external_start(container)
            self._reject_external_lifecycle_in_flight(container)
        if action == "start":
            if external_discovered:
                start_command = discovered.get("start_command")
                if start_command:
                    self._start_external_lifecycle_task(
                        container, "start", str(start_command),
                    )
                    self._record_external_lifecycle_intent(container, "start")
                else:
                    await self.manager.start_container(
                        container, explicit=True, managed=False,
                    )
            else:
                await self.manager.start_container(container, explicit=True)
            if discovered is None:
                self.store.update_desired_state(deployment_id, "running")
        elif action == "stop":
            if external_discovered:
                stop_command = discovered.get("stop_command")
                if stop_command:
                    self._start_external_lifecycle_task(
                        container, "stop", str(stop_command),
                    )
                    self._record_external_lifecycle_intent(container, "stop")
                else:
                    await self.manager.stop_container(
                        container, explicit=True, managed=False,
                    )
            else:
                await self.manager.stop_container(container, explicit=True)
        else:
            raise ValueError("action must be start or stop")
        current = self.store.deployment(deployment_id) or deployment
        current["status"] = "running" if action == "start" else "stopped"
        return current

    def _record_external_lifecycle_intent(
        self, container_name: str, action: str,
    ) -> None:
        """Mirror hook-backed Start/Stop intent in Manager's container ledger."""
        stopped = getattr(self.manager, "_explicitly_stopped_containers", None)
        if stopped is None:
            stopped = self.manager._explicitly_stopped_containers = set()
        if action == "stop":
            stopped.add(container_name)
        else:
            stopped.discard(container_name)

    def _reject_external_lifecycle_in_flight(self, container_name: str) -> None:
        """Reject any action while a lifecycle hook runs for this container."""
        entry = self._external_lifecycle_tasks.get(container_name)
        if entry is not None and not entry["task"].done():
            raise ValueError(
                f"a {entry['action']} command is already running for container "
                f"{container_name}"
            )

    async def _interrupt_external_start(self, container_name: str) -> None:
        """Terminate an in-flight external start hook so Stop can take over."""
        entry = self._external_lifecycle_tasks.get(container_name)
        if entry is None or entry["task"].done():
            return
        if entry.get("action") != "start":
            self._reject_external_lifecycle_in_flight(container_name)

        task = entry["task"]
        process = entry.get("process")
        ready = entry.get("ready")
        if process is None and ready is not None:
            try:
                await asyncio.wait_for(
                    ready.wait(), timeout=_EXTERNAL_HOOK_TERM_TIMEOUT,
                )
            except asyncio.TimeoutError:
                # Subprocess creation itself is stuck. There is no published
                # child to signal, so prevent the task from proceeding.
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                process = entry.get("process")
                if process is not None and process.returncode is None:
                    raise RuntimeError(
                        "could not cancel the pending start command for "
                        f"container {container_name}; stop was not started"
                    )
                if self._external_lifecycle_tasks.get(container_name) is entry:
                    self._external_lifecycle_tasks.pop(container_name, None)
                return
            process = entry.get("process")
        if process is None:
            # Spawning failed or the task was cancelled before a child existed.
            with suppress(asyncio.CancelledError):
                await task
        else:
            if not task.done():
                self._signal_process_group(
                    process, signal.SIGTERM, entry.get("process_group_id"),
                )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(task),
                        timeout=_EXTERNAL_HOOK_TERM_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    self._signal_process_group(
                        process, _EXTERNAL_HOOK_KILL_SIGNAL,
                        entry.get("process_group_id"),
                    )
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(task),
                            timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                        )
                    except asyncio.TimeoutError as exc:
                        raise RuntimeError(
                            "could not interrupt the running start command for "
                            f"container {container_name}; stop was not started"
                        ) from exc
            else:
                with suppress(asyncio.CancelledError):
                    await task
            if process.returncode is None:
                self._signal_process_group(
                    process, _EXTERNAL_HOOK_KILL_SIGNAL,
                    entry.get("process_group_id"),
                )
                try:
                    await asyncio.wait_for(
                        process.wait(), timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                    )
                except asyncio.TimeoutError as exc:
                    raise RuntimeError(
                        "could not terminate the running start command for "
                        f"container {container_name}; stop was not started"
                    ) from exc
        if self._external_lifecycle_tasks.get(container_name) is entry:
            self._external_lifecycle_tasks.pop(container_name, None)

    def _start_external_lifecycle_task(
        self, container_name: str, action: str, command: str,
    ) -> None:
        """Run a label-defined lifecycle script as a background task."""
        # Lifecycle work is tracked per container, not per action: a stop must
        # never run concurrently with an in-flight start of the same stack.
        self._reject_external_lifecycle_in_flight(container_name)
        # These commands come from Docker labels on the local host. Anyone
        # able to create a container with arbitrary labels already has docker
        # socket access (root-equivalent), so executing a label-defined
        # command as the controller user does not widen the local trust
        # boundary. Manager only surfaces labels whose value differs from the
        # container's immutable image (verified by image ID, not the mutable
        # tag), so hooks baked into an image via Dockerfile LABEL never reach
        # this dispatch site.
        entry: dict[str, Any] = {
            "action": action, "task": None, "process": None,
            "process_group_id": None, "ready": asyncio.Event(),
        }
        task = asyncio.create_task(
            self._run_external_lifecycle_command(
                container_name, action, command, entry,
            )
        )
        entry["task"] = task
        self._external_lifecycle_tasks[container_name] = entry

    async def _run_external_lifecycle_command(
        self, container_name: str, action: str, command: str,
        entry: dict[str, Any],
    ) -> None:
        started = time.monotonic()
        process = None
        process_group_id = None
        try:
            spawn_options: dict[str, Any] = {}
            if os.name == "posix":
                # Run the hook in its own session so close() can signal the
                # whole process group, including scripted children.
                spawn_options["start_new_session"] = True
            elif os.name == "nt":
                spawn_options["creationflags"] = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200,
                )
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_options,
            )
            if os.name in {"posix", "nt"}:
                process_group_id = process.pid
            current = self._external_lifecycle_tasks.get(container_name)
            if current is entry and entry.get("task") is asyncio.current_task():
                # Publish the handle so close() can terminate the child; mere
                # task cancellation does not kill the subprocess.
                entry["process"] = process
                # Both launch modes use the shell PID as the group ID.
                entry["process_group_id"] = process_group_id
                entry["ready"].set()
            stdout_tail, stderr_tail = await self._read_bounded_output(process)
            duration = time.monotonic() - started
            self._write_lifecycle_output(
                container_name, action, process.returncode,
                stdout_tail, stderr_tail,
            )
            # Hook output may contain credentials or paths, so only lifecycle
            # metadata goes to the server log (which unauthenticated clients
            # can read); the bounded tails are persisted under the data dir.
            message = (
                "external %s command for container %s exited with code %s "
                "after %.1fs"
            )
            arguments = (action, container_name, process.returncode, duration)
            if process.returncode:
                logger.error(message, *arguments)
            else:
                logger.info(message, *arguments)
        except asyncio.CancelledError:
            # Stop and close() can cancel while subprocess publication is in
            # flight. The lifecycle task owns any child it successfully
            # spawned, so cancellation must kill that whole tree before the
            # registry entry can disappear.
            if process is not None:
                self._signal_process_group(
                    process, _EXTERNAL_HOOK_KILL_SIGNAL, process_group_id,
                )
                if process.returncode is None:
                    with suppress(asyncio.TimeoutError, ProcessLookupError):
                        await asyncio.wait_for(
                            process.wait(), timeout=_EXTERNAL_HOOK_KILL_TIMEOUT,
                        )
            raise
        except Exception:
            logger.exception(
                "external %s command for container %s failed to run",
                action, container_name,
            )
        finally:
            entry["ready"].set()
            current = self._external_lifecycle_tasks.get(container_name)
            if current is entry and entry.get("task") is asyncio.current_task():
                self._external_lifecycle_tasks.pop(container_name, None)

    def _write_lifecycle_output(
        self, container_name: str, action: str, returncode: int | None,
        stdout_tail: bytes, stderr_tail: bytes,
    ) -> None:
        """Persist bounded hook output where only the controller can read it."""
        try:
            directory = self._data_dir / "external-hooks"
            directory.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", container_name)
            path = directory / f"{safe_name}-{action}.log"
            path.write_bytes(
                f"exit code: {returncode}\n--- stdout tail ---\n".encode()
                + stdout_tail
                + b"\n--- stderr tail ---\n"
                + stderr_tail
                + b"\n"
            )
        except OSError:
            logger.warning(
                "could not persist external %s output for container %s",
                action, container_name,
            )

    @staticmethod
    async def _read_bounded_output(process: Any) -> tuple[bytes, bytes]:
        """Drain both streams incrementally, keeping only a bounded tail.

        ``communicate()`` would buffer the entire stdout/stderr of a
        multi-minute lifecycle script in memory; only the last
        ``_EXTERNAL_HOOK_OUTPUT_TAIL`` bytes per stream are retained for the
        completion log.
        """

        async def drain(stream: Any, tail: bytearray) -> None:
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    return
                tail.extend(chunk)
                overflow = len(tail) - _EXTERNAL_HOOK_OUTPUT_TAIL
                if overflow > 0:
                    del tail[:overflow]

        stdout_tail, stderr_tail = bytearray(), bytearray()
        await asyncio.gather(
            drain(process.stdout, stdout_tail),
            drain(process.stderr, stderr_tail),
        )
        await process.wait()
        return bytes(stdout_tail), bytes(stderr_tail)

    async def _preparable_deployment_model(
        self, deployment_id: str, node_ids: list[str] | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Resolve a saved or safely promotable deployment for preparation."""
        deployment = self.store.deployment(deployment_id, include_private=True)
        direct_recovery: tuple[dict[str, Any], dict[str, Any]] | None = None
        if deployment is None and deployment_id.startswith("container:"):
            container = await self._resolve_discovered_container(deployment_id)
            runtime = self._container_runtime(container)
            deployment = self._discovered_deployment(
                container,
                runtime,
                container.get("model") or container.get("served_model"),
            )
            model = str((deployment.get("model") or {}).get("repository") or "")
            if node_ids and _is_path_reference(model):
                # A path-backed container launch is validated per node by the
                # agent probe; the plan only reports which hosts expose the
                # directory, so it needs no launch contract or promotion. A
                # container-internal cache path is not host-backed and keeps
                # the promotion gate below for the cache flow.
                availability = await self._local_path_availability(
                    model, node_ids,
                )
                if self._path_is_host_backed(
                    model, deployment.get("settings"), availability,
                ):
                    return deployment, model, "main"
            if not (
                deployment.get("direct_start")
                and deployment.get("promotable") is True
            ):
                raise ValueError(
                    "discovered deployment cannot prepare weights before promotion"
                )
            load_settings = container.get("load_settings") or {}
            direct_recovery = self._direct_start_launch_contract(
                container,
                runtime,
                str(
                    load_settings.get("model") or container.get("model")
                    or container.get("served_model") or ""
                ),
            )
            if direct_recovery is None:
                raise ValueError(
                    "discovered deployment launch identity could not be recovered"
                )
        if deployment is None:
            raise LookupError("deployment not found")
        if (
            deployment.get("kind") != DeploymentKind.MANAGED.value
            and not deployment_id.startswith("container:")
        ):
            raise ValueError("external endpoints do not use cached model weights")
        model = str(
            (direct_recovery[0].get("model") if direct_recovery else None)
            or (deployment.get("model") or {}).get("repository") or ""
        )
        # A path-backed model resolves through a mount on each node instead of
        # Virtual NAS, so preparation reports per-node path availability rather
        # than a transfer plan.
        if not model:
            raise ValueError("deployment does not reference a Hugging Face model")
        revision = (
            _optional_string(
                direct_recovery[1].get("model_revision")
                if direct_recovery else None
            )
            or _optional_string(deployment.get("model_revision"))
            or _optional_string(
                (deployment.get("model") or {}).get("revision")
            )
            or "main"
        )
        return deployment, model, revision

    def _llama_selective_artifact(
        self, deployment: dict[str, Any], model: str,
    ) -> list[str] | None:
        """Return the selected artifact files for a repo-relative bookmark.

        Llama.cpp selects GGUF files and NInfer selects one compiled
        ``.ninfer`` artifact. ``None`` means this deployment does not download
        a selected file set (a controller-local artifact, or another runtime).
        """
        runtime = str(deployment.get("runtime") or "")
        if runtime not in (
            RuntimeKind.LLAMA_CPP.value, RuntimeKind.NINFER.value,
        ):
            return None
        artifact = str(
            (deployment.get("model") or {}).get("artifact")
            or (deployment.get("settings") or {}).get("artifact")
            or ""
        )
        if not artifact or _artifact_is_controller_local(artifact):
            return None
        relative = self._validate_public_gguf_artifact(
            model, artifact, None,
            extensions=(".ninfer",) if runtime == RuntimeKind.NINFER.value
            else (".gguf",),
        )
        return self._expand_gguf_shard_files(relative)

    async def _selected_files_size(
        self, model: str, resolved_revision: str, files: list[str],
    ) -> int | None:
        """Estimate the Hub size of exactly the selected GGUF files.

        Returns ``None`` when the estimate is unavailable (offline, private
        repository, older agent) so capacity gating degrades to the exact
        per-node check that runs at prepare time.
        """
        virtual_nas = getattr(self.manager, "virtual_nas", None)
        estimate = getattr(virtual_nas, "estimate_selected_files_size", None)
        if not callable(estimate):
            return None
        try:
            size = await estimate(model, resolved_revision, files)
        except Exception:
            return None
        return size if isinstance(size, int) and not isinstance(size, bool) and size > 0 else None

    async def _path_preparation_plan(
        self, model: str, revision: str, node_ids: list[str],
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Report per-node availability of a host-path model directory.

        Returns ``None`` when *model* is not host-backed: a container-internal
        cache path also looks like a path, so it stays on the Hugging Face
        preparation flow unless the controller mounts the directory, the
        record is marked local, or a selected node exposes it.
        """
        if not _is_path_reference(model):
            return None
        availability = await self._local_path_availability(model, node_ids)
        if not self._path_is_host_backed(model, settings, availability):
            return None
        cluster_nodes = {
            str(node.get("id")): str(node.get("name") or node.get("id"))
            for node in await self.manager.cluster_nodes()
        }
        targets: list[dict[str, Any]] = []
        for node_id, available in availability.items():
            targets.append({
                "node_id": node_id,
                "node_name": cluster_nodes.get(node_id, node_id),
                "eligible": available,
                "reason": None if available
                else "Model path is not available on this node",
                "free_bytes": None,
                "required_free_bytes": None,
                "active_job_id": None,
                "active_job_status": None,
                "active_job_kind": None,
                "has_preparation_conflict": False,
                "preparation_conflict_reason": None,
                "has_required_weights": available,
                "has_model_cache": False,
                "download_eligible": False,
                "download_reason": None,
                "transfer_after_download_eligible": False,
                "transfer_after_download_reason": None,
                "transfer_after_download_required_free_bytes": None,
            })
        missing = [target for target in targets if not target["has_required_weights"]]
        return {
            "enabled": True,
            "model_id": model,
            "revision": revision,
            "path_backed": True,
            "resolved_revision": None,
            "source": None,
            "sources": [],
            "download": None,
            "download_error": None,
            "targets": targets,
            "staging_reserve_bytes": 0,
            "node_ids": list(node_ids),
            "eligible": not missing,
            "action": "ready",
            "download_node_id": None,
            "download_node_ids": [],
            "transfer_target_node_ids": [],
            "reason": (
                "; ".join(
                    f"{target['node_name']}: {target['reason']}"
                    for target in missing
                )
            ) or None,
        }

    async def _llama_preparation_plan(
        self, model: str, revision: str, files: list[str],
        node_ids: list[str],
        *, target_drive_ids: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Plan selective GGUF preparation for one llama.cpp bookmark.

        Readiness is per-file: a node is ready when any configured drive holds
        every selected file of the resolved revision (including snapshots the
        selective downloader marked as deliberately partial). Capacity is
        estimated per drive from the selected files' Hub sizes so undersized
        drives are flagged and secondary drives with room can be selected.
        """
        from .storage_drives import DEFAULT_DRIVE_ID, DEFAULT_DRIVE_LABEL, validate_drive_id

        requested_drives = {
            str(k): validate_drive_id(v)
            for k, v in (target_drive_ids or {}).items()
            if k and v
        }
        resolved = await self._resolved_model_revision(model, revision)
        required_bytes = await self._selected_files_size(model, resolved, files)
        inventory = {
            str(node.get("id")): node
            for node in await self.manager.model_cache_inventory()
        }
        nodes = {
            str(node.get("id")): node
            for node in await self.manager.cluster_nodes()
        }

        # Presence checks hit every selected agent; run them concurrently and
        # skip nodes cluster_nodes already reports offline. Results are
        # tri-state: True/False when the check answered, None when it could
        # not (offline, unreachable, or an older agent without the endpoint).
        presence = getattr(self.manager, "node_has_model_files", None)
        presence_available = callable(presence)

        def drives_for_node(node_id: str) -> list[dict[str, Any]]:
            entry = inventory.get(node_id) or {}
            raw = entry.get("drives")
            if isinstance(raw, list) and raw:
                return [dict(d) for d in raw if isinstance(d, dict)]
            return [{
                "id": DEFAULT_DRIVE_ID,
                "label": DEFAULT_DRIVE_LABEL,
                "is_primary": True,
                "free_size": entry.get("cache_free_size"),
                "total_size": entry.get("total_size"),
                "models": list(entry.get("models") or []),
            }]

        node_drive_lists = {node_id: drives_for_node(node_id) for node_id in node_ids}

        async def check_drive_presence(node_id: str, d_id: str) -> bool | None:
            node = nodes.get(node_id)
            if not presence_available or node is None or node.get("online") is False:
                return None
            try:
                if d_id != DEFAULT_DRIVE_ID:
                    return bool(await presence(node_id, model, resolved, files, drive_id=d_id))
                return bool(await presence(node_id, model, resolved, files))
            except Exception:
                return None

        check_keys: list[tuple[str, str]] = [
            (node_id, validate_drive_id(d.get("id")))
            for node_id in node_ids
            for d in node_drive_lists[node_id]
        ]
        raw_checks = await asyncio.gather(
            *(check_drive_presence(nid, did) for nid, did in check_keys),
            return_exceptions=True,
        )
        presence_by_drive: dict[tuple[str, str], bool | None] = {}
        for key, res in zip(check_keys, raw_checks):
            presence_by_drive[key] = res if isinstance(res, bool) else None

        targets: list[dict[str, Any]] = []
        for node_id in node_ids:
            node = nodes.get(node_id)
            entry = inventory.get(node_id) or {}
            if node is None:
                # An unknown, removed, or mistyped node ID must never look
                # downloadable; preparation would fail on it later anyway.
                targets.append({
                    "node_id": node_id,
                    "node_name": node_id,
                    "eligible": False,
                    "reason": "Unknown cluster node",
                    "free_bytes": None,
                    "required_free_bytes": None,
                    "active_job_id": None,
                    "active_job_status": None,
                    "active_job_kind": None,
                    "has_preparation_conflict": False,
                    "preparation_conflict_reason": None,
                    "has_required_weights": False,
                    "has_model_cache": False,
                    "download_eligible": False,
                    "download_reason": "Unknown cluster node",
                    "transfer_after_download_eligible": False,
                    "transfer_after_download_reason": None,
                    "transfer_after_download_required_free_bytes": None,
                })
                continue
            online = node.get("online") is not False
            capable = node_id == "local" or bool(
                entry.get("virtual_nas_download_capable", True)
            )
            multi_capable = node_id == "local" or bool(
                entry.get("multi_drive_capable", False)
            )
            node_drives = node_drive_lists[node_id]
            drive_presence: dict[str, bool] = {}
            for drive in node_drives:
                d_id = validate_drive_id(drive.get("id"))
                d_models = list(drive.get("models") or [])
                d_model_entry = next((
                    item for item in d_models
                    if isinstance(item, dict) and item.get("model_id") == model
                ), None)
                raw_p = presence_by_drive.get((node_id, d_id))
                if isinstance(raw_p, bool):
                    drive_presence[d_id] = raw_p
                else:
                    # A successful answer is authoritative even when it reports
                    # files missing; the inventory fallback applies only when
                    # the per-file check raised or was unavailable.
                    drive_presence[d_id] = bool(
                        d_model_entry
                        and not d_model_entry.get("partial")
                        and resolved in (d_model_entry.get("revisions") or [])
                    )
            has_weights = any(drive_presence.values())
            required_free = (
                download_required_free_bytes(required_bytes, 0)
                if required_bytes is not None and not has_weights
                else None
            )

            drive_options: list[dict[str, Any]] = []
            for drive in node_drives:
                d_id = validate_drive_id(drive.get("id"))
                d_label = str(
                    drive.get("label")
                    or (DEFAULT_DRIVE_LABEL if d_id == DEFAULT_DRIVE_ID else d_id)
                )
                d_is_primary = bool(drive.get("is_primary", d_id == DEFAULT_DRIVE_ID))
                d_models = list(drive.get("models") or [])
                d_model_entry = next((
                    item for item in d_models
                    if isinstance(item, dict) and item.get("model_id") == model
                ), None)
                d_free = (
                    entry.get("cache_free_size")
                    if d_is_primary and drive.get("free_size") is None
                    else drive.get("free_size")
                )
                if d_is_primary and entry.get("cache_free_size") is None and "cache_free_size" in entry:
                    d_free = None
                d_has_weights = drive_presence.get(d_id, False)
                d_multi_ok = d_id == DEFAULT_DRIVE_ID or multi_capable
                d_available = drive.get("available") is not False
                d_capacity_reason = None
                if not d_available:
                    d_capacity_reason = "Storage drive is unavailable or unmounted"
                elif not d_is_primary and d_free is None:
                    d_capacity_reason = "Free cache capacity is unavailable"
                elif (
                    not has_weights
                    and required_free is not None
                    and d_free is not None
                    and d_model_entry is None
                    and d_free < required_free
                ):
                    d_capacity_reason = (
                        "Not enough free cache space for the GGUF download"
                    )
                d_dl_ok = (
                    online and capable and d_multi_ok
                    and d_capacity_reason is None
                )
                d_dl_reason = (
                    None if d_dl_ok
                    else "Node is offline" if not online
                    else "Node must be updated before downloading from Hugging Face"
                    if not capable
                    else "Node must be updated before downloading to a secondary drive"
                    if not d_multi_ok
                    else d_capacity_reason
                )
                drive_options.append({
                    "id": d_id,
                    "label": d_label,
                    "is_primary": d_is_primary,
                    "free_bytes": d_free,
                    "total_bytes": drive.get("total_size"),
                    "has_required_weights": d_has_weights,
                    "has_model_cache": d_model_entry is not None,
                    "has_partial_model_cache": bool(
                        d_model_entry
                        and (d_model_entry.get("partial") or d_model_entry.get("has_partial_download"))
                    ),
                    "eligible": False,
                    "reason": None,
                    "download_eligible": d_dl_ok,
                    "download_reason": d_dl_reason,
                    "download_required_free_bytes": required_free,
                    "transfer_after_download_eligible": False,
                    "transfer_after_download_reason": None,
                })

            explicit_drive_id = requested_drives.get(str(node_id))
            if explicit_drive_id is not None:
                selected_drive = next(
                    (d for d in drive_options if d["id"] == explicit_drive_id),
                    None,
                )
                if selected_drive is None:
                    raise LookupError(
                        f"storage drive '{explicit_drive_id}' not found on node '{node_id}'"
                    )
            else:
                primary_opt = drive_options[0]
                ready_drive = next(
                    (d for d in drive_options if d["has_required_weights"]),
                    None,
                )
                if len(drive_options) == 1:
                    selected_drive = primary_opt
                elif ready_drive is not None:
                    selected_drive = ready_drive
                elif primary_opt["download_eligible"]:
                    selected_drive = primary_opt
                else:
                    fit_candidates = [
                        d for d in drive_options[1:] if d["download_eligible"]
                    ]
                    if fit_candidates:
                        fit_candidates.sort(key=lambda d: -(d.get("free_bytes") or 0))
                        selected_drive = fit_candidates[0]
                    else:
                        selected_drive = primary_opt

            targets.append({
                "node_id": node_id,
                "node_name": str(node.get("name") or node_id),
                "drive_id": selected_drive["id"],
                "drive_label": selected_drive["label"],
                "recommended_drive_id": selected_drive["id"],
                "drives": drive_options,
                "eligible": False,
                "reason": None,
                "free_bytes": selected_drive["free_bytes"],
                "required_free_bytes": required_free,
                "active_job_id": None,
                "active_job_status": None,
                "active_job_kind": None,
                "has_preparation_conflict": False,
                "preparation_conflict_reason": None,
                "has_required_weights": has_weights,
                "has_model_cache": selected_drive["has_model_cache"],
                "download_eligible": selected_drive["download_eligible"],
                "download_reason": selected_drive["download_reason"],
                "transfer_after_download_eligible": False,
                "transfer_after_download_reason": None,
                "transfer_after_download_required_free_bytes": None,
            })
        missing = [target for target in targets if not target["has_required_weights"]]
        blocked = [target for target in missing if not target["download_eligible"]]
        return {
            "enabled": True,
            "model_id": model,
            "revision": revision,
            "resolved_revision": resolved,
            "source": None,
            "sources": [],
            "download": None,
            "download_error": None,
            "targets": targets,
            "staging_reserve_bytes": 0,
            "node_ids": [str(node_id) for node_id in node_ids],
            "eligible": not blocked,
            "action": "ready" if not missing else "download",
            "download_node_id": missing[0]["node_id"] if missing else None,
            "download_node_ids": [
                target["node_id"] for target in missing if target["download_eligible"]
            ],
            "transfer_target_node_ids": [],
            "reason": (
                "; ".join(
                    f"{target['node_name']}: {target['download_reason']}"
                    for target in blocked
                )
            ) or None,
        }

    async def _prepare_llama_files(
        self, deployment: dict[str, Any], model: str, revision: str,
        files: list[str], node_ids: list[str],
        download_node_id: str | None = None,
        *, target_drive_ids: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Place the selected GGUF files on every selected node.

        One node seeds from Hugging Face (the saved or request-provided seed
        preference when set) and the rest receive file-scoped Virtual NAS
        streams, so duplicate Hub bandwidth is never paid for the same
        artifact.
        """
        from .storage_drives import DEFAULT_DRIVE_ID, validate_drive_id

        resolved = await self._resolved_model_revision(model, revision)
        seed = download_node_id or _optional_string(
            (deployment.get("settings") or {}).get("download_node_id")
        )
        initial_plan = await self._llama_preparation_plan(
            model, revision, files, node_ids,
            target_drive_ids=target_drive_ids,
        )
        if not initial_plan.get("eligible"):
            raise RuntimeError(
                str(initial_plan.get("reason") or "selected nodes are not eligible")
            )
        resolved_drive_map: dict[str, str] = {}
        for item in initial_plan.get("targets") or []:
            nid = item.get("node_id")
            did = item.get("drive_id")
            if nid in node_ids and did:
                resolved_drive_map[str(nid)] = validate_drive_id(did)
        if target_drive_ids:
            for nid, did in target_drive_ids.items():
                if nid in node_ids and did:
                    resolved_drive_map[str(nid)] = validate_drive_id(did)
        dist_kwargs = (
            {"target_drive_ids": resolved_drive_map}
            if any(v != DEFAULT_DRIVE_ID for v in resolved_drive_map.values())
            else {}
        )
        await self._distribute_gguf_artifact(
            model, resolved, files, node_ids, seed, revision,
            **dist_kwargs,
        )
        plan = await self._llama_preparation_plan(
            model, revision, files, node_ids,
            target_drive_ids=resolved_drive_map or target_drive_ids,
        )
        return {"workflow_id": None, "job_ids": [], "jobs": [], "plan": plan}

    async def _persist_prepared_revision(
        self, deployment_id: str, plan: dict[str, Any] | None,
    ) -> None:
        """Record the immutable revision preparation resolved for a launch."""
        resolved = (plan or {}).get("resolved_revision")
        if not isinstance(resolved, str) or not resolved:
            return
        stored = self.store.deployment(deployment_id, include_private=True)
        if stored is None:
            return
        settings = dict(stored.get("settings") or {})
        if settings.get("prepared_revision") == resolved:
            return
        settings["prepared_revision"] = resolved
        self.store.update_managed_routing(
            stored["id"],
            self._local_configuration(settings),
            stored.get("container_name"),
            stored.get("_base_url"),
        )

    async def _validated_strata_preparation_nodes(
        self, node_ids: list[str],
    ) -> list[str]:
        """Deduplicate and validate a Strata preparation selection.

        The Strata fast path fabricates its ready plan, so it must reject
        unknown node ids exactly like the generic planner: otherwise a
        stale client selection succeeds here and only the launch rejects it.
        """
        selected = list(dict.fromkeys(
            str(item).strip() for item in node_ids if str(item).strip()
        ))
        available = {
            str(node.get("id")) for node in await self.manager.cluster_nodes()
        }
        unknown = [node_id for node_id in selected if node_id not in available]
        if unknown:
            raise ValueError(f"unknown cluster node(s): {', '.join(unknown)}")
        return selected

    async def deployment_preparation_preflight(
        self, deployment_id: str, node_ids: list[str],
        target_drive_ids: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Plan per-node weight preparation for a saved or promoted launch."""
        deployment, model, revision = await self._preparable_deployment_model(
            deployment_id, node_ids,
        )
        path_plan = await self._path_preparation_plan(
            model, revision, node_ids, deployment.get("settings"),
        )
        if path_plan is not None:
            return path_plan
        files = self._llama_selective_artifact(deployment, model)
        if files is not None:
            return await self._llama_preparation_plan(
                model, revision, files, node_ids,
                target_drive_ids=target_drive_ids,
            )
        if deployment.get("runtime") == RuntimeKind.STRATA.value:
            # Strata downloads its own pinned checkpoint into the container's
            # data volume on first start, so the cluster cache never holds the
            # weights and sizing the whole repository would demand a
            # preparation no launch ever needs.
            selected_ids = await self._validated_strata_preparation_nodes(node_ids)
            return {
                "enabled": True, "model_id": model, "revision": revision,
                "sources": [],
                "targets": [
                    {
                        "node_id": node_id, "node_name": node_id,
                        "eligible": True, "has_required_weights": True,
                    }
                    for node_id in selected_ids
                ],
                "node_ids": selected_ids, "eligible": True,
                "action": "ready", "download_node_id": None,
                "download_node_ids": [],
                "transfer_target_node_ids": [], "reason": None,
                "staging_reserve_bytes": 0,
            }
        drive_kwargs = (
            {"target_drive_ids": target_drive_ids}
            if target_drive_ids is not None else {}
        )
        return await self.manager.recipe_model_preparation_preflight(
            model, revision, node_ids, **drive_kwargs,
        )

    async def deployment_prepare(
        self, deployment_id: str, node_ids: list[str],
        download_node_id: str | None = None,
        target_drive_ids: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Queue Virtual NAS preparation for a saved or promoted launch."""
        deployment, model, revision = await self._preparable_deployment_model(
            deployment_id, node_ids,
        )
        path_plan = await self._path_preparation_plan(
            model, revision, node_ids, deployment.get("settings"),
        )
        if path_plan is not None:
            return {
                "workflow_id": None, "job_ids": [], "jobs": [],
                "node_ids": list(node_ids), "action": "ready",
                "plan": path_plan,
            }
        files = self._llama_selective_artifact(deployment, model)
        if deployment.get("runtime") == RuntimeKind.STRATA.value:
            # Nothing to transfer: the container fetches its own pinned
            # checkpoint inside its data volume on first start.
            selected_ids = await self._validated_strata_preparation_nodes(node_ids)
            return {
                "workflow_id": None, "job_ids": [], "jobs": [],
                "node_ids": selected_ids, "action": "ready", "plan": None,
            }
        if files is not None:
            result = await self._prepare_llama_files(
                deployment, model, revision, files, node_ids, download_node_id,
                target_drive_ids=target_drive_ids,
            )
        else:
            prep_kwargs: dict[str, Any] = {}
            if download_node_id is not None:
                prep_kwargs["download_node_id"] = download_node_id
            if target_drive_ids is not None:
                prep_kwargs["target_drive_ids"] = target_drive_ids
            result = await self.manager.queue_recipe_model_preparation(
                model, revision, node_ids, **prep_kwargs,
            )
        await self._persist_prepared_revision(deployment_id, result.get("plan"))
        return result

    async def deployment_logs(self, deployment_id: str, tail: Any = 300) -> dict[str, Any]:
        """Return recent container logs for a deployment, all ranks included."""
        deployment = self.store.deployment(deployment_id, include_private=True)
        if not deployment and deployment_id.startswith("container:"):
            container = await self._resolve_discovered_container(deployment_id)
            deployment = self._discovered_deployment(
                container, self._container_runtime(container),
                container.get("model") or container.get("served_model"),
            )
        if not deployment:
            raise LookupError("deployment not found")
        if (
            deployment.get("kind") != DeploymentKind.MANAGED.value
            and not str(deployment_id).startswith("container:")
        ):
            raise ValueError("external endpoints have no managed logs")
        try:
            bounded_tail = min(100_000, max(1, int(tail)))
        except (TypeError, ValueError) as exc:
            raise ValueError("tail must be an integer") from exc

        manager_id = deployment.get("settings", {}).get("manager_deployment_id")
        cluster = next(
            (
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id") == manager_id
            ),
            None,
        ) if manager_id else None
        if cluster is None:
            cluster = self._owning_cluster_deployment(deployment.get("container_name"))

        if cluster:
            members = [
                member for member in (cluster.get("members") or [])
                if isinstance(member, dict) and member.get("container_name")
            ]
            if members:
                def member_rank(member: dict[str, Any]) -> int:
                    try:
                        rank = member.get("rank")
                        return int(rank) if rank is not None else 2 ** 31
                    except (TypeError, ValueError):
                        return 2 ** 31

                members.sort(key=member_rank)
                results = await asyncio.gather(
                    *(self.manager._member_action(member, "logs", log_tail=bounded_tail)
                      for member in members),
                    return_exceptions=True,
                )

                def member_body(
                    member: dict[str, Any], result: Any,
                ) -> tuple[str, str | None]:
                    error = None
                    logs = result.get("logs") if isinstance(result, dict) else None
                    if isinstance(logs, str) and logs:
                        return logs, error
                    # Ranks still queued/creating — and older agents that
                    # reply 404 until Docker creates the container — have
                    # no logs yet; the coordinator's launch status is the
                    # useful signal there.
                    phase = member.get("phase") or {}
                    message = phase.get("message") or (
                        "Waiting for the node agent to begin launch"
                        if member.get("status") in {"queued", "creating"}
                        else "No output has been reported yet"
                    )
                    body = f"=== Coordinator launch status ===\n{message}"
                    if isinstance(result, Exception):
                        error = str(result)
                        body += f"\n\nAgent log request: {error}"
                    return body, error

                def member_section(member: dict[str, Any], body: str) -> str:
                    label = f"rank {member.get('rank')} · node {member.get('node_id')}"
                    return f"===== {label} ({member.get('container_name')}) =====\n{body}"

                sections = []
                public_members = []
                for member, result in zip(members, results):
                    body, error = member_body(member, result)
                    sections.append(member_section(member, body))
                    public_member = {
                        "node_id": member.get("node_id"),
                        "rank": member.get("rank"),
                        "container_name": member.get("container_name"),
                        "logs": body,
                    }
                    for field in ("node_name", "status"):
                        if member.get(field) is not None:
                            public_member[field] = member[field]
                    if error is not None:
                        # This is the same transport detail already present in
                        # the backward-compatible aggregate fallback above.
                        public_member["error"] = error
                    public_members.append(public_member)
                return {
                    "logs": "\n\n".join(sections),
                    "members": public_members,
                }

        container = deployment.get("container_name")
        if not container:
            raise LookupError("managed container not found")
        if deployment_id.startswith("container:") and not deployment.get("managed"):
            return {"logs": await self.manager.get_logs(container, bounded_tail)}
        return {"logs": await self.manager.get_cluster_member_logs(container, bounded_tail)}

    async def delete_deployment(self, deployment_id: str) -> dict[str, Any]:
        # Start/stop can replace the Manager deployment and its member names.
        # Take the same record lock before reading either catalog so deletion
        # cannot act on a stale pre-relaunch snapshot.
        async with self._deployment_lifecycle_lock(deployment_id):
            return await self._delete_deployment_locked(deployment_id)

    async def _delete_deployment_locked(
        self, deployment_id: str,
    ) -> dict[str, Any]:
        # A provisional row is visible while Docker launch is in flight. Wait
        # only for that deployment to settle; unrelated removals must remain
        # responsive during a slow image pull or container startup.
        provisional = self.store.deployment(deployment_id, include_private=True)
        if provisional:
            launch_complete = self._deployment_launches.get(provisional["id"])
            if launch_complete is not None:
                await launch_complete.wait()
        deployment = self.store.deployment(deployment_id, include_private=True)
        discovered = False
        if not deployment and deployment_id.startswith("container:"):
            container = await self._resolve_discovered_container(deployment_id)
            deployment = self._discovered_deployment(
                container, self._container_runtime(container),
                container.get("model") or container.get("served_model"),
            )
            discovered = True
        if not deployment:
            raise LookupError("deployment not found")
        manager_id = deployment.get("settings", {}).get("manager_deployment_id")
        linked = next((
            item for item in getattr(self.manager, "deployments", [])
            if isinstance(item, dict) and item.get("id")
            and item.get("sparkdeck_record_id") == deployment.get("id")
        ), None)
        owner = self._owning_cluster_deployment(deployment.get("container_name"))
        cluster_removed = False
        manager_missing = False
        if manager_id:
            try:
                result = await self.manager.deployment_action(manager_id, "remove")
            except (LookupError, ValueError) as exc:
                if not _is_missing_deployment_error(exc):
                    raise
                manager_missing = True
            else:
                if not result.get("ok"):
                    raise RuntimeError(
                        "; ".join(result.get("errors") or ["cluster removal failed"])
                    )
                cluster_removed = True
        if manager_missing:
            # Manager can replace a deployment under its own lifecycle lock
            # (for example, an automatic vLLM capacity adjustment) without
            # taking this service's record lock. Refresh both catalogs after
            # the old ID is confirmed absent so its replacement is not orphaned.
            deployment = (
                self.store.deployment(deployment_id, include_private=True)
                or deployment
            )
            refreshed_manager_id = (
                deployment.get("settings", {}).get("manager_deployment_id")
            )
            linked = next((
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id") and (
                    item.get("sparkdeck_record_id") == deployment.get("id")
                    or item.get("id") == refreshed_manager_id
                )
            ), None)
            owner = self._owning_cluster_deployment(
                deployment.get("container_name"),
            )
            manager_id = refreshed_manager_id or manager_id
        current_owner = linked or owner
        if (
            not cluster_removed and current_owner
            and (manager_missing or current_owner["id"] != manager_id)
        ):
            # Removing one rank of a cluster would leave the health monitor to
            # resurrect the deployment. This also covers a stale saved Manager
            # ID when the container has since been adopted by another cluster.
            try:
                result = await self.manager.deployment_action(
                    current_owner["id"], "remove",
                )
            except (LookupError, ValueError) as exc:
                if not _is_missing_deployment_error(exc):
                    raise
                cluster_removed = True
            else:
                if not result.get("ok"):
                    raise RuntimeError(
                        "; ".join(result.get("errors") or ["cluster removal failed"])
                    )
                cluster_removed = True
        if not cluster_removed and manager_id:
            cluster_removed = await self._remove_orphaned_cluster_members(
                deployment, str(manager_id),
            )
        if not cluster_removed and (
            deployment["kind"] == DeploymentKind.MANAGED.value or discovered
        ) and deployment.get("container_name"):
            try:
                await self.manager.remove_container(deployment["container_name"])
            except Exception as exc:
                if not _is_missing_container_error(exc):
                    raise
        if not discovered:
            self._delete_credential(deployment_id, deployment.get("_credential_ref"))
            self.store.delete_deployment(deployment_id)
        self._invalidate_external_probe_cache(deployment_id)
        return {"ok": True, "id": deployment_id}

    async def _remove_orphaned_cluster_members(
        self, deployment: dict[str, Any], manager_id: str,
    ) -> bool:
        """Remove every persisted rank after its Manager record disappeared."""
        node_ids = [
            str(node_id).strip()
            for node_id in (deployment.get("settings") or {}).get("node_ids") or []
            if str(node_id).strip()
        ]
        if not node_ids:
            return False
        primary_name = str(deployment.get("container_name") or "")
        primary_prefix = f"cluster-{manager_id}-r0-"
        suffix = (
            primary_name[len(primary_prefix):]
            if primary_name.startswith(primary_prefix) else ""
        )
        if not suffix:
            if len(node_ids) > 1 or any(
                node_id != LOCAL_NODE_ID for node_id in node_ids
            ):
                raise RuntimeError(
                    "saved cluster member names are unavailable; refusing to "
                    "delete the deployment record while remote ranks may remain"
                )
            return False
        members = [
            {
                "node_id": node_id,
                "rank": rank,
                "container_name": f"cluster-{manager_id}-r{rank}-{suffix}",
            }
            for rank, node_id in enumerate(node_ids)
        ]
        result = await self.manager.remove_orphaned_deployment_members(members)
        if not result.get("ok"):
            raise RuntimeError(
                "; ".join(result.get("errors") or ["cluster removal failed"])
            )
        return True

    def _clone_launch_configuration(
        self, stored: dict[str, Any], runtime: RuntimeKind,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Normalize persisted and Manager-owned settings for a fresh launch."""
        settings = copy.deepcopy(stored.get("settings") or {})
        manager_id = settings.get("manager_deployment_id")
        manager_deployment = None
        lookup = getattr(self.manager, "_deployment", None)
        if manager_id and callable(lookup):
            manager_deployment = lookup(str(manager_id))
        if manager_deployment is None and manager_id:
            manager_deployment = next((
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and str(item.get("id")) == str(manager_id)
            ), None)
        launch_settings = (
            copy.deepcopy(manager_deployment.get("launch_settings"))
            if isinstance(manager_deployment, dict)
            and isinstance(manager_deployment.get("launch_settings"), dict)
            else {}
        )
        launch_inputs = {
            **settings,
            **launch_settings,
            "engine": runtime.value,
        }
        sanitize_args = getattr(
            self.manager, "_without_sensitive_cli_credentials", None,
        )
        extra_args = list(launch_inputs.get("extra_args") or [])
        if callable(sanitize_args):
            extra_args = sanitize_args(extra_args)
        launch_inputs["extra_args"] = extra_args
        normalized = self._local_configuration(launch_inputs)
        controls = self.manager._deployment_launch_controls(launch_inputs)

        if manager_deployment is not None:
            # The live Manager argv is authoritative. A historical
            # ``settings.launch_controls`` object may describe an older edit;
            # carrying it into a bookmark would rewrite the copied argv on its
            # first preview/start.
            normalized["launch_controls"] = controls

        def preserve(key: str, value: Any) -> None:
            if value is not None:
                normalized[key] = value

        def replace_from_manager(key: str, value: Any) -> None:
            if manager_deployment is None:
                preserve(key, value)
            elif value is None:
                normalized.pop(key, None)
            else:
                normalized[key] = value

        for pricing_key in (
            "input_cost_per_1m", "cache_cost_per_1m", "output_cost_per_1m",
        ):
            preserve(pricing_key, launch_inputs.get(pricing_key))
        replace_from_manager("context_length", controls.get("context_window"))
        replace_from_manager("max_concurrency", controls.get("max_concurrency"))
        if runtime is RuntimeKind.VLLM:
            replace_from_manager(
                "tensor_parallel_size", controls.get("tensor_parallel_size"),
            )
            replace_from_manager(
                "pipeline_parallel_size", controls.get("pipeline_parallel_size"),
            )
        if runtime is RuntimeKind.SGLANG:
            replace_from_manager(
                "tensor_parallel_size", launch_inputs.get("sg_tp_size"),
            )
            replace_from_manager(
                "max_running_requests", controls.get("max_concurrency"),
            )
            replace_from_manager(
                "mem_fraction_static", launch_inputs.get("sg_mem_fraction"),
            )
        elif runtime is RuntimeKind.LLAMA_CPP:
            replace_from_manager("parallel_slots", controls.get("max_concurrency"))
            replace_from_manager("gpu_layers", launch_inputs.get("llama_gpu_layers"))

        for runtime_identity_key in (
            "manager_deployment_id", "managed_by", "automation_run_id",
        ):
            normalized.pop(runtime_identity_key, None)
        return normalized, launch_settings

    def _clone_llama_artifact_identity(
        self, repository: str, artifact: Any,
        extensions: tuple[str, ...] = (".gguf",),
    ) -> tuple[str | None, str | None]:
        """Restore a Manager cache reference and its pinned snapshot revision."""
        value = _optional_string(artifact)
        if value is None:
            return None, None
        normalized = value.replace("\\", "/")
        parts = PurePosixPath(normalized).parts
        encoded_repository = "models--" + repository.replace("/", "--")
        if (
            len(parts) >= 4
            and parts[0].casefold() == encoded_repository.casefold()
            and parts[1].casefold() == "snapshots"
            and re.fullmatch(r"[0-9a-f]{40}", parts[2], re.IGNORECASE)
        ):
            relative = "/".join(parts[3:])
            return (
                self._validate_public_gguf_artifact(
                    repository, relative, None, extensions=extensions,
                ).as_posix(),
                parts[2],
            )
        return value, None

    async def clone_deployment(self, deployment_id: str) -> dict[str, Any]:
        """Copy a persisted or discovered configuration without its live runtime."""
        async with self._deployment_create_lock:
            if deployment_id.startswith("container:"):
                container = await self._resolve_discovered_container(deployment_id)
                runtime = RuntimeKind(self._container_runtime(container))
                load_settings = dict(container.get("load_settings") or {})
                if load_settings.get("editable") is False:
                    raise ValueError(
                        "discovered deployment cannot be cloned safely because its "
                        "launch command contains credentials or unsupported arguments"
                    )
                extra_args = [
                    str(value) for value in load_settings.get("extra_args") or []
                ]
                self._reject_sensitive_launch_args(extra_args)
                environment = normalize_runtime_environment(
                    load_settings.get("environment"), runtime.value,
                )
                controls = _discovered_launch_controls(
                    self.manager, runtime.value, load_settings, extra_args,
                )
                try:
                    tensor_parallel = max(
                        1, int(controls.get("tensor_parallel_size") or 1),
                    )
                except (TypeError, ValueError):
                    tensor_parallel = 1
                model = str(
                    load_settings.get("model") or container.get("model")
                    or container.get("served_model") or ""
                ).strip()
                if not model:
                    raise ValueError(
                        "could not determine the discovered deployment model"
                    )
                settings = self._local_configuration({
                    **load_settings,
                    "extra_args": extra_args,
                    "environment": environment,
                    "launch_controls": controls,
                    "context_length": controls.get("context_window"),
                    "max_concurrency": controls.get("max_concurrency"),
                    "tensor_parallel_size": controls.get("tensor_parallel_size"),
                    "pipeline_parallel_size": controls.get("pipeline_parallel_size"),
                    "image": container.get("image"),
                    # A clone is an unlaunched bookmark. Its topology is selected
                    # when Run is pressed; it must not claim the source container.
                    "node_ids": [],
                    "deployment_mode": (
                        "sharded" if tensor_parallel > 1 else "single"
                    ),
                })
                stored = {
                    "id": deployment_id,
                    "alias": str(
                        container.get("alias") or container.get("served_model")
                        or model
                    ),
                    "runtime": runtime.value,
                    "kind": DeploymentKind.MANAGED.value,
                    "model": {
                        "repository": model,
                        "revision": None,
                        # The inspection result records NInfer's positional
                        # artifact as an in-container cache path; the clone
                        # bookmark needs the repo-relative path (subdirectories
                        # included) so its first launch can re-resolve it. An
                        # arbitrary mount is not a Hub snapshot, so such
                        # containers cannot be cloned into a bookmark.
                        "artifact": (
                            _repo_relative_ninfer_artifact(
                                load_settings.get("artifact_path")
                            )
                            if runtime is RuntimeKind.NINFER
                            and load_settings.get("artifact_path")
                            else load_settings.get("artifact")
                        ),
                        "quantization": (
                            load_settings.get("quantization")
                            or container.get("variant")
                        ),
                    },
                    "settings": settings,
                    "desired_state": "stopped",
                }
                if runtime is RuntimeKind.NINFER and not stored["model"]["artifact"]:
                    raise ValueError(
                        "cannot clone this NInfer container: its artifact is "
                        "not a Hugging Face cache snapshot, so no repo-relative "
                        "reference can be derived; deploy the artifact from the "
                        "Models page instead"
                    )
            else:
                stored = self.store.deployment(deployment_id, include_private=True)
            if not stored:
                raise LookupError("deployment not found")

            root_alias = re.sub(
                r"^\(Copy(?: \d+)?\)\s+", "", str(stored["alias"]), count=1,
            ).strip() or str(stored["alias"])
            aliases = {
                str(item.get("alias") or "").casefold()
                for item in self.store.deployments()
            }
            copy_number = 1
            while True:
                prefix = "(Copy)" if copy_number == 1 else f"(Copy {copy_number})"
                alias = f"{prefix} {root_alias}"
                if alias.casefold() not in aliases:
                    break
                copy_number += 1

            clone_id = str(uuid.uuid4())
            kind = DeploymentKind(str(stored["kind"]))
            runtime = RuntimeKind(str(stored["runtime"]))
            settings, launch_settings = self._clone_launch_configuration(
                stored, runtime,
            )
            if kind is DeploymentKind.MANAGED:
                settings.pop("port", None)
            model = stored.get("model") or {}
            repository = str(model.get("repository") or "")
            artifact = model.get("artifact")
            revision = _optional_string(model.get("revision"))
            if runtime is RuntimeKind.LLAMA_CPP:
                artifact, snapshot_revision = self._clone_llama_artifact_identity(
                    repository,
                    launch_settings.get("llama_artifact") or artifact,
                )
                revision = snapshot_revision or revision
            clone_base_url = (
                stored.get("_base_url")
                if kind is DeploymentKind.EXTERNAL else None
            )
            clone = Deployment(
                id=clone_id,
                alias=alias,
                runtime=runtime,
                kind=kind,
                model=ModelIdentity(
                    repository=repository,
                    revision=revision,
                    artifact=artifact,
                    quantization=_optional_string(model.get("quantization")),
                ),
                settings=settings,
                base_url_set=bool(clone_base_url),
                desired_state=(
                    "stopped" if kind is DeploymentKind.MANAGED
                    else str(stored.get("desired_state") or "running")
                ),
            )

            credential_ref = None
            if stored.get("_credential_ref"):
                api_key = self._get_credential(
                    stored["id"], stored.get("_credential_ref"),
                )
                if api_key is None:
                    raise RuntimeError(
                        "deployment credential could not be read from OS credential storage"
                    )
                credential_ref = self._store_credential(clone_id, api_key)
            try:
                self.store.add_deployment(
                    clone, clone_base_url, credential_ref,
                )
            except Exception:
                self._delete_credential(clone_id, credential_ref)
                raise

            result = self.store.deployment(clone_id) or clone.to_dict()
            if kind is DeploymentKind.MANAGED:
                result["status"] = "saved"
                node_ids = [str(item) for item in settings.get("node_ids") or []]
                if node_ids:
                    result["node_ids"] = node_ids
                result.update(self._saved_layout_contract(settings, clone.runtime.value))
            return result

    def _managed_deployment_reserved_selectors(
        self, model: str, settings: dict[str, Any],
        runtime: str = "",
    ) -> list[str]:
        """Return the selectors a saved managed launch will publish.

        ``runtime`` is the store record's runtime: runtimes whose public id
        lives in saved settings rather than argv (Strata's launch control)
        need it to resolve a bookmark's future served name.
        """
        selectors = [model] if model else []
        resolver = getattr(self.manager, "_deployment_served_models", None)
        if callable(resolver):
            selectors.extend(resolver({
                "model": model,
                "runtime": runtime,
                "launch_settings": {**settings, "model": model},
            }))
        return selectors

    async def _assert_deployment_alias_available(
        self, alias: str, deployment_id: str,
    ) -> None:
        """Display aliases stay unique across the whole deployment catalog.

        Repository and served selectors are deliberately not checked here:
        multiple records may target the same model, and a live overlap is
        reported by ``_deployment_selector_warnings`` when a start is
        requested.
        """
        folded = alias.casefold()
        for item in await self.deployments():
            if str(item.get("id") or "") == deployment_id:
                continue
            identity_occupied = {
                str(item.get("id") or "").casefold(),
                str(item.get("alias") or "").casefold(),
            }
            if folded in identity_occupied:
                raise ValueError(f"deployment alias '{alias}' is already in use")

    async def _next_available_deployment_alias(self, base: str) -> str:
        """Return ``base``, suffixed -2, -3, ... until the alias is free.

        Creation never fails on a taken alias: multiple profiles of one
        model are routine, and the display alias is the only namespace
        creation must keep unique.
        """
        occupied: set[str] = set()
        for item in await self.deployments():
            occupied.add(str(item.get("id") or "").strip().casefold())
            occupied.add(str(item.get("alias") or "").strip().casefold())
        base = base.strip()
        if base.casefold() not in occupied:
            return base
        for index in range(2, 101):
            candidate = f"{base}-{index}"
            if candidate.casefold() not in occupied:
                return candidate
        return f"{base}-{uuid.uuid4().hex[:8]}"

    async def _start_action_selector_warnings(self, deployment_id: str) -> list[str]:
        """Resolve the record a start action targets, then collect its warnings."""
        stored = self.store.deployment(deployment_id, include_private=True)
        if not stored and deployment_id.startswith("container:"):
            container = await self._resolve_discovered_container(deployment_id)
            stored = self._discovered_deployment(
                container,
                self._container_runtime(container),
                container.get("model") or container.get("served_model"),
            )
        if stored:
            return await self._deployment_selector_warnings(stored)
        return []

    async def _deployment_selector_warnings(
        self, deployment: dict[str, Any],
    ) -> list[str]:
        """Warn when a launch reuses a request id a live deployment serves.

        Records may share repository and served selectors while saved or
        stopped, and a shared name is permitted at launch: routing resolves
        it to the most recently deployed owner. Running two deployments under
        the same request id is legitimate (parallel profiles, an A/B pair),
        so the overlap surfaces as a soft warning on the action instead of
        blocking it. A discovered container start is a real launch too (its
        Docker restart or promotion refreshes the owner recency); only
        registered external endpoints stay exempt, because SparkDeck does
        not own their lifecycle and their desired state cannot reserve a
        launch.
        """
        kind = str(deployment.get("kind") or "")
        if kind != DeploymentKind.MANAGED.value and not str(
            deployment.get("id") or ""
        ).startswith("container:"):
            return []
        requested: list[tuple[str, str]] = []
        seen: set[str] = set()
        candidates: list[tuple[str, str]] = [
            (str(deployment.get("alias") or ""), "alias"),
            *(
                (str(item), "selector")
                for item in self._managed_deployment_reserved_selectors(
                    str((deployment.get("model") or {}).get("repository") or ""),
                    dict(deployment.get("settings") or {}),
                    str(deployment.get("runtime") or ""),
                )
            ),
        ]
        for selector, label in candidates:
            folded = selector.strip().casefold()
            if not selector.strip() or folded in seen:
                continue
            seen.add(folded)
            requested.append((selector.strip(), label))
        if not requested:
            return []
        warnings: list[str] = []
        for item in await self.deployments():
            item_id = str(item.get("id") or "")
            if item_id == str(deployment.get("id")):
                continue
            external_endpoint = (
                item.get("kind") == DeploymentKind.EXTERNAL.value
                and not item_id.startswith("container:")
                and not item.get("has_start_hook")
                and not item.get("has_stop_hook")
            )
            if external_endpoint and item.get("status") != "running":
                # Saved intent does not control an external server. An offline
                # copied endpoint must not prevent a real managed launch.
                continue
            instances = item.get("instances")
            # Independent Stop leaves the parent running intent intact. Once
            # every group has explicitly finished stopping, that stale intent
            # must not reserve selectors. Pending recreation still owns them.
            all_groups_stopped = (
                item.get("deployment_mode") == "grouped_sharded"
                and item.get("status") == "stopped"
                and item.get("launch_phase") == "stopped"
                and isinstance(instances, list)
                and bool(instances)
                and all(
                    isinstance(instance, dict)
                    and instance.get("status") == "stopped"
                    and instance.get("desired_state") == "stopped"
                    for instance in instances
                )
            )
            if (
                item_id not in self._deployment_launches
                and str(item.get("status") or "") not in {"running", "starting"}
                and (
                    str(item.get("desired_state") or "") != "running"
                    or all_groups_stopped
                )
            ):
                continue
            item_alias = str(item.get("alias") or "")
            public_ids = self._deployment_public_model_ids(item)
            if not external_endpoint and public_ids == ([item_alias] if item_alias else []):
                # A live record without configured served names publishes its
                # repository id (the runtime default request id) alongside
                # its alias.
                repository = str(
                    (item.get("model") or {}).get("repository") or ""
                ).strip()
                if repository:
                    public_ids = [*public_ids, repository]
            occupied = {
                item_alias.casefold(),
                *(str(value).casefold() for value in public_ids),
            }
            for selector, label in requested:
                if selector.casefold() in occupied:
                    message = (
                        f"deployment {label} '{selector}' is already served by "
                        f"running deployment '{item.get('alias')}'; requests "
                        "using that name may reach either deployment while "
                        "both run"
                    )
                    if message not in warnings:
                        warnings.append(message)
        return warnings

    async def rename_deployment(self, deployment_id: str, alias: Any) -> dict[str, Any]:
        alias = str(alias or "").strip()
        if not alias:
            raise ValueError("alias is required")
        if deployment_id.startswith("container:"):
            async with self._deployment_lifecycle_lock(deployment_id):
                container = await self._resolve_discovered_container(deployment_id)
                name = str(container.get("name") or "")
                if self._owning_cluster_deployment(name) is not None:
                    raise ValueError(
                        "rename the cluster deployment instead of one discovered member"
                    )
                self._reject_external_lifecycle_in_flight(name)
                async with self._deployment_alias_lock:
                    await self._assert_deployment_alias_available(
                        alias, deployment_id,
                    )
                    await self.manager.update_container_alias(name, alias)
                return await self.deployment_detail(deployment_id)
        stored = self.store.deployment(deployment_id, include_private=True)
        if not stored:
            raise LookupError("deployment not found")
        async with self._deployment_alias_lock:
            await self._assert_deployment_alias_available(alias, deployment_id)
            manager_id = stored.get("settings", {}).get("manager_deployment_id")
            if manager_id:
                # Keep the Manager record in sync so /api/state and MCP cluster
                # listings (and future Manager-driven rebuilds) use the new name.
                self.manager.update_deployment_alias(manager_id, alias)
            self.store.update_alias(stored["id"], alias)
        stored.pop("_base_url", None)
        stored.pop("_credential_ref", None)
        return {**stored, "alias": alias}

    def _owning_cluster_deployment(self, container_name: str | None) -> dict[str, Any] | None:
        """Return the managed cluster deployment a container is a rank of."""
        if not container_name:
            return None
        return next(
            (
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id")
                and any(
                    isinstance(member, dict)
                    and member.get("container_name") == container_name
                    for member in (item.get("members") or [])
                )
            ),
            None,
        )

    async def _resolve_discovered_container(self, deployment_id: str) -> dict[str, Any]:
        name = deployment_id.removeprefix("container:")
        try:
            container = next(
                (item for item in await self.manager.list_containers()
                 if item.get("name") == name),
                None,
            )
        except Exception as exc:
            raise LookupError("managed container is unavailable") from exc
        if container is None or self._container_runtime(container) not in self.registry.kinds:
            raise LookupError("managed container not found")
        return container

    def _discovered_deployment(
        self, container: dict[str, Any], runtime: str, model: str
    ) -> dict[str, Any]:
        phase = container.get("phase") if isinstance(container.get("phase"), dict) else {}
        status = _managed_container_status(container)
        if not container.get("managed") and container.get("status") == "created":
            # Docker-created external containers are idle and startable. The
            # same state remains a launch phase for SparkDeck-managed runs.
            status = "stopped"
        settings = self._safe_configuration(container.get("load_settings") or {})
        if settings.get("context_length") is None and settings.get("context_window") is not None:
            settings["context_length"] = settings["context_window"]
        direct_recovery = (
            self._direct_start_launch_contract(container, runtime, model)
            if container.get("direct_start") else None
        )
        direct_portable = bool(
            direct_recovery
            and self._recovered_launch_is_portable(direct_recovery[0])
            and container.get("mounts_replayable") is True
            and container.get("launch_prefix_replayable") is True
            and container.get("environment_replayable") is True
            and container.get("user_replayable") is True
            and container.get("working_dir_replayable") is True
            and container.get("gpu_requests_replayable") is True
            and container.get("ipc_mode_replayable") is True
            and container.get("read_only_rootfs_replayable") is True
            and container.get("runtime_contract_replayable") is True
            and self._direct_start_has_replayable_network_topology(
                container, direct_recovery[1],
            )
            and container.get("resource_constraints_replayable") is True
            and container.get("image_replayable") is True
        )
        result = {
            # Synthetic IDs intentionally key by container name. A cluster
            # deployment ID may be shared by several ranks and cannot identify
            # an individual legacy container action safely.
            "id": f"container:{container.get('name')}",
            "alias": container.get("alias") or container.get("served_model") or model,
            "runtime": runtime,
            "kind": "managed" if container.get("managed") else "external",
            "model": {
                "repository": model, "revision": None, "artifact": None,
                "quantization": container.get("variant"),
            },
            "status": status,
            "container_name": container.get("name"),
            "settings": settings,
            "base_url_set": bool(container.get("port")),
            "port": container.get("port"),
            "managed": bool(container.get("managed")),
            # An unmanaged container has no persisted desired state. Distinguish
            # a SparkDeck explicit Stop (kept in the manager's stop ledger) from
            # an unexpected Docker exit so the Logs view does not report a crash
            # as an intentional shutdown.
            "desired_state": (
                "stopped"
                if str(container.get("name") or "") in getattr(
                    self.manager, "_explicitly_stopped_containers", (),
                )
                else "running"
            ),
            "promotable": (
                (container.get("load_settings") or {}).get("editable") is not False
                and not str(container.get("start_command") or "").strip()
                and not str(container.get("stop_command") or "").strip()
                and (not container.get("direct_start") or direct_portable)
            ),
            "controllable": True,
            "logs_available": True,
            "removable": True,
        }
        served_models = container.get("served_models")
        if isinstance(served_models, list):
            result["served_models"] = list(served_models)
        if container.get("served_model"):
            result["served_model"] = container["served_model"]
        # Label-defined lifecycle hooks are advertised as capability booleans
        # only. The raw shell strings can embed paths or tokens and must not
        # appear in the unauthenticated list/detail payloads; the action
        # dispatcher re-resolves the container summary for the real commands.
        result["has_start_hook"] = bool(
            str(container.get("start_command") or "").strip()
        )
        result["has_stop_hook"] = bool(
            str(container.get("stop_command") or "").strip()
        )
        result["has_settings_env_file"] = bool(
            str(container.get("settings_env_file") or "").strip()
        )
        result["direct_start"] = bool(container.get("direct_start"))
        last_deployed_at = _container_last_deployed_at(container)
        if last_deployed_at is not None:
            result["last_deployed_at"] = last_deployed_at
        try:
            tensor_parallel = max(
                1, int(result["settings"].get("tensor_parallel_size") or 1),
            )
        except (TypeError, ValueError):
            tensor_parallel = 1
        result.update({
            "deployment_mode": "sharded" if tensor_parallel > 1 else "single",
            "required_node_count": tensor_parallel,
        })
        if direct_recovery is not None:
            result.update(direct_recovery[1])
        if status == "starting" and phase:
            result.update({
                "launch_phase": str(phase.get("phase") or "starting"),
                "launch_message": str(phase.get("message") or "Container is starting"),
            })
        return result

    def _shared_selector_owners(
        self,
        deployments: list[dict[str, Any]],
        request_owners: dict[str, set[str]],
    ) -> dict[str, str]:
        """Choose the live owner each shared request id routes to.

        Mirrors the inference path: an exact live id/alias match keeps the
        name, a routing policy publishes the shared name on its first live
        member (the priority instance), otherwise the most recently deployed
        owner wins. The catalog must publish the shared name on the same
        owner inference prefers or discovery and inference disagree.
        """
        by_id = {deployment["id"]: deployment for deployment in deployments}
        winners: dict[str, str] = {}
        for model_id, owners in request_owners.items():
            if len(owners) < 2:
                continue
            exact = self.store.deployment(model_id, include_private=True)
            if exact is not None and exact["id"] in owners:
                winners[model_id] = str(exact["id"])
                continue
            policy = self._model_routing_policies.get(model_id)
            if policy is not None:
                priority = next(
                    (
                        str(member["deployment_id"])
                        for member in policy["members"]
                        if member["deployment_id"] in by_id
                        and member["deployment_id"] in owners
                    ),
                    None,
                )
                if priority is not None:
                    winners[model_id] = priority
                    continue
            candidates = [by_id[owner] for owner in owners if owner in by_id]
            if not candidates:
                continue
            winners[model_id] = str(
                max(candidates, key=self._selector_owner_sort_key)["id"],
            )
        return winners

    async def models(self) -> dict[str, Any]:
        data = []
        seen = set()
        all_deployments = await self.deployments()
        deployments = [
            deployment for deployment in all_deployments
            if self._deployment_can_serve_inference(deployment)
        ]
        public_ids = {
            deployment["id"]: self._deployment_public_model_ids(deployment)
            for deployment in deployments
        }
        request_owners = self._deployment_request_owners(
            deployments, public_ids,
        )
        shared_owners = self._shared_selector_owners(deployments, request_owners)
        balanced = self._balanced_shared_ids(deployments, request_owners)
        for deployment in deployments:
            model_ids = [
                model_id for model_id in public_ids[deployment["id"]]
                if self._model_id_routes_to_deployment(
                    model_id, deployment, request_owners, shared_owners, balanced,
                )
            ]
            alias = str(deployment.get("alias") or "").strip()
            if (
                alias
                and alias not in model_ids
                and (not model_ids
                     or all(model_id in balanced for model_id in model_ids))
                and self._model_id_routes_to_deployment(
                    alias, deployment, request_owners, shared_owners, balanced,
                )
            ):
                # An alias is listed whenever it is the deployment's only
                # selector, and balanced pool ids do not count as one:
                # otherwise advertising the pool would hide every owner's
                # unique name.
                model_ids = [*model_ids, alias]
            for model_id in model_ids:
                # A balanced shared id is advertised once per owner, so its
                # discovery entries describe the whole pool.
                if model_id not in balanced and model_id in seen:
                    continue
                seen.add(model_id)
                data.append({
                    "id": model_id, "object": "model", "created": 0,
                    "owned_by": "sparkdeck", "runtime": deployment["runtime"],
                    "deployment_id": deployment["id"], "model": deployment["model"],
                    "container_name": deployment.get("container_name"),
                    "port": deployment.get("port"),
                })
        loaded_llama = await self._native_llama_model()
        if (
            loaded_llama
            and loaded_llama not in seen
            and not request_owners.get(loaded_llama)
            and self.store.deployment(loaded_llama, include_private=True) is None
        ):
            data.append({
                "id": loaded_llama, "object": "model", "created": 0,
                "owned_by": "llama.cpp", "runtime": RuntimeKind.LLAMA_CPP.value,
                "model": {
                    "repository": loaded_llama, "revision": None,
                    "artifact": None, "quantization": None,
                },
            })
        for model in await self._cached_embedding_models():
            model_id = model["model_id"]
            if model_id in seen:
                # A chat deployment that happens to serve the same repository
                # keeps its own entry; the embedding face is not advertised
                # twice under one id.
                continue
            seen.add(model_id)
            entry: dict[str, Any] = {
                "id": model_id, "object": "model", "created": 0,
                "owned_by": "sentence-transformers", "type": "embedding",
                # The revision is the one revision the cluster serves for this
                # id, published so a caller can pin the vector space it is
                # building against.
                "model": {"repository": model_id, "revision": model.get("revision")},
                "nodes": list(model.get("node_ids") or []),
            }
            if model.get("dimension") is not None:
                entry["dimension"] = model["dimension"]
            data.append(entry)
        default_target = self._default_model_target()
        if default_target:
            # Routing reserves the name case-insensitively: every case variant
            # of "default" redirects to the configured target, so a deployment
            # that publishes the reserved name keeps its other request ids
            # while the reserved entry is replaced by the alias entry.
            winner = self._default_model_winner_id(
                default_target, deployments, request_owners, shared_owners,
            )
            # Snapshot the winning deployment's own entry before the reserved
            # entries are removed: a deployment whose only published id is a
            # case variant of "default" still supplies the alias entry's
            # metadata.
            winner_entry = None
            if winner is not None:
                winner_entry = next(
                    (
                        item for item in data
                        if item.get("deployment_id") == winner
                    ),
                    None,
                )
            reserved_ids = {
                item["id"] for item in data
                if item["id"].casefold() == self.DEFAULT_MODEL_REQUEST_ID
            }
            if reserved_ids:
                data = [
                    item for item in data
                    if item["id"] not in reserved_ids
                ]
                seen.difference_update(reserved_ids)
            # The target may be listed under its own id; an embedding row that
            # happens to share the id serves a different surface, so it falls
            # through to the winning chat deployment instead. A balanced
            # target has one entry per owner, and the reserved alias must
            # represent every owner it can reach.
            target_entries = [
                item for item in data
                if item["id"] == default_target
                and item.get("type") != "embedding"
            ]
            if not target_entries and winner_entry is not None \
                    and winner_entry.get("type") != "embedding":
                target_entries = [winner_entry]
            # Advertise the alias only while its target is actually served as
            # a chat model, so the listing never promises a name the gateway
            # cannot route.
            for target_entry in target_entries:
                data.append({
                    **target_entry,
                    "id": self.DEFAULT_MODEL_REQUEST_ID,
                    "alias_of": default_target,
                })
            if target_entries:
                seen.add(self.DEFAULT_MODEL_REQUEST_ID)
        codex_listed: list[str] = []
        for item in data:
            # A balanced shared id has one entry per owner; the coding
            # catalog lists each request id once.
            if item.get("type") == "embedding" or item["id"] in codex_listed:
                continue
            codex_listed.append(item["id"])
        return {
            "object": "list", "data": data,
            "models": [codex_model(item_id) for item_id in codex_listed],
        }

    async def _cached_embedding_models(self) -> list[dict[str, Any]]:
        """Return embedding models to advertise, never failing the model list.

        ``/v1/models`` is how clients discover chat deployments, so a cache
        scan that goes wrong — an unreachable node, an unreadable manifest —
        must drop the embedding entries rather than break the whole listing.
        The scan also runs on the client's clock, so discovery answers from the
        last completed inventory instead of waiting for the walk: a listing
        that takes seconds reads as an endpoint that is not answering.
        """
        try:
            discovered = await self.manager.embedding_models(discovery=True)
            return list(discovered.get("models") or [])
        except Exception:
            logger.warning("embedding model discovery failed", exc_info=True)
            return []

    async def embeddings(
        self, model: str, inputs: list[str], *, normalize: bool = True,
        encoding_format: str = "float",
    ) -> dict[str, Any]:
        """Serve one OpenAI-compatible embedding request from a cached model.

        Embeddings never enter the deployment proxy: they are produced by a
        local SentenceTransformers worker rather than routed to a registered
        runtime, so this bypasses deployment resolution entirely.
        """
        result = await self.manager.embed(model, inputs, normalize)
        return embeddings_response(
            model, result["embeddings"], result["prompt_tokens"], encoding_format,
        )

    def _deployment_public_model_ids(self, deployment: dict[str, Any]) -> list[str]:
        """Return the request ids explicitly served by one deployment.

        SparkDeck's alias remains a valid gateway selector, but an explicit
        runtime served name is the public OpenAI model id. Cluster launch
        settings live on Manager's durable deployment record, so registered
        deployments must consult that record instead of replacing the served
        identity with their UI alias.
        """
        configured = deployment.get("served_models")
        if not isinstance(configured, list):
            configured = []
        if not configured and deployment.get("served_model"):
            configured = [deployment["served_model"]]
        if not configured:
            manager_id = (deployment.get("settings") or {}).get(
                "manager_deployment_id"
            )
            linked = next(
                (
                    item for item in getattr(self.manager, "deployments", [])
                    if isinstance(item, dict) and (
                        item.get("id") == manager_id
                        or item.get("sparkdeck_record_id") == deployment.get("id")
                    )
                ),
                None,
            )
            resolver = getattr(self.manager, "_deployment_served_models", None)
            if linked is not None and callable(resolver):
                configured = resolver(linked)
            elif deployment.get("status") == "saved" and callable(resolver):
                # A bookmark has no Manager record yet, but its first launch
                # will publish the repository or an explicit served-model
                # name from these settings. Reserve those future request ids
                # now so a discovered container alias cannot capture one and
                # be silently shadowed when the bookmark starts.
                model = deployment.get("model") or {}
                configured = resolver({
                    "model": str(model.get("repository") or ""),
                    "runtime": str(deployment.get("runtime") or ""),
                    "launch_settings": dict(deployment.get("settings") or {}),
                })
        normalized = list(dict.fromkeys(
            str(value).strip() for value in configured if str(value).strip()
        ))
        alias = str(deployment.get("alias") or "").strip()
        return normalized or ([alias] if alias else [])

    def _deployment_request_owners(
        self,
        deployments: list[dict[str, Any]],
        public_ids: dict[str, list[str]] | None = None,
    ) -> dict[str, set[str]]:
        """Map every served name and compatibility alias to its owners."""
        owners: dict[str, set[str]] = {}
        public_ids = public_ids or {
            deployment["id"]: self._deployment_public_model_ids(deployment)
            for deployment in deployments
        }
        for deployment in deployments:
            deployment_id = deployment["id"]
            request_ids = list(public_ids[deployment_id])
            alias = str(deployment.get("alias") or "").strip()
            if alias:
                request_ids.append(alias)
            for model_id in request_ids:
                owners.setdefault(model_id, set()).add(deployment_id)
        return owners

    def _model_id_routes_to_deployment(
        self,
        model_id: str,
        deployment: dict[str, Any],
        request_owners: dict[str, set[str]],
        shared_owners: dict[str, str] | None = None,
        balanced_ids: frozenset[str] | set[str] = frozenset(),
    ) -> bool:
        """Return whether gateway lookup selects exactly this deployment."""
        if model_id in balanced_ids:
            # A balanced shared id has no single owner: every live owner
            # advertises it, matching how the proxy spreads its requests.
            return deployment["id"] in request_owners.get(model_id, set())
        winner = (shared_owners or {}).get(model_id)
        if winner is not None:
            return winner == deployment["id"]
        exact = self.store.deployment(model_id, include_private=True)
        owners = request_owners.get(model_id, set())
        if exact is not None and exact["id"] in owners:
            return exact["id"] == deployment["id"]
        return owners == {deployment["id"]}

    def _balanced_shared_ids(
        self,
        deployments: list[dict[str, Any]],
        request_owners: dict[str, set[str]],
    ) -> set[str]:
        """Shared request ids that balance across owners instead of a winner.

        Without a live policy there is no priority: every live owner joins
        the routing pool, so discovery must advertise the name on each of
        them rather than pinning the newest one.
        """
        live_ids = {deployment["id"] for deployment in deployments}
        balanced: set[str] = set()
        for model_id, owners in request_owners.items():
            if len(owners & live_ids) < 2:
                continue
            # An exact live id/alias always wins in the proxy — a deployment
            # whose ID is the requested name routes even when it does not
            # serve the name — so the id is not a pool.
            exact = self.store.deployment(model_id, include_private=True)
            if exact is not None and exact["id"] in live_ids:
                continue
            # Only members that actually serve this id route it; a live
            # member relaunched under other served names falls back to the
            # balancing pool exactly like the proxy does.
            policy = self._model_routing_policies.get(model_id)
            if policy is not None and any(
                member["deployment_id"] in owners
                for member in policy["members"]
            ):
                continue
            balanced.add(model_id)
        return balanced

    @staticmethod
    def _deployment_can_serve_inference(deployment: dict[str, Any]) -> bool:
        """Keep surviving engine groups available through the public router."""
        if deployment.get("status") in ("running", "registered"):
            return True
        # Overall health includes intentionally stopped groups. Inference
        # availability only requires one running group; Manager still owns
        # selection, admission, load balancing, and per-group stop checks.
        return (
            deployment.get("status") == "degraded"
            and deployment.get("deployment_mode") == "grouped_sharded"
            and deployment.get("desired_state") != "stopped"
            and any(
                instance.get("status") == "running"
                and instance.get("desired_state") != "stopped"
                for instance in deployment.get("instances") or []
                if isinstance(instance, dict)
            )
        )

    async def _live_candidates_for_model_id(
        self, model_id: str,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Resolve a request id to its exact owner or its shared-name candidates.

        An exact live id/alias match returns ``(deployment, [])``; a shared
        request id returns ``(None, candidates)`` spanning persisted records
        and discovered containers, so one candidate set drives both the
        default newest-owner resolution and policy routing.
        """
        deployments = [
            deployment
            for deployment in await self.deployments(
                wait_for_external_probes=False,
            )
            if self._deployment_can_serve_inference(deployment)
        ]
        live_by_id = {deployment["id"]: deployment for deployment in deployments}
        stored_deployments = self.store.deployments(include_private=True)
        stored_by_id = {
            deployment["id"]: deployment for deployment in stored_deployments
        }
        exact = self.store.deployment(model_id, include_private=True)
        if exact is not None and exact["id"] in live_by_id:
            return {**exact, **live_by_id[exact["id"]]}, []

        # One candidate set spans persisted records and discovered
        # containers: a shared request id has a single winner regardless of
        # which class each owner belongs to.
        candidates: list[dict[str, Any]] = []
        for stored in stored_deployments:
            live = live_by_id.get(stored["id"])
            if live is None:
                continue
            if model_id in self._deployment_public_model_ids(live):
                candidates.append({**stored, **live})
        for deployment in deployments:
            if deployment["id"] in stored_by_id:
                continue
            if (
                model_id in self._deployment_public_model_ids(deployment)
                or model_id == str(deployment.get("alias") or "").strip()
            ):
                candidates.append(deployment)
        return None, candidates

    async def _live_deployment_for_model_id(
        self, model_id: str,
    ) -> dict[str, Any] | None:
        """Resolve a request id to the live deployment that owns it."""
        exact, candidates = await self._live_candidates_for_model_id(model_id)
        if exact is not None:
            return exact
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Several live deployments may share one request id; routing has to
        # stay deterministic, so the most recently deployed owner answers
        # while the older ones remain reachable by their aliases.
        chosen = max(candidates, key=self._selector_owner_sort_key)
        self._note_shared_selector_owner(model_id, chosen)
        return chosen

    # Observed states that a deployment meant to be serving passes through
    # when its node misses one routing fan-out: an unreachable member folds to
    # "degraded", unavailable Docker inventory to "unknown", and a primary
    # whose phase was not read as ready (or a recovery) to "starting".
    _TRANSIENTLY_UNOBSERVED_STATUSES = frozenset({"degraded", "unknown", "starting"})

    async def _transiently_unobserved_owners(
        self, model_id: str,
    ) -> list[dict[str, Any]]:
        """Return the stored owners of a request id that cannot be seen now.

        Liveness comes from a routing snapshot, so a node that misses one
        fan-out (a Wi-Fi blip, a Tailscale re-key) publishes its deployment
        as degraded, unknown, or starting until the next one. Without an
        owner, a served-name request fell through to the legacy
        local-container lookup and failed with a terminal HTTP 404 ("No
        managed container found") although the deployment was still meant
        to serve. The stored owner keeps the request instead, so Manager's
        live member health check decides and real unavailability surfaces
        as a retryable 503. The caller applies the same selection the live
        path uses (configured priority and caps, then least-in-flight
        balancing) because these owners never reached the live selectors.
        Consulted only when no live owner exists; an explicit stop, a
        confirmed stop, and a launch error keep the previous behavior.
        """
        stored_by_id = {
            deployment["id"]: deployment
            for deployment in self.store.deployments(include_private=True)
        }
        owners: list[dict[str, Any]] = []
        for deployment in await self.deployments(wait_for_external_probes=False):
            stored = stored_by_id.get(deployment["id"])
            if stored is None:
                continue
            if (deployment.get("kind") or stored.get("kind")) != DeploymentKind.MANAGED.value:
                continue
            if "stopped" in (stored.get("desired_state"), deployment.get("desired_state")):
                continue
            if deployment.get("status") not in self._TRANSIENTLY_UNOBSERVED_STATUSES:
                continue
            if model_id in self._deployment_public_model_ids(deployment):
                owners.append({**stored, **deployment})
        return owners

    # ---- Model routing policies: priority + concurrency overflow ----

    MAX_MODEL_ROUTING_MEMBERS = 16
    MAX_MODEL_ROUTING_CONCURRENCY = 1000

    def _load_model_routing_policies(self) -> dict[str, dict[str, Any]]:
        path = self._model_routing_path
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("model routing policy file is unreadable; ignoring it")
            return {}
        rows = value.get("policies") if isinstance(value, dict) else None
        if not isinstance(rows, list):
            return {}
        policies: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                policy = self._normalize_model_routing_policy(row)
            except ValueError:
                continue
            policies[policy["model"]] = policy
        return policies

    def _save_model_routing_policies(
        self, policies: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        source = self._model_routing_policies if policies is None else policies
        atomic_private_json_write(self._model_routing_path, {
            "policies": [source[key] for key in sorted(source)],
        })

    @classmethod
    def _normalize_model_routing_policy(cls, value: Any) -> dict[str, Any]:
        """Validate one policy; member order is the routing priority."""
        if not isinstance(value, dict):
            raise ValueError("model routing policy must be an object")
        model = str(value.get("model") or "").strip()
        if not model or len(model) > 512:
            raise ValueError("model must be a non-empty string of at most 512 characters")
        members_raw = value.get("members")
        if (
            not isinstance(members_raw, list)
            or not 1 <= len(members_raw) <= cls.MAX_MODEL_ROUTING_MEMBERS
        ):
            raise ValueError(
                "members must list between 1 and "
                f"{cls.MAX_MODEL_ROUTING_MEMBERS} instances"
            )
        members: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in members_raw:
            if not isinstance(row, dict):
                raise ValueError("each routing member must be an object")
            deployment_id = str(row.get("deployment_id") or "").strip()
            if not deployment_id:
                raise ValueError("each routing member requires a deployment_id")
            if deployment_id in seen:
                raise ValueError(f"duplicate routing member: {deployment_id}")
            seen.add(deployment_id)
            limit = row.get("max_concurrency")
            if limit is not None:
                if (
                    isinstance(limit, bool)
                    or not isinstance(limit, int)
                    or not 1 <= limit <= cls.MAX_MODEL_ROUTING_CONCURRENCY
                ):
                    raise ValueError(
                        "max_concurrency must be null or an integer between 1 and "
                        f"{cls.MAX_MODEL_ROUTING_CONCURRENCY}"
                    )
            members.append({
                "deployment_id": deployment_id,
                "max_concurrency": limit,
            })
        return {
            "model": model,
            "members": members,
            "updated_at": value.get("updated_at"),
        }

    async def model_routing_policies(self) -> list[dict[str, Any]]:
        """List policies enriched with live member status and in-flight counts."""
        live = {
            deployment["id"]: deployment
            for deployment in await self.deployments()
            if self._deployment_can_serve_inference(deployment)
        }
        items = []
        for key in sorted(self._model_routing_policies):
            policy = self._model_routing_policies[key]
            members = []
            for member in policy["members"]:
                deployment_id = member["deployment_id"]
                stored = self.store.deployment(deployment_id) or {}
                live_row = live.get(deployment_id) or {}
                # Live means routable for this policy id: a running
                # deployment relaunched under other served names is not a
                # candidate _select_routed_member would ever pick.
                serves_policy_model = bool(live_row) and policy["model"] in (
                    self._deployment_public_model_ids(live_row)
                )
                row = live_row or stored
                node_names = [
                    str(node.get("name") or node.get("id") or "")
                    for node in row.get("selected_nodes") or []
                    if isinstance(node, dict)
                ] or [str(node_id) for node_id in row.get("node_ids") or []]
                members.append({
                    **member,
                    "alias": str(row.get("alias") or deployment_id),
                    "runtime": row.get("runtime"),
                    "status": str(
                        live_row.get("status")
                        or stored.get("desired_state")
                        or "unknown"
                    ),
                    "node_names": [name for name in node_names if name],
                    "live": serves_policy_model,
                    "inflight": self._model_routing_inflight.get(deployment_id, 0),
                })
            items.append({
                "model": policy["model"],
                "members": members,
                "updated_at": policy.get("updated_at"),
            })
        return items

    async def upsert_model_routing_policy(
        self, body: Any,
    ) -> dict[str, Any]:
        if isinstance(body, dict) and body.get("members") == []:
            # Saving an emptied membership clears the policy: removing every
            # pair is how an operator expresses "route this model without a
            # priority policy", and that state must be savable.
            model = str(body.get("model") or "").strip()
            if not model:
                raise ValueError("model must be a non-empty string of at most 512 characters")
            self.delete_model_routing_policy(model)
            return {"model": model, "members": [], "updated_at": None}
        policy = self._normalize_model_routing_policy(body)
        live_deployments = await self.deployments()
        live_ids = {deployment["id"] for deployment in live_deployments}
        # Routing indexes members by canonical deployment id only, so an
        # alias accepted by the store lookup must be resolved before it is
        # persisted, or the member would never match at selection time.
        for member in policy["members"]:
            member_id = member["deployment_id"]
            stored = self.store.deployment(member_id)
            if stored is not None:
                member["deployment_id"] = str(stored["id"])
            elif member_id not in live_ids:
                discovered = next(
                    (deployment for deployment in live_deployments
                     if str(deployment.get("alias") or "").strip() == member_id),
                    None,
                )
                if discovered is None:
                    raise LookupError(f"deployment not found: {member_id}")
                member["deployment_id"] = str(discovered["id"])
        if len({member["deployment_id"] for member in policy["members"]}) \
                != len(policy["members"]):
            raise ValueError("policy members must be unique")
        policy["updated_at"] = datetime.now(timezone.utc).isoformat()
        # Persist the staged mapping first: a failed write must leave the
        # active in-memory routing exactly as it was.
        staged = dict(self._model_routing_policies)
        staged[policy["model"]] = policy
        self._save_model_routing_policies(staged)
        self._model_routing_policies = staged
        items = await self.model_routing_policies()
        return next(item for item in items if item["model"] == policy["model"])

    def delete_model_routing_policy(self, model: str) -> bool:
        key = str(model or "").strip()
        if key not in self._model_routing_policies:
            return False
        staged = dict(self._model_routing_policies)
        staged.pop(key, None)
        self._save_model_routing_policies(staged)
        self._model_routing_policies = staged
        return True

    def _reserve_policy_slot(self, deployment_id: str) -> bool:
        """Count a directly-routed request in the shared load counters.

        Alias and source-IP traffic must be visible to whichever selector
        runs next: the policy selector enforces caps from these counters and
        the no-policy balancer spreads by them, so a deployment busy on its
        unique selector cannot also be picked as idle for the shared id.
        Only configured policy members have a cap to enforce, but every
        deployment is counted.
        """
        if not deployment_id:
            return False
        self._model_routing_inflight[deployment_id] = (
            self._model_routing_inflight.get(deployment_id, 0) + 1
        )
        return True

    def _select_routed_member(
        self, model_id: str, candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Pick a policy member for a shared request id and reserve its slot.

        Members are tried in priority order; the first live member below its
        concurrency cap wins, so request ``cap + 1`` overflows to the next
        instance. When every capped member is saturated, the least-loaded
        live member takes the request instead of failing it. The reservation
        is part of the selection: callers release the slot when the response
        completes.
        """
        policy = self._model_routing_policies.get(model_id)
        if not policy:
            return None
        live_by_id = {
            str(candidate.get("id") or ""): candidate for candidate in candidates
        }
        members = [
            member for member in policy["members"]
            if member["deployment_id"] in live_by_id
        ]
        if not members:
            return None
        chosen: str | None = None
        for member in members:
            limit = member["max_concurrency"]
            inflight = self._model_routing_inflight.get(member["deployment_id"], 0)
            if limit is None or inflight < limit:
                chosen = member["deployment_id"]
                break
        if chosen is None:
            chosen = min(
                members,
                key=lambda member: self._model_routing_inflight.get(
                    member["deployment_id"], 0,
                ),
            )["deployment_id"]
        self._model_routing_inflight[chosen] = (
            self._model_routing_inflight.get(chosen, 0) + 1
        )
        return live_by_id[chosen]

    _SHARED_PREFIX_AFFINITY_MIN_LEAD = 4

    @classmethod
    def _shared_owner_prefix_affinity_lead_limit(cls, least: int) -> int:
        # Match Manager._prefix_affinity_lead_limit: keep cached continuations
        # sticky through normal concurrent jitter (at least 4 above a lightly
        # loaded sibling, scaling to +50% of least-loaded active count) while
        # still bounding skew so one deployment cannot absorb unbounded load.
        return max(cls._SHARED_PREFIX_AFFINITY_MIN_LEAD, (max(0, least) + 1) // 2)

    @staticmethod
    def _shared_owner_max_concurrency(deployment: dict[str, Any]) -> int | None:
        settings = deployment.get("settings")
        if not isinstance(settings, dict) or not settings:
            return None
        candidates = [settings.get("max_concurrency")]
        controls = settings.get("launch_controls")
        if isinstance(controls, dict):
            candidates.append(controls.get("max_concurrency"))
        for raw in candidates:
            if not isinstance(raw, bool) and isinstance(raw, int) and raw > 0:
                return raw
        return None

    def _shared_owner_affinity_context(
        self,
        model_id: str,
        candidates: list[dict[str, Any]],
        body: dict[str, Any],
        endpoint: str,
        caller_ip: str | None,
    ) -> tuple[PrefixAffinity, str, list[tuple[str, int]]] | None:
        """Build a prefix-affinity context for independent deployments sharing a model id."""
        if len(candidates) < 2:
            return None
        affinity = getattr(self, "_shared_prefix_affinity", None)
        if affinity is None:
            affinity = self._shared_prefix_affinity = PrefixAffinity()
        keys = affinity.keys(body, endpoint)
        if not keys:
            return None
        identities = sorted(
            (
                str(candidate.get("id") or ""),
                str((candidate.get("settings") or {}).get("manager_deployment_id") or ""),
                str(candidate.get("last_deployed_at") or ""),
                str(
                    candidate.get("container_id")
                    or (candidate.get("settings") or {}).get("container_id")
                    or ""
                ),
                str(candidate.get("started_at") or ""),
            )
            for candidate in candidates
        )
        scope = json.dumps(
            [
                model_id,
                endpoint,
                caller_ip,
                getattr(self.manager, "_prefix_affinity_generation", 0),
                identities,
            ],
            sort_keys=True,
        )
        return affinity, scope, keys

    @staticmethod
    def _remember_shared_owner_affinity(
        context: tuple[PrefixAffinity, str, list[tuple[str, int]]] | None,
        deployment_id: str,
    ) -> None:
        if context is not None and deployment_id:
            affinity, scope, keys = context
            affinity.remember(scope, keys, deployment_id)

    @staticmethod
    def _shared_affinity_stream_error(chunk: Any) -> bool:
        if not isinstance(chunk, str):
            return False
        for line in chunk.splitlines():
            if line.startswith("data:"):
                try:
                    payload = json.loads(line[5:].strip())
                except (ValueError, TypeError):
                    continue
                if isinstance(payload, dict) and "error" in payload:
                    return True
        return False

    async def _remember_shared_owner_affinity_stream(
        self,
        stream: AsyncIterator[str],
        context: tuple[PrefixAffinity, str, list[tuple[str, int]]],
        deployment_id: str,
        cancel: Any = None,
    ) -> AsyncIterator[str]:
        failed = False
        completed = False
        try:
            async for chunk in stream:
                failed = failed or self._shared_affinity_stream_error(chunk)
                if isinstance(chunk, str) and "data: [DONE]" in chunk:
                    completed = True
                yield chunk
            if completed and not failed and not (cancel and cancel.is_set()):
                self._remember_shared_owner_affinity(context, deployment_id)
        finally:
            await close_async_stream(stream)

    def _select_balanced_shared_owner(
        self,
        model_id: str,
        candidates: list[dict[str, Any]],
        *,
        affinity_context: tuple[PrefixAffinity, str, list[tuple[str, int]]] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Spread shared-name traffic across live owners, preserving prefix cache affinity.

        Without a manually configured policy there is no priority to honor,
        and answering every request from the newest owner wastes the rest of
        the fleet. Multi-turn chat continuations stay pinned to the owner that
        already warmed their prompt prefix (within the lead skew budget and
        below that owner's concurrency cap). Cold first turns and non-chat
        requests pick the least-loaded owner and rotate among ties through a
        per-request-id cursor so new conversations spread evenly across owners.
        """
        inflight = self._model_routing_inflight
        ordered = sorted(
            candidates, key=self._balanced_owner_sort_key, reverse=True,
        )
        by_id = {str(candidate.get("id") or ""): candidate for candidate in ordered}
        least = min(
            inflight.get(str(candidate.get("id") or ""), 0)
            for candidate in ordered
        )
        if affinity_context is not None and len(ordered) >= 2:
            affinity, scope, keys = affinity_context
            preferred_id = affinity.lookup(scope, keys, list(by_id))
            preferred = by_id.get(preferred_id) if preferred_id is not None else None
            if preferred is not None:
                preferred_inflight = inflight.get(preferred_id, 0)
                max_concurrency = self._shared_owner_max_concurrency(preferred)
                other_has_free_slot = any(
                    cid != preferred_id
                    and (
                        self._shared_owner_max_concurrency(candidate) is None
                        or inflight.get(cid, 0)
                        < self._shared_owner_max_concurrency(candidate)
                    )
                    for cid, candidate in by_id.items()
                )
                saturated = (
                    max_concurrency is not None
                    and preferred_inflight >= max_concurrency
                    and other_has_free_slot
                )
                within_lead = (
                    preferred_inflight - least
                    < self._shared_owner_prefix_affinity_lead_limit(least)
                )
                if not saturated and within_lead:
                    inflight[preferred_id] = preferred_inflight + 1
                    return preferred, preferred_id
        order = tuple(str(candidate.get("id") or "") for candidate in ordered)
        turn = self._model_routing_rotation.get(model_id)
        if turn is None or turn["order"] != order:
            turn = {"order": order, "cursor": 0}
            self._model_routing_rotation[model_id] = turn
        cursor = turn["cursor"]
        turn["cursor"] = cursor + 1
        tied = [
            candidate for candidate in ordered
            if inflight.get(str(candidate.get("id") or ""), 0) == least
        ]
        deployment = tied[cursor % len(tied)]
        deployment_id = str(deployment.get("id") or "")
        inflight[deployment_id] = inflight.get(deployment_id, 0) + 1
        # Deliberately not _note_shared_selector_owner: balanced selections
        # alternate between owners by design, and that helper warns on every
        # ownership change, which would flood the log at one line per request.
        return deployment, deployment_id

    def _release_routing_slot(self, deployment_id: str) -> None:
        current = self._model_routing_inflight.get(deployment_id, 0)
        if current > 1:
            self._model_routing_inflight[deployment_id] = current - 1
        else:
            self._model_routing_inflight.pop(deployment_id, None)

    async def _release_routing_slot_stream(
        self, stream: AsyncIterator[str], deployment_id: str,
    ) -> AsyncIterator[str]:
        try:
            async for chunk in stream:
                yield chunk
        finally:
            try:
                await close_async_stream(stream)
            finally:
                self._release_routing_slot(deployment_id)

    def _note_shared_selector_owner(
        self, model_id: str, chosen: dict[str, Any],
    ) -> None:
        """Log a shared request id's owner when the ownership changes.

        A shared name is legitimate, so the request path must not log on
        every inference; one line per ownership change is enough to explain
        where a bare model id currently lands.
        """
        observed = getattr(self, "_shared_selector_owners_log", None)
        if observed is None:
            observed = self._shared_selector_owners_log = {}
        owner = str(chosen.get("id") or "")
        if observed.get(model_id) == owner:
            return
        observed[model_id] = owner
        logger.warning(
            "served model name %r is shared by several live deployments; "
            "routing to %r",
            model_id, chosen.get("alias") or owner,
        )

    @classmethod
    def _selector_owner_timestamp(cls, value: Any) -> float | None:
        """Parse a deployment timestamp into epoch seconds, or ``None``.

        Records carry epoch floats on some writers and ISO-8601 strings on
        others, so both forms must order correctly.
        """
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(
                    value.strip().replace("Z", "+00:00"),
                ).timestamp()
            except ValueError:
                return None
        return None

    @classmethod
    def _selector_owner_sort_key(
        cls, deployment: dict[str, Any],
    ) -> tuple[float, str]:
        """Order live owners of a shared selector; newest deployment wins.

        Timestamps are absent on some discovered containers, so the id is
        the deterministic tiebreaker and the fallback.
        """
        for field in ("last_deployed_at", "last_used_at", "created_at"):
            stamp = cls._selector_owner_timestamp(deployment.get(field))
            if stamp is not None:
                return (stamp, str(deployment.get("id") or ""))
        return (0.0, str(deployment.get("id") or ""))

    @classmethod
    def _balanced_owner_sort_key(
        cls, deployment: dict[str, Any],
    ) -> tuple[float, str]:
        """Order the balancing pool by launch identity only.

        ``_selector_owner_sort_key`` falls back to ``last_used_at`` when a
        deployment carries no launch timestamp, and traffic moves that field:
        ordering the turn by it would reshuffle the pool as a side effect of
        the very requests the turn is meant to spread. The id stays the
        deterministic fallback.
        """
        for field in ("last_deployed_at", "created_at"):
            stamp = cls._selector_owner_timestamp(deployment.get(field))
            if stamp is not None:
                return (stamp, str(deployment.get("id") or ""))
        return (0.0, str(deployment.get("id") or ""))

    def source_ip_routing_rules(self) -> list[dict[str, Any]]:
        return self.manager.list_source_ip_routing_rules()

    async def upsert_source_ip_routing_rule(
        self, value: dict[str, Any],
    ) -> dict[str, Any]:
        # Structural validation happens in Manager so disk reload and API
        # writes share one contract. Enabled routes additionally require a
        # live deployment which currently owns the exact request model.
        normalized = self.manager._normalize_source_ip_routing_rule(value)
        observed_replicas = None
        observed_instances = None
        observed_members = None
        if normalized["enabled"]:
            target = await self._source_routed_deployment(
                normalized, normalized["requested_model"], validating=True,
            )
            observed_replicas = target.get("replicas")
            observed_instances = target.get("instances")
            observed_members = target.get("_source_routing_members")
        return self.manager.upsert_source_ip_routing_rule(
            normalized,
            observed_replicas=observed_replicas,
            observed_instances=observed_instances,
            observed_members=observed_members,
        )

    def delete_source_ip_routing_rule(
        self, source_ip: str, requested_model: str,
    ) -> bool:
        return self.manager.delete_source_ip_routing_rule(
            source_ip, requested_model,
        )

    def _source_routing_config_signature(self, stored: dict) -> str:
        """Cheap local config identity; health observations are cached separately."""
        linked = next((item for item in getattr(self.manager, "deployments", [])
                       if item.get("sparkdeck_record_id") == stored.get("id")), {})
        return json.dumps({
            "stored": {key: stored.get(key) for key in (
                "id", "alias", "runtime", "kind", "model", "settings", "desired_state",
            )},
            "manager_id": linked.get("id"),
            "manager_model": linked.get("model"),
            "record_id": linked.get("sparkdeck_record_id"),
            "mode": linked.get("mode"),
            "engine": linked.get("engine"),
            "served_model": linked.get("served_model"),
            "served_models": linked.get("served_models"),
            "launch_settings": linked.get("launch_settings"),
            "settings_dirty": linked.get("settings_dirty"),
            "desired_state": linked.get("desired_state"),
            "members": [(m.get("node_id"), m.get("rank"), m.get("instance_id"),
                         m.get("container_name"), m.get("container_id"),
                         m.get("launch_settings_fingerprint"), m.get("desired_state"))
                        for m in linked.get("members") or []],
        }, sort_keys=True, default=str)

    async def _source_routing_member_state(self, deployment: dict, member: dict, coordinator: bool) -> dict:
        from cluster import NodeAgentResponseError

        name = member["container_name"]
        node_id = member["node_id"]
        if node_id == "local":
            container = await self.manager._container_by_name(name)
            ready = bool(container and container.get("status") == "running")
            if ready and coordinator:
                ready = await self.manager._check_ready(container, strict_health=True)
            return {"status": (container or {}).get("status", "missing"), "ready": ready,
                    "served_models": (container or {}).get("served_models")
                    or ([(container or {})["served_model"]] if (container or {}).get("served_model") else [])}
        try:
            state = await self.manager.node_registry.request(
                node_id, "GET", f"/api/agent/containers/{name}/state?check_ready={'true' if coordinator else 'false'}",
                timeout=8,
            )
            if state.get("served_model") and not state.get("served_models"):
                state = {**state, "served_models": [state["served_model"]]}
            if not (deployment.get("settings_dirty") and coordinator) or state.get("served_models"):
                return state
        except NodeAgentResponseError as exc:
            if exc.status_code != 404:
                raise
        # Older agents lack the endpoint or its served-name metadata. Inspect
        # only this selected node, never global inventory or sibling groups.
        status = await self.manager.node_registry.request(node_id, "GET", "/api/agent/status", timeout=8)
        if status.get("docker_ready") is not True or status.get("inventory_available") is False:
            raise RuntimeError("selected node container inventory is unavailable")
        container = next((row for row in status.get("containers") or [] if row.get("name") == name), {})
        ready = container.get("status") == "running"
        if ready and coordinator:
            health = await self.manager.node_registry.request(
                node_id, "POST", "/api/agent/inference/health", timeout=8,
                json_body={"model": deployment.get("model"), "_sparkdeck_container_name": name,
                           "_sparkdeck_deployment_id": deployment["id"], "strict_health": True},
            )
            ready = health.get("ready") is True and health.get("health_status") == 200
        return {"status": container.get("status", "missing"), "ready": ready,
                "served_models": container.get("served_models")
                or ([container["served_model"]] if container.get("served_model") else [])}

    async def _observe_source_routing_target(self, stored: dict, rule: dict) -> list[dict]:
        deployment, nodes = self.manager.source_ip_routing_target(
            stored["id"], rule.get("instance_id"), rule["node_ids"],
        )
        mode = deployment.get("mode")
        members = [m for m in self.manager._cluster_members_sorted(deployment)
                   if m.get("node_id") in nodes
                   and (mode != "grouped_sharded" or m.get("instance_id") == rule.get("instance_id"))]
        if stored.get("desired_state") == "stopped" or deployment.get("desired_state") == "stopped" or any(m.get("desired_state") == "stopped" for m in members):
            raise RuntimeError("selected serving unit is stopped")
        probes = [asyncio.create_task(
            self._source_routing_member_state(deployment, member, mode == "replicated" or int(member.get("rank") or 0) == 0))
            for member in members
        ]
        try:
            observations = await asyncio.gather(*probes)
        finally:
            for probe in probes:
                if not probe.done():
                    probe.cancel()
            await asyncio.gather(*probes, return_exceptions=True)
        observed_members = []
        for member, state in zip(members, observations):
            coordinator = mode == "replicated" or int(member.get("rank") or 0) == 0
            healthy = state.get("status") == "running" and (not coordinator or state.get("ready") is True)
            observed_members.append({**member, "status": "running" if healthy else "unknown",
                                     "node_status": "online", "node_docker_ready": True,
                                     "phase": {"phase": "ready" if healthy else "unknown"}})
        healthy = bool(observed_members) and all(m["status"] == "running" for m in observed_members)
        observed = {**deployment, "members": observed_members, "status": "running" if healthy else "unknown"}
        live = {**stored, "status": "running" if healthy else "unknown", "deployment_mode": mode,
                "desired_state": deployment.get("desired_state"), "managed": True,
                "served_models": self.manager._deployment_served_models(deployment)}
        observed_names = list(dict.fromkeys(
            str(name) for member, state in zip(members, observations)
            if mode == "replicated" or int(member.get("rank") or 0) == 0
            for name in state.get("served_models") or [] if name
        ))
        if observed_names:
            live["served_models"] = observed_names
        elif deployment.get("settings_dirty"):
            raise RuntimeError("selected serving unit's active model names are unavailable")
        if mode == "replicated":
            live["replicas"] = _replica_summary(observed)
        elif mode == "grouped_sharded":
            live["instances"] = _grouped_instance_summary(observed)
        if mode in {"single", "sharded"}:
            live["_source_routing_members"] = [
                {key: member.get(key) for key in (
                    "node_id", "rank", "container_name", "status", "desired_state",
                    "node_status", "node_docker_ready",
                )} for member in observed_members
            ]
        return [live]

    async def _refresh_source_routing_snapshot(self, key: str, stored: dict, rule: dict, signature: str) -> None:
        try:
            rows = await asyncio.wait_for(self._observe_source_routing_target(stored, rule), timeout=10.0)
            current = self.store.deployment(stored["id"], include_private=True)
            if current is None or self._source_routing_config_signature(current) != signature:
                raise RuntimeError("source-IP routing configuration changed during health refresh")
            entry = (time.monotonic() + 4.0, copy.deepcopy(rows), signature)
        except asyncio.CancelledError:
            raise
        except Exception:
            entry = (time.monotonic() + 1.0, None, signature)
        finally:
            self._source_routing_refresh_tasks.pop(key, None)
        if key not in self._source_routing_cache and len(self._source_routing_cache) >= 128:
            self._source_routing_cache.pop(next(iter(self._source_routing_cache)))
        self._source_routing_cache[key] = entry

    async def _source_routing_snapshot(self, stored: dict, rule: dict) -> list[dict]:
        from manager import SourceRoutingUnavailable

        if not isinstance(getattr(self, "_source_routing_cache", None), dict):
            self._source_routing_cache = {}
        if not hasattr(self, "_source_routing_refresh_tasks"):
            self._source_routing_refresh_tasks = {}
        key = json.dumps([stored["id"], rule.get("instance_id"), rule.get("node_ids")])
        signature = self._source_routing_config_signature(stored)
        cached = self._source_routing_cache.get(key)
        if not cached or cached[0] <= time.monotonic() or cached[2] != signature:
            task = self._source_routing_refresh_tasks.get(key)
            if task is None:
                if len(self._source_routing_refresh_tasks) >= 128:
                    raise SourceRoutingUnavailable("source-IP routing health refresh capacity is unavailable")
                if len(self._source_routing_cache) >= 128:
                    self._source_routing_cache.pop(next(iter(self._source_routing_cache)))
                task = asyncio.create_task(
                    self._refresh_source_routing_snapshot(key, stored, rule, signature),
                )
                self._source_routing_refresh_tasks[key] = task
            await asyncio.shield(task)
        cached = self._source_routing_cache.get(key)
        if not cached or cached[1] is None or cached[0] <= time.monotonic() or cached[2] != self._source_routing_config_signature(stored):
            raise SourceRoutingUnavailable("source-IP routing health snapshot is unavailable")
        return copy.deepcopy(cached[1])

    async def _source_routed_deployment(
        self,
        rule: dict[str, Any],
        requested_model: str,
        *,
        validating: bool = False,
    ) -> dict[str, Any]:
        from manager import SourceRoutingUnavailable

        stable_id = str(rule.get("deployment_id") or "")
        stored = self.store.deployment(stable_id, include_private=True)
        error_type = LookupError if validating else SourceRoutingUnavailable
        if stored is None:
            raise error_type("source-IP routing target deployment is unavailable")
        live = next((
            deployment for deployment in await self._source_routing_snapshot(stored, rule)
            if deployment.get("id") == stable_id
        ), None)
        if stored is None or live is None:
            raise error_type("source-IP routing target deployment is unavailable")
        deployment = {**stored, **live}
        replicas = deployment.get("replicas") or []
        replicated = deployment.get("deployment_mode") == "replicated" or "replicas" in deployment
        healthy_replica = (
            replicated
            and deployment.get("status") == "degraded"
            and deployment.get("desired_state") != "stopped"
            and any(replica.get("available") is True for replica in replicas)
        )
        if not self._deployment_can_serve_inference(deployment) and not healthy_replica:
            raise error_type("source-IP routing target deployment is unavailable")
        if replicated:
            selected = next((
                replica for replica in replicas
                if [replica.get("node_id")] == rule.get("node_ids")
            ), None)
            if selected is None or selected.get("available") is not True:
                raise error_type("source-IP routing target replica is unavailable")
        if deployment.get("deployment_mode") == "grouped_sharded":
            selected_instance = next((
                instance for instance in deployment.get("instances") or []
                if instance.get("instance_id") == rule.get("instance_id")
            ), None)
            if (
                selected_instance is None
                or list(selected_instance.get("node_ids") or [])
                != list(rule.get("node_ids") or [])
                or selected_instance.get("status") != "running"
                or selected_instance.get("desired_state") == "stopped"
            ):
                raise error_type(
                    "source-IP routing target engine group is unavailable"
                )
        if (
            deployment.get("kind") != DeploymentKind.MANAGED.value
            or deployment.get("runtime") not in {
                RuntimeKind.VLLM.value, RuntimeKind.SGLANG.value,
                RuntimeKind.TENSORFOLD.value, RuntimeKind.NINFER.value,
            }
        ):
            raise error_type(
                "source-IP routing target is not a supported managed runtime"
            )
        owned_models = set(self._deployment_public_model_ids(deployment))
        owned_models.add(stable_id)
        alias = str(deployment.get("alias") or "").strip()
        if alias:
            owned_models.add(alias)
        if requested_model not in owned_models:
            raise error_type(
                "source-IP routing target does not own the requested model"
            )
        settings = deployment.get("settings") or {}
        manager_deployment = next((
            item for item in getattr(self.manager, "deployments", [])
            if isinstance(item, dict)
            and item.get("sparkdeck_record_id") == stable_id
        ), None)
        if manager_deployment is None:
            raise error_type("source-IP routing target deployment is unavailable")
        manager_id = str(manager_deployment.get("id") or "")
        configured_manager_id = str(settings.get("manager_deployment_id") or "")
        if configured_manager_id and configured_manager_id != manager_id:
            raise error_type(
                "source-IP routing target deployment generation changed"
            )
        deployment["settings"] = {
            **settings, "manager_deployment_id": manager_id,
        }
        return deployment

    async def _pin_source_route(
        self, source_route: dict[str, Any], requested_model: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolve and decorate a validated source-IP routing rule."""
        deployment = await self._source_routed_deployment(
            source_route, requested_model,
        )
        pinned = {
            **source_route,
            "_observed_replicas": deployment.get("replicas"),
            "_observed_instances": deployment.get("instances"),
            "_observed_members": deployment.get("_source_routing_members"),
        }
        return pinned, deployment

    async def _source_rule_for_request(
        self, caller_ip: str | None, requested_model: str,
    ) -> dict[str, Any] | None:
        """Resolve pins from persisted ownership before live model selection."""
        if not caller_ip:
            return None
        source_rules = getattr(self.manager, "source_ip_routing_rules_for_source", None)
        if not callable(source_rules):
            return None
        rules = source_rules(caller_ip)
        exact = next((rule for rule in rules if rule.get("requested_model") == requested_model), None)
        if exact is not None:
            # An explicitly disabled exact rule restores ordinary routing;
            # another naming form must not silently re-enable its pin.
            return exact if exact.get("enabled") is True else None
        matches = []
        owners = {}
        observed_targets = {}
        for rule in rules:
            if rule.get("enabled") is not True:
                continue
            stable_id = str(rule.get("deployment_id") or "")
            if stable_id not in owners:
                owners[stable_id] = self.store.deployment(stable_id, include_private=True)
            stored = owners[stable_id]
            if stored is None:
                continue
            # Ownership survives an absent Manager runtime just as it does
            # for a saved launch bookmark. Resolve its persisted launch names
            # without requiring the deployment to appear in live inventory.
            owned_models = set(self._deployment_public_model_ids({**stored, "status": "saved"}))
            owned_models.add(stable_id)
            alias = str(stored.get("alias") or "").strip()
            if alias:
                owned_models.add(alias)
            linked = next((item for item in getattr(self.manager, "deployments", [])
                           if item.get("sparkdeck_record_id") == stable_id), {})
            if requested_model not in owned_models and linked.get("settings_dirty"):
                # Saved settings describe the next launch. Inspect only this
                # caller's pinned serving unit for names its current runtime
                # still owns; unavailable observations must never fail open.
                target = (stable_id, rule.get("instance_id"), tuple(rule.get("node_ids") or []))
                if target not in observed_targets:
                    observed_targets[target] = await self._source_routing_snapshot(stored, rule)
                for live in observed_targets[target]:
                    if live.get("id") == stable_id:
                        owned_models.update(self._deployment_public_model_ids(live))
            if requested_model in owned_models:
                matches.append(rule)
        if not matches:
            return None
        targets = {
            (rule["deployment_id"], rule.get("instance_id"), tuple(rule.get("node_ids") or []))
            for rule in matches
        }
        if len(targets) != 1:
            from manager import SourceRoutingUnavailable

            raise SourceRoutingUnavailable(
                "source-IP routing has conflicting alternate-name pins; configure an exact rule"
            )
        return min(matches, key=lambda rule: rule["requested_model"])

    DEFAULT_MODEL_REQUEST_ID = "default"

    def _default_model_target(self) -> str:
        """Return the configured default model request id, or '' when unset.

        The Settings page stores the target request id verbatim; an empty or
        self-referential value disables the reserved "default" alias.
        """
        value = self.store.get_setting("default_model", "")
        target = str(value if isinstance(value, str) else "").strip()
        if not target or target.casefold() == self.DEFAULT_MODEL_REQUEST_ID:
            return ""
        return target

    def resolve_default_model(self, requested_model: str) -> str:
        """Resolve the reserved "default" request id to the configured target.

        The name passes through unchanged whenever the alias is unset or does
        not apply, so callers (including the /v1/responses adapter, which
        builds response metadata from the original request) may treat this as
        a total normalization of a requested model name.
        """
        if requested_model.casefold() != self.DEFAULT_MODEL_REQUEST_ID:
            return requested_model
        return self._default_model_target() or requested_model

    def _default_model_winner_id(
        self, target: str,
        deployments: list[dict[str, Any]],
        request_owners: dict[str, set[str]],
        shared_owners: dict[str, str],
    ) -> str | None:
        """Return the live deployment id proxy() would select for target.

        Mirrors the inference resolution order: an exact stored id/alias wins
        only while it is live — proxy() keeps resolving through the candidate
        set when the stored record is stopped — then the shared-name winner,
        then a single owner.
        """
        exact = self.store.deployment(target, include_private=True)
        if exact is not None and str(exact["id"]) in {
            deployment["id"] for deployment in deployments
        }:
            return str(exact["id"])
        winner = shared_owners.get(target)
        if winner is not None:
            return str(winner)
        owners = request_owners.get(target, set())
        return str(next(iter(owners))) if len(owners) == 1 else None

    async def proxy(self, body: dict[str, Any], endpoint: str,
                    cancel: Any = None, *, caller_ip: str | None = None,
                    ) -> dict[str, Any] | AsyncIterator[str]:
        requested_model = str(body.get("model") or "")
        resolved_model = self.resolve_default_model(requested_model)
        if resolved_model != requested_model:
            # The reserved alias behaves exactly like a request that named
            # the configured model: source-IP rules, policies, and the
            # legacy container path all see the resolved identity, and the
            # registered paths already rewrite the upstream body.
            requested_model = resolved_model
            body = {**body, "model": resolved_model}
        route_lookup = getattr(self.manager, "source_ip_routing_rule", None)
        source_route = (
            route_lookup(caller_ip, requested_model)
            if callable(route_lookup) else None
        )
        if source_route is None:
            source_route = await self._source_rule_for_request(caller_ip, requested_model)
        stored_deployment = self.store.deployment(
            requested_model, include_private=True,
        )
        routing_slot: str | None = None
        shared_affinity_context: tuple[PrefixAffinity, str, list[tuple[str, int]]] | None = None
        if source_route is not None:
            source_route, deployment = await self._pin_source_route(
                source_route, requested_model,
            )
        else:
            exact, candidates = await self._live_candidates_for_model_id(
                requested_model
            )
            if exact is not None:
                deployment = exact
            else:
                # A manually configured policy routes by priority with a
                # concurrency overflow. Without one, no automatic priority
                # exists: new conversations take turns across live owners while
                # multi-turn continuations stay sticky to the cached owner.
                deployment = self._select_routed_member(
                    requested_model, candidates,
                )
                if deployment is not None:
                    routing_slot = str(deployment.get("id") or "")
                elif len(candidates) == 1:
                    deployment = candidates[0]
                elif candidates:
                    shared_affinity_context = self._shared_owner_affinity_context(
                        requested_model, candidates, body, endpoint, caller_ip,
                    )
                    deployment, routing_slot = self._select_balanced_shared_owner(
                        requested_model,
                        candidates,
                        affinity_context=shared_affinity_context,
                    )
            if deployment is None:
                deployment = stored_deployment
                if deployment is None:
                    owners = await self._transiently_unobserved_owners(
                        requested_model,
                    )
                    if owners:
                        # The blipped owners never reached the live
                        # selectors above, so run the same selection on
                        # them: configured priority and caps first, then
                        # the no-policy prefix-sticky balanced selector.
                        deployment = self._select_routed_member(
                            requested_model, owners,
                        )
                        if deployment is not None:
                            routing_slot = str(deployment.get("id") or "")
                        elif len(owners) == 1:
                            deployment = owners[0]
                        else:
                            shared_affinity_context = self._shared_owner_affinity_context(
                                requested_model, owners, body, endpoint, caller_ip,
                            )
                            deployment, routing_slot = (
                                self._select_balanced_shared_owner(
                                    requested_model,
                                    owners,
                                    affinity_context=shared_affinity_context,
                                )
                            )
        if routing_slot is None and deployment is not None:
            # Alias and source-IP traffic bypasses the policy selector but
            # still consumes a policy member's concurrency budget.
            direct_id = str(deployment.get("id") or "")
            if self._reserve_policy_slot(direct_id):
                routing_slot = direct_id
        observation = self._community_observation_start(
            self._community_observation_scopes(deployment, requested_model), deferred=True,
        )
        context_token = self._community_observation.set(observation)
        streaming = False
        try:
            if deployment:
                route_kwargs = (
                    {"source_route": source_route} if source_route else {}
                )
                result = await self._proxy_registered(
                    deployment, body, endpoint, cancel, caller_ip=caller_ip,
                    **route_kwargs,
                )
            else:
                # Compatibility for existing vLLM/SGLang containers. Resolve the
                # container's source repository rather than publishing an
                # arbitrary served alias as the model identity.
                started = time.monotonic()
                caller_kwargs = {"caller_ip": caller_ip} if caller_ip else {}
                result = await self._run_service_prompt_gate(
                    ("legacy", requested_model),
                    lambda _deployment: self.manager.proxy_chat_completions(
                        body, cancel, **caller_kwargs,
                    )
                    if endpoint == "chat/completions"
                    else self.manager.proxy_completions(body, cancel, **caller_kwargs),
                    cancel=cancel, model=requested_model,
                )
                model, runtime, settings = await self._legacy_model_identity(
                    requested_model
                )
                if hasattr(result, "__aiter__"):
                    result = self._observe_stream(
                        result, None, model, runtime, settings, started
                    )
                else:
                    self._record_response(
                        None, model, runtime, settings, started, result
                    )
            if hasattr(result, "__aiter__"):
                streaming = True
                stream = self._community_observed_stream(result, observation)
                if shared_affinity_context is not None and deployment is not None:
                    stream = self._remember_shared_owner_affinity_stream(
                        stream,
                        shared_affinity_context,
                        str(deployment.get("id") or ""),
                        cancel,
                    )
                if routing_slot is not None:
                    stream = self._release_routing_slot_stream(
                        stream, routing_slot,
                    )
                return stream
            if (
                shared_affinity_context is not None
                and deployment is not None
                and not (cancel and cancel.is_set())
                and not (isinstance(result, dict) and "error" in result)
            ):
                self._remember_shared_owner_affinity(
                    shared_affinity_context, str(deployment.get("id") or ""),
                )
            return result
        finally:
            self._community_observation.reset(context_token)
            if not streaming:
                self._community_observation_end(observation)
                if routing_slot is not None:
                    self._release_routing_slot(routing_slot)

    def _community_observation_scopes(
        self, deployment: dict[str, Any] | None, requested_model: str,
        *, member: dict[str, Any] | None = None,
    ) -> frozenset[str]:
        """Return private in-memory identities for potentially shared hardware."""
        if deployment:
            settings = deployment.get("settings") or {}
            manager_id = settings.get("manager_deployment_id")
            linked = next((
                item for item in getattr(self.manager, "deployments", [])
                if isinstance(item, dict) and item.get("id") == manager_id
            ), None)
            if member is not None and linked is not None:
                return self._engine_observation_scopes(linked, member)
            node_ids = {
                str(node_id)
                for source in (
                    deployment.get("node_ids") or [],
                    settings.get("node_ids") or [],
                    (linked or {}).get("node_ids") or [],
                )
                for node_id in source
                if str(node_id)
            }
            node_ids.update(
                str(member.get("node_id"))
                for member in (linked or {}).get("members") or []
                if isinstance(member, dict) and member.get("node_id")
            )
            if node_ids:
                return frozenset(f"node:{node_id}" for node_id in node_ids)
            if deployment.get("kind") == DeploymentKind.MANAGED.value:
                return frozenset({"node:local"})
            endpoint = normalize_openai_base_url(deployment.get("_base_url") or "")
            if endpoint:
                return frozenset({f"endpoint:{endpoint.casefold()}"})
            return frozenset({f"deployment:{deployment.get('id')}"})
        return frozenset({f"legacy-model:{requested_model.casefold()}"})

    def _community_observation_start(
        self, scopes: frozenset[str] | None = None,
        *, deferred: bool = False,
    ) -> dict[str, Any] | None:
        snapshot = self.store.community_consent_snapshot()
        scopes = scopes or frozenset({"unspecified"})
        observation = {
            "id": str(uuid.uuid4()),
            # Opted-out requests carry only lifecycle state. They never reach
            # sample collection, but remain visible long enough to invalidate
            # an opted-in request whose decode overlaps them.
            "enabled": bool(snapshot.get("enabled")),
            "generation": int(snapshot.get("generation") or 0),
            "scopes": scopes,
            "contaminated": False,
        }
        if not deferred:
            self._community_observation_activate(observation)
        return observation

    @staticmethod
    def _engine_observation_scopes(deployment: dict, member: dict) -> frozenset[str]:
        if deployment.get("mode") == "grouped_sharded":
            members = [item for item in deployment.get("members") or []
                       if item.get("instance_id") == member.get("instance_id")]
        elif deployment.get("mode") == "replicated":
            members = [member]
        else:
            members = deployment.get("members") or [member]
        return frozenset(f"node:{item['node_id']}" for item in members if item.get("node_id"))

    def _activate_group_observation(self, deployment: dict, member: dict) -> None:
        self._community_observation_activate(
            self._community_observation.get(), self._engine_observation_scopes(deployment, member),
        )

    def _community_manager_requests_overlap(self, scopes: frozenset[str]) -> bool:
        for rec in getattr(self.manager, "_active_reqs", {}).values():
            if rec.get("paused"):
                continue
            nodes = (rec.get("group") or {}).get("node_ids")
            if not nodes or scopes.intersection(f"node:{node}" for node in nodes):
                return True
        return False

    def _community_observation_activate(
        self, observation: dict | None, scopes: frozenset[str] | None = None,
    ) -> None:
        if observation is None:
            return
        if scopes is not None:
            observation["scopes"] = scopes
        scopes = observation["scopes"]
        if observation.get("startup_benchmark") and "manager_scope_sequences" not in observation:
            sequences = getattr(self.manager, "_inference_scope_sequences", {})
            observation["manager_scope_sequences"] = {scope: sequences.get(scope, 0) for scope in scopes}
            observation.setdefault("manager_requests_expected", 1)
            if self._community_manager_requests_overlap(scopes):
                observation["contaminated"] = True
        for active in self._community_active_observations.values():
            if active is observation:
                continue
            if scopes.intersection(active.get("scopes") or ()):
                observation["contaminated"] = True
                active["contaminated"] = True
        self._community_active_observations[observation["id"]] = observation

    def _community_observation_end(self, observation: dict[str, Any] | None) -> None:
        if observation is not None and observation.get("id"):
            self._community_active_observations.pop(observation["id"], None)

    async def _community_observed_stream(
        self, stream: AsyncIterator[str], observation: dict[str, Any] | None,
    ) -> AsyncIterator[str]:
        try:
            while True:
                token = self._community_observation.set(observation)
                try:
                    chunk = await anext(stream)
                except StopAsyncIteration:
                    break
                finally:
                    self._community_observation.reset(token)
                yield chunk
        finally:
            token = self._community_observation.set(observation)
            try:
                await close_async_stream(stream)
            finally:
                try:
                    self._community_observation.reset(token)
                finally:
                    self._community_observation_end(observation)

    @staticmethod
    def _startup_probe_kwargs(startup_benchmark: bool) -> dict[str, bool]:
        """Only forward the probe marker when a startup benchmark is active.

        Ordinary requests must keep an unchanged proxy signature (no extra
        keyword) so downstream call sites and call assertions are unaffected.
        """
        return {"startup_benchmark": True} if startup_benchmark else {}

    async def _run_service_prompt_gate(
        self, key: Any, factory: Any, *, cancel: Any, model: str,
        deployment: dict[str, Any] | None = None,
    ) -> Any:
        """Publish service waiters and revalidate their target before dispatch."""
        deployment_id = str((deployment or {}).get("id") or "")
        discovered = deployment_id.startswith("container:")
        original = None
        container = None
        credential = None
        if deployment is not None:
            if discovered:
                container = copy.deepcopy(await self._resolve_discovered_container(deployment_id))
            else:
                original = copy.deepcopy(self.store.deployment(deployment_id, include_private=True))
                if original is None or original.get("id") != deployment_id:
                    raise LookupError("deployment is unavailable")
                credential = self._get_credential(deployment_id, original.get("_credential_ref"))
        group_resolver = getattr(self.manager, "_request_group", None)
        group = (
            group_resolver(model, deployment_id or None, (deployment or {}).get("container_name"))
            if callable(group_resolver) else {
                "model": model, "deployment_id": deployment_id or None,
                "group_id": deployment_id or model, "instance_id": None, "node_names": [],
            }
        )
        pending = getattr(self.manager, "_prompt_waiting_requests", None)
        if pending is None:
            pending = self.manager._prompt_waiting_requests = {}
        ticket = object()
        pending[ticket] = {"model": model, "created_at": time.monotonic(), "group": group}

        async def dispatch():
            pending.pop(ticket, None)
            current = deployment
            if discovered:
                live = await self._resolve_discovered_container(deployment_id)
                if any(live.get(field) != container.get(field) for field in (
                    "id", "container_id", "name", "runtime", "port", "model",
                    "served_model", "load_settings", "started_at",
                )) or live.get("status") != "running":
                    raise LookupError("container changed while waiting for prompt processing")
                current = self._discovered_deployment(
                    live, deployment["runtime"], deployment["model"]["repository"],
                )
            elif original is not None:
                stored = self.store.deployment(deployment_id, include_private=True)
                fields = ("id", "created_at", "alias", "kind", "runtime", "model",
                          "settings", "container_name", "_base_url", "_credential_ref", "desired_state")
                if stored is None or any(stored.get(field) != original.get(field) for field in fields):
                    raise LookupError("deployment changed while waiting for prompt processing")
                if self._get_credential(deployment_id, stored.get("_credential_ref")) != credential:
                    raise LookupError("deployment credentials changed while waiting for prompt processing")
                current = {**deployment, **stored}
            self._community_observation_activate(
                self._community_observation.get(),
                self._community_observation_scopes(current, model),
            )
            return await factory(current)

        try:
            from manager import INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS
            return await self.prompt_gate.run(
                key, dispatch, cancel=cancel,
                timeout=INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS,
            )
        finally:
            pending.pop(ticket, None)

    async def _proxy_registered(self, deployment: dict[str, Any], body: dict[str, Any],
                                endpoint: str, cancel: Any, *,
                                caller_ip: str | None = None,
                                startup_benchmark: bool = False,
                                source_route: dict | None = None,
                                ) -> dict[str, Any] | AsyncIterator[str]:
        factory = lambda current: self._proxy_registered_unlimited(
            current, body, endpoint, cancel, caller_ip=caller_ip,
            startup_benchmark=startup_benchmark, source_route=source_route,
        )
        if (deployment.get("settings") or {}).get("manager_deployment_id") and (
            deployment.get("runtime") in (
                RuntimeKind.VLLM.value, RuntimeKind.SGLANG.value,
                RuntimeKind.LAYA.value, RuntimeKind.TENSORFOLD.value,
                RuntimeKind.NINFER.value,
            )
            and deployment.get("kind") == DeploymentKind.MANAGED.value
        ):
            # Manager acquires the selected group's slot, including failover.
            # Laya belongs here for the same reason vLLM and SGLang do: a
            # managed record's stored endpoint is the controller's own port
            # mapping, so a deployment placed on a remote node is only
            # reachable through Manager's member-aware routing. TensorFold
            # and NInfer members carry the same stored-endpoint shape.
            return await factory(deployment)
        return await self._run_service_prompt_gate(
            ("deployment", deployment["id"]), factory, cancel=cancel,
            model=str(body.get("model") or deployment.get("alias") or ""), deployment=deployment,
        )

    async def _proxy_registered_unlimited(self, deployment: dict[str, Any], body: dict[str, Any],
                                         endpoint: str, cancel: Any, *,
                                         caller_ip: str | None = None,
                                         startup_benchmark: bool = False,
                                         source_route: dict | None = None,
                                         ) -> dict[str, Any] | AsyncIterator[str]:
        manager_desired = None
        manager_id = (deployment.get("settings") or {}).get(
            "manager_deployment_id"
        )
        if manager_id:
            linked = next(
                (
                    item for item in getattr(self.manager, "deployments", [])
                    if isinstance(item, dict) and item.get("id") == manager_id
                ),
                None,
            )
            manager_desired = (linked or {}).get("desired_state")
        if (
            deployment.get("kind") == DeploymentKind.MANAGED.value
            and (
                deployment.get("desired_state") == "stopped"
                or manager_desired == "stopped"
            )
        ):
            if source_route is not None:
                from manager import SourceRoutingUnavailable
                raise SourceRoutingUnavailable(
                    "source-IP routing target deployment is unavailable"
                )
            raise RuntimeError(
                "deployment is stopped; start it before sending inference requests"
            )
        local_container = str(deployment.get("id") or "").startswith("container:")
        if (
            (
                deployment.get("kind") == DeploymentKind.MANAGED.value
                or local_container
            )
            and deployment.get("runtime") in (
                RuntimeKind.VLLM.value, RuntimeKind.SGLANG.value,
                RuntimeKind.LAYA.value, RuntimeKind.TENSORFOLD.value,
                RuntimeKind.NINFER.value, RuntimeKind.STRATA.value,
            )
        ):
            route_kwargs = (
                {"source_route": source_route} if source_route else {}
            )
            return await self._proxy_managed(
                deployment, body, endpoint, cancel, caller_ip=caller_ip,
                startup_benchmark=startup_benchmark,
                **route_kwargs,
            )
        base_url = normalize_openai_base_url(deployment.get("_base_url") or "")
        if not base_url:
            raise LookupError("deployment endpoint is unavailable")
        api_key = self._get_credential(deployment["id"], deployment.get("_credential_ref"))
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        upstream_body = dict(body)
        upstream_body["model"] = deployment["model"]["repository"]
        started = time.monotonic()
        if upstream_body.get("stream"):
            upstream_body["stream_options"] = {
                **(upstream_body.get("stream_options") or {}), "include_usage": True,
            }
            return await self._http_stream(
                f"{base_url}/v1/{endpoint}", upstream_body, headers,
                deployment, started, cancel,
            )
        upstream = self.manager.http.post(
            f"{base_url}/v1/{endpoint}", json=upstream_body,
            headers=headers, timeout=600,
        )
        response = (
            await self.manager._await_or_cancel(upstream, cancel)
            if cancel is not None
            else await upstream
        )
        response.raise_for_status()
        data = response.json()
        managed = deployment.get("kind") == DeploymentKind.MANAGED.value
        self._record_response(
            deployment["id"], deployment["model"]["repository"],
            deployment["runtime"], self._model_observation_settings(deployment),
            started, data,
            revision=deployment["model"].get("revision"),
            hardware=(
                self._hardware_snapshot()
                if managed else self._unknown_hardware_snapshot()
            ),
            hardware_verified=managed,
        )
        data["model"] = deployment["alias"]
        return data

    async def _proxy_managed(self, deployment: dict[str, Any], body: dict[str, Any],
                             endpoint: str, cancel: Any, *,
                             caller_ip: str | None = None,
                             startup_benchmark: bool = False,
                             source_route: dict | None = None,
                             ) -> dict[str, Any] | AsyncIterator[str]:
        """Keep managed single- and multi-node requests on Manager's admission path.

        Covers vLLM, SGLang, and Laya: all three run as managed members whose
        real endpoint is discovered per member, so Manager must own member
        selection, admission, load balancing, and failover.
        """
        requested_model = str(body.get("model") or deployment["alias"])
        model = deployment["model"]["repository"]
        upstream_body = {**body, "model": model}
        stream = bool(upstream_body.get("stream"))
        started = time.monotonic()
        settings = self._model_observation_settings(deployment)
        manager_id = settings.get("manager_deployment_id")
        route_observation: dict[str, Any] = {}
        caller_kwargs = {"caller_ip": caller_ip} if caller_ip else {}
        route_kwargs = (
            {"source_route": source_route} if source_route else {}
        )
        result = (
            await self.manager.proxy_cluster_inference(
                manager_id, model, upstream_body, endpoint, cancel,
                route_observation=route_observation,
                **route_kwargs,
                **caller_kwargs,
            )
            if manager_id
            else (
                await self.manager._vllm_chat(
                    model, upstream_body, stream, cancel,
                    container_name=deployment.get("container_name"),
                    deployment_id=deployment["id"],
                    **caller_kwargs, **self._startup_probe_kwargs(startup_benchmark),
                )
                if endpoint == "chat/completions"
                else await self.manager._vllm_completions(
                    model, upstream_body, stream, cancel,
                    container_name=deployment.get("container_name"),
                    deployment_id=deployment["id"],
                    **caller_kwargs, **self._startup_probe_kwargs(startup_benchmark),
                )
            )
        )
        revision = deployment["model"].get("revision")
        if hasattr(result, "__aiter__"):
            async def serving_hardware():
                return await self._managed_hardware_snapshot(
                    deployment, route_observation.get("member"),
                    require_serving_member=bool(manager_id),
                )

            return self._observe_stream(
                result, deployment["id"], model, deployment["runtime"], settings,
                started, revision=revision, response_model=requested_model,
                hardware_resolver=serving_hardware,
            )
        hardware, hardware_verified = await self._managed_hardware_snapshot(
            deployment, route_observation.get("member"),
            require_serving_member=bool(manager_id),
        )
        self._record_response(
            deployment["id"], model, deployment["runtime"], settings, started,
            result, revision=revision, hardware=hardware,
            hardware_verified=hardware_verified,
        )
        if isinstance(result, dict):
            result["model"] = requested_model
        return result

    async def _http_stream(self, url: str, body: dict[str, Any], headers: dict[str, str],
                           deployment: dict[str, Any], started: float,
                           cancel: Any) -> AsyncIterator[str]:
        upstream_body = dict(body)
        retried_without_stream_options = False
        while True:
            response_context = self.manager.http.stream(
                "POST", url, json=upstream_body, headers=headers, timeout=None
            )
            enter = response_context.__aenter__()
            response = (
                await self.manager._await_or_cancel(enter, cancel)
                if cancel is not None
                else await enter
            )
            if (
                response.status_code == 400
                and upstream_body.get("stream_options")
                and not retried_without_stream_options
            ):
                # Older llama-server/SGLang releases may not support this
                # OpenAI extension. Streaming still works; only terminal
                # usage-based benchmark capture is unavailable for that run.
                try:
                    await response.aread()
                finally:
                    await response_context.__aexit__(None, None, None)
                upstream_body = {
                    key: value for key, value in upstream_body.items()
                    if key != "stream_options"
                }
                retried_without_stream_options = True
                continue
            try:
                # Validate while the route can still return the real upstream
                # status. Deferring this until iteration would cause FastAPI's
                # StreamingResponse to commit a misleading HTTP 200 first.
                response.raise_for_status()
            except BaseException as exc:
                await response_context.__aexit__(type(exc), exc, exc.__traceback__)
                raise
            return self._consume_http_stream(
                response_context, response, deployment, started, cancel,
            )

    async def _consume_http_stream(
        self, response_context: Any, response: Any, deployment: dict[str, Any],
        started: float, cancel: Any,
    ) -> AsyncIterator[str]:
        first_token_at: float | None = None
        usage: dict[str, Any] | None = None
        stream_error: BaseException | None = None
        try:
            async for line in response.aiter_lines():
                if cancel is not None and cancel.is_set():
                    return
                if not line:
                    continue
                parsed = _parse_sse(line)
                if parsed:
                    if parsed.get("usage"):
                        usage = parsed["usage"]
                    if first_token_at is None and _chunk_has_output(parsed):
                        first_token_at = time.monotonic()
                    if parsed.get("model"):
                        parsed["model"] = deployment["alias"]
                        line = "data: " + json.dumps(parsed, separators=(",", ":"))
                yield f"{line}\n\n"
                if line.startswith("data:") and line[5:].strip() == "[DONE]":
                    break
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            with anyio.CancelScope(shield=True):
                if stream_error is None:
                    await response_context.__aexit__(None, None, None)
                else:
                    await response_context.__aexit__(
                        type(stream_error), stream_error, stream_error.__traceback__,
                    )
        if usage:
            self._record_usage(
                deployment["id"], deployment["model"]["repository"],
                deployment["runtime"], self._model_observation_settings(deployment),
                started,
                usage, first_token_at,
                revision=deployment["model"].get("revision"),
                hardware=self._unknown_hardware_snapshot(), hardware_verified=False,
                stream_timing_trusted=False,
            )

    async def _observe_stream(self, stream: AsyncIterator[str], deployment_id: str | None,
                              model: str, runtime: str, settings: dict[str, Any],
                              started: float, revision: str | None = None,
                              response_model: str | None = None,
                              hardware: dict[str, Any] | None = None,
                              hardware_verified: bool = True,
                              hardware_resolver: Any = None,
                              timing_clock: Any = None) -> AsyncIterator[str]:
        """Consume upstream independently so client backpressure cannot skew TPS.

        The relay bounds queued chunks. If it ever fills, the producer may be
        delayed by the downstream client and the measurement is marked
        untrusted instead of being contributed.
        """
        relay: asyncio.Queue[Any] = asyncio.Queue(
            maxsize=_STREAM_OBSERVATION_QUEUE_SIZE,
        )
        finished = object()
        first_token_at = None
        usage = None
        timing_trusted = True
        completed = False
        stream_failed = False
        clock = timing_clock or time.monotonic
        observation = self._community_observation.get()

        async def produce() -> None:
            nonlocal first_token_at, usage, timing_trusted, completed, stream_failed
            cancelled = False
            observation_ended = False
            try:
                async for chunk in stream:
                    text = (
                        chunk.decode("utf-8", errors="replace")
                        if isinstance(chunk, bytes) else str(chunk)
                    )
                    if response_model:
                        text = _rewrite_sse_model(text, response_model)
                    for line in text.splitlines():
                        payload = line[5:].strip() if line.startswith("data:") else ""
                        if payload == "[DONE]":
                            completed = True
                        parsed = _parse_sse(line)
                        if parsed and parsed.get("error"):
                            stream_failed = True
                        if parsed and parsed.get("usage"):
                            usage = parsed["usage"]
                        if (
                            parsed and first_token_at is None
                            and _chunk_has_output(parsed)
                        ):
                            first_token_at = clock()
                    if relay.full():
                        timing_trusted = False
                    await relay.put(
                        text.encode("utf-8") if isinstance(chunk, bytes) else text
                    )
                completed_at = clock()
                # Concurrency eligibility follows upstream inference lifetime,
                # not however long a client takes to drain the bounded relay.
                self._community_observation_end(observation)
                observation_ended = True
                if usage and completed and not stream_failed:
                    resolved_hardware = hardware
                    resolved_verified = hardware_verified
                    if hardware_resolver is not None:
                        resolved_hardware, resolved_verified = await hardware_resolver()
                    self._record_usage(
                        deployment_id, model, runtime, settings, started, usage,
                        first_token_at, revision=revision,
                        hardware=resolved_hardware,
                        hardware_verified=resolved_verified,
                        stream_timing_trusted=timing_trusted,
                        completed_at=completed_at,
                    )
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                if not observation_ended:
                    self._community_observation_end(observation)
                try:
                    await close_async_stream(stream)
                finally:
                    if not cancelled:
                        await relay.put(finished)

        producer = asyncio.create_task(produce())
        try:
            while True:
                chunk = await relay.get()
                if chunk is finished:
                    break
                yield chunk
            await producer
        finally:
            if not producer.done():
                producer.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(producer, return_exceptions=True)

    def _record_response(self, deployment_id: str | None, model: str, runtime: str,
                         settings: dict[str, Any], started: float, data: dict[str, Any],
                         revision: str | None = None,
                         hardware: dict[str, Any] | None = None,
                         hardware_verified: bool = True) -> None:
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            timings = data.get("timings") or {}
            self._record_usage(
                deployment_id, model, runtime, settings, started, usage, None,
                native_generation_tps=_positive_float(timings.get("predicted_per_second")),
                native_prompt_tps=_positive_float(timings.get("prompt_per_second")),
                revision=revision,
                hardware=hardware, hardware_verified=hardware_verified,
            )

    def _record_usage(self, deployment_id: str | None, model: str, runtime: str,
                      settings: dict[str, Any], started: float, usage: dict[str, Any],
                      first_token_at: float | None,
                      native_generation_tps: float | None = None,
                      native_prompt_tps: float | None = None,
                      revision: str | None = None,
                      hardware: dict[str, Any] | None = None,
                      hardware_verified: bool = True,
                      stream_timing_trusted: bool = True,
                      completed_at: float | None = None) -> None:
        observation = self._community_observation.get()
        passive_observation = observation is not None
        # Only the synthetic startup probe contributes automatic telemetry.
        # Ordinary requests still track overlap, but never create sample rows.
        if passive_observation and (
            not observation.get("startup_benchmark")
            or not observation.get("enabled") or observation.get("contaminated")
            or not stream_timing_trusted
            or getattr(self, "_startup_benchmark_busy", lambda: False)()
        ):
            return
        if passive_observation and "manager_request_sequence" in observation:
            expected = int(observation.get("manager_requests_expected", 1))
            if getattr(self.manager, "_req_seq", 0) > observation["manager_request_sequence"] + expected:
                return
        if passive_observation and "manager_scope_sequences" in observation:
            sequences = getattr(self.manager, "_inference_scope_sequences", {})
            expected = observation.get("manager_requests_expected", 1)
            if any(sequences.get(scope, 0) > count + expected
                   for scope, count in observation["manager_scope_sequences"].items()):
                return
        completed = time.monotonic() if completed_at is None else completed_at
        input_tokens = max(0, int(usage.get("prompt_tokens") or 0))
        output_tokens = max(0, int(usage.get("completion_tokens") or 0))
        latency = max(0.000001, completed - started)
        generation_seconds = max(0.000001, completed - (first_token_at or started))
        runtime_kind = RuntimeKind(runtime)
        safe_settings = self._safe_configuration(settings)
        tensor_parallel_size = community_tensor_parallel_size(safe_settings)
        if tensor_parallel_size is not None:
            # Persist the normalized runtime default as well as explicit TP so
            # local history and outbound cohorts describe the same setting.
            safe_settings["tensor_parallel_size"] = tensor_parallel_size
        kv_cache_dtype = _kv_cache_dtype(settings)
        if kv_cache_dtype is not None:
            safe_settings["kv_cache_dtype"] = kv_cache_dtype
        quantization = _weight_quantization(settings, model)
        observed_generation_tps = (
            round(output_tokens / generation_seconds, 3)
            if output_tokens and first_token_at is not None else None
        )
        observed_prompt_tps = (
            round(input_tokens / max(0.000001, first_token_at - started), 3)
            if first_token_at is not None and input_tokens else None
        )
        generation_tps = native_generation_tps or observed_generation_tps
        prompt_tps = native_prompt_tps or observed_prompt_tps
        public_model = _public_model_id(model)
        startup_eligible = bool(
            public_model != "local-model"
            and 0 < input_tokens < _COMMUNITY_SAMPLE_MAX_INPUT_TOKENS
            and output_tokens == 200
            and first_token_at is not None
            and completed > first_token_at
            and generation_tps is not None
            and runtime_kind.value in self.registry.kinds
            and hardware_verified
            and tensor_parallel_size is not None
        )
        legacy_eligible = bool(
            public_model != "local-model" and input_tokens > 0
            and output_tokens >= 16 and latency > 0
            and generation_tps is not None
            and community_context_window(safe_settings) is not None
            and runtime_kind.value in self.registry.kinds
            and hardware_verified
        )
        eligible = startup_eligible if passive_observation else legacy_eligible
        if passive_observation and not eligible:
            return
        # For community evidence this compatibility field represents observed
        # prompt occupancy, not the deployment's configured maximum context.
        if passive_observation:
            safe_settings["context_length"] = input_tokens
            safe_settings["benchmark_concurrency"] = 1
            safe_settings["benchmark_depth"] = 0
            safe_settings["benchmark_source"] = "container_startup"
        sample = BenchmarkSample(
            id=str(uuid.uuid4()), created_at=datetime.now(timezone.utc).isoformat(),
            deployment_id=deployment_id,
            model=ModelIdentity(
                # Preserve public identities and give private models a stable,
                # non-sensitive local label instead of the old "local-model".
                repository=_local_benchmark_model_id(
                    model, deployment_id, upload_model_id=public_model,
                ),
                revision=_optional_string(revision),
                quantization=quantization,
            ),
            runtime=runtime_kind,
            runtime_version=_optional_string(safe_settings.get("runtime_version")),
            hardware=hardware if hardware is not None else self._hardware_snapshot(),
            configuration=safe_settings, input_tokens=input_tokens,
            output_tokens=output_tokens, latency_ms=round(latency * 1000, 3),
            ttft_ms=None if first_token_at is None else round((first_token_at - started) * 1000, 3),
            generation_tokens_per_second=generation_tps,
            prompt_tokens_per_second=prompt_tps,
            cold_start=None, eligible_for_community=eligible,
        )
        if not passive_observation:
            consent = bool(self.store.get_setting("community_consent", False))
            self.store.add_benchmark(sample, queue=eligible and consent)
            return
        seen_key = observation.get("seen_key")
        if self.store.add_benchmark_if_consented(
            sample, int(observation.get("generation") or 0),
            extra_settings={seen_key: True} if seen_key else None,
        ):
            # Only an actually-persisted sample confirms a successful startup
            # probe; the seen marker is committed in the same transaction.
            observation["startup_recorded"] = True

    async def _runtime_for_legacy_model(self, model: str) -> str:
        _, runtime, _ = await self._legacy_model_identity(model)
        return runtime

    async def _legacy_model_identity(
        self, requested_model: str,
    ) -> tuple[str, str, dict[str, Any]]:
        if await self._native_llama_model() == requested_model:
            variant = getattr(self.manager, "_unsloth_variant", lambda value: None)(
                requested_model
            )
            return requested_model, RuntimeKind.LLAMA_CPP.value, {
                "gguf_variant": variant,
            }
        try:
            for container in await self.manager.list_containers():
                ids = self.manager._container_model_ids(container)
                if requested_model in ids:
                    repository = str(container.get("model") or "").strip()
                    if _public_model_id(repository) == "local-model":
                        repository = _local_benchmark_model_id(
                            repository or requested_model, None,
                            upload_model_id="local-model",
                        )
                    settings = dict(
                        container.get("load_settings")
                        or container.get("settings")
                        or {}
                    )
                    for key in ("quantization", "artifact", "gguf_variant"):
                        if container.get(key) is not None:
                            settings[key] = container[key]
                    return repository, self._container_runtime(container), settings
        except Exception:
            pass
        # An unlinked served alias is not a trustworthy public repository.
        return requested_model or "Unknown model", RuntimeKind.VLLM.value, {}

    @staticmethod
    def _model_observation_settings(deployment: dict[str, Any]) -> dict[str, Any]:
        settings = dict(deployment.get("settings") or {})
        model = deployment.get("model") or {}
        for key in ("quantization", "artifact"):
            if model.get(key) is not None:
                settings[key] = model[key]
        return settings

    async def _native_llama_model(self) -> str | None:
        loaded_model = getattr(self.manager, "_unsloth_loaded_model", None)
        if loaded_model is None:
            return None
        result = loaded_model()
        if not inspect.isawaitable(result):
            return None
        return await result

    @staticmethod
    def _container_runtime(container: dict[str, Any]) -> str:
        runtime = str(container.get("runtime") or container.get("engine") or "vllm")
        return "llama.cpp" if runtime in ("llama", "llama-server", "llama_cpp") else runtime

    @staticmethod
    def _safe_configuration(settings: dict[str, Any]) -> dict[str, Any]:
        configuration = {
            key: value
            for key, value in settings.items()
            if key in _SAFE_CONFIGURATION_KEYS and key != "gpu_memory_utilization"
        }
        utilization = settings.get("gpu_memory_utilization")
        if (
            isinstance(utilization, (int, float))
            and not isinstance(utilization, bool)
            and math.isfinite(float(utilization))
            and 0 < float(utilization) <= 1
        ):
            configuration["gpu_memory_utilization"] = float(utilization)
        return configuration

    @staticmethod
    def _local_configuration(settings: dict[str, Any]) -> dict[str, Any]:
        configuration = SparkDeckService._safe_configuration(settings)
        configuration.update({
            key: value for key, value in settings.items()
            if key in _LOCAL_ROUTING_KEYS
        })
        return configuration

    async def _managed_hardware_snapshot(
        self, deployment: dict[str, Any], serving_member: dict[str, Any] | None = None,
        *, require_serving_member: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Resolve benchmark hardware from the cluster member that serves requests."""
        if deployment.get("kind") != DeploymentKind.MANAGED.value:
            return self._unknown_hardware_snapshot(), False
        manager_id = (deployment.get("settings") or {}).get("manager_deployment_id")
        if not manager_id:
            hardware = self._hardware_snapshot()
            return hardware, bool(hardware.get("gpu_count"))
        try:
            if serving_member is None:
                if require_serving_member:
                    return self._unknown_hardware_snapshot(), False
                cluster, serving_member = self.manager._cluster_primary_member(manager_id)
                if cluster.get("mode") in {"replicated", "grouped_sharded"}:
                    # Coordinated counters do not carry per-request routes.
                    # A mixed replica run cannot inherit the primary engine's
                    # GPU profile; preserve it locally as unknown evidence.
                    return self._unknown_hardware_snapshot(), False
            else:
                cluster = self.manager._deployment(manager_id) or {}
            node_ids = sorted(scope.removeprefix("node:") for scope in
                              self._engine_observation_scopes(cluster, serving_member))
            if not node_ids:
                return self._unknown_hardware_snapshot(), False

            async def collect(node_id):
                if node_id == "local":
                    return self._hardware_snapshot()
                stats = await self.manager.node_registry.request(
                    node_id, "GET", "/api/agent/stats", timeout=5,
                )
                if not isinstance(stats, dict):
                    raise ValueError("serving node did not report hardware")
                return self._hardware_snapshot(stats)

            snapshots = await asyncio.gather(*(collect(node_id) for node_id in node_ids))
            if any(not snapshot.get("gpu_count") for snapshot in snapshots):
                return self._unknown_hardware_snapshot(), False
            architectures = {snapshot["architecture"] for snapshot in snapshots}
            combined = benchmark_hardware({
                "architecture": next(iter(architectures)) if len(architectures) == 1 else "mixed",
                "gpus": [gpu for snapshot in snapshots for gpu in snapshot["gpus"]],
            })["hardware"]
            return combined, True
        except Exception:
            # Hardware collection must never make an otherwise valid inference
            # fail. Unknown remote hardware remains local-only evidence.
            return self._unknown_hardware_snapshot(), False

    def _hardware_snapshot(self, stats: dict[str, Any] | None = None) -> dict[str, Any]:
        local = stats is None
        if stats is None:
            stats = getattr(self.manager, "_stats_cache", {}) or {}
        return benchmark_hardware({
            "architecture": stats.get("architecture") or (platform.machine() if local else "unknown"),
            "gpus": stats.get("gpus"),
        })["hardware"]

    @staticmethod
    def _unknown_hardware_snapshot() -> dict[str, Any]:
        return {"hardware_class": "unknown", "gpu_count": None, "gpus": []}

    @staticmethod
    def _validate_base_url(value: Any) -> str:
        text = str(value or "").strip().rstrip("/")
        parsed = urlparse(text)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an http or https URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query parameters, or fragments")
        return normalize_openai_base_url(text)

    @staticmethod
    def _store_credential(deployment_id: str, api_key: Any) -> str | None:
        if not api_key:
            return None
        try:
            import keyring
            keyring.set_password("SparkDeck", deployment_id, str(api_key))
        except Exception as exc:
            raise RuntimeError("OS credential storage is unavailable; the API key was not stored") from exc
        return f"keyring:{deployment_id}"

    @staticmethod
    def _get_credential(deployment_id: str, credential_ref: str | None) -> str | None:
        if not credential_ref:
            return None
        try:
            import keyring
            return keyring.get_password("SparkDeck", deployment_id)
        except Exception:
            return None

    @staticmethod
    def _delete_credential(deployment_id: str, credential_ref: str | None) -> None:
        if not credential_ref:
            return
        try:
            import keyring
            keyring.delete_password("SparkDeck", deployment_id)
        except Exception:
            pass


def _optional_string(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _bounded_benchmark_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an integer")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or not text.lstrip("+-").isdigit():
            raise ValueError(f"{name} must be an integer")
        parsed = int(text)
    else:
        raise ValueError(f"{name} must be an integer")
    minimum = 0 if allow_zero else 1
    if parsed < minimum or parsed > 100_000_000:
        raise ValueError(f"{name} is outside the supported range")
    return parsed


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0 or parsed > 86_400:
        raise ValueError(f"{name} is outside the supported range")
    return parsed


def _requested_node_ids(body: dict[str, Any]) -> list[str] | None:
    raw = body.get("node_ids")
    scalar = body.get("node_id")
    if raw is None and scalar is None:
        return None
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise ValueError("node_ids must be an array")
    values = [*raw, scalar] if scalar is not None else list(raw)
    result = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("node_ids must contain non-empty node IDs")
        node_id = value.strip()
        if node_id not in result:
            result.append(node_id)
    if not result:
        raise ValueError("node_ids must contain at least one node ID")
    return result


def _deployment_status(value: Any) -> str:
    status = str(value or "unknown").casefold()
    if status in ("running", "ready"):
        return "running"
    if status in ("created", "restarting", "launching", "starting", "recovering"):
        return "starting"
    if status in ("exited", "dead", "removed", "stopped"):
        return "stopped"
    if status == "stopping":
        return "stopping"
    if status == "degraded":
        # A grouped-sharded deployment with a deliberately stopped group is
        # partially serving, not failed; the card must say so.
        return "degraded"
    if status in ("error", "unhealthy"):
        return "error"
    return "unknown"


def _deployment_process_lost(cluster: dict[str, Any], instance: Any = None) -> bool:
    """Distinguish confirmed rank loss/health recovery from readiness or outages."""
    if cluster.get("desired_state") == "stopped" or cluster.get("status") in {"stopped", "stopping"}:
        return False
    members = [
        member for member in cluster.get("members") or []
        if isinstance(member, dict)
        and (instance is None or str(member.get("instance_id") or 0) == str(instance))
    ]
    expected = [member for member in members if member.get("desired_state") != "stopped"]
    for member in expected:
        member_status = member.get("status")
        if member_status in {"exited", "dead", "removed", "error"}:
            return True
        if member_status == "missing" and member.get("node_docker_ready") is True:
            # An absent container is only a confirmed loss when the node's
            # container inventory was reliable. A reachable node reporting
            # docker_ready=false advertises nothing and must not be treated
            # as a crash, or recovery later manufactures a false launch.
            return True
    # Startup reconnects and environment migrations also use recovering. Only
    # the health recovery path proves a broken generation. For grouped layouts
    # require evidence in that group so healthy siblings never emit crashes.
    if cluster.get("status") == "recovering" and cluster.get("health_issue"):
        return instance is None or any(
            member.get("status") in {"starting", "restarting", "stopped"}
            for member in expected
        )
    return False


def _deployment_recreating(cluster: dict[str, Any], instance: Any = None) -> bool:
    """Whether a deliberate recreation is in flight for this engine group.

    Recreation publishes ``recreate_pending`` while it tears down and queues
    replacement ranks. Such a transition ends the previous generation rather
    than being a readiness wobble, so the eventual running state must announce
    a new launch instead of matching the stale running tuple.
    """
    return any(
        member.get("recreate_pending")
        for member in cluster.get("members") or []
        if isinstance(member, dict)
        and (instance is None or str(member.get("instance_id") or 0) == str(instance))
    )


_ABSENT_MEMBER_STATUSES = {"exited", "stopped", "dead", "missing"}
_IN_FLIGHT_CLUSTER_STATUSES = {"launching", "starting", "stopping", "recovering"}


def _observed_absent_ranks(cluster: dict[str, Any]) -> bool:
    """True when every rank is observed absent with no recreate pending.

    An empty or unreadable member list proves nothing, so it never counts as
    absence: stale members must not be mistaken for a stopped generation.
    """
    members = cluster.get("members")
    if not isinstance(members, list) or not members:
        return False
    return all(
        isinstance(member, dict)
        and member.get("status") in _ABSENT_MEMBER_STATUSES
        and not member.get("recreate_pending")
        for member in members
    )


_MISSING_CONTAINER_ERROR_MARKERS = (
    "no such container",
    "managed container not found",
    "cluster member not found",
)


def _missing_container_error(error: Any) -> bool:
    """Whether a Docker or node-agent reply reports an absent container.

    For stop and remove that absence is the desired end state, not a failure,
    so the marker test is deliberately narrow: a manifest or image-pull error
    must not be mistaken for a missing container.
    """
    text = str(error or "").casefold()
    return any(marker in text for marker in _MISSING_CONTAINER_ERROR_MARKERS)


_ABSENCE_FRAGMENT = re.compile(
    r"\bno such container\b|\bmanaged container not found\b|\bcluster member not found\b",
    re.IGNORECASE,
)
# Fragments are joined on ";" by the aggregation that builds these messages.
_ERROR_FRAGMENT_SEPARATOR = re.compile(r"[;\n]+")


def _only_missing_container_errors(error: Any) -> bool:
    """Whether every reported cause in an aggregated error is an absence.

    Manager assembles a deployment error from its member failures, so one string
    can carry both an expected missing-container response and an actionable
    fault such as an unreachable node. Testing the whole message for a marker
    would match the first fragment and discard the real diagnostic with the
    expected one, so each fragment must positively name an absence.
    """
    text = str(error or "").strip()
    if not text:
        return False
    fragments = [
        fragment.strip()
        for fragment in _ERROR_FRAGMENT_SEPARATOR.split(text)
        if fragment.strip()
    ]
    return bool(fragments) and all(
        _ABSENCE_FRAGMENT.search(fragment) for fragment in fragments
    )


def _stale_missing_container_error(cluster: dict[str, Any], error: str) -> bool:
    """Whether a recorded error only reports absent containers for a stopped
    deployment that never successfully launched.

    Such a deployment owns no containers, so a Docker/agent 404 from probing or
    stopping one is the expected state, not a persistent error worth surfacing
    on the card. Any other cause in the same message is still a real failure and
    keeps the error.
    """
    return (
        _only_missing_container_errors(error)
        and cluster.get("desired_state") == "stopped"
        and not cluster.get("last_deployed_at")
    )


def _reconcile_stale_running_intent(
    cluster: dict[str, Any], stored_desired: str | None,
) -> bool:
    """Correct a Manager running intent that outlived the operator's stop.

    A Manager-only launch (automation, promotion, or the legacy action route)
    can revive a cluster while the SparkDeck record keeps the persisted stop
    the operator requested. The deployment then reports "stopped" and still
    pins every node it holds: the stale running intent keeps it inside the
    health monitor's recovery set, so an aborted stop is retried forever and
    ``_observed_occupied_node_ids`` never releases the nodes.

    Once nothing is observed running there is nothing left to interrupt, so
    the record's stop wins and the Manager intent is corrected in place. Live
    or in-flight ranks are never touched: they still need their reservation
    and the operator's next explicit action.

    Returns True when the cluster intent changed.
    """
    if stored_desired != "stopped" or cluster.get("desired_state") != "running":
        return False
    if cluster.get("status") in _IN_FLIGHT_CLUSTER_STATUSES:
        return False
    if not _observed_absent_ranks(cluster):
        return False
    cluster["desired_state"] = "stopped"
    for member in cluster.get("members") or []:
        if isinstance(member, dict):
            member["desired_state"] = "stopped"
    return True


def _live_manager_cluster(
    items: list[Any], cluster: dict[str, Any],
) -> dict[str, Any]:
    """Return the durable Manager cluster behind a serialized state copy."""
    cluster_id = cluster.get("id")
    if not cluster_id:
        return cluster
    return next(
        (
            item for item in items
            if isinstance(item, dict) and item.get("id") == cluster_id
        ),
        cluster,
    )


def _member_occupies_no_node(member: dict[str, Any]) -> bool:
    """Whether a rank provably holds no container on its node.

    A node is only released when every rank on it satisfies this and the caller
    confirms stopped intent or a failed launch with healthy, empty inventory.
    This predicate answers only "is this rank itself holding a node?".

    ``error`` counts as absent because Manager records a launch that failed
    before any container existed that way, and a cluster whose launches never
    succeeded cannot be holding its nodes.

    The one deliberate nuance is ``failed_stop_error``. It normally keeps the
    node reserved, because a stop that could not be carried out may leave a
    container running. It is ignored only when the recorded failure is itself a
    missing-container 404, which proves the rank it failed to stop does not
    exist — stale bookkeeping from a stop attempted before the container was
    ever created.
    """
    failed_stop_error = member.get("failed_stop_error")
    if failed_stop_error and not _only_missing_container_errors(failed_stop_error):
        # Manager stores "; "-joined stop failures here, so one string can carry
        # an absence and a real fault. A stop that may not have been carried out
        # leaves the node reserved.
        return False
    if member.get("status") in _ABSENT_MEMBER_STATUSES:
        return True
    # ``error`` is a launch failure, not a crash: a cluster whose launches never
    # produced a container cannot be holding its nodes, which is what lets a
    # sibling profile claim them. It stays separate from
    # ``_ABSENT_MEMBER_STATUSES`` because converging a durable stop must require
    # a positive absence observation rather than a failed one.
    #
    # That reasoning only holds when the absence was actually observed. Manager
    # keeps a saved ``error`` status when a node answers with Docker
    # unavailable, and an older agent can synthesize an empty inventory after
    # enumeration fails; releasing a node then could schedule another deployment
    # onto hardware that still holds a partially created workload. Manager marks
    # those nodes with ``docker_ready`` false, so require that confirmation.
    return (
        member.get("status") == "error"
        and member.get("node_docker_ready") is not False
    )


def _observed_occupied_node_ids(cluster: dict[str, Any]) -> list[str] | None:
    """Reserve online live ranks without claiming stopped or offline peers.

    Only call with a refreshed Manager inventory, never persisted members.
    Offline nodes are treated as stopped and cannot be selected for starts.
    Online stopped intent alone cannot prove a container stopped. In-flight
    operations retain their online reservations.
    """
    members = cluster.get("members")
    if not isinstance(members, list) or not members:
        return None
    occupied = set(cluster.get("node_ids") or [])
    offline = {
        member["node_id"] for member in members if member.get("node_id") and (
            member.get("node_status") in {"offline", "unreachable", "disconnected"}
            or member.get("status") == "unreachable"
        )
    }
    if cluster.get("status") in {"launching", "starting", "stopping", "recovering"}:
        return sorted((occupied | {
            member["node_id"] for member in members if member.get("node_id")
        }) - offline)
    by_node: dict[str, list[dict[str, Any]]] = {}
    for member in members:
        if member.get("node_id"):
            by_node.setdefault(member["node_id"], []).append(member)
    cluster_stopped = (
        (cluster.get("desired_state") or "running") == "stopped"
        or cluster.get("status") == "stopped"
    )
    for node_id, ranks in by_node.items():
        # A node is released when every rank on it is absent, AND that absence
        # reflects stopped intent somewhere: either the whole record is stopped,
        # or every rank on this node explicitly stopped. The per-rank case
        # matters for grouped deployments, where one engine group can be stopped
        # while the record as a whole still intends to run — its nodes must be
        # selectable again even though the record reports "running".
        ranks_stopped = all(
            (rank.get("desired_state") or "running") == "stopped"
            for rank in ranks
        )
        # A failed launch can retain running intent even though it never
        # created a container. Error deployments are not automatically recovered;
        # their saved intent must not reserve hardware indefinitely. Require
        # explicit, healthy inventory for every rank before releasing that node.
        failed_launch_absent = cluster.get("status") == "error" and all(
            rank.get("has_live_container") is False
            and rank.get("node_status") == "online"
            and rank.get("node_docker_ready") is True
            and rank.get("node_inventory_available") is True
            for rank in ranks
        )
        idle = (cluster_stopped or ranks_stopped or failed_launch_absent) and all(
            not rank.get("recreate_pending")
            and _member_occupies_no_node(rank)
            for rank in ranks
        )
        if idle:
            occupied.discard(node_id)
        else:
            occupied.add(node_id)
    return sorted(occupied - offline)


def _replica_summary(cluster: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose observed replica health without leaking private member metadata."""
    from manager import Manager

    return [
        {
            "node_id": member.get("node_id"),
            "node_name": member.get("node_name") or member.get("node_id"),
            "rank": member.get("rank"),
            "status": member.get("status") or "unknown",
            "desired_state": member.get("desired_state") or cluster.get("desired_state"),
            "online": str(member.get("node_status") or "").casefold()
            in {"online", "degraded"},
            "available": cluster.get("desired_state") != "stopped"
            and str(member.get("node_status") or "").casefold() in {"online", "degraded"}
            and Manager._member_record_available(member),
        }
        for member in cluster.get("members") or []
        if isinstance(member, dict) and member.get("node_id")
    ]


def _grouped_instance_summary(cluster: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-engine-group state for a grouped-sharded deployment card.

    One entry per instance group so the UI can render per-instance Start and
    Stop controls without receiving raw per-rank member rows.
    """
    groups: dict[int, dict[str, Any]] = {}
    for member in cluster.get("members") or []:
        if not isinstance(member, dict):
            continue
        try:
            group_id = int(member.get("instance_id") or 0)
        except (TypeError, ValueError):
            group_id = 0
        entry = groups.setdefault(group_id, {
            "instance_id": group_id,
            "statuses": [],
            "desired_state": "running",
            "node_names": [],
            "node_ids": [],
            "primary_ready": False,
            "has_live_containers": False,
        })
        entry["has_live_containers"] |= member.get("has_live_container") is True
        if member.get("node_id"):
            entry["node_ids"].append(str(member["node_id"]))
        entry["node_names"].append(
            str(member.get("node_name") or member.get("node_id") or ""),
        )
        entry["statuses"].append(_deployment_status(member.get("status")))
        if member.get("rank") == 0:
            phase = member.get("phase")
            entry["primary_ready"] = (
                (phase.get("phase") if isinstance(phase, dict) else phase) == "ready"
            )
        if str(member.get("desired_state") or "running") == "stopped":
            entry["desired_state"] = "stopped"
    for entry in groups.values():
        states = entry.pop("statuses")
        primary_ready = entry.pop("primary_ready")
        if cluster.get("desired_state") == "stopped":
            entry["desired_state"] = "stopped"
        if cluster.get("status") == "stopped":
            entry["status"] = "stopped"
        elif cluster.get("status") == "stopping":
            entry["status"] = "stopping"
        elif "error" in states:
            entry["status"] = "error"
        elif "stopping" in states:
            entry["status"] = "stopping"
        elif states and all(state == "stopped" for state in states):
            entry["status"] = "stopped"
        elif states and all(state in {"running", "ready"} for state in states):
            # Docker running only confirms processes exist. Each independent
            # engine must reach its own API-ready phase before its group turns
            # green. Headless TP workers do not expose an API, so require their
            # containers to run, but use rank zero for engine readiness.
            entry["status"] = "running" if primary_ready else "starting"
        else:
            entry["status"] = "starting"
        entry["node_names"].sort()
    return [groups[key] for key in sorted(groups)]


def _deployment_launch_progress(deployment: dict[str, Any]) -> dict[str, str]:
    """Flatten honest per-member launch state for deployment list cards."""
    if deployment.get("status") == "unknown" and deployment.get("status_message") == "Docker is unavailable":
        return {"launch_phase": "unknown", "launch_message": "Docker is unavailable"}
    if deployment.get("status") == "error" or deployment.get("error"):
        return {
            "launch_phase": "error",
            "launch_message": str(
                deployment.get("error") or "Deployment launch failed"
            ),
        }
    if deployment.get("status") == "stopping":
        # Ranks exit one by one while a stop is in flight; reporting the
        # first exited rank's phase would flash "Exited" under the card.
        return {
            "launch_phase": "stopping",
            "launch_message": "Stopping deployment",
        }
    status = str(deployment.get("status") or "").strip()
    status_message = str(deployment.get("status_message") or "").strip()
    if status_message and status in {"launching", "starting", "recovering"}:
        # A transition message (recreating containers whose environment
        # drifted, resuming an interrupted launch) explains the card state
        # better than the per-rank phases it supersedes.
        return {
            "launch_phase": "recovering" if status == "recovering" else "starting",
            "launch_message": status_message,
        }
    members = [
        member for member in (deployment.get("members") or [])
        if isinstance(member, dict)
    ]
    if status == "stopped":
        # Completed Stop is authoritative over stale heartbeat launch phases.
        # Independent recreation temporarily keeps stopped intent while its
        # new ranks are queued; only those actual creates retain progress.
        members = [
            member for member in members
            if member.get("recreate_pending")
            and member.get("status") in {"queued", "creating"}
        ]
        if not members:
            return {
                "launch_phase": "stopped",
                "launch_message": "Deployment stopped",
            }
    if (
        deployment.get("mode") == "grouped_sharded"
        and deployment.get("desired_state") != "stopped"
        and status != "stopped"
    ):
        # An intentionally stopped peer group is not part of this launch.
        # Recreated ranks keep stopped intent until every create settles, so
        # retain their pending progress while excluding ordinary stopped peers.
        members = [
            member for member in members
            if member.get("desired_state") != "stopped"
            or member.get("recreate_pending")
        ]
        groups: dict[int, list[dict[str, Any]]] = {}
        for member in members:
            member = dict(member)
            if member.get("node_status") in {"offline", "unreachable", "disconnected"}:
                member["phase"] = {"phase": "unreachable", "message": "Group node is unreachable"}
            elif member.get("error"):
                member["phase"] = {"phase": "error", "message": str(member["error"])}
            elif member.get("status") in {"dead", "error", "unreachable", "missing", "unknown", "exited", "stopped"}:
                member["phase"] = {"phase": "error", "message": "An expected group rank is not running"}
            groups.setdefault(int(member.get("instance_id") or 0), []).append(member)
        members = []
        def healthy_member(member: dict[str, Any]) -> bool:
            phase = member.get("phase") or {}
            phase_name = phase.get("phase") if isinstance(phase, dict) else phase
            return (
                str(member.get("status") or "").casefold() in {"running", "ready"}
                and not member.get("error")
                and not member.get("recreate_pending")
                and member.get("node_status") not in {"offline", "unreachable", "disconnected"}
                and str(phase_name or "").casefold()
                not in {"error", "dead", "unreachable", "missing", "unknown", "failed"}
            )

        for group in groups.values():
            try:
                expected_ranks = (
                    0 if deployment.get("settings_dirty") else
                    int((deployment.get("launch_settings") or {}).get("tensor_parallel_size") or 0)
                )
            except (TypeError, ValueError):
                expected_ranks = 0
            if expected_ranks and (
                len(group) != expected_ranks
                or {int(member.get("rank") or 0) for member in group} != set(range(expected_ranks))
            ):
                group.append({"phase": {"phase": "missing", "message": "A tensor-parallel rank is missing"}})
            primary = next((member for member in group if int(member.get("rank") or 0) == 0), None)
            healthy = all(healthy_member(member) for member in group)
            # Headless ranks never report HTTP ready. Their coordinator owns
            # progress once every rank is running without a reported failure.
            members.extend([primary] if primary is not None and healthy else group)
    # Report the least-advanced active rank. Rank order is only a tie-breaker:
    # a queued worker must win over a rank-0 image pull, and an image pull must
    # win over another rank that has already started loading model weights.
    phase_order = {
        "queued": 0,
        "recovering": 0,
        "preparing": 1,
        "checking_image": 2,
        "pulling_image": 3,
        "creating": 4,
        "creating_container": 4,
        "created": 5,
        "starting": 5,
        "running": 5,
        "downloading": 6,
        "loading": 7,
        "initializing": 8,
        "ready": 9,
    }
    terminal_order = {
        "error": 0, "dead": 1, "unreachable": 2,
        "missing": 3, "unknown": 4,
    }

    def member_order(member: dict[str, Any]) -> tuple[int, int, int]:
        phase = member.get("phase")
        raw_phase = phase.get("phase") if isinstance(phase, dict) else phase
        phase_name = str(
            raw_phase or member.get("status") or "starting"
        ).casefold()
        rank = int(member.get("rank") or 0)
        if phase_name in terminal_order:
            # Another rank may still be actively pulling/creating/loading.
            # Keep reporting that work until no active phase remains; only
            # then surface terminal inventory state ahead of already-ready ranks.
            return 1, terminal_order[phase_name], rank
        if phase_name == "ready":
            return 2, phase_order[phase_name], rank
        return 0, phase_order.get(phase_name, phase_order["starting"]), rank

    members.sort(key=member_order)
    for member in members:
        raw_phase = member.get("phase")
        phase = raw_phase if isinstance(raw_phase, dict) else {}
        phase_name = str(
            phase.get("phase") or raw_phase or member.get("status") or ""
        ).strip()
        message = str(phase.get("message") or "").strip()
        if not message and member.get("error"):
            message = str(member["error"])
        if phase_name or message:
            public_phase = (
                "error" if phase_name.casefold() in terminal_order else phase_name
            )
            return {
                "launch_phase": public_phase or "starting",
                "launch_message": (
                    message or phase_name.replace("_", " ").title()
                ),
            }
    status = str(deployment.get("status") or "starting").strip()
    return {
        "launch_phase": status,
        "launch_message": "Preparing deployment launch",
    }


def _managed_container_status(container: dict[str, Any]) -> str:
    status = _deployment_status(container.get("status"))
    if status != "running":
        return status
    phase = container.get("phase") or {}
    return "running" if phase.get("phase") == "ready" else "starting"


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _cli_argument_value(arguments: Any, flag: str) -> str | None:
    values = [str(value) for value in arguments or []]
    found = None
    for index, value in enumerate(values):
        if value == flag and index + 1 < len(values):
            candidate = values[index + 1]
            if not candidate.startswith("-"):
                found = _optional_string(candidate)
        prefix = f"{flag}="
        if value.startswith(prefix):
            candidate = _optional_string(value[len(prefix):])
            if candidate is not None:
                found = candidate
    return found


def _weight_quantization(settings: dict[str, Any], model: str) -> str:
    """Resolve model-weight quantization without conflating KV-cache dtype."""
    return (
        canonical_quantization(
            _cli_argument_value(settings.get("extra_args"), "--quantization")
        )
        or canonical_quantization(settings.get("quantization"))
        or quantization_from_text(
            settings.get("gguf_variant"), settings.get("artifact"), model,
        )
        or "UNKNOWN"
    )


def _kv_cache_dtype(settings: dict[str, Any]) -> str | None:
    controls = settings.get("launch_controls")
    if isinstance(controls, dict) and "kv_cache_dtype" in controls:
        value = controls["kv_cache_dtype"]
    else:
        value = _cli_argument_value(
            settings.get("extra_args"), "--kv-cache-dtype",
        )
    return canonical_quantization(value)


def _is_missing_container_error(exc: Exception) -> bool:
    if exc.__class__.__name__ == "NotFound":
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 404


def _is_missing_deployment_error(exc: Exception) -> bool:
    return str(exc).strip().casefold() in {
        "deployment not found",
        "cluster deployment not found",
    }


def _artifact_is_controller_local(artifact: str | None) -> bool:
    """True when the artifact names a file on this host (platform-aware)."""
    if not artifact:
        return False
    try:
        return Path(artifact).expanduser().is_absolute()
    except (OSError, ValueError, RuntimeError):
        # An unresolvable "~user" home makes the reference unusable; callers
        # treat this as "not controller-local" and repo-relative validation
        # rejects it as a malformed artifact.
        return False


def _public_model_id(value: str) -> str:
    """Exclude endpoint URLs and local paths from the upload-facing identity."""
    text = str(value or "").strip()
    if (
        not text
        or urlparse(text).scheme
        or Path(text).is_absolute()
        or text.startswith(("./", "../", "~"))
        or Path(text).expanduser().exists()
        or "\\" in text
        or text.casefold().endswith((".gguf", ".bin", ".safetensors", ".pt", ".pth"))
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", text
        )
    ):
        return "local-model"
    return text


def _local_benchmark_model_id(
    value: str, deployment_id: str | None, *, upload_model_id: str | None = None,
) -> str:
    """Return a local grouping key without exposing private model identifiers."""
    public_model_id = upload_model_id or _public_model_id(value)
    if public_model_id != "local-model":
        return public_model_id
    private_model_id = str(value or "").strip()
    if re.fullmatch(r"Private model [0-9a-f]{8}", private_model_id):
        return private_model_id
    identity = json.dumps(
        [str(deployment_id or "").strip(), private_model_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:16]
    # This deliberately does not resemble an owner/repository ID, so the
    # upload-facing sanitizer will reject it if it ever reaches that boundary.
    return f"Private model {digest[:8]}"


def _parse_sse(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        value = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _rewrite_sse_model(text: str, alias: str) -> str:
    """Rewrite model identities without disturbing SSE framing or event types."""
    output = []
    for framed_line in text.splitlines(keepends=True):
        line = framed_line.rstrip("\r\n")
        ending = framed_line[len(line):]
        parsed = _parse_sse(line)
        if parsed is not None and "model" in parsed:
            parsed["model"] = alias
            line = "data: " + json.dumps(parsed, separators=(",", ":"))
        output.append(line + ending)
    return "".join(output)


def _chunk_has_output(chunk: dict[str, Any]) -> bool:
    for choice in chunk.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") or {}
        if isinstance(delta, dict) and (
            delta.get("content")
            or delta.get("reasoning_content")
            or delta.get("reasoning")
        ):
            return True
        if choice.get("text"):
            return True
    return False
