"""Cluster node persistence, pairing credentials, and remote-agent client.

The browser only talks to the coordinator.  This module keeps remote agent
tokens server-side and exposes sanitized node state for the UI.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import urlparse

import httpx

from sparkdeck.private_json import atomic_private_json_write as _atomic_json_write


LOCAL_NODE_ID = "local"
AGENT_PROTOCOL_VERSION = 2
# Fresh window for a cached node snapshot, and the longer window during which
# a known-negative snapshot may be served while it is refreshed in the
# background.  Without the negative window, every request that fans out to
# the cluster re-dials an offline node and waits out its full connect timeout.
NODE_STATUS_CACHE_TTL_SECONDS = 4.0
NODE_NEGATIVE_CACHE_SERVE_SECONDS = 60.0
COORDINATOR_ID_HEADER = "X-SparkDeck-Coordinator-ID"
AGENT_FABRIC_PORT = 7878
# Advertised by agents whose Manager can launch the TensorFold engine. Older
# agents reject the unknown engine at container creation, so a mixed-version
# cluster must be caught in preflight rather than mid-launch.
TENSORFOLD_CAPABILITY = "tensorfold-launch-v1"
# Same contract as TENSORFOLD_CAPABILITY for the NInfer artifact engine.
NINFER_CAPABILITY = "ninfer-launch-v1"
# Same contract as TENSORFOLD_CAPABILITY for the Strata expert-offload engine.
STRATA_CAPABILITY = "strata-launch-v1"
# Advertised by agents whose Manager stamps the Strata served-model-name
# label. strata-launch-v1 agents launch Strata fine but never publish a
# custom public id, so a launch that sets one must fail in preflight on a
# mixed-version cluster.
STRATA_SERVED_NAME_CAPABILITY = "strata-served-name-v1"
# Advertised by agents that can report their local NVIDIA driver major
# version as "strata-nvidia-driver:<major>". The default Strata image has a
# driver floor, and without the advertisement the controller can only learn
# about a too-old driver from the node-side launcher, i.e. after a
# relocation already removed the serving ranks.
STRATA_DRIVER_CAPABILITY_PREFIX = "strata-nvidia-driver:"
# Advertised by agents that support the orchestrated controller-role
# transfer: staging a state bundle, promoting to controller, and re-binding
# to a promoted controller. A mixed-version cluster must be caught in
# preflight because a mid-transfer failure between old and new agents has
# no automatic unwind.
CONTROLLER_TRANSFER_CAPABILITY = "controller-transfer-v1"


class NodeAgentResponseError(RuntimeError):
    """A non-success response returned by an authenticated cluster agent."""

    def __init__(self, node_name: str, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{node_name} agent error: HTTP {status_code}: {detail}")


def normalize_agent_url(value: str) -> str:
    url = (value or "").strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("agent URL must be an http(s) URL with a hostname")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("agent URL cannot contain credentials, query, or fragment")
    return url


class AgentCredentials:
    """Credentials used when this controller is contacted as a node agent."""

    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "agent.json"
        self.data = self._load_or_create()

    def _load_or_create(self) -> dict:
        if self.path.exists():
            try:
                value = json.loads(self.path.read_text(encoding="utf-8"))
                if value.get("agent_token") and value.get("pairing_code"):
                    if not value.get("cluster_join_code"):
                        value["cluster_join_code"] = f"{secrets.randbelow(1_000_000):06d}"
                        value["cluster_join_code_issued_at"] = time.time()
                        _atomic_json_write(self.path, value)
                    elif not value.get("cluster_join_code_issued_at"):
                        value["cluster_join_code_issued_at"] = time.time()
                        _atomic_json_write(self.path, value)
                    return value
            except Exception:
                pass
        value = {
            "node_id": uuid.uuid4().hex,
            "agent_token": secrets.token_urlsafe(32),
            "pairing_code": f"{secrets.randbelow(1_000_000):06d}",
            "cluster_join_code": f"{secrets.randbelow(1_000_000):06d}",
            "cluster_join_code_issued_at": time.time(),
            "created_at": time.time(),
        }
        _atomic_json_write(self.path, value)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return value

    @property
    def node_id(self) -> str:
        return self.data["node_id"]

    def accepts_token(self, token: str) -> bool:
        return bool(token) and secrets.compare_digest(
            token, self.data.get("agent_token", "")
        )

    def authorize_controller(self, token: str, controller_id: str) -> bool:
        """Authorize and durably claim one coordinator for legacy pairings."""
        if not self.accepts_token(token) or not str(controller_id or "").strip():
            return False
        controller_id = str(controller_id).strip()
        owner = str(self.data.get("paired_controller_id") or "")
        if owner:
            return secrets.compare_digest(owner, controller_id)
        value = {
            **self.data,
            "paired_controller_id": controller_id,
            "controller_claimed_at": time.time(),
        }
        _atomic_json_write(self.path, value)
        self.data = value
        return True

    @property
    def cluster_join_code(self) -> str:
        return str(self.data["cluster_join_code"])

    def current_cluster_join_code(self, ttl_seconds: float = 600.0) -> str:
        issued_at = float(self.data.get("cluster_join_code_issued_at") or 0)
        if time.time() - issued_at > ttl_seconds:
            self._rotate_cluster_join_code()
        return self.cluster_join_code

    def _rotate_cluster_join_code(self) -> None:
        self.data["cluster_join_code"] = f"{secrets.randbelow(1_000_000):06d}"
        self.data["cluster_join_code_issued_at"] = time.time()
        _atomic_json_write(self.path, self.data)

    def consume_cluster_join_code(self, join_code: str) -> None:
        """Consume the controller's one-time cluster join code and rotate it."""
        if not join_code or not secrets.compare_digest(
            str(join_code), self.current_cluster_join_code()
        ):
            raise ValueError("invalid or expired cluster join code")
        self._rotate_cluster_join_code()

    def revoke_remote_access(self) -> None:
        """Durably invalidate every credential shared during cluster pairing.

        Keep the stable node ID, but replace the agent bearer and both pairing
        codes in one atomic write.  Updating ``self.data`` only after the write
        succeeds ensures callers never clear a controller assignment based on
        an in-memory-only revocation that would disappear after a restart.
        """
        value = {
            **self.data,
            "agent_token": secrets.token_urlsafe(32),
            "pairing_code": f"{secrets.randbelow(1_000_000):06d}",
            "cluster_join_code": f"{secrets.randbelow(1_000_000):06d}",
            "cluster_join_code_issued_at": time.time(),
            "credentials_rotated_at": time.time(),
        }
        value.pop("paired_at", None)
        value.pop("paired_controller_id", None)
        value.pop("controller_claimed_at", None)
        _atomic_json_write(self.path, value)
        self.data = value

    def rebind_controller(self, controller_id: str) -> None:
        """Durably claim a new coordinator during a controller transfer.

        Unlike :meth:`pair`, the agent bearer stays unchanged: the promoted
        controller already holds it from the transferred node registry, and
        rotating it would leave the new controller unable to reach this node.
        """
        controller_id = str(controller_id or "").strip()
        if not controller_id:
            raise ValueError("controller id is required")
        value = {
            **self.data,
            "paired_controller_id": controller_id,
            "paired_at": time.time(),
        }
        _atomic_json_write(self.path, value)
        self.data = value

    def validate_pairing_code(self, pairing_code: str) -> None:
        if not pairing_code or not secrets.compare_digest(
            str(pairing_code), str(self.data.get("pairing_code", ""))
        ):
            raise ValueError("invalid pairing code")

    def pair(self, pairing_code: str, controller_id: str) -> dict:
        self.validate_pairing_code(pairing_code)
        controller_id = str(controller_id or "").strip()
        if not controller_id:
            raise ValueError("controller id is required")
        # One-time pairing codes prevent another controller from replaying a
        # code seen in logs. Rotating the bearer makes coordinator ownership
        # exclusive, so a previously paired cluster cannot keep reading or
        # relaying this node's usage after it joins a different cluster.
        value = {
            **self.data,
            "agent_token": secrets.token_urlsafe(32),
            "pairing_code": f"{secrets.randbelow(1_000_000):06d}",
            "paired_controller_id": controller_id,
            "paired_at": time.time(),
        }
        _atomic_json_write(self.path, value)
        self.data = value
        return {
            "node_id": self.node_id,
            "agent_token": value["agent_token"],
            "protocol_version": AGENT_PROTOCOL_VERSION,
        }


class NodeRegistry:
    def __init__(
        self, data_dir: Path, http: httpx.AsyncClient,
        controller_id: str = "",
        connection_resolver: Callable[[Any], Awaitable[Any]] | None = None,
        fabric_http: httpx.AsyncClient | None = None,
        control_http: httpx.AsyncClient | None = None,
    ):
        self.path = Path(data_dir) / "nodes.json"
        self.http = http
        self._default_http = http
        # Separate control-plane probes/RPCs from long-lived inference/transfer
        # streams so high inference concurrency cannot starve node health checks.
        self.control_http = control_http or http
        # Manager provides a dedicated client with trust_env=False.  Falling
        # back to ``http`` keeps lightweight test callers source-compatible.
        self.fabric_http = fabric_http or http
        self.controller_id = str(controller_id or "")
        self.connection_resolver = connection_resolver
        self.nodes = self._load()
        self._status_cache: dict[str, tuple[float, dict]] = {}
        self._status_generations: dict[str, int] = {}
        # node_id -> {"task": asyncio.Task, "details": bool} for the probe
        # currently in flight, so concurrent callers share one dial.
        self._probe_inflight: dict[str, dict] = {}

    def _control_http(self) -> httpx.AsyncClient:
        if self.http is not getattr(self, "_default_http", None):
            return self.http
        return getattr(self, "control_http", None) or self.http

    async def _connection_targets(
        self, agent_url: str, path: str,
    ) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
        if self.connection_resolver is None:
            return [(f"{agent_url}{path}", {}, {})]
        connection = await self.connection_resolver(agent_url)
        return [
            (
                f"{connect_url}{path}",
                {"Host": connection.host_header},
                {"sni_hostname": connection.sni_hostname},
            )
            for connect_url in connection.connect_urls
        ]

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except Exception:
            return []

    def _save(self) -> None:
        _atomic_json_write(self.path, self.nodes)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def get(self, node_id: str) -> dict | None:
        if node_id == LOCAL_NODE_ID:
            return {"id": LOCAL_NODE_ID, "name": "This node", "local": True}
        return next((n for n in self.nodes if n.get("id") == node_id), None)

    def cached_status(self, node_id: str) -> dict | None:
        """Read a recent connectivity observation without probing the node."""
        cached = self._status_cache.get(node_id)
        if cached and time.monotonic() - cached[0] < NODE_STATUS_CACHE_TTL_SECONDS:
            return cached[1]
        return None

    async def pair_remote(
        self,
        agent_url: str,
        pairing_code: str,
        name: str | None = None,
        fabric_ip: str | None = None,
        fabric_interface: str | None = None,
    ) -> dict:
        url = normalize_agent_url(agent_url)
        try:
            targets = await self._connection_targets(
                url, "/api/agent/pair",
            )
            last_error: httpx.HTTPError | None = None
            for target, pinned_headers, extensions in targets:
                try:
                    response = await self._control_http().post(
                        target,
                        headers=pinned_headers,
                        json={
                            "pairing_code": str(pairing_code or ""),
                            "controller_id": self.controller_id,
                        },
                        timeout=10,
                        extensions=extensions,
                        follow_redirects=False,
                    )
                    response.raise_for_status()
                    paired = response.json()
                    break
                except httpx.HTTPStatusError:
                    raise
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    last_error = exc
            else:
                if last_error is None:
                    raise RuntimeError("node agent has no connectable endpoints")
                raise last_error
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise ValueError(f"agent rejected pairing: {detail}") from exc
        except httpx.HTTPError as exc:
            raise ValueError(f"could not contact node agent: {exc}") from exc
        if not paired.get("agent_token") or not paired.get("node_id"):
            raise ValueError("node agent returned an invalid pairing response")
        node_id = paired["node_id"]
        node = {
            "id": node_id,
            "name": (name or paired.get("name") or "Remote node").strip(),
            "agent_url": url,
            "agent_token": paired["agent_token"],
            "fabric_ip": (fabric_ip or "").strip() or None,
            "fabric_interface": (fabric_interface or "").strip() or None,
            "enabled": True,
            "hidden_from_dashboard": False,
            "protocol_version": paired.get("protocol_version"),
            "paired_at": time.time(),
            "usage_reconciled": False,
        }
        self.nodes = [n for n in self.nodes if n.get("id") != node_id]
        self.nodes.append(node)
        self._save()
        self._status_cache.pop(node_id, None)
        return self.public_config(node)

    def update(self, node_id: str, changes: dict) -> dict:
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID:
            raise ValueError("remote node not found")
        if (
            "hidden_from_dashboard" in changes
            and not isinstance(changes["hidden_from_dashboard"], bool)
        ):
            raise ValueError("hidden_from_dashboard must be a boolean")
        for key in (
            "name", "fabric_ip", "fabric_interface", "enabled",
            "hidden_from_dashboard",
        ):
            if key in changes:
                node[key] = changes[key]
        if "agent_url" in changes:
            node["agent_url"] = normalize_agent_url(changes["agent_url"])
        self._save()
        self._status_cache.pop(node_id, None)
        return self.public_config(node)

    def remove(self, node_id: str) -> bool:
        before = len(self.nodes)
        self.nodes = [n for n in self.nodes if n.get("id") != node_id]
        if len(self.nodes) == before:
            return False
        self._save()
        self._status_cache.pop(node_id, None)
        return True

    def mark_usage_reconciled(self, node_id: str) -> None:
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID:
            raise ValueError("remote node not found")
        if node.get("usage_reconciled") is True:
            return
        node["usage_reconciled"] = True
        self._save()

    @staticmethod
    def public_config(node: dict) -> dict:
        return {
            k: v for k, v in node.items()
            if k not in {"agent_token", "forward_token", "forward_token_hash"}
        }

    def set_forward_token(self, node_id: str, token: str) -> None:
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID:
            raise ValueError("remote node not found")
        node.pop("forward_token", None)
        node["forward_token_hash"] = hashlib.sha256(str(token).encode("utf-8")).hexdigest()
        self._save()

    def accepts_forward_token(self, node_id: str, token: str) -> bool:
        node = self.get(node_id)
        candidate = hashlib.sha256(str(token).encode("utf-8")).hexdigest() if token else ""
        return bool(
            node
            and node_id != LOCAL_NODE_ID
            and node.get("enabled", True)
            and token
            and secrets.compare_digest(candidate, str(node.get("forward_token_hash") or ""))
        )

    def direct_transfer_source(self, node_id: str) -> str | None:
        """Return a fabric-reachable source endpoint for a direct archive pull."""
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID or not node.get("enabled", True):
            return None
        try:
            fabric_ip = str(ipaddress.ip_address(str(node.get("fabric_ip") or "")))
            urlparse(str(node["agent_url"]))
        except (KeyError, TypeError, ValueError):
            return None
        host = f"[{fabric_ip}]" if ":" in fabric_ip else fabric_ip
        return f"http://{host}:{AGENT_FABRIC_PORT}"

    async def resolve_direct_transfer_source(self, node_id: str) -> str | None:
        """Resolve a data-plane endpoint without ever selecting Wi-Fi.

        An explicitly paired fabric IP remains authoritative.  When it has not
        been recorded, obtain the agent's cached/live status and select only a
        literal IPv4 address from an UP RDMA interface.  A node that reports a
        fabric but cannot expose a usable endpoint must fail loudly; a node
        without any RDMA fabric remains compatible with management routing.
        """
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID or not node.get("enabled", True):
            return None
        if node.get("fabric_ip"):
            endpoint = self.direct_transfer_source(node_id)
            if endpoint is None:
                raise RuntimeError(
                    f"{node.get('name', node_id)} has no valid HTTP fabric endpoint"
                )
            return endpoint

        status = await self.probe(node, details=True)
        configured_interface = str(node.get("fabric_interface") or "").strip()
        rdma_interfaces = [
            interface for interface in (status.get("interfaces") or [])
            if isinstance(interface, dict) and interface.get("rdma")
        ]
        candidates = [
            interface for interface in rdma_interfaces
            if not configured_interface or interface.get("name") == configured_interface
        ]
        if configured_interface and not candidates:
            raise RuntimeError(
                f"{node.get('name', node_id)} has no reported RDMA interface named {configured_interface}"
            )
        if candidates:
            for interface in candidates:
                if not interface.get("up"):
                    if configured_interface:
                        raise RuntimeError(
                            f"{node.get('name', node_id)} RDMA interface {interface.get('name')} is down"
                        )
                    continue
                for value in interface.get("ipv4") or []:
                    try:
                        address = ipaddress.ip_address(str(value))
                    except ValueError:
                        continue
                    if address.version == 4:
                        return f"http://{address}:{AGENT_FABRIC_PORT}"
                if configured_interface:
                    raise RuntimeError(
                        f"{node.get('name', node_id)} RDMA interface {interface.get('name')} has no usable IPv4 address"
                    )
            raise RuntimeError(
                f"{node.get('name', node_id)} reports RDMA interfaces but none has a usable UP IPv4 endpoint"
            )
        if status.get("fabric_ready") is True:
            raise RuntimeError(
                f"{node.get('name', node_id)} reports a fabric but no usable UP RDMA IPv4 endpoint"
            )
        return None

    async def request(
        self,
        node_id: str,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        timeout: float = 30,
        allow_disabled: bool = False,
    ) -> Any:
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID:
            raise ValueError("remote node not found")
        if not allow_disabled and not node.get("enabled", True):
            raise ValueError(f"node {node.get('name', node_id)} is disabled")
        try:
            targets = await self._connection_targets(
                node["agent_url"], path,
            )
            last_error: httpx.HTTPError | None = None
            for target, pinned_headers, extensions in targets:
                try:
                    response = await self._control_http().request(
                        method,
                        target,
                        headers={
                            **pinned_headers,
                            "Authorization": f"Bearer {node['agent_token']}",
                            COORDINATOR_ID_HEADER: self.controller_id,
                        },
                        json=json_body,
                        timeout=timeout,
                        extensions=extensions,
                        follow_redirects=False,
                    )
                    response.raise_for_status()
                    if not response.content:
                        return None
                    return response.json()
                except httpx.HTTPStatusError:
                    raise
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    last_error = exc
            if last_error is None:
                raise RuntimeError(
                    f"{node.get('name', node_id)} agent has no connectable endpoints"
                )
            raise last_error
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise NodeAgentResponseError(
                str(node.get("name", node_id)), exc.response.status_code, detail,
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"could not contact {node.get('name', node_id)}: {exc}"
            ) from exc

    async def open_stream(
        self,
        node_id: str,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        content: AsyncIterator[bytes] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 600,
        use_fabric: bool = False,
    ) -> httpx.Response:
        """Open an authenticated agent stream; the caller must close it.

        ``use_fabric`` is reserved for high-volume data-plane streams.  Once a
        node has a fabric endpoint configured, do not fall back to its
        management URL: doing so would silently put the archive back on the
        controller's Tailscale/Wi-Fi path.
        """
        node = self.get(node_id)
        if not node or node_id == LOCAL_NODE_ID:
            raise ValueError("remote node not found")
        if not node.get("enabled", True):
            raise ValueError(f"node {node.get('name', node_id)} is disabled")
        request_headers = dict(headers or {})
        request_headers["Authorization"] = f"Bearer {node['agent_token']}"
        request_headers[COORDINATOR_ID_HEADER] = self.controller_id
        fabric_endpoint = (
            await self.resolve_direct_transfer_source(node_id)
            if use_fabric else None
        )
        if use_fabric and fabric_endpoint is not None:
            targets = [(f"{fabric_endpoint}{path}", {}, {})]
        else:
            targets = await self._connection_targets(
                node["agent_url"], path,
            )
        payload: dict[str, Any] = {}
        if content is not None:
            payload["content"] = content
        elif json_body is not None:
            payload["json"] = json_body
        last_error: httpx.HTTPError | None = None
        stream_client = self.fabric_http if use_fabric and fabric_endpoint is not None else self.http
        for target, pinned_headers, extensions in targets:
            candidate_headers = {**request_headers, **pinned_headers}
            request = stream_client.build_request(
                method, target, headers=candidate_headers,
                timeout=timeout, extensions=extensions, **payload,
            )
            try:
                return await stream_client.send(
                    request, stream=True, follow_redirects=False,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_error = exc
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"could not contact {node.get('name', node_id)}: {exc}"
                ) from exc
        if last_error is None:
            raise RuntimeError(
                f"could not contact {node.get('name', node_id)}: no connectable endpoints"
            )
        raise RuntimeError(
            f"could not contact {node.get('name', node_id)}: {last_error}"
        ) from last_error

    def invalidate_status(self, node_id: str) -> None:
        """Discard lifecycle-stale inventory, including in-flight probes."""
        self._status_cache.pop(node_id, None)
        self._status_generations[node_id] = self._status_generations.get(node_id, 0) + 1

    async def probe(
        self, node: dict, *, force: bool = False, details: bool = True,
        allow_stale_negative: bool = False,
    ) -> dict:
        node_id = node["id"]
        cached = self._status_cache.get(node_id)
        if not force and cached:
            age = time.monotonic() - cached[0]
            entry = cached[1]
            # A negative snapshot (unreachable or disabled) is a complete
            # observation: its probe ran and already waited out the failure.
            # It carries no ``docker_ready``, so the old details check refused
            # to reuse it and every request re-dialed a black-holed offline
            # node for its full connect timeout. Reuse the negative snapshot
            # within the normal freshness window instead.
            negative = entry.get("online") is False
            if age < NODE_STATUS_CACHE_TTL_SECONDS and (
                not details or "docker_ready" in entry or negative
            ):
                return entry
            if (
                details and allow_stale_negative and negative
                and age < NODE_NEGATIVE_CACHE_SERVE_SECONDS
            ):
                # Past the freshness window but still last-seen dead: hand
                # back the stale negative snapshot and refresh it without
                # making this caller wait on the dead node. Opt-in, and only
                # observational snapshot consumers (node dashboards, the
                # routing fan-out) accept it: decision consumers — transfer
                # endpoint selection, pre-download validation, liveness
                # broadcasts — would act as if a recovered worker were still
                # dead (management-routed giant transfers, wrongly skipped
                # agents) for the length of the background re-dial, so they
                # fall through and share or start the fresh probe instead.
                self._ensure_probe(node, details=True)
                return entry
        inflight = self._probe_inflight.get(node_id)
        if not force and self._reusable_probe(inflight, details=details):
            # Shield so one cancelled caller cannot tear down the shared dial.
            return await asyncio.shield(inflight["task"])
        task = self._start_probe(node, details=details)
        return await asyncio.shield(task)

    @staticmethod
    def _reusable_probe(inflight: dict | None, *, details: bool) -> bool:
        """True when the in-flight probe already satisfies the request."""
        return bool(
            inflight
            and not inflight["task"].done()
            # A details probe supersedes a liveness-only probe, not the
            # other way around: results must always be rich enough for the
            # caller that awaits them.
            and (inflight["details"] or not details)
        )

    def _start_probe(self, node: dict, *, details: bool) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(
            self._probe_now(node, details=details),
        )
        self._probe_inflight[node["id"]] = {"task": task, "details": details}
        task.add_done_callback(
            lambda finished, key=node["id"]: self._forget_probe(key, finished)
        )
        return task

    def _ensure_probe(self, node: dict, *, details: bool) -> None:
        """Schedule a background refresh, deduplicated per node."""
        if self._reusable_probe(
            self._probe_inflight.get(node["id"]), details=details,
        ):
            return
        self._start_probe(node, details=details)

    def _forget_probe(self, node_id: str, finished: asyncio.Task) -> None:
        current = self._probe_inflight.get(node_id)
        if current is not None and current["task"] is finished:
            self._probe_inflight.pop(node_id, None)
        if not finished.cancelled():
            # Background refreshes have no awaiting caller; retrieve the
            # result so asyncio does not warn about an unretrieved exception.
            finished.exception()

    async def _probe_now(self, node: dict, *, details: bool) -> dict:
        node_id = node["id"]
        generation = self._status_generations.get(node_id, 0)
        cached = self._status_cache.get(node_id)
        started = time.monotonic()
        public = self.public_config(node)
        if not node.get("enabled", True):
            result = {**public, "status": "disabled", "online": False}
        else:
            try:
                status_has_details = False
                try:
                    status = await self.request(
                        node_id, "GET", "/api/agent/health", timeout=3,
                    )
                except NodeAgentResponseError as exc:
                    # Keep older paired agents compatible. Only a genuine
                    # missing endpoint falls back to the expensive status API.
                    if exc.status_code != 404:
                        raise
                    status = await self.request(
                        node_id, "GET", "/api/agent/status", timeout=3,
                    )
                    status_has_details = True
                compatible = status.get("protocol_version") == AGENT_PROTOCOL_VERSION
                issues = []
                if not compatible:
                    issues.append("agent protocol version mismatch")
                if status.get("docker_ready") is False:
                    issues.append(
                        str(status.get("status_message") or "").strip()
                        or "Docker is unavailable"
                    )
                if details and not status_has_details:
                    try:
                        details_status = await self.request(
                            node_id, "GET", "/api/agent/status", timeout=15,
                        )
                        status = {**status, **details_status}
                    except Exception as exc:
                        issues.append(f"agent telemetry unavailable: {exc}")
                        if cached:
                            status = {**cached[1], **status}
                if status.get("docker_ready") is False:
                    issues.append(
                        str(status.get("status_message") or "").strip()
                        or "Docker is unavailable"
                    )
                authoritative_name = str(public.get("name") or "").strip()
                if details and authoritative_name and str(status.get("name") or "").strip() != authoritative_name:
                    try:
                        await self.request(node_id, "PATCH", "/api/agent/node", json_body={"name": authoritative_name}, timeout=10)
                        status["name"] = authoritative_name
                    except Exception:
                        issues.append("node name synchronization pending")
                result = {
                    **public,
                    **status,
                    "status": "online" if not issues else "degraded",
                    "online": True,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    "last_seen": time.time(),
                }
                # The controller's durable registry is authoritative for the
                # user-assigned display name. Agent status may briefly retain
                # the prior local name after an offline rename. Dashboard
                # visibility is also controller-owned presentation state.
                result["name"] = public.get("name") or status.get("name")
                result["hidden_from_dashboard"] = bool(
                    public.get("hidden_from_dashboard", False)
                )
                result["status_message"] = "; ".join(issues) or None
            except Exception as exc:
                previous = cached[1] if cached else {}
                result = {
                    **public,
                    "status": "unreachable",
                    "online": False,
                    "last_seen": previous.get("last_seen"),
                    "status_message": str(exc),
                }
        if generation != self._status_generations.get(node_id, 0):
            # A lifecycle action settled while this snapshot was being read.
            # Do not publish or cache pre-action readiness for that node.
            return await self._probe_now(node, details=details)
        self._status_cache[node_id] = (time.monotonic(), result)
        return result

    async def public_nodes(
        self, local_status: dict, *, allow_stale_negative: bool = False,
    ) -> list[dict]:
        import asyncio

        # Decision consumers (launch validation, node selection) probe fresh
        # by default, so a recovered worker is never rejected as offline from
        # a stale snapshot. Only the read-only state snapshot passes the
        # opt-in to serve a known-dead node from the stale-negative window
        # while the background refresh runs.
        remote = await asyncio.gather(
            *[
                self.probe(n, allow_stale_negative=allow_stale_negative)
                for n in self.nodes
            ],
            return_exceptions=True,
        )
        result = [{
            "id": LOCAL_NODE_ID,
            "name": local_status.get("name") or "This node",
            "local": True,
            "enabled": True,
            "status": "online",
            "online": True,
            "last_seen": time.time(),
            **local_status,
        }]
        for node, status in zip(self.nodes, remote):
            if isinstance(status, Exception):
                result.append({
                    **self.public_config(node),
                    "status": "unreachable",
                    "online": False,
                    "status_message": str(status),
                })
            else:
                result.append(status)
        return result
