import asyncio
import json
import socket
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import docker
import httpx
import requests

from cluster import (
    AGENT_PROTOCOL_VERSION,
    COORDINATOR_ID_HEADER,
    AgentCredentials,
    NodeAgentResponseError,
    NodeRegistry,
    normalize_agent_url,
)
from manager import (
    DEPLOYMENT_CRASH_RETRY_DELAY_SECONDS,
    DEPLOYMENT_CRASH_RETRY_LIMIT,
    DEPLOYMENT_LABEL,
    MODE_LABEL,
    SERVICE_PORT_LABEL,
    Manager,
    PERSISTED_DEPLOYMENT_ARGS_ERROR,
)
from sparkdeck.onboarding import resolve_agent_connection


class AgentCredentialsTests(unittest.TestCase):
    def test_pairing_code_and_previous_controller_token_are_rotated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            credentials = AgentCredentials(Path(directory))
            code = credentials.data["pairing_code"]
            previous_token = credentials.data["agent_token"]

            paired = credentials.pair(code, "controller-a")

            self.assertTrue(credentials.accepts_token(paired["agent_token"]))
            self.assertFalse(credentials.accepts_token(previous_token))
            self.assertNotEqual(credentials.data["pairing_code"], code)
            with self.assertRaisesRegex(ValueError, "invalid pairing code"):
                credentials.pair(code, "controller-a")
            self.assertEqual(
                oct((Path(directory) / "agent.json").stat().st_mode & 0o777),
                "0o600",
            )

    def test_pairing_does_not_activate_credentials_before_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            credentials = AgentCredentials(Path(directory))
            original = dict(credentials.data)

            with mock.patch(
                "cluster._atomic_json_write", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    credentials.pair(original["pairing_code"], "controller-a")

            self.assertEqual(credentials.data, original)
            self.assertTrue(credentials.accepts_token(original["agent_token"]))

    def test_legacy_token_is_claimed_by_only_one_controller(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            credentials = AgentCredentials(Path(directory))
            token = credentials.data["agent_token"]

            self.assertTrue(credentials.authorize_controller(token, "controller-a"))
            self.assertTrue(credentials.authorize_controller(token, "controller-a"))
            self.assertFalse(credentials.authorize_controller(token, "controller-b"))
            reloaded = AgentCredentials(Path(directory))
            self.assertFalse(reloaded.authorize_controller(token, "controller-b"))

    def test_agent_url_rejects_embedded_credentials(self) -> None:
        self.assertEqual(normalize_agent_url("http://spark-2:7878/"), "http://spark-2:7878")
        with self.assertRaises(ValueError):
            normalize_agent_url("http://user:secret@spark-2:7878")


class SparkRunReferenceTests(unittest.TestCase):
    UUID = "13321ed7-516e-412a-ba13-bf00c4d805c3"

    def test_normalizes_common_portal_inputs(self) -> None:
        expected = f"@spark-arena/{self.UUID}"
        for value in (
            self.UUID,
            f"https://spark-arena.com/api/recipes/{self.UUID}/raw",
            f"https://spark-arena.com/recipes/{self.UUID}",
            f"sparkrun run @spark-arena/{self.UUID} --solo",
        ):
            with self.subTest(value=value):
                self.assertEqual(Manager._normalize_spark_reference(value), expected)

    def test_preserves_local_recipe_reference(self) -> None:
        self.assertEqual(
            Manager._normalize_spark_reference("recipes/custom.yaml"),
            "recipes/custom.yaml",
        )

    def test_cli_error_does_not_expose_traceback(self) -> None:
        stderr = b"Traceback (most recent call last):\nValueError: recipe not found\n"
        self.assertEqual(
            Manager._sparkrun_error(stderr, "missing"),
            "recipe not found",
        )


class NodeRegistryTests(unittest.IsolatedAsyncioTestCase):
    def test_direct_transfer_source_uses_only_literal_fabric_http_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878/sparkdeck",
                "agent_token": "agent-secret", "fabric_ip": "169.254.10.2",
            }]
            self.assertEqual(
                registry.direct_transfer_source("remote-1"),
                "http://169.254.10.2:7878",
            )
            registry.nodes[0]["fabric_ip"] = "not-an-ip"
            self.assertIsNone(registry.direct_transfer_source("remote-1"))

    async def test_authenticated_stream_uses_configured_fabric_endpoint(self) -> None:
        management_requests = []
        fabric_requests = []

        def management_handler(request: httpx.Request) -> httpx.Response:
            management_requests.append(request)
            return httpx.Response(500, request=request)

        def fabric_handler(request: httpx.Request) -> httpx.Response:
            fabric_requests.append(request)
            return httpx.Response(200, content=b"archive", request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(management_handler))
            fabric_client = httpx.AsyncClient(
                transport=httpx.MockTransport(fabric_handler), trust_env=False,
            )
            registry = NodeRegistry(
                Path(directory), client, "controller", fabric_http=fabric_client,
            )
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "https://worker.tail.example:9443/sparkdeck",
                "agent_token": "agent-secret", "fabric_ip": "169.254.10.2",
            }]
            registry._connection_targets = mock.AsyncMock()
            try:
                response = await registry.open_stream(
                    "remote-1", "GET", "/api/agent/virtual-nas/models/org%2Fmodel/export",
                    use_fabric=True,
                )
                self.assertEqual(b"archive", b"".join([chunk async for chunk in response.aiter_bytes()]))
                await response.aclose()
            finally:
                await fabric_client.aclose()
                await client.aclose()

        self.assertEqual(
            str(fabric_requests[0].url),
            "http://169.254.10.2:7878/api/agent/virtual-nas/models/org%2Fmodel/export",
        )
        self.assertEqual(fabric_requests[0].headers["authorization"], "Bearer agent-secret")
        self.assertFalse(getattr(fabric_client, "_trust_env"))
        self.assertEqual(management_requests, [])
        registry._connection_targets.assert_not_awaited()

    async def test_fabric_stream_infers_configured_rdma_interface_from_agent_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878/sparkdeck",
                "agent_token": "agent-secret", "fabric_interface": "cx7b",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": True,
                "interfaces": [
                    {"name": "wifi", "up": True, "rdma": False, "ipv4": ["10.0.0.5"]},
                    {"name": "cx7a", "up": True, "rdma": True, "ipv4": ["169.254.10.2"]},
                    {"name": "cx7b", "up": True, "rdma": True, "ipv4": ["169.254.10.3"]},
                ],
            })
            try:
                endpoint = await registry.resolve_direct_transfer_source("remote-1")
            finally:
                await registry.http.aclose()

        self.assertEqual(endpoint, "http://169.254.10.3:7878")

    async def test_fabric_stream_rejects_configured_rdma_interface_that_is_down(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878",
                "agent_token": "agent-secret", "fabric_interface": "cx7",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": False,
                "interfaces": [{"name": "cx7", "up": False, "rdma": True, "ipv4": []}],
            })
            try:
                with self.assertRaisesRegex(RuntimeError, "RDMA interface cx7 is down"):
                    await registry.resolve_direct_transfer_source("remote-1")
            finally:
                await registry.http.aclose()

    async def test_fabric_stream_uses_healthy_rdma_when_another_port_is_down(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "https://worker.tail.example",
                "agent_token": "agent-secret",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": True,
                "interfaces": [
                    {"name": "cx7a", "up": False, "rdma": True, "ipv4": ["169.254.10.2"]},
                    {"name": "cx7b", "up": True, "rdma": True, "ipv4": ["169.254.10.3"]},
                ],
            })
            try:
                endpoint = await registry.resolve_direct_transfer_source("remote-1")
            finally:
                await registry.http.aclose()

        self.assertEqual(endpoint, "http://169.254.10.3:7878")

    async def test_fabric_stream_rejects_reported_rdma_interface_without_ipv4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878",
                "agent_token": "agent-secret",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": False,
                "interfaces": [{"name": "cx7", "up": True, "rdma": True, "ipv4": []}],
            })
            try:
                with self.assertRaisesRegex(RuntimeError, "RDMA interfaces but none has a usable UP IPv4 endpoint"):
                    await registry.resolve_direct_transfer_source("remote-1")
            finally:
                await registry.http.aclose()

    async def test_fabric_stream_rejects_ready_fabric_without_rdma_ipv4_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = NodeRegistry(Path(directory), httpx.AsyncClient(), "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878",
                "agent_token": "agent-secret",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": True,
                "interfaces": [{
                    "name": "wifi", "up": True, "rdma": False, "ipv4": ["10.0.0.5"],
                }],
            })
            try:
                with self.assertRaisesRegex(RuntimeError, "no usable UP RDMA IPv4 endpoint"):
                    await registry.resolve_direct_transfer_source("remote-1")
            finally:
                await registry.http.aclose()

    async def test_fabric_stream_does_not_fallback_when_configured_endpoint_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient()
            registry = NodeRegistry(Path(directory), client, "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878",
                "agent_token": "agent-secret", "fabric_ip": "not-an-ip",
            }]
            registry._connection_targets = mock.AsyncMock()
            try:
                with self.assertRaisesRegex(RuntimeError, "no valid HTTP fabric endpoint"):
                    await registry.open_stream(
                        "remote-1", "GET", "/api/agent/virtual-nas/models/org%2Fmodel/export",
                        use_fabric=True,
                    )
            finally:
                await client.aclose()

        registry._connection_targets.assert_not_awaited()

    async def test_fabric_stream_uses_management_endpoint_only_without_fabric_configuration(self) -> None:
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"archive", request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(Path(directory), client, "controller")
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://100.100.20.30:7878/sparkdeck",
                "agent_token": "agent-secret",
            }]
            registry.probe = mock.AsyncMock(return_value={
                "fabric_ready": False,
                "interfaces": [{
                    "name": "wifi", "up": True, "rdma": False, "ipv4": ["10.0.0.5"],
                }],
            })
            try:
                response = await registry.open_stream(
                    "remote-1", "GET", "/api/agent/virtual-nas/models/org%2Fmodel/export",
                    use_fabric=True,
                )
                await response.aclose()
            finally:
                await client.aclose()

        self.assertEqual(
            str(requests[0].url),
            "http://100.100.20.30:7878/sparkdeck/api/agent/virtual-nas/models/org%2Fmodel/export",
        )

    async def test_authenticated_request_preserves_agent_response_status(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                409,
                json={"detail": "fan mode changed; refresh and try again"},
                request=request,
            )

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(Path(directory), client, "controller")
            registry.nodes = [{
                "id": "remote-1",
                "name": "Spark 2",
                "agent_url": "https://worker.tail.example:7878",
                "agent_token": "agent-secret",
                "enabled": True,
            }]
            registry._connection_targets = mock.AsyncMock(return_value=[(
                httpx.URL("https://100.100.20.30:7878/api/agent/fan-control/settings"),
                {"Host": "worker.tail.example:7878"},
                {"sni_hostname": "worker.tail.example"},
            )])
            try:
                with self.assertRaises(NodeAgentResponseError) as raised:
                    await registry.request(
                        "remote-1", "PATCH", "/api/agent/fan-control/settings",
                        json_body={"mode": "curve"},
                    )
            finally:
                await client.aclose()

        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("fan mode changed", raised.exception.detail)
        self.assertIn("Spark 2 agent error: HTTP 409", str(raised.exception))

    async def test_authenticated_consent_can_reach_a_disabled_joined_worker(self) -> None:
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200, json={"applied": True, "enabled": False}, request=request,
            )

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(Path(directory), client, "controller")
            registry.nodes = [{
                "id": "remote-1",
                "name": "Spark Disabled",
                "agent_url": "https://worker.tail.example:7878",
                "agent_token": "agent-secret",
                "enabled": False,
            }]
            registry._connection_targets = mock.AsyncMock(return_value=[(
                httpx.URL("https://100.100.20.30:7878/api/agent/community-consent"),
                {"Host": "worker.tail.example:7878"},
                {"sni_hostname": "worker.tail.example"},
            )])
            try:
                with self.assertRaisesRegex(ValueError, "is disabled"):
                    await registry.request(
                        "remote-1", "PUT", "/api/agent/community-consent",
                        json_body={"enabled": False},
                    )

                result = await registry.request(
                    "remote-1", "PUT", "/api/agent/community-consent",
                    json_body={"enabled": False}, allow_disabled=True,
                )
            finally:
                await client.aclose()

        self.assertEqual(result, {"applied": True, "enabled": False})
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0].headers["authorization"], "Bearer agent-secret",
        )
        self.assertEqual(
            json.loads(requests[0].content), {"enabled": False},
        )

    async def test_authenticated_request_pins_validated_agent_address(self) -> None:
        requests = []
        resolutions = []

        def resolve(host, port, **kwargs):
            resolutions.append((host, port))
            address = "100.100.20.30" if len(resolutions) == 1 else "203.0.113.10"
            return [(
                socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                (address, port),
            )]

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"ok": True}, request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(
                Path(directory), client, "controller",
                connection_resolver=resolve_agent_connection,
            )
            registry.nodes = [{
                "id": "remote-1",
                "name": "Spark 2",
                "agent_url": "https://worker.tail.example:7878/sparkdeck",
                "agent_token": "agent-secret",
                "enabled": True,
            }]
            try:
                with mock.patch(
                    "sparkdeck.onboarding.socket.getaddrinfo", side_effect=resolve,
                ):
                    result = await registry.request(
                        "remote-1", "POST", "/api/agent/containers",
                        json_body={"hf_token": "hf-secret"},
                    )
            finally:
                await client.aclose()

        self.assertEqual(result, {"ok": True})
        self.assertEqual(resolutions, [("worker.tail.example", 7878)])
        self.assertEqual(
            str(requests[0].url),
            "https://100.100.20.30:7878/sparkdeck/api/agent/containers",
        )
        self.assertEqual(requests[0].headers["host"], "worker.tail.example:7878")
        self.assertEqual(requests[0].extensions["sni_hostname"], "worker.tail.example")
        self.assertEqual(requests[0].headers["authorization"], "Bearer agent-secret")
        self.assertEqual(json.loads(requests[0].content)["hf_token"], "hf-secret")

    async def test_authenticated_request_tries_each_pinned_safe_address(self) -> None:
        requests = []
        resolution_count = 0

        def resolve(host, port, **kwargs):
            nonlocal resolution_count
            resolution_count += 1
            return [
                (
                    socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                    ("fd7a:115c:a1e0::10", port, 0, 0),
                ),
                (
                    socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                    ("100.100.20.30", port),
                ),
            ]

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if len(requests) == 1:
                raise httpx.ConnectError("IPv6 unavailable", request=request)
            return httpx.Response(200, json={"ok": True}, request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(
                Path(directory), client, "controller",
                connection_resolver=resolve_agent_connection,
            )
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "https://worker.tail.example:7878",
                "agent_token": "agent-secret",
            }]
            try:
                with mock.patch(
                    "sparkdeck.onboarding.socket.getaddrinfo", side_effect=resolve,
                ):
                    result = await registry.request(
                        "remote-1", "POST", "/api/agent/containers",
                        json_body={"hf_token": "hf-secret"},
                    )
            finally:
                await client.aclose()

        self.assertEqual(result, {"ok": True})
        self.assertEqual(resolution_count, 1)
        self.assertEqual([str(request.url) for request in requests], [
            "https://[fd7a:115c:a1e0::10]:7878/api/agent/containers",
            "https://100.100.20.30:7878/api/agent/containers",
        ])
        self.assertTrue(all(
            request.headers["authorization"] == "Bearer agent-secret"
            and request.headers["host"] == "worker.tail.example:7878"
            and request.extensions["sni_hostname"] == "worker.tail.example"
            for request in requests
        ))

    async def test_pairing_tries_each_pinned_safe_address(self) -> None:
        requests = []
        resolution_count = 0

        def resolve(host, port, **kwargs):
            nonlocal resolution_count
            resolution_count += 1
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("100.64.0.10", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("100.64.0.11", port)),
            ]

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if len(requests) == 1:
                raise httpx.ConnectTimeout("first address timed out", request=request)
            return httpx.Response(200, json={
                "node_id": "remote-1", "agent_token": "agent-secret",
                "protocol_version": AGENT_PROTOCOL_VERSION,
            }, request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(
                Path(directory), client, "controller",
                connection_resolver=resolve_agent_connection,
            )
            try:
                with mock.patch(
                    "sparkdeck.onboarding.socket.getaddrinfo", side_effect=resolve,
                ):
                    paired = await registry.pair_remote(
                        "http://worker.tail.example:7878/sparkdeck/", "123456",
                    )
            finally:
                await client.aclose()

        self.assertEqual(paired["id"], "remote-1")
        self.assertEqual(
            paired["agent_url"], "http://worker.tail.example:7878/sparkdeck"
        )
        self.assertEqual(resolution_count, 1)
        self.assertEqual([str(request.url) for request in requests], [
            "http://100.64.0.10:7878/sparkdeck/api/agent/pair",
            "http://100.64.0.11:7878/sparkdeck/api/agent/pair",
        ])
        self.assertTrue(all(
            json.loads(request.content)["pairing_code"] == "123456"
            and request.headers["host"] == "worker.tail.example:7878"
            for request in requests
        ))

    async def test_open_stream_tries_each_pinned_safe_address(self) -> None:
        requests = []
        resolution_count = 0

        def resolve(host, port, **kwargs):
            nonlocal resolution_count
            resolution_count += 1
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("100.64.0.20", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("100.64.0.21", port)),
            ]

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if len(requests) == 1:
                raise httpx.ConnectError("first address refused", request=request)
            return httpx.Response(200, content=b"stream", request=request)

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            registry = NodeRegistry(
                Path(directory), client, "controller",
                connection_resolver=resolve_agent_connection,
            )
            registry.nodes = [{
                "id": "remote-1", "name": "Spark 2", "enabled": True,
                "agent_url": "http://worker.tail.example:7878/sparkdeck",
                "agent_token": "agent-secret",
            }]
            try:
                with mock.patch(
                    "sparkdeck.onboarding.socket.getaddrinfo", side_effect=resolve,
                ):
                    response = await registry.open_stream(
                        "remote-1", "GET", "/api/agent/files",
                    )
                    body = await response.aread()
                    await response.aclose()
            finally:
                await client.aclose()

        self.assertEqual(body, b"stream")
        self.assertEqual(resolution_count, 1)
        self.assertEqual([str(request.url) for request in requests], [
            "http://100.64.0.20:7878/sparkdeck/api/agent/files",
            "http://100.64.0.21:7878/sparkdeck/api/agent/files",
        ])
        self.assertTrue(all(
            request.headers["authorization"] == "Bearer agent-secret"
            and request.headers["host"] == "worker.tail.example:7878"
            for request in requests
        ))

    async def test_agent_connection_rejects_public_dns_with_base_path(self) -> None:
        def resolve(host, port, **kwargs):
            return [(
                socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                ("203.0.113.10", port),
            )]

        with mock.patch(
            "sparkdeck.onboarding.socket.getaddrinfo", side_effect=resolve,
        ):
            with self.assertRaisesRegex(ValueError, "Tailscale or loopback"):
                await resolve_agent_connection(
                    "https://worker.example:7878/sparkdeck"
                )

    async def test_pairing_persists_secret_but_returns_public_config(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/agent/pair")
            self.assertEqual(json.loads(request.content), {
                "pairing_code": "123456",
                "controller_id": "controller",
            })
            return httpx.Response(200, json={
                "node_id": "remote-1",
                "agent_token": "durable-secret",
                "name": "Spark 2",
                "protocol_version": AGENT_PROTOCOL_VERSION,
            })

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                registry = NodeRegistry(Path(directory), client, "controller")
                public = await registry.pair_remote(
                    "http://spark-2:7878", "123456", fabric_ip="169.254.10.2",
                )
            finally:
                await client.aclose()
            self.assertNotIn("agent_token", public)
            saved = json.loads((Path(directory) / "nodes.json").read_text())
            self.assertEqual(saved[0]["agent_token"], "durable-secret")
            self.assertEqual(saved[0]["fabric_ip"], "169.254.10.2")
            self.assertFalse(saved[0]["usage_reconciled"])

    async def test_probe_distinguishes_online_and_degraded_nodes(self) -> None:
        docker_ready = True

        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["authorization"], "Bearer secret")
            self.assertEqual(request.headers[COORDINATOR_ID_HEADER], "controller")
            return httpx.Response(200, json={
                "node_id": "remote-1",
                "protocol_version": AGENT_PROTOCOL_VERSION,
                "docker_ready": docker_ready,
                "status_message": None if docker_ready else (
                    "SparkDeck's service user cannot access Docker. Add this "
                    "user to the docker group, then restart the user session."
                ),
                "fabric_ready": True,
                "interfaces": [],
                "stats": {},
                "containers": [],
            })

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                registry = NodeRegistry(Path(directory), client, "controller")
                node = {
                    "id": "remote-1", "name": "Spark 2",
                    "agent_url": "http://spark-2:7878", "agent_token": "secret",
                    "enabled": True,
                }
                registry.nodes = [node]
                online = await registry.probe(node, force=True, details=True)
                self.assertEqual(online["status"], "online")

                docker_ready = False
                degraded = await registry.probe(node, force=True, details=True)
                self.assertEqual(degraded["status"], "degraded")
                self.assertTrue(degraded["online"])
                self.assertIn(
                    "service user cannot access Docker",
                    degraded["status_message"],
                )
            finally:
                await client.aclose()

    async def test_health_probe_keeps_node_online_when_telemetry_times_out(self) -> None:
        requests = []

        async def request(node_id, method, path, **_kwargs):
            requests.append(path)
            if path == "/api/agent/health":
                return {"protocol_version": AGENT_PROTOCOL_VERSION, "online": True}
            raise RuntimeError("could not contact Spark 2: timed out")

        with tempfile.TemporaryDirectory() as directory:
            client = httpx.AsyncClient()
            try:
                registry = NodeRegistry(Path(directory), client, "controller")
                node = {
                    "id": "remote-1", "name": "Spark 2",
                    "agent_url": "http://spark-2:7878", "agent_token": "secret",
                    "enabled": True,
                }
                registry.nodes = [node]
                registry.request = request

                result = await registry.probe(node, force=True, details=False)

                self.assertTrue(result["online"])
                self.assertEqual(result["status"], "online")
                self.assertEqual(requests, ["/api/agent/health"])
            finally:
                await client.aclose()

    async def test_update_liveness_snapshot_requests_health_without_details(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"cluster_node_name": "Controller"}
        instance.agent_health = mock.Mock(return_value={
            "node_id": "controller-id",
            "name": "Controller",
            "protocol_version": AGENT_PROTOCOL_VERSION,
            "capabilities": ["cluster_update_main_v1"],
            "app_revision": "a" * 40,
            "online": True,
        })
        remote = {
            "id": "remote-1", "name": "Spark 2", "local": False,
            "enabled": True, "online": True,
            "capabilities": ["cluster_update_main_v1"],
            "app_revision": "b" * 40,
        }
        instance.node_registry = mock.Mock()
        instance.node_registry.nodes = [{
            "id": "remote-1", "name": "Spark 2", "enabled": True,
        }]
        instance.node_registry.probe = mock.AsyncMock(return_value=remote)

        nodes = await instance.cluster_node_liveness()

        self.assertEqual(nodes[0]["id"], "local")
        self.assertEqual(nodes[0]["app_revision"], "a" * 40)
        self.assertEqual(nodes[1], remote)
        instance.node_registry.probe.assert_awaited_once_with(
            instance.node_registry.nodes[0], details=False,
        )


class LlamaRpcClusterTests(unittest.IsolatedAsyncioTestCase):
    def test_gguf_variant_size_includes_every_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = (
                root / "hub" / "models--example--Huge-GGUF" /
                "snapshots" / "snapshot-1" / "Q8_0"
            )
            snapshot.mkdir(parents=True)
            for shard, size in ((1, 11), (2, 13), (3, 17)):
                path = snapshot / f"Huge-Q8_0-{shard:05d}-of-00003.gguf"
                path.write_bytes(b"x" * size)

            instance = Manager.__new__(Manager)
            instance.settings = {"hf_cache": str(root)}
            models = instance._scan_gguf_models()

            variant = models[0]["variants"][0]
            self.assertEqual(variant["size_bytes"], 41)
            self.assertEqual(len(variant["files"]), 3)
            self.assertIn("-00001-of-00003.gguf", variant["path"])

    def test_gguf_scan_omits_variant_without_first_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = (
                root / "hub" / "models--example--Incomplete-GGUF" /
                "snapshots" / "snapshot-1" / "Q8_0"
            )
            snapshot.mkdir(parents=True)
            for shard in (2, 3):
                path = snapshot / f"Incomplete-Q8_0-{shard:05d}-of-00003.gguf"
                path.write_bytes(b"incomplete")

            instance = Manager.__new__(Manager)
            instance.settings = {"hf_cache": str(root)}

            self.assertEqual(instance._scan_gguf_models(), [])

    def test_gguf_scan_separates_dspark_drafts_from_target_variants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = (
                root / "hub" / "models--unsloth--DeepSeek-V4-GGUF" /
                "snapshots" / "snapshot-1"
            )
            target = snapshot / "UD-Q8_K_XL" / "DeepSeek-V4-UD-Q8_K_XL.gguf"
            q8_draft = snapshot / "dspark-DeepSeek-V4-Q8_0.gguf"
            bf16_draft = snapshot / "dspark" / "dspark-DeepSeek-V4-BF16.gguf"
            for path, size in ((target, 17), (q8_draft, 11), (bf16_draft, 13)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x" * size)

            instance = Manager.__new__(Manager)
            instance.settings = {"hf_cache": str(root)}
            model = instance._scan_gguf_models()[0]

            self.assertEqual([v["quant"] for v in model["variants"]], ["UD-Q8_K_XL"])
            self.assertEqual(
                [draft["quant"] for draft in model["dspark_drafts"]],
                ["Q8_0", "BF16"],
            )

    def test_dspark_arguments_use_separate_draft_and_shared_token_count(self) -> None:
        argv, draft = Manager._llama_speculative_args(
            ["llama-server", "-m", "target.gguf"],
            {
                "mtp_enabled": False,
                "dspark_enabled": True,
                "mtp_predict_tokens": 3,
            },
            {
                "id": "unsloth/DeepSeek-V4-GGUF",
                "dspark_drafts": [
                    {"quant": "BF16", "path": "/draft-bf16.gguf"},
                    {"quant": "Q8_0", "path": "/draft-q8.gguf"},
                ],
            },
        )

        self.assertEqual(argv[argv.index("--spec-type") + 1], "draft-dspark")
        self.assertEqual(argv[argv.index("--spec-draft-model") + 1], "/draft-q8.gguf")
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "3")
        self.assertEqual(argv[argv.index("--spec-draft-ngl") + 1], "99")
        self.assertEqual(draft["quant"], "Q8_0")

    def test_dspark_requires_a_downloaded_draft(self) -> None:
        with self.assertRaisesRegex(LookupError, "no DSPARK draft GGUF"):
            Manager._llama_speculative_args(
                ["llama-server"],
                {
                    "mtp_enabled": False,
                    "dspark_enabled": True,
                    "mtp_predict_tokens": 3,
                },
                {"id": "unsloth/DeepSeek-V4-GGUF", "dspark_drafts": []},
            )

    def test_mtp_and_dspark_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be enabled"):
            Manager._llama_speculative_args(
                ["llama-server"],
                {
                    "mtp_enabled": True,
                    "dspark_enabled": True,
                    "mtp_predict_tokens": 3,
                },
                {},
            )

    def test_rpc_progress_uses_fabric_transfer_counter(self) -> None:
        instance = Manager.__new__(Manager)
        instance._llama_pid = 123
        instance._interface_tx_counter = lambda interfaces: 1050
        instance._rpc_tx_counter = lambda endpoints: self.fail(
            "route lookup should not run during progress polling"
        )
        info = {
            "size_bytes": 200,
            "tensor_parallel_size": 2,
            "rpc_endpoints": ["169.254.1.2:50052"],
            "rpc_tx_start": 1000,
            "rpc_interfaces": ["cx7-test"],
        }

        percent, detail = instance._llama_transfer_progress(info)

        self.assertEqual(percent, 48)
        self.assertIn("RPC transfer over cx7-test", detail)
        self.assertIn("50.0 B / ~100.0 B", detail)

    def test_cached_local_load_stays_indeterminate_without_physical_io(self) -> None:
        instance = Manager.__new__(Manager)
        instance._llama_pid = 123
        instance._proc_read_bytes = lambda pid: 1000
        info = {
            "size_bytes": 200,
            "rpc_endpoints": [],
            "read_bytes_start": 1000,
        }

        percent, detail = instance._llama_transfer_progress(info)

        self.assertIsNone(percent)
        self.assertIn("filesystem cache", detail)

    def test_llama_logs_are_read_incrementally(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._llama_log_dir = Path(directory)
            instance._llama_current_log = instance._llama_log_dir / "llama-server-1.log"
            instance._llama_current_log.write_text("first\nsecond\n")
            instance._llama_launching = None
            instance._llama_model = "example/model"
            instance._llama_pid = None
            instance._llama_adopt_tried = True

            first = instance.get_llama_server_logs(since=0, limit_bytes=4096)
            second = instance.get_llama_server_logs(
                since=first["next_offset"], limit_bytes=4096
            )

            self.assertEqual(first["text"], "first\nsecond\n")
            self.assertTrue(first["complete"])
            self.assertEqual(second["text"], "")
            self.assertEqual(second["log_id"], "llama-server-1.log")

    def test_llama_log_chunks_preserve_split_utf8_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._llama_log_dir = Path(directory)
            instance._llama_current_log = instance._llama_log_dir / "llama-server-utf8.log"
            expected = "a" * 4095 + "€" + "z"
            instance._llama_current_log.write_bytes(expected.encode())
            instance._llama_launching = None
            instance._llama_model = "example/model"
            instance._llama_pid = None
            instance._llama_adopt_tried = True

            first = instance.get_llama_server_logs(since=0, limit_bytes=4096)
            second = instance.get_llama_server_logs(
                since=first["next_offset"], limit_bytes=4096
            )

            self.assertNotIn("�", first["text"] + second["text"])
            self.assertEqual(first["text"] + second["text"], expected)

    def test_llama_logs_resolve_selected_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._llama_log_dir = Path(directory)
            first_path = instance._llama_log_dir / "llama-server-a.log"
            second_path = instance._llama_log_dir / "llama-server-b.log"
            first_path.write_text("model A log")
            second_path.write_text("model B log")
            instance._llama_model_logs = {
                "example/a": str(first_path),
                "example/b": str(second_path),
            }
            instance._llama_current_log = second_path
            instance._llama_current_log_model = "example/b"
            instance._llama_launching = None
            instance._llama_model = "example/b"
            instance._llama_pid = None
            instance._llama_adopt_tried = True

            result = instance.get_llama_server_logs(model_path="example/a")

            self.assertEqual(result["text"], "model A log")
            self.assertEqual(result["model"], "example/a")

    def test_llama_log_names_are_collision_resistant(self) -> None:
        log_dir = Path("/tmp/logs")

        first = Manager._new_llama_log_path(log_dir)
        second = Manager._new_llama_log_path(log_dir)

        self.assertNotEqual(first, second)
        self.assertRegex(first.name, r"^llama-server-\d+-[0-9a-f]{8}\.log$")

    def test_tp2_arguments_use_rpc_tensor_split(self) -> None:
        argv = Manager._llama_tensor_parallel_args(
            ["llama-server", "-m", "model.gguf"],
            ["10.100.144.2:50052"],
            2,
        )

        self.assertEqual(argv[argv.index("--rpc") + 1], "10.100.144.2:50052")
        self.assertEqual(argv[argv.index("--split-mode") + 1], "tensor")
        self.assertEqual(argv[argv.index("--tensor-split") + 1], "1,1")
        self.assertEqual(argv[argv.index("--fit") + 1], "off")

    def test_layer_split_arguments_use_rpc_workers(self) -> None:
        argv = Manager._llama_tensor_parallel_args(
            ["llama-server", "-m", "model.gguf"],
            ["10.100.144.2:50052"],
            2,
            "layer",
        )

        self.assertEqual(argv[argv.index("--rpc") + 1], "10.100.144.2:50052")
        self.assertEqual(argv[argv.index("--split-mode") + 1], "layer")
        self.assertEqual(argv[argv.index("--tensor-split") + 1], "1,1")

    def test_rejects_unknown_llama_split_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported llama.cpp split mode"):
            Manager._llama_tensor_parallel_args(
                ["llama-server", "-m", "model.gguf"],
                ["10.100.144.2:50052"],
                2,
                "unsupported",
            )

    async def test_starts_remote_rpc_worker_on_connectx_fabric(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"llama_rpc_port": 50052}
        instance._llama_rpc_nodes = []
        instance._llama_rpc_endpoints = []
        requests = []

        async def cluster_nodes(local_stats=None):
            return [
                {
                    "id": "local", "local": True, "name": "Spark 1",
                    "online": True, "fabric_ip": "10.100.144.1",
                    "fabric_interface": "enp1s0f0np0", "interfaces": [],
                },
                {
                    "id": "remote-1", "local": False, "name": "Spark 2",
                    "online": True, "fabric_ip": None,
                    "fabric_interface": None,
                    "interfaces": [{
                        "name": "enp1s0f0np0", "up": True, "rdma": True,
                        "ipv4": ["10.100.144.2"],
                    }],
                },
            ]

        class Registry:
            async def request(self, node_id, method, path, **kwargs):
                requests.append((node_id, method, path, kwargs))
                return {"running": True}

        instance.cluster_nodes = cluster_nodes
        instance.node_registry = Registry()

        endpoints = await instance._start_llama_rpc_cluster(2)

        self.assertEqual(endpoints, ["10.100.144.2:50052"])
        self.assertEqual(instance._llama_rpc_nodes, ["remote-1"])
        self.assertEqual(requests[0][0:3], (
            "remote-1", "POST", "/api/agent/llama-rpc"
        ))
        self.assertEqual(requests[0][3]["json_body"], {
            "host": "10.100.144.2", "port": 50052,
        })

    async def test_saved_short_quant_matches_ggml_model_filename(self) -> None:
        instance = Manager.__new__(Manager)
        instance._scan_gguf_models = lambda: [{
            "id": "example/model-GGUF",
            "variants": [{"quant": "ggml-model-Q8_0", "path": "/m.gguf"}],
        }]

        _, variant = await instance._find_gguf("example/model-GGUF", "Q8_0")

        self.assertEqual(variant["path"], "/m.gguf")


class DistributedLaunchTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _usage_sync_manager(
        root: Path, node_id: str, token_stats: dict, hourly: dict,
    ) -> Manager:
        instance = Manager.__new__(Manager)
        instance.settings = {}
        instance.agent_credentials = mock.Mock(node_id=node_id)
        instance.token_stats = json.loads(json.dumps(token_stats))
        instance.hourly_token_stats = json.loads(json.dumps(hourly))
        instance.token_stats_path = root / f"{node_id}-tokens.json"
        instance.hourly_token_stats_path = root / f"{node_id}-hourly.json"
        instance.token_usage_sync_path = root / f"{node_id}-sync.json"
        instance.token_usage_sync = instance._load_token_usage_sync()
        instance._rebuild_synced_token_usage()
        return instance

    @staticmethod
    def _write_infiniband_port_states(root: Path, devices: dict[str, str]) -> Path:
        """Build a fake ``/sys/class/infiniband`` tree with port-1 state files.

        ``devices`` maps HCA name to kernel sysfs state text, e.g.
        ``"4: ACTIVE"`` or ``"1: DOWN"``. Returns ``root`` so callers can pass
        it as ``sys_class_infiniband``.
        """
        for name, state in devices.items():
            port = root / name / "ports" / "1"
            port.mkdir(parents=True)
            (port / "state").write_text(f"{state}\n", encoding="ascii")
        return root

    def test_distributed_network_environment_lists_all_active_hcas(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # Uncabled twins (DOWN) are omitted; both ACTIVE RoCE twins are listed.
            infiniband = self._write_infiniband_port_states(Path(directory), {
                "rocep1s0f0": "1: DOWN",
                "roceP2p1s0f0": "1: DOWN",
                "rocep1s0f1": "4: ACTIVE",
                "roceP2p1s0f1": "4: ACTIVE",
            })

            environment = Manager._distributed_network_environment(
                "enp1s0f1np1", infiniband,
            )

        self.assertEqual(environment, {
            "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
            "GLOO_SOCKET_IFNAME": "enp1s0f1np1",
            "NCCL_IB_GID_INDEX": None,
            "NCCL_NET": "IB",
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "rocep1s0f1,roceP2p1s0f1",
            "UCX_NET_DEVICES": "rocep1s0f1:1,roceP2p1s0f1:1",
        })

    def test_distributed_network_environment_overrides_stale_rdma_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # Empty sysfs tree: no ACTIVE HCAs, so RDMA defaults must be cleared.
            environment = Manager._distributed_network_environment(
                "eth0", Path(directory),
            )

        self.assertEqual(environment["NCCL_NET"], "Socket")
        self.assertEqual(environment["NCCL_IB_DISABLE"], "1")
        self.assertEqual(environment["NCCL_IB_HCA"], "")
        self.assertEqual(environment["UCX_NET_DEVICES"], "")
        self.assertEqual(environment["NCCL_SOCKET_IFNAME"], "eth0")
        self.assertEqual(environment["GLOO_SOCKET_IFNAME"], "eth0")
        self.assertIsNone(environment["NCCL_IB_GID_INDEX"])

    def test_usage_alias_is_persisted_and_can_be_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.token_stats = {"model/a [Q8]": {"input": 1}}
            instance.usage_aliases = {}
            instance.usage_aliases_path = Path(directory) / "usage_aliases.json"
            instance.usage_merge_groups = {}
            instance.usage_merge_groups_path = (
                Path(directory) / "usage_merge_groups.json"
            )

            saved = instance.update_usage_alias(
                "model/a [Q8]", "Fast local",
                merge_group="DeepSeek", update_merge_group=True,
            )
            self.assertEqual(saved["alias"], "Fast local")
            self.assertEqual(saved["merge_group"], "DeepSeek")
            self.assertEqual(
                json.loads(instance.usage_aliases_path.read_text()),
                {"model/a [Q8]": "Fast local"},
            )
            self.assertEqual(
                json.loads(instance.usage_merge_groups_path.read_text()),
                {"model/a [Q8]": "DeepSeek"},
            )

            cleared = instance.update_usage_alias(
                "model/a [Q8]", None,
                merge_group=None, update_merge_group=True,
            )
            self.assertIsNone(cleared["alias"])
            self.assertIsNone(cleared["merge_group"])
            self.assertEqual(json.loads(instance.usage_aliases_path.read_text()), {})
            self.assertEqual(
                json.loads(instance.usage_merge_groups_path.read_text()), {}
            )

    def test_usage_alias_update_is_atomic_when_merge_group_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.token_stats = {"model/a": {"input": 1}}
            instance.usage_aliases = {"model/a": "Original"}
            instance.usage_merge_groups = {}
            instance.usage_aliases_path = Path(directory) / "usage_aliases.json"
            instance.usage_merge_groups_path = Path(directory) / "usage_merge_groups.json"
            instance._save_usage_aliases()

            with self.assertRaisesRegex(ValueError, "120 characters"):
                instance.update_usage_alias(
                    "model/a", "Changed", merge_group="x" * 121,
                    update_merge_group=True,
                )

            self.assertEqual(instance.usage_aliases, {"model/a": "Original"})
            self.assertEqual(
                json.loads(instance.usage_aliases_path.read_text()),
                {"model/a": "Original"},
            )

    def test_one_usage_model_can_be_erased_without_touching_others(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            instance = Manager.__new__(Manager)
            instance.token_stats_path = root / "token_stats.json"
            instance.hourly_token_stats_path = root / "hourly.json"
            instance.speed_samples_path = root / "speed.json"
            instance.usage_aliases_path = root / "aliases.json"
            instance.usage_merge_groups_path = root / "groups.json"
            instance.token_stats = {
                "model/a": {"input": 10}, "model/b": {"input": 20},
            }
            instance.session_token_stats = {
                "model/a": {"input": 1}, "model/b": {"input": 2},
            }
            instance.speed_samples = {
                "model/a": [{"tokens": 1}], "model/b": [{"tokens": 2}],
            }
            instance.hourly_token_stats = {
                "2026-08-14T01": {
                    "model/a": {"input": 3}, "model/b": {"input": 4},
                },
            }
            instance.usage_aliases = {
                "model/a": "A", "model/b": "B",
            }
            instance.usage_merge_groups = {
                "model/a": "group", "model/b": "group",
            }

            result = instance.erase_usage_model("model/a")

            self.assertEqual(result, {"ok": True, "model": "model/a"})
            for mapping in (
                instance.token_stats, instance.session_token_stats,
                instance.speed_samples, instance.usage_aliases,
                instance.usage_merge_groups,
            ):
                self.assertNotIn("model/a", mapping)
                self.assertIn("model/b", mapping)
            self.assertNotIn(
                "model/a", instance.hourly_token_stats["2026-08-14T01"]
            )
            self.assertIn(
                "model/b", instance.hourly_token_stats["2026-08-14T01"]
            )
            self.assertNotIn(
                "model/a", json.loads(instance.token_stats_path.read_text())
            )

    def test_token_usage_sync_fans_out_three_node_totals_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node1 = self._usage_sync_manager(
                root, "node-1",
                {"model/a": {"input": 10, "output": 2, "requests": 1}},
                {"2026-08-15T07": {"model/a": {"input": 10, "output": 2,
                                                  "requests": 1}}},
            )
            node2 = self._usage_sync_manager(
                root, "node-2",
                {"model/b": {"input": 20, "output": 4, "requests": 1}},
                {"2026-08-15T07": {"model/b": {"input": 20, "output": 4,
                                                  "requests": 1}}},
            )
            node3 = self._usage_sync_manager(
                root, "node-3",
                {"model/a": {"input": 5, "output": 3, "requests": 1},
                 "model/c": {"input": 30, "output": 6, "requests": 1}},
                {"2026-08-15T07": {
                    "model/a": {"input": 5, "output": 3, "requests": 1},
                    "model/c": {"input": 30, "output": 6, "requests": 1},
                }},
            )

            # Node 1 acts as the paired coordinator: pull both peers, then
            # push the union back to them.
            self.assertTrue(node1.merge_token_usage_sync(
                node2.token_usage_sync_snapshot()
            ))
            self.assertTrue(node1.merge_token_usage_sync(
                node3.token_usage_sync_snapshot()
            ))
            union = node1.token_usage_sync_snapshot()
            self.assertTrue(node2.merge_token_usage_sync(union))
            self.assertTrue(node3.merge_token_usage_sync(union))

            for node in (node1, node2, node3):
                self.assertEqual(node.token_stats["model/a"]["input"], 15)
                self.assertEqual(node.token_stats["model/a"]["output"], 5)
                self.assertEqual(node.token_stats["model/b"]["input"], 20)
                self.assertEqual(node.token_stats["model/c"]["input"], 30)
                self.assertEqual(
                    node.hourly_token_stats["2026-08-15T07"]["model/a"]["input"],
                    15,
                )

            # Replaying the same full-mesh snapshots must not add them again.
            before = json.loads(json.dumps(node1.token_stats))
            self.assertFalse(node1.merge_token_usage_sync(union))
            self.assertEqual(node1.token_stats, before)

    async def test_token_usage_sync_always_pulls_every_paired_node(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller",
                {"model/a": {"input": 10, "output": 2, "requests": 1}},
                {"2026-08-26T18": {"model/a": {"input": 10, "output": 2}}},
            )
            worker = self._usage_sync_manager(
                root, "worker",
                {"model/b": {"input": 20, "output": 4, "requests": 1}},
                {"2026-08-26T18": {"model/b": {"input": 20, "output": 4}}},
            )
            worker._reset_synced_token_usage()
            worker._record_local_synced_tokens(
                "model/b", 20, 4, 0, None, None, "2026-08-26T18"
            )
            worker._rebuild_synced_token_usage()
            requests = []

            class Registry:
                nodes = [{"id": "worker", "name": "Worker", "enabled": True}]
                fail_push = False

                async def request(self, node_id, method, path, **kwargs):
                    requests.append((node_id, method, path, kwargs))
                    if method == "GET":
                        # Older workers reported this hidden opt-in as false,
                        # but their ledger is still valid and must be counted.
                        return {
                            **worker.token_usage_sync_snapshot(),
                            "enabled": False,
                        }
                    if self.fail_push:
                        raise TimeoutError("push timed out")
                    worker.merge_token_usage_sync(kwargs["json_body"])
                    return {"enabled": True, "changed": True}

                def mark_usage_reconciled(self, node_id):
                    self.nodes[0]["usage_reconciled"] = True

            controller.node_registry = Registry()
            controller._token_usage_sync_status = {
                "enabled": False, "last_sync_at": None,
                "peers": 0, "error": None,
            }

            status = await controller.sync_token_usage_once()

            self.assertTrue(status["enabled"])
            self.assertEqual(status["peers"], 1)
            self.assertIsNone(status["error"])
            self.assertEqual(controller.token_stats["model/a"]["input"], 10)
            self.assertEqual(controller.token_stats["model/b"]["input"], 20)
            self.assertEqual(worker.token_stats["model/a"]["input"], 10)
            self.assertTrue(controller.node_registry.nodes[0]["usage_reconciled"])
            self.assertEqual(
                [(method, path) for _, method, path, _ in requests],
                [("GET", "/api/agent/token-usage"),
                 ("POST", "/api/agent/token-usage")],
            )

            controller.node_registry.fail_push = True
            status = await controller.sync_token_usage_once()

            self.assertIsNone(status["pull_error"])
            self.assertIn("push timed out", status["push_error"])
            self.assertIn("push timed out", status["error"])
            self.assertEqual(controller.token_stats["model/b"]["input"], 20)

    def test_legacy_usage_sync_opt_out_is_discarded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings_path = Path(directory) / "settings.json"
            instance.settings_path.write_text(json.dumps({
                "sync_token_usage": False,
                "max_retries": 7,
            }))

            settings = instance._load_settings()

        self.assertNotIn("sync_token_usage", settings)
        self.assertEqual(settings["max_retries"], 7)

    def test_legacy_linux_hf_cache_default_is_migrated_to_user_home(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings_path = Path(directory) / "settings.json"
            instance.settings_path.write_text(json.dumps({
                "hf_cache": "/home/hyudryu/.cache/huggingface",
                "max_retries": 7,
            }))

            settings = instance._load_settings()

            self.assertEqual(
                settings["hf_cache"],
                str(Path.home() / ".cache" / "huggingface"),
            )
            self.assertEqual(
                json.loads(instance.settings_path.read_text())["hf_cache"],
                str(Path.home() / ".cache" / "huggingface"),
            )
            self.assertEqual(settings["max_retries"], 7)

    def test_legacy_hf_cache_migration_keeps_parsed_settings_when_write_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings_path = Path(directory) / "settings.json"
            instance.settings_path.write_text(json.dumps({
                "hf_cache": "/home/hyudryu/.cache/huggingface",
                "max_retries": 7,
            }))

            with mock.patch(
                "manager._atomic_private_json_write",
                side_effect=OSError("read only"),
            ):
                settings = instance._load_settings()

        self.assertEqual(settings["max_retries"], 7)
        self.assertEqual(settings["hf_cache"], str(Path.home() / ".cache" / "huggingface"))

    def test_root_service_hf_cache_default_is_migrated_to_user_home(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings_path = Path(directory) / "settings.json"
            instance.settings_path.write_text(json.dumps({
                "hf_cache": "/root/.cache/huggingface",
                "max_retries": 7,
            }))

            settings = instance._load_settings()

        self.assertEqual(
            settings["hf_cache"], str(Path.home() / ".cache" / "huggingface")
        )

    def test_token_usage_sync_reset_epoch_rejects_stale_totals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node1 = self._usage_sync_manager(
                root, "node-1", {"model/a": {"input": 10}},
                {"2026-08-15T07": {"model/a": {"input": 10}}},
            )
            node2 = self._usage_sync_manager(
                root, "node-2", {"model/b": {"input": 20}},
                {"2026-08-15T07": {"model/b": {"input": 20}}},
            )
            stale = node2.token_usage_sync_snapshot()
            node1.merge_token_usage_sync(stale)
            node1._reset_synced_token_usage()
            node1._rebuild_synced_token_usage()

            self.assertEqual(node1.token_stats, {})
            self.assertFalse(node1.merge_token_usage_sync(stale))
            self.assertEqual(node1.token_stats, {})
            self.assertTrue(node2.merge_token_usage_sync(
                node1.token_usage_sync_snapshot()
            ))
            self.assertEqual(node2.token_stats, {})
            # Lifetime reset preserves historical hourly analysis counters.
            self.assertIn("model/a", node2.hourly_token_stats["2026-08-15T07"])
            self.assertIn("model/b", node2.hourly_token_stats["2026-08-15T07"])

    def test_first_sync_reconciles_reset_without_erasing_either_node(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller", {"model/a": {"input": 10}},
                {"2026-08-15T07": {"model/a": {"input": 10}}},
            )
            worker = self._usage_sync_manager(
                root, "worker", {"model/b": {"input": 20}},
                {"2026-08-15T07": {"model/b": {"input": 20}}},
            )
            worker._reset_synced_token_usage()
            worker._record_local_synced_tokens(
                "model/b", 20, 0, 0, None, None, "2026-08-15T07"
            )
            worker._rebuild_synced_token_usage()

            controller.reconcile_token_usage_sync(
                worker.token_usage_sync_snapshot(), "worker"
            )

            self.assertEqual(controller.token_stats["model/a"]["input"], 10)
            self.assertEqual(controller.token_stats["model/b"]["input"], 20)

    def test_reconciliation_preserves_usage_recorded_during_first_sync(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller", {"model/a": {"input": 10}}, {}
            )
            worker = self._usage_sync_manager(
                root, "worker", {"model/b": {"input": 20}}, {}
            )
            controller.reconcile_token_usage_sync(
                worker.token_usage_sync_snapshot(), "worker"
            )
            union = {
                **controller.token_usage_sync_snapshot(),
                "reconcile_origin": "worker",
            }
            worker._record_local_synced_tokens(
                "model/b", 5, 0, 0, None, None, "2026-08-26T19"
            )
            worker._rebuild_synced_token_usage()

            worker.merge_token_usage_sync(union)

            self.assertEqual(worker.token_stats["model/a"]["input"], 10)
            self.assertEqual(worker.token_stats["model/b"]["input"], 25)

    def test_reconciliation_preserves_coordinator_model_tombstones(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller", {"model/a": {"input": 10}}, {}
            )
            worker = self._usage_sync_manager(
                root, "worker", {"model/b": {"input": 20}}, {}
            )
            controller.token_usage_sync["model_epochs"]["future/model"] = [
                4, "controller",
            ]
            controller.reconcile_token_usage_sync(
                worker.token_usage_sync_snapshot(), "worker"
            )
            union = {
                **controller.token_usage_sync_snapshot(),
                "reconcile_origin": "worker",
            }

            worker._record_local_synced_tokens(
                "future/model", 7, 0, 0, None, None, "2026-08-26T19"
            )
            worker._rebuild_synced_token_usage()
            worker.merge_token_usage_sync(union)

            self.assertEqual(
                worker.token_usage_sync["model_epochs"]["future/model"],
                [4, "controller"],
            )
            self.assertEqual(
                worker.token_usage_sync["origins"]["worker"]["model_epochs"][
                    "future/model"
                ],
                [4, "controller"],
            )
            self.assertEqual(worker.token_stats["future/model"]["input"], 7)

    def test_reconciliation_drops_usage_learned_from_a_previous_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_controller = self._usage_sync_manager(
                root, "old-controller", {"private/model": {"input": 99}}, {}
            )
            worker = self._usage_sync_manager(
                root, "worker", {"local/model": {"input": 20}}, {}
            )
            worker.merge_token_usage_sync(
                old_controller.token_usage_sync_snapshot()
            )
            new_controller = self._usage_sync_manager(
                root, "new-controller", {"new/model": {"input": 5}}, {}
            )

            new_controller.reconcile_token_usage_sync(
                worker.token_usage_sync_snapshot(), "worker"
            )

            self.assertEqual(
                set(new_controller.token_usage_sync["origins"]),
                {"new-controller", "worker"},
            )
            self.assertEqual(
                set(new_controller.token_stats), {"new/model", "local/model"}
            )

    def test_rolling_speed_combines_samples_from_every_cluster_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller", {"model": {"output": 100}}, {}
            )
            worker = self._usage_sync_manager(
                root, "worker", {"model": {"output": 200}}, {}
            )
            controller.token_usage_sync["origins"]["controller"][
                "speed_samples"
            ] = {"model": [{
                "tokens": 100, "started_at": 1000, "ended_at": 1010,
            }]}
            worker.token_usage_sync["origins"]["worker"]["speed_samples"] = {
                "model": [{
                    "tokens": 200, "started_at": 1000, "ended_at": 1010,
                }]
            }
            controller.merge_token_usage_sync(worker.token_usage_sync_snapshot())

            speed = controller.rolling_generation_speed(["model"])

            self.assertEqual(speed["tokens"], 300)
            self.assertAlmostEqual(speed["active_time_s"], 10.0)
            self.assertAlmostEqual(speed["tok_s"], 30.0)
            self.assertAlmostEqual(controller.active_decode_time_s(["model"]), 10.0)

    def test_cluster_active_decode_time_preserves_disjoint_origin_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller",
                {"model": {"output": 100, "gen_tokens": 100, "gen_time_s": 10, "decode_time_s": 10.0}},
                {},
            )
            worker = self._usage_sync_manager(
                root, "worker",
                {"model": {"output": 200, "gen_tokens": 200, "gen_time_s": 15, "decode_time_s": 15.0}},
                {},
            )
            controller.token_usage_sync["origins"]["controller"]["speed_samples"] = {
                "model": [{"tokens": 100, "started_at": 1000, "ended_at": 1010}],
            }
            worker.token_usage_sync["origins"]["worker"]["speed_samples"] = {
                "model": [{"tokens": 200, "started_at": 2000, "ended_at": 2015}],
            }
            controller.merge_token_usage_sync(worker.token_usage_sync_snapshot())

            self.assertAlmostEqual(controller.active_decode_time_s(["model"]), 25.0)
            self.assertAlmostEqual(controller.token_stats["model"]["decode_time_s"], 25.0)

    def test_cluster_active_decode_time_preserves_overlap_after_speed_sample_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(root, "controller", {}, {})
            worker = self._usage_sync_manager(root, "worker", {}, {})
            controller.session_token_stats = {}
            worker.session_token_stats = {}
            controller._queue_speed_samples_save = mock.Mock()
            worker._queue_speed_samples_save = mock.Mock()

            with mock.patch("manager.time.time", return_value=1010.0):
                controller._record_tokens("model", 100, 100, gen_time_s=10.0)
                worker._record_tokens("model", 100, 200, gen_time_s=10.0)
            controller.merge_token_usage_sync(worker.token_usage_sync_snapshot())
            self.assertAlmostEqual(controller.active_decode_time_s(["model"]), 10.0)

            # Evict controller's old speed sample via a disjoint 1s 1M-token request.
            with mock.patch("manager.time.time", return_value=2001.0):
                controller._record_tokens("model", 100, 1_000_000, gen_time_s=1.0)

            self.assertEqual(
                len(controller.token_usage_sync["origins"]["controller"]["speed_samples"]["model"]),
                1,
            )
            self.assertAlmostEqual(controller.active_decode_time_s(["model"]), 11.0)
            self.assertAlmostEqual(controller.token_stats["model"]["decode_time_s"], 11.0)

    def test_cluster_speed_is_independent_of_remote_wall_clock_skew(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = self._usage_sync_manager(
                root, "controller", {"model": {"output": 100}}, {}
            )
            worker = self._usage_sync_manager(
                root, "worker", {"model": {"output": 200}}, {}
            )
            controller.token_usage_sync["origins"]["controller"][
                "speed_samples"
            ] = {"model": [{
                "tokens": 100, "started_at": 1000, "ended_at": 1010,
            }]}
            worker.token_usage_sync["origins"]["worker"]["speed_samples"] = {
                "model": [{
                    "tokens": 200, "started_at": 1060, "ended_at": 1070,
                }]
            }
            controller.merge_token_usage_sync(worker.token_usage_sync_snapshot())

            speed = controller.rolling_generation_speed(["model"])

            self.assertEqual(speed["tokens"], 300)
            self.assertAlmostEqual(speed["tok_s"], 30.0)

    def test_hourly_usage_is_utc_and_bounded_to_activity_window(self) -> None:
        with mock.patch("manager.datetime") as mocked_datetime:
            mocked_datetime.now.return_value = datetime(2026, 8, 26, 18)
            self.assertEqual(Manager._usage_hour_key(), "2026-08-26T18")
            mocked_datetime.now.assert_called_once_with(timezone.utc)

        hourly = {
            "2025-08-20T00": {"model": {"input": 1}},
            "2025-08-22T00": {"model": {"input": 2}},
            "2026-08-26T18": {"model": {"input": 3}},
        }
        changed = Manager._prune_hourly_usage(
            hourly, datetime(2026, 8, 26, 18, tzinfo=timezone.utc)
        )

        self.assertTrue(changed)
        self.assertNotIn("2025-08-20T00", hourly)
        self.assertIn("2025-08-22T00", hourly)
        self.assertIn("2026-08-26T18", hourly)

    def test_hourly_ledger_pruning_scans_at_most_once_per_utc_hour(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = self._usage_sync_manager(
                Path(directory), "worker", {"model": {"input": 1}},
                {"2026-08-26T18": {"model": {"input": 1}}},
            )
            instance.token_usage_sync["hourly_retention_cutoff"] = "stale"

            with mock.patch.object(
                Manager,
                "_prune_hourly_usage",
                wraps=Manager._prune_hourly_usage,
            ) as prune:
                instance._record_local_synced_tokens(
                    "model", 1, 0, 0, None, None, "2026-08-26T19"
                )
                first_count = prune.call_count
                instance._record_local_synced_tokens(
                    "model", 1, 0, 0, None, None, "2026-08-26T19"
                )
                instance.token_usage_sync_snapshot()

            self.assertEqual(first_count, 1)
            self.assertEqual(prune.call_count, 1)

    def test_usage_merge_group_combines_counters_cost_and_concurrent_speed(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "deepseek-thinking": {
                "input": 100, "cached": 40, "output": 100,
                "requests": 1, "gen_tokens": 100, "gen_time_s": 10,
            },
            "deepseek-chat": {
                "input": 200, "cached": 80, "output": 200,
                "requests": 1, "gen_tokens": 200, "gen_time_s": 10,
            },
        }
        instance.usage_aliases = {"deepseek-chat": "Non-thinking"}
        instance.usage_merge_groups = {
            "deepseek-thinking": "DeepSeek",
            "deepseek-chat": "DeepSeek",
        }
        instance.speed_samples = {
            "deepseek-thinking": [{
                "tokens": 100, "started_at": 1000, "ended_at": 1010,
            }],
            "deepseek-chat": [{
                "tokens": 200, "started_at": 1000, "ended_at": 1010,
            }],
        }
        instance.deployments = []
        instance.unsloth_settings = {}

        rows = instance.usage_rows()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "DeepSeek")
        self.assertEqual(rows[0]["stats"]["input"], 300)
        self.assertEqual(rows[0]["stats"]["cached"], 120)
        self.assertEqual(rows[0]["stats"]["output"], 300)
        self.assertEqual(rows[0]["stats"]["requests"], 2)
        self.assertAlmostEqual(rows[0]["stats"]["decode_time_s"], 10.0)
        self.assertAlmostEqual(rows[0]["speed"]["tok_s"], 30.0)

    def test_usage_routing_rule_rolls_source_into_destination_row(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "xxx/abcdefg": {
                "input": 100, "cached": 25, "output": 40,
                "requests": 2, "gen_tokens": 40, "gen_time_s": 4,
            },
            "xxx/1234567": {
                "input": 300, "cached": 75, "output": 60,
                "requests": 3, "gen_tokens": 60, "gen_time_s": 6,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"xxx/abcdefg": "xxx/1234567"}
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        rows = instance.usage_rows()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["key"], "model:xxx/1234567")
        self.assertEqual(rows[0]["label"], "xxx/1234567")
        self.assertEqual(rows[0]["stats"]["input"], 400)
        self.assertEqual(rows[0]["stats"]["cached"], 100)
        self.assertEqual(rows[0]["stats"]["output"], 100)
        self.assertEqual(rows[0]["stats"]["requests"], 5)
        self.assertEqual(rows[0]["routed_sources"], ["xxx/abcdefg"])
        self.assertEqual(
            [member["model"] for member in rows[0]["members"]],
            ["xxx/1234567", "xxx/abcdefg"],
        )

    def test_usage_display_name_cleans_hf_cache_paths_and_variants(self) -> None:
        raw_snapshot = (
            "/home/hyudryu/.cache/huggingface/hub/"
            "models--nvidia--GLM-5.3-Flash-FP4-Local/snapshots/"
            "76348ddb2be2e35e39ecfc00e75dc07703f4f3d5"
        )
        cases = [
            (
                f"{raw_snapshot} [modelopt_mixed+bfloat16]",
                "nvidia/GLM-5.3-Flash-FP4-Local",
            ),
            (raw_snapshot, "nvidia/GLM-5.3-Flash-FP4-Local"),
            (
                f"{raw_snapshot}/model-Q4_K_M.gguf [Q4_K_M]",
                "nvidia/GLM-5.3-Flash-FP4-Local",
            ),
            (
                "models--org--model/snapshots/deadbeef/model.gguf",
                "org/model",
            ),
            (
                "/home/hyudryu/.cache/huggingface/hub/"
                "models--nvidia--GLM-5.3-Flash-FP4-Local",
                "nvidia/GLM-5.3-Flash-FP4-Local",
            ),
            (
                r"C:\Users\mark\.cache\huggingface\hub\models--nvidia--GLM-5.3-Flash-FP4-Local\snapshots\76348ddb [fp8]",
                "nvidia/GLM-5.3-Flash-FP4-Local",
            ),
            (
                "/cache/hub/models--nvidia--GLM--5.3/snapshots/abc123",
                "nvidia/GLM--5.3",
            ),
            (
                "/cache/hub/models--gpt2/snapshots/abc123 [bfloat16]",
                "gpt2",
            ),
            ("org/model [awq]", "org/model"),
            ("/data/models/local-weights [fp8]", "/data/models/local-weights"),
            ("claude-opus-4", "claude-opus-4"),
            ("[only-brackets]", "[only-brackets]"),
            ("/cache/hub/models--org--/snapshots/abc123", "/cache/hub/models--org--/snapshots/abc123"),
            ("/cache/hub/models--org--repo/snapshots/..", "/cache/hub/models--org--repo/snapshots/.."),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(Manager._usage_display_name(raw), expected)

    def test_usage_rows_uses_clean_default_label_and_preserves_raw_identity(self) -> None:
        raw_key = (
            "/home/hyudryu/.cache/huggingface/hub/"
            "models--nvidia--GLM-5.3-Flash-FP4-Local/snapshots/"
            "76348ddb2be2e35e39ecfc00e75dc07703f4f3d5 [modelopt_mixed+bfloat16]"
        )
        aliased_key = (
            "/home/hyudryu/.cache/huggingface/hub/"
            "models--org--aliased/snapshots/abcdef01 [fp8]"
        )
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            raw_key: {
                "input": 1000, "cached": 200, "output": 400,
                "requests": 4, "gen_tokens": 400, "gen_time_s": 8,
            },
            aliased_key: {
                "input": 500, "cached": 0, "output": 100,
                "requests": 1, "gen_tokens": 100, "gen_time_s": 2,
            },
        }
        instance.usage_aliases = {aliased_key: "Custom [Prod]"}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        rows = {row["route_target"]: row for row in instance.usage_rows()}

        self.assertEqual(rows[raw_key]["label"], "nvidia/GLM-5.3-Flash-FP4-Local")
        self.assertEqual(rows[raw_key]["key"], f"model:{raw_key}")
        self.assertEqual(rows[raw_key]["members"][0]["model"], raw_key)
        self.assertEqual(rows[aliased_key]["label"], "Custom [Prod]")

    def test_usage_routing_rule_prices_source_at_final_master_rates(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "gemini-2.5-flash": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
            "claude-opus-4": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {
            "gemini-2.5-flash": "master-alias",
            "master-alias": "claude-opus-4",
        }
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        rows = instance.usage_rows()

        # Claude Opus costs $15/M input + $75/M output. Both the direct
        # master usage and routed Gemini usage must use those rates.
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "claude-opus-4")
        self.assertEqual(rows[0]["total_cost"], 180.0)

    def test_usage_routing_falls_back_to_priced_member_when_master_unpriced(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy-master": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
            "claude-opus-4": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"claude-opus-4": "legacy-master"}
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        row = instance.usage_rows()[0]

        self.assertEqual(row["route_target"], "legacy-master")
        self.assertEqual(row["pricing_model"], "claude-opus-4")
        self.assertEqual(row["total_cost"], 180.0)

    def test_usage_cache_estimate_splits_hits_misses_and_adjusts_cost(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "claude-opus-4": {
                "input": 1_000_000, "cached": 100_000, "output": 0,
            },
        }
        instance.session_token_stats = {}
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.usage_cache_estimates = {
            "model:claude-opus-4": {
                "rate_pct": 80.0,
                "legacy_input": 1_000_000,
                "measured_cached": 100_000,
                "estimated_cached": 700_000,
            },
        }
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        row = instance.usage_rows()[0]

        self.assertEqual(row["stats"]["measured_cached"], 100_000)
        self.assertEqual(row["stats"]["estimated_cached"], 700_000)
        self.assertEqual(row["stats"]["cached"], 800_000)
        self.assertEqual(row["stats"]["input_miss"], 200_000)
        self.assertTrue(row["cost_estimated"])
        self.assertEqual(row["total_cost"], 4.2)

    def test_usage_routing_carries_source_cache_estimate_to_destination(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy-source": {
                "input": 1_000_000, "cached": 100_000, "output": 0,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"legacy-source": "claude-opus-4"}
        instance.usage_cache_estimates = {
            "model:legacy-source": {"estimated_cached": 700_000},
        }
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        row = instance.usage_rows()[0]

        self.assertEqual(row["key"], "model:claude-opus-4")
        self.assertEqual(row["stats"]["measured_cached"], 100_000)
        self.assertEqual(row["stats"]["estimated_cached"], 700_000)
        self.assertEqual(row["stats"]["cached"], 800_000)
        self.assertEqual(row["total_cost"], 4.2)

    def test_usage_merge_group_reprices_estimated_cache_hits(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "claude-opus-4": {
                "input": 1_000_000, "cached": 100_000, "output": 0,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {"claude-opus-4": "Combined"}
        instance.usage_routing_rules = {}
        instance.usage_cache_estimates = {
            "group:Combined": {"estimated_cached": 700_000},
        }
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        row = instance.usage_rows()[0]

        self.assertEqual(row["stats"]["cached"], 800_000)
        self.assertTrue(row["cost_estimated"])
        self.assertEqual(row["total_cost"], 4.2)

    def test_usage_routing_rules_persist_update_delete_and_reject_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.usage_routing_rules = {}
            instance.usage_routing_rules_path = (
                Path(directory) / "usage_routing_rules.json"
            )

            instance.update_usage_routing_rule("model/a", "model/b")
            instance.update_usage_routing_rule("model/b", "model/c")
            self.assertEqual(
                json.loads(instance.usage_routing_rules_path.read_text()),
                {"model/a": "model/b", "model/b": "model/c"},
            )
            with self.assertRaisesRegex(ValueError, "cycle"):
                instance.update_usage_routing_rule("model/c", "model/a")
            self.assertNotIn("model/c", instance.usage_routing_rules)

            instance.update_usage_routing_rule("model/a", "model/c")
            self.assertEqual(instance.usage_routing_rules["model/a"], "model/c")
            instance.delete_usage_routing_rule("model/a")
            self.assertNotIn("model/a", instance.usage_routing_rules)
            self.assertEqual(
                json.loads(instance.usage_routing_rules_path.read_text()),
                {"model/b": "model/c"},
            )

    def test_get_token_stats_exposes_routing_rules(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "xxx/abcdefg": {
                "input": 100, "cached": 25, "output": 40,
                "requests": 2, "gen_tokens": 40, "gen_time_s": 4,
            },
            "xxx/1234567": {
                "input": 300, "cached": 75, "output": 60,
                "requests": 3, "gen_tokens": 60, "gen_time_s": 6,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {"xxx/abcdefg": "Fleet"}
        instance.usage_routing_rules = {"xxx/abcdefg": "xxx/1234567"}
        instance.speed_samples = {}
        instance.deployments = []
        instance.unsloth_settings = {}

        stats = instance.get_token_stats()

        self.assertEqual(stats["routing_rules"], {"xxx/abcdefg": "xxx/1234567"})
        self.assertEqual(stats["merge_groups"], {"xxx/abcdefg": "Fleet"})
        self.assertEqual(stats["groups"][0]["key"], "model:xxx/1234567")

    def test_rolling_speed_uses_only_newest_one_million_output_tokens(self) -> None:
        instance = Manager.__new__(Manager)
        instance.speed_samples = {
            "model": [
                {"tokens": 9_000_000, "started_at": 0, "ended_at": 90},
                {"tokens": 2_000_000, "started_at": 100, "ended_at": 110},
            ],
        }

        speed = instance.rolling_generation_speed(["model"])

        self.assertEqual(speed["tokens"], 1_000_000)
        self.assertAlmostEqual(speed["active_time_s"], 5.0)

    def test_rolling_speed_sums_five_overlapping_streams(self) -> None:
        instance = Manager.__new__(Manager)
        instance.speed_samples = {
            "model": [
                {"tokens": 100, "started_at": 1000, "ended_at": 1010}
                for _ in range(5)
            ],
        }

        speed = instance.rolling_generation_speed(["model"])

        self.assertEqual(speed["tokens"], 500)
        self.assertAlmostEqual(speed["active_time_s"], 10.0)
        self.assertAlmostEqual(speed["tok_s"], 50.0)

    def test_rolling_speed_cuts_boundary_across_concurrent_streams(self) -> None:
        instance = Manager.__new__(Manager)
        instance.speed_samples = {
            "model": [
                {"tokens": 300_000, "started_at": 1000, "ended_at": 1010}
                for _ in range(5)
            ],
        }

        speed = instance.rolling_generation_speed(["model"])

        self.assertEqual(speed["tokens"], 1_000_000)
        self.assertAlmostEqual(speed["active_time_s"], 20 / 3)
        self.assertAlmostEqual(speed["tok_s"], 150_000.0)

    def test_cluster_pricing_applies_cache_miss_hit_and_output_rates(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "model": "deepseek/model",
            "pricing_model_key": "deepseek/model [nvfp4]",
            "launch_settings": {
                "input_cost_per_1m": 2.0,
                "cache_cost_per_1m": 0.5,
                "output_cost_per_1m": 4.0,
            },
        }]
        instance.unsloth_settings = {}

        cost = instance.calculate_cost("deepseek/model [nvfp4]", {
            "input": 1_000_000,
            "cached": 250_000,
            "output": 500_000,
        })

        self.assertEqual(cost["input_cost_per_1m"], 2.0)
        self.assertEqual(cost["cache_cost_per_1m"], 0.5)
        self.assertEqual(cost["output_cost_per_1m"], 4.0)
        self.assertEqual(cost["total_cost"], 3.62)

    def test_cluster_pricing_matches_exact_usage_identity(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [
            {
                "model": "org/model",
                "pricing_model_key": "org/model",
                "launch_settings": {"output_cost_per_1m": 1.0},
            },
            {
                "model": "org/model-large",
                "pricing_model_key": "org/model-large",
                "launch_settings": {"output_cost_per_1m": 9.0},
            },
        ]
        instance.unsloth_settings = {}

        cost = instance.calculate_cost(
            "org/model-large", {"input": 0, "cached": 0, "output": 1_000_000}
        )

        self.assertEqual(cost["output_cost_per_1m"], 9.0)

    def test_usage_member_exposes_actionable_persisted_deployment_pricing(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "org/model [nvfp4]": {
                "input": 100, "cached": 25, "output": 40, "requests": 1,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-1",
            "model": "org/model",
            "pricing_model_key": "org/model [nvfp4]",
            "launch_settings": {
                "input_cost_per_1m": 1.25,
                "cache_cost_per_1m": None,
                "output_cost_per_1m": 0.0,
            },
        }]

        member = instance.usage_rows()[0]["members"][0]

        self.assertEqual(member["deployment_id"], "deployment-1")
        self.assertEqual(member["pricing"], {
            "input_cost_per_1m": 1.25,
            "cache_cost_per_1m": None,
            "output_cost_per_1m": 0.0,
        })

    def test_usage_member_resolves_routed_destination_pricing(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy/source": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"legacy/source": "org/master"}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-master",
            "model": "org/master",
            "pricing_model_key": "org/master",
            "launch_settings": {
                "input_cost_per_1m": 2.0,
                "cache_cost_per_1m": 0.5,
                "output_cost_per_1m": 4.0,
            },
        }]

        row = instance.usage_rows()[0]
        member = row["members"][0]

        self.assertEqual(row["pricing_model"], "org/master")
        self.assertEqual(member["routed_to"], "org/master")
        self.assertEqual(member["deployment_id"], "deployment-master")
        self.assertEqual(member["pricing"]["output_cost_per_1m"], 4.0)

    def test_routed_row_honors_explicit_all_zero_destination_pricing(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "claude-opus-4": {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"claude-opus-4": "org/free-model"}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-free",
            "model": "org/free-model",
            "pricing_model_key": "org/free-model",
            "launch_settings": {
                "input_cost_per_1m": 0.0,
                "cache_cost_per_1m": 0.0,
                "output_cost_per_1m": 0.0,
            },
        }]

        row = instance.usage_rows()[0]
        member = row["members"][0]

        self.assertEqual(row["pricing_model"], "org/free-model")
        self.assertEqual(row["total_cost"], 0.0)
        self.assertEqual(member["deployment_id"], "deployment-free")
        self.assertEqual(member["pricing"], {
            "input_cost_per_1m": 0.0,
            "cache_cost_per_1m": 0.0,
            "output_cost_per_1m": 0.0,
        })

    def test_routed_row_exposes_one_pricing_editor_on_destination(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy/source": {
                "input": 100, "cached": 0, "output": 10,
            },
            "org/master": {
                "input": 200, "cached": 0, "output": 20,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {"legacy/source": "org/master"}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-master",
            "model": "org/master",
            "pricing_model_key": "org/master",
            "launch_settings": {
                "input_cost_per_1m": 2.0,
                "cache_cost_per_1m": 0.5,
                "output_cost_per_1m": 4.0,
            },
        }]

        row = instance.usage_rows()[0]
        members = {member["model"]: member for member in row["members"]}

        self.assertEqual(
            members["org/master"]["deployment_id"], "deployment-master",
        )
        self.assertEqual(
            members["org/master"]["pricing"]["output_cost_per_1m"], 4.0,
        )
        self.assertIsNone(members["legacy/source"]["deployment_id"])
        self.assertIsNone(members["legacy/source"]["pricing"])
        self.assertEqual(
            sum(member["deployment_id"] is not None for member in row["members"]),
            1,
        )

    def test_routed_merge_group_exposes_one_editor_per_pricing_deployment(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy/source": {"input": 100, "cached": 0, "output": 10},
            "org/master": {"input": 200, "cached": 0, "output": 20},
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {"org/master": "Combined model"}
        instance.usage_routing_rules = {"legacy/source": "org/master"}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-master",
            "model": "org/master",
            "pricing_model_key": "org/master",
            "launch_settings": {
                "input_cost_per_1m": 2.0,
                "cache_cost_per_1m": 0.5,
                "output_cost_per_1m": 4.0,
            },
        }]

        row = instance.usage_rows()[0]
        members = {member["model"]: member for member in row["members"]}

        self.assertIsNone(row["route_target"])
        self.assertEqual(row["merge_group"], "Combined model")
        self.assertEqual(members["legacy/source"]["routed_to"], "org/master")
        self.assertEqual(
            members["org/master"]["deployment_id"], "deployment-master",
        )
        self.assertIsNone(members["legacy/source"]["deployment_id"])
        self.assertIsNone(members["legacy/source"]["pricing"])
        self.assertEqual(
            sum(member["deployment_id"] is not None for member in row["members"]),
            1,
        )

    def test_routed_row_uses_stable_editor_when_destination_has_no_usage(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "legacy/z-source": {"input": 100, "cached": 0, "output": 10},
            "legacy/a-source": {"input": 200, "cached": 0, "output": 20},
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {
            "legacy/z-source": "org/master",
            "legacy/a-source": "org/master",
        }
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [{
            "id": "deployment-master",
            "model": "org/master",
            "pricing_model_key": "org/master",
            "launch_settings": {"output_cost_per_1m": 4.0},
        }]

        row = instance.usage_rows()[0]
        members = {member["model"]: member for member in row["members"]}

        self.assertEqual(
            members["legacy/a-source"]["deployment_id"],
            "deployment-master",
        )
        self.assertIsNone(members["legacy/z-source"]["deployment_id"])
        self.assertEqual(
            sum(member["deployment_id"] is not None for member in row["members"]),
            1,
        )

    def test_ambiguous_deployment_pricing_is_not_order_dependent_or_editable(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "org/model": {
                "input": 0, "cached": 0, "output": 1_000_000,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [
            {
                "id": "deployment-a",
                "pricing_model_key": "org/model",
                "launch_settings": {"output_cost_per_1m": 1.0},
            },
            {
                "id": "deployment-b",
                "pricing_model_key": "org/model",
                "launch_settings": {"output_cost_per_1m": 9.0},
            },
        ]

        cost = instance.calculate_cost("org/model", instance.token_stats["org/model"])
        member = instance.usage_rows()[0]["members"][0]

        self.assertEqual(cost["output_cost_per_1m"], 0.0)
        self.assertIsNone(member["deployment_id"])
        self.assertIsNone(member["pricing"])

    def test_unlinked_usage_identity_is_editable_and_priced_by_usage_rates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.usage_pricing_path = Path(directory) / "usage_pricing.json"
            instance.usage_pricing = {}
            instance.token_stats = {
                "org/historical": {
                    "input": 1_000_000, "cached": 0, "output": 1_000_000,
                },
            }
            instance.usage_aliases = {}
            instance.usage_merge_groups = {}
            instance.usage_routing_rules = {}
            instance.speed_samples = {}
            instance.unsloth_settings = {}
            instance.deployments = [{
                "id": "deployment-renamed",
                "model": "org/renamed-model",
                "launch_settings": {"model": "org/renamed-model"},
            }]

            row = instance.usage_rows()[0]
            member = row["members"][0]

            self.assertIsNone(member["deployment_id"])
            self.assertEqual(member["pricing_model"], "org/historical")
            self.assertEqual(member["pricing"], {
                "input_cost_per_1m": None,
                "cache_cost_per_1m": None,
                "output_cost_per_1m": None,
            })
            self.assertEqual(row["total_cost"], 0.0)

            instance.update_usage_pricing("org/historical", {
                "input_cost_per_1m": 1.0,
                "cache_cost_per_1m": 0.25,
                "output_cost_per_1m": 2.0,
            })

            row = instance.usage_rows()[0]
            self.assertEqual(
                row["members"][0]["pricing"]["output_cost_per_1m"], 2.0,
            )
            self.assertEqual(row["total_cost"], 3.0)
            self.assertEqual(
                json.loads(instance.usage_pricing_path.read_text()),
                {"org/historical": {
                    "input_cost_per_1m": 1.0,
                    "cache_cost_per_1m": 0.25,
                    "output_cost_per_1m": 2.0,
                }},
            )

    def test_routed_destination_without_counters_can_record_usage_pricing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.usage_pricing_path = Path(directory) / "usage_pricing.json"
            instance.usage_pricing = {}
            instance.token_stats = {
                "legacy/source": {
                    "input": 0, "cached": 0, "output": 1_000_000,
                },
            }
            instance.usage_aliases = {}
            instance.usage_merge_groups = {}
            instance.usage_routing_rules = {
                "legacy/source": "org/destination",
            }
            instance.speed_samples = {}
            instance.unsloth_settings = {}
            instance.deployments = []

            row = instance.usage_rows()[0]
            owner = row["members"][0]

            # The destination exists only as a routing target, yet the row is
            # billed as it, so its editor must be saveable.
            self.assertEqual(row["route_target"], "org/destination")
            self.assertEqual(owner["pricing_model"], "org/destination")
            instance.update_usage_pricing(
                "org/destination", {"output_cost_per_1m": 2.0},
            )

            row = instance.usage_rows()[0]
            self.assertEqual(
                row["members"][0]["pricing"]["output_cost_per_1m"], 2.0,
            )
            self.assertEqual(row["total_cost"], 2.0)

    def test_merge_group_exposes_one_editor_per_usage_pricing_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.usage_pricing_path = Path(directory) / "usage_pricing.json"
            instance.usage_pricing = {}
            instance.token_stats = {
                "legacy/a-source": {
                    "input": 0, "cached": 0, "output": 1_000_000,
                },
                "legacy/b-source": {
                    "input": 0, "cached": 0, "output": 1_000_000,
                },
            }
            instance.usage_aliases = {}
            instance.usage_merge_groups = {"org/master": "Shared"}
            instance.usage_routing_rules = {
                "legacy/a-source": "org/master",
                "legacy/b-source": "org/master",
            }
            instance.speed_samples = {}
            instance.unsloth_settings = {}
            instance.deployments = []

            row = instance.usage_rows()[0]
            editors = [
                member for member in row["members"]
                if member.get("pricing") is not None
            ]

            self.assertEqual(row["merge_group"], "Shared")
            self.assertEqual(len(editors), 1)
            self.assertEqual(editors[0]["pricing_model"], "org/master")
            instance.update_usage_pricing(
                "org/master", {"output_cost_per_1m": 2.0},
            )
            self.assertEqual(instance.usage_rows()[0]["total_cost"], 4.0)

    def test_merge_group_keeps_case_distinct_usage_pricing_editors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.usage_pricing_path = Path(directory) / "usage_pricing.json"
            instance.usage_pricing = {}
            instance.token_stats = {
                "org/Model": {
                    "input": 0, "cached": 0, "output": 1_000_000,
                },
                "org/model": {
                    "input": 0, "cached": 0, "output": 1_000_000,
                },
            }
            instance.usage_aliases = {}
            instance.usage_merge_groups = {
                "org/Model": "Shared", "org/model": "Shared",
            }
            instance.usage_routing_rules = {}
            instance.speed_samples = {}
            instance.unsloth_settings = {}
            instance.deployments = []

            row = instance.usage_rows()[0]
            editors = [
                member for member in row["members"]
                if member.get("pricing") is not None
            ]

            self.assertEqual(len(editors), 2)
            self.assertEqual(
                {editor["pricing_model"] for editor in editors},
                {"org/Model", "org/model"},
            )
            instance.update_usage_pricing(
                "org/Model", {"output_cost_per_1m": 2.0},
            )
            instance.update_usage_pricing(
                "org/model", {"output_cost_per_1m": 5.0},
            )
            self.assertEqual(instance.usage_rows()[0]["total_cost"], 7.0)

    def test_deployment_pricing_wins_over_stored_usage_rates(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "org/model": {"input": 0, "cached": 0, "output": 1_000_000},
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.usage_pricing = {
            "org/model": {
                "input_cost_per_1m": None,
                "cache_cost_per_1m": None,
                "output_cost_per_1m": 7.0,
            },
        }
        instance.deployments = [{
            "id": "deployment-1",
            "pricing_model_key": "org/model",
            "launch_settings": {"output_cost_per_1m": 1.5},
        }]

        cost = instance.calculate_cost("org/model")
        member = instance.usage_rows()[0]["members"][0]

        self.assertEqual(cost["output_cost_per_1m"], 1.5)
        self.assertEqual(member["deployment_id"], "deployment-1")
        with self.assertRaisesRegex(ValueError, "managed by a deployment"):
            instance.update_usage_pricing(
                "org/model", {"output_cost_per_1m": 7.0},
            )

    def test_erasing_usage_removes_its_recorded_usage_pricing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            instance = Manager.__new__(Manager)
            instance.token_stats_path = base / "token_stats.json"
            instance.hourly_token_stats_path = base / "hourly_token_stats.json"
            instance.speed_samples_path = base / "speed_samples.json"
            instance.usage_aliases_path = base / "usage_aliases.json"
            instance.usage_merge_groups_path = base / "usage_merge_groups.json"
            instance.usage_pricing_path = base / "usage_pricing.json"
            instance.token_stats = {
                "org/model": {"input": 1, "cached": 0, "output": 1},
            }
            instance.hourly_token_stats = {}
            instance.speed_samples = {}
            instance.usage_aliases = {}
            instance.usage_merge_groups = {}
            instance.session_token_stats = {}
            instance.usage_pricing = {
                "org/model": {
                    "input_cost_per_1m": 1.0,
                    "cache_cost_per_1m": None,
                    "output_cost_per_1m": 2.0,
                },
            }
            instance._save_usage_pricing()

            instance.erase_usage_model("org/model")

            self.assertNotIn("org/model", instance.usage_pricing)
            self.assertEqual(
                json.loads(instance.usage_pricing_path.read_text()), {},
            )

    async def test_clone_identical_pricing_has_one_owner_and_saves_as_a_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.token_stats = {
                "legacy/source": {
                    "input": 1_000_000, "cached": 0, "output": 1_000_000,
                },
                "org/model": {
                    "input": 100, "cached": 0, "output": 10,
                },
            }
            instance.usage_aliases = {}
            instance.usage_merge_groups = {}
            instance.usage_routing_rules = {"legacy/source": "org/model"}
            instance.speed_samples = {}
            instance.unsloth_settings = {}
            identical_pricing = {
                "input_cost_per_1m": 1.0,
                "cache_cost_per_1m": 0.25,
                "output_cost_per_1m": 4.0,
            }
            instance.deployments = [
                {
                    "id": "clone-b",
                    "created_at": 20,
                    "pricing_model_key": "org/model",
                    "launch_settings": dict(identical_pricing),
                },
                {
                    "id": "source-a",
                    "created_at": 10,
                    "pricing_model_key": "org/model",
                    "launch_settings": dict(identical_pricing),
                },
            ]

            # Identical copied rates still price usage, and only the stable
            # source owner is exposed even when routing combines two members.
            cost = instance.calculate_cost(
                "org/model", instance.token_stats["org/model"],
            )
            row = instance.usage_rows()[0]
            members = {member["model"]: member for member in row["members"]}
            self.assertEqual(cost["output_cost_per_1m"], 4.0)
            self.assertEqual(
                members["org/model"]["deployment_id"], "source-a",
            )
            self.assertIsNone(members["legacy/source"]["deployment_id"])
            self.assertEqual(
                sum(member["deployment_id"] is not None for member in row["members"]),
                1,
            )

            await instance.update_deployment_pricing("source-a", {
                "input_cost_per_1m": 2.0,
                "cache_cost_per_1m": 0.5,
                "output_cost_per_1m": 8.0,
            })

            self.assertEqual(
                {
                    deployment["launch_settings"]["output_cost_per_1m"]
                    for deployment in instance.deployments
                },
                {8.0},
            )
            self.assertEqual(
                instance.calculate_cost("org/model", {
                    "input": 0, "cached": 0, "output": 1_000_000,
                })["output_cost_per_1m"],
                8.0,
            )
            with self.assertRaisesRegex(ValueError, "managed by deployment source-a"):
                await instance.update_deployment_pricing("clone-b", {
                    "output_cost_per_1m": 9.0,
                })

            await instance.update_deployment_pricing("source-a", {
                "input_cost_per_1m": None,
                "cache_cost_per_1m": None,
                "output_cost_per_1m": None,
            })
            self.assertEqual(
                instance._usage_member_pricing("org/model")["deployment_id"],
                "source-a",
            )

    def test_usage_pricing_prefers_unique_live_owner_among_blank_matches(self) -> None:
        instance = Manager.__new__(Manager)
        instance.token_stats = {
            "deepseek/model [nvfp4]": {
                "input": 0, "cached": 0, "output": 10, "requests": 1,
            },
        }
        instance.usage_aliases = {}
        instance.usage_merge_groups = {}
        instance.usage_routing_rules = {}
        instance.speed_samples = {}
        instance.unsloth_settings = {}
        instance.deployments = [
            {
                "id": "tp2-stopped",
                "pricing_model_key": "deepseek/model [nvfp4]",
                "status": "stopped",
                "desired_state": "stopped",
                "launch_settings": {},
            },
            {
                "id": "tp4-running",
                "pricing_model_key": "deepseek/model [nvfp4]",
                "status": "ready",
                "desired_state": "running",
                "launch_settings": {},
            },
        ]

        member = instance.usage_rows()[0]["members"][0]

        self.assertEqual(member["deployment_id"], "tp4-running")
        self.assertEqual(member["pricing"], {
            "input_cost_per_1m": None,
            "cache_cost_per_1m": None,
            "output_cost_per_1m": None,
        })

    def test_pricing_rejects_non_finite_numbers(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-negative number"):
                    Manager._pricing_value(value, "output_cost_per_1m")

    async def test_recipe_clone_controls_and_update_are_durable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.lock = asyncio.Lock()
            instance.recipes = []
            instance.recipes_path = Path(directory) / "recipes.json"

            base = await instance.add_recipe(
                "model/a", name="Base", extra_args=[], force_new=True,
                environment={"NCCL_DEBUG": "WARN"},
            )
            clone = await instance.add_recipe(
                "model/a",
                name="Variant",
                extra_args=[],
                launch_controls={"max_concurrency": 8},
                force_new=True,
            )
            updated = await instance.update_recipe(
                clone["id"],
                {
                    "launch_controls": {"context_window": 32768},
                    "environment": {"HF_HUB_OFFLINE": "1"},
                },
            )

            self.assertNotEqual(base["id"], clone["id"])
            self.assertEqual(
                instance._cli_option(updated["extra_args"], {"--max-num-seqs"}, int),
                8,
            )
            self.assertEqual(
                instance._cli_option(updated["extra_args"], {"--max-model-len"}, int),
                32768,
            )
            saved = json.loads(instance.recipes_path.read_text())
            self.assertEqual(len(saved), 2)
            self.assertEqual(base["environment"], {"NCCL_DEBUG": "WARN"})
            self.assertEqual(updated["environment"], {"HF_HUB_OFFLINE": "1"})

            sglang = await instance.add_recipe(
                "model/b", engine="sglang",
                environment={"NCCL_DEBUG": "WARN"},
            )
            self.assertEqual(sglang["environment"], {"NCCL_DEBUG": "WARN"})

    async def test_recipe_update_creates_missing_speculative_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.lock = asyncio.Lock()
            instance.recipes = [{
                "id": "spec-env",
                "name": "Speculative",
                "model": "model/a",
                "engine": "vllm",
                "deployment_mode": "single",
                "node_ids": ["local"],
                "extra_args": [
                    "--speculative-config", "${SPECULATIVE_CONFIG}",
                ],
                "environment": {},
            }]
            instance.recipes_path = Path(directory) / "recipes.json"

            updated = await instance.update_recipe("spec-env", {
                "launch_controls": {
                    "speculative_method": "dspark",
                    "draft_sample_method": "probabilistic",
                    "dspark_num_speculative_tokens": 5,
                },
            })

            self.assertEqual(
                instance._cli_option(updated["extra_args"], {"--speculative-config"}),
                "${SPECULATIVE_CONFIG}",
            )
            self.assertEqual(json.loads(updated["environment"]["SPECULATIVE_CONFIG"]), {
                "method": "dspark",
                "draft_sample_method": "probabilistic",
                "num_speculative_tokens": 5,
            })
            saved = json.loads(instance.recipes_path.read_text())
            self.assertEqual(saved[0]["environment"], updated["environment"])

    async def test_recipe_delete_is_durable_and_clears_transient_launch_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.lock = asyncio.Lock()
            instance.recipes = [{"id": "delete-me"}, {"id": "keep-me"}]
            instance.recipe_launches = {
                "delete-me": {"phase": "ready"},
                "keep-me": {"phase": "starting"},
            }
            instance.recipes_path = Path(directory) / "recipes.json"

            self.assertTrue(await instance.delete_recipe("delete-me"))
            self.assertFalse(await instance.delete_recipe("missing"))

            self.assertEqual(instance.recipes, [{"id": "keep-me"}])
            self.assertEqual(instance.recipe_launches, {"keep-me": {"phase": "starting"}})
            self.assertEqual(
                json.loads(instance.recipes_path.read_text()),
                [{"id": "keep-me"}],
            )

    async def test_sglang_launch_survives_recipe_deletion_after_progress_starts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.lock = asyncio.Lock()
            instance.recipes = [{"id": "delete-me"}]
            instance.recipe_launches = {}
            instance.recipes_path = Path(directory) / "recipes.json"
            instance.settings = {
                "hf_cache": str(Path(directory) / "huggingface"),
                "shm_size": "1g",
            }
            instance.client = mock.Mock()
            instance.client.images.get.return_value = mock.Mock()
            container = mock.Mock()
            container.reload.return_value = None
            instance._run_managed_container = mock.Mock(return_value=container)
            instance._container_summary = mock.Mock(return_value={"name": "sglang-test"})
            instance._created_container_model_source = mock.Mock(return_value="org/model")
            instance._cluster_launch_update = mock.Mock()
            instance._build_volumes = mock.Mock(return_value={})
            instance._container_hf_environment = mock.Mock(return_value={})
            instance._allocate_port = mock.AsyncMock(return_value=8001)

            async def delete_during_evict(*, protect: str) -> None:
                self.assertEqual(protect, "sglang")
                self.assertTrue(await instance.delete_recipe("delete-me"))

            instance.evict_other_backends = mock.AsyncMock(side_effect=delete_during_evict)

            result = await instance.create_container(
                "org/model", engine="sglang", recipe_id="delete-me",
            )

            self.assertEqual(result, {"name": "sglang-test", "model_source": "org/model"})
            self.assertEqual(instance.recipes, [])
            self.assertEqual(instance.recipe_launches, {})
            instance._run_managed_container.assert_called_once()

    def test_hf_cache_mount_uses_image_hf_home(self) -> None:
        instance = Manager.__new__(Manager)
        image = type("Image", (), {
            "attrs": {"Config": {"Env": ["HOME=/tmp", "HF_HOME=/cache/huggingface"]}}
        })()
        instance.client = type("Client", (), {
            "images": type("Images", (), {"get": lambda self, name: image})()
        })()

        volumes = instance._build_volumes(
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "/host/huggingface",
            "custom-vllm:latest",
        )

        self.assertEqual(
            volumes["/host/huggingface"]["bind"], "/cache/huggingface"
        )

    def test_hf_cache_mount_falls_back_for_standard_images(self) -> None:
        instance = Manager.__new__(Manager)
        image = type("Image", (), {"attrs": {"Config": {"Env": []}}})()
        instance.client = type("Client", (), {
            "images": type("Images", (), {"get": lambda self, name: image})()
        })()

        volumes = instance._build_volumes(
            "example/Model", "/host/huggingface", "standard-vllm:latest"
        )

        self.assertEqual(
            volumes["/host/huggingface"]["bind"], "/root/.cache/huggingface"
        )

    def test_hf_snapshot_model_binds_repo_root(self) -> None:
        instance = Manager.__new__(Manager)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
            snapshot = repo / "snapshots" / "1bae0e1088993b9b82de08f59de5be5a34e42170"
            (snapshot).mkdir(parents=True)
            (repo / "blobs").mkdir()

            volumes = instance._build_volumes(str(snapshot))

            resolved_repo = str(repo.resolve())
            self.assertEqual(
                volumes, {resolved_repo: {"bind": resolved_repo, "mode": "rw"}}
            )

    def test_plain_local_model_bind_unchanged(self) -> None:
        instance = Manager.__new__(Manager)
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "models" / "mymodel"
            model.mkdir(parents=True)

            volumes = instance._build_volumes(str(model))

            resolved = str(model.resolve())
            self.assertEqual(volumes, {resolved: {"bind": resolved, "mode": "rw"}})

    def test_hf_snapshot_repo_root_shape_guard(self) -> None:
        root = "/cache/hub/models--org--name"
        self.assertEqual(
            Manager._hf_snapshot_repo_root(f"{root}/snapshots/abc123"), root
        )
        # Not a hub-cache name / not a single revision segment: keep the old bind.
        self.assertIsNone(
            Manager._hf_snapshot_repo_root("/data/engraved/snapshots/abc123")
        )
        self.assertIsNone(
            Manager._hf_snapshot_repo_root(f"{root}/snapshots/abc123/extra")
        )
        self.assertIsNone(Manager._hf_snapshot_repo_root(f"{root}/snapshots/"))
        self.assertIsNone(Manager._hf_snapshot_repo_root("/snapshots/abc123"))

    def test_created_container_model_source_uses_node_runtime_provenance(self) -> None:
        instance = Manager.__new__(Manager)
        instance._resolve_local_path = mock.Mock(return_value=None)
        container = mock.Mock()

        container.exec_run.return_value = (0, b"")
        self.assertEqual(
            instance._created_container_model_source(container, "models/customer"),
            "local",
        )
        container.exec_run.assert_called_once_with([
            "test", "-e", "--", "models/customer",
        ])

        container.exec_run.reset_mock()
        container.exec_run.return_value = (1, b"")
        self.assertEqual(
            instance._created_container_model_source(container, "org/model"),
            "public_repository",
        )

        instance._resolve_local_path.return_value = "/models/mounted"
        container.exec_run.reset_mock()
        self.assertEqual(
            instance._created_container_model_source(container, "/models/mounted"),
            "local",
        )
        container.exec_run.assert_not_called()

        instance._resolve_local_path.return_value = None
        container.exec_run.side_effect = RuntimeError("container unavailable")
        self.assertEqual(
            instance._created_container_model_source(container, "org/model"),
            "unknown",
        )

        container.exec_run.reset_mock()
        container.exec_run.side_effect = None
        container.exec_run.return_value = (0, b"")
        self.assertEqual(
            instance._created_container_model_source(
                container, "/cache/models/org--model/snapshots/rev",
            ),
            "public_repository",
        )
        container.exec_run.assert_not_called()

    def test_launched_model_source_only_trusts_host_directories(self) -> None:
        instance = Manager.__new__(Manager)
        instance._resolve_local_path = mock.Mock(side_effect=lambda model: (
            "/mnt/share/models" if model == "/mnt/share/models" else None
        ))

        self.assertEqual(
            instance._launched_model_source("/mnt/share/models"), "local",
        )
        # A path that only exists inside the container's HF cache bind is not
        # a host directory and must not persist local provenance.
        self.assertEqual(
            instance._launched_model_source("/cache/models/org--model/snapshots/rev"),
            "public_repository",
        )
        self.assertEqual(instance._launched_model_source("org/model"), "public_repository")

    def test_hf_token_is_masked_publicly_and_exported_to_containers(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"hf_token": "hf_test_secret", "hf_cache": ""}

        public = instance.public_settings()
        environment = instance._container_hf_environment()

        self.assertEqual(public["hf_token"], "")
        self.assertTrue(public["hf_token_configured"])
        self.assertNotIn("hf_test_secret", json.dumps(public))
        self.assertEqual(environment["HF_TOKEN"], "hf_test_secret")
        self.assertEqual(environment["HUGGING_FACE_HUB_TOKEN"], "hf_test_secret")

    async def test_members_are_persisted_before_slow_node_launches_finish(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings = {
                "cluster_fabric_ip": "169.254.10.1",
                "cluster_fabric_interface": "cx7-local",
            }
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = []
            entered = 0
            both_entered = asyncio.Event()
            release = asyncio.Event()

            async def cluster_nodes(local_stats=None):
                return [
                    {
                        "id": "local", "name": "Spark 1", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.1",
                        "fabric_interface": "cx7-local", "interfaces": [],
                    },
                    {
                        "id": "remote-1", "name": "Spark 2", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.2",
                        "fabric_interface": "cx7-remote", "interfaces": [],
                    },
                ]

            async def allocate_port():
                return 8008

            async def create_member(node_id, payload):
                nonlocal entered
                entered += 1
                if entered == 2:
                    both_entered.set()
                await release.wait()
                return {"id": f"container-{node_id}", "status": "running"}

            instance.cluster_nodes = cluster_nodes
            instance._allocate_port = allocate_port
            instance._create_member = create_member

            launch_persisted = asyncio.get_running_loop().create_future()
            task = asyncio.create_task(instance.create_deployment({
                "model": "deepseek-ai/DeepSeek-V4-Flash",
                "engine": "vllm",
                "deployment_mode": "sharded",
                "node_ids": ["local", "remote-1"],
            }, launch_persisted=launch_persisted))
            durable = await asyncio.wait_for(launch_persisted, 1)
            await asyncio.wait_for(both_entered.wait(), 1)

            self.assertIs(durable, instance.deployments[0])
            self.assertEqual(len(instance.deployments[0]["members"]), 2)
            self.assertTrue(all(
                member["status"] == "queued"
                for member in instance.deployments[0]["members"]
            ))
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(len(persisted[0]["members"]), 2)
            self.assertEqual(persisted[0]["api_port"], 8008)

            release.set()
            await task
            self.assertTrue(all(
                member["phase"]["phase"] == "starting"
                for member in instance.deployments[0]["members"]
            ))

    async def test_cluster_logs_show_progress_before_container_exists(self) -> None:
        instance = Manager.__new__(Manager)
        instance.cluster_member_launches = {}
        instance._cluster_launch_update(
            "cluster-test-r0", "pulling_image",
            "Downloading Docker image example/vllm:latest; this can take several minutes",
            model="example/model",
            cluster_member={"deployment_id": "test", "node_id": "local", "rank": 0},
        )

        async def is_managed_container(name):
            return False

        instance.is_managed_container = is_managed_container
        logs = await instance.get_cluster_member_logs("cluster-test-r0")

        self.assertIn("Controller launch progress", logs)
        self.assertIn("Downloading Docker image", logs)
        self.assertIn("Container has not been created yet", logs)

    async def test_cancelled_durable_launch_is_marked_for_reconciliation(self) -> None:
        instance = Manager.__new__(Manager)
        unrelated = {
            "id": "legacy-without-reverse-link",
            "sparkdeck_record_id": None,
            "status": "ready",
            "members": [],
        }
        interrupted = {
            "id": "cluster-1",
            "sparkdeck_record_id": None,
            "status": "launching",
            "members": [{"rank": 0, "phase": {"phase": "queued"}}],
        }
        instance.deployments = [unrelated, interrupted]
        instance._save_deployments = mock.Mock()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def blocked_create(_body, _persisted, identity):
            identity["deployment_id"] = "cluster-1"
            entered.set()
            await release.wait()

        instance._create_deployment = blocked_create
        persisted = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(instance.create_deployment(
            {}, launch_persisted=persisted,
        ))
        await asyncio.wait_for(entered.wait(), 1)

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(unrelated["status"], "ready")
        self.assertEqual(interrupted["status"], "recovering")
        self.assertEqual(
            interrupted["members"][0]["phase"]["phase"],
            "recovering",
        )
        instance._save_deployments.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "stopped before it was accepted"):
            await persisted

    async def test_acceptance_lock_releases_before_slow_launch_finishes(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = []
        entered = []
        first_accept = asyncio.Event()
        first_finish = asyncio.Event()
        second_entered = asyncio.Event()

        async def controlled_create(body, persisted, identity):
            identity["deployment_id"] = body["id"]
            entered.append(body["id"])
            if body["id"] == "first":
                await first_accept.wait()
                persisted.set_result({"id": "first"})
                await first_finish.wait()
            else:
                second_entered.set()
                persisted.set_result({"id": "second"})
            return {"id": body["id"]}

        instance._create_deployment = controlled_create
        first = asyncio.create_task(instance.create_deployment({"id": "first"}))
        await asyncio.sleep(0)
        second = asyncio.create_task(instance.create_deployment({"id": "second"}))
        await asyncio.sleep(0)
        self.assertEqual(entered, ["first"])

        first_accept.set()
        await asyncio.wait_for(second_entered.wait(), 1)
        self.assertEqual(entered, ["first", "second"])
        self.assertFalse(first.done())

        first_finish.set()
        self.assertEqual((await first)["id"], "first")
        self.assertEqual((await second)["id"], "second")

    async def test_concurrent_launches_persist_distinct_auto_ports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = []
            instance.settings = {
                "port_range_start": 8000, "port_range_end": 8001,
                "cluster_fabric_ip": None, "cluster_fabric_interface": None,
            }
            instance.cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "name": "Controller", "online": True,
                "docker_ready": True, "fabric_ip": None,
                "fabric_interface": None, "interfaces": [],
            }])
            instance.client = mock.Mock()
            instance.client.containers.list.return_value = []
            instance._resolved_hf_token = mock.Mock(return_value="")
            both_started = asyncio.Event()
            finish = asyncio.Event()
            payloads = []

            async def create_member(_node_id, payload):
                payloads.append(payload)
                if len(payloads) == 2:
                    both_started.set()
                await finish.wait()
                return {
                    "id": payload["name"], "status": "running",
                    "port": payload["port"], "model_source": "public_repository",
                }

            instance._create_member = create_member
            first = asyncio.create_task(instance.create_deployment({
                "model": "org/first", "deployment_mode": "single",
                "node_ids": ["local"],
            }))
            second = asyncio.create_task(instance.create_deployment({
                "model": "org/second", "deployment_mode": "single",
                "node_ids": ["local"],
            }))
            await asyncio.wait_for(both_started.wait(), 1)

            self.assertEqual(
                sorted(item["api_port"] for item in instance.deployments),
                [8000, 8001],
            )
            finish.set()
            await asyncio.gather(first, second)

    async def test_cluster_logs_preserve_launch_progress_when_docker_is_offline(self) -> None:
        instance = Manager.__new__(Manager)
        instance.cluster_member_launches = {}
        instance._cluster_launch_update(
            "cluster-test-r0", "pulling_image", "Downloading Docker image",
            model="example/model",
            cluster_member={"deployment_id": "test", "node_id": "local", "rank": 0},
        )

        async def is_managed_container(name):
            raise docker.errors.DockerException("daemon offline")

        instance.is_managed_container = is_managed_container
        logs = await instance.get_cluster_member_logs("cluster-test-r0")

        self.assertIn("Controller launch progress", logs)
        self.assertIn("Downloading Docker image", logs)
        self.assertIn("Docker is unavailable: daemon offline", logs)

    async def test_cluster_logs_preserve_progress_on_docker_transport_failure(self) -> None:
        instance = Manager.__new__(Manager)
        instance.cluster_member_launches = {}
        instance._cluster_launch_update(
            "cluster-test-r0", "creating", "Creating the model container",
            model="example/model",
            cluster_member={"deployment_id": "test", "node_id": "local", "rank": 0},
        )

        async def is_managed_container(name):
            raise requests.exceptions.ConnectionError("socket disappeared")

        instance.is_managed_container = is_managed_container
        logs = await instance.get_cluster_member_logs("cluster-test-r0")

        self.assertIn("Controller launch progress", logs)
        self.assertIn("Creating the model container", logs)
        self.assertIn("Docker is unavailable: socket disappeared", logs)

    async def test_combined_logs_fall_back_to_coordinator_status(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "test",
            "members": [{
                "node_id": "remote-1", "node_name": "Spark 2", "rank": 1,
                "container_name": "cluster-test-r1", "status": "queued",
                "phase": {"phase": "queued", "message": "Waiting for image pull"},
            }],
        }]

        async def member_action(member, action):
            raise RuntimeError("older agent has not created the container")

        instance._member_action = member_action
        result = await instance.deployment_logs("test")

        self.assertIn("Coordinator launch status", result["members"][0]["logs"])
        self.assertIn("Waiting for image pull", result["members"][0]["logs"])
        self.assertIn("older agent", result["members"][0]["logs"])
        self.assertIsNone(result["members"][0]["error"])

    async def test_remove_cluster_member_is_idempotent_when_already_absent(self) -> None:
        instance = Manager.__new__(Manager)
        instance.cluster_member_launches = {}

        async def is_managed_container(name):
            return False

        instance.is_managed_container = is_managed_container

        self.assertEqual(
            await instance.remove_cluster_member("missing-member"),
            {"ok": True, "already_absent": True},
        )

    async def test_remove_deployment_accepts_missing_members(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "stale-deployment",
                "status": "error",
                "members": [
                    {"node_id": "local", "container_name": "missing-r0"},
                    {"node_id": "remote-1", "container_name": "missing-r1"},
                ],
            }]

            async def member_action(member, action):
                if member["node_id"] == "local":
                    raise ValueError("cluster member not found")
                raise RuntimeError(
                    'Spark 2 agent error: {"detail":"cluster member not found"}'
                )

            instance._member_action = member_action

            result = await instance.deployment_action("stale-deployment", "remove")

            # Action results report the deployment's status alongside the
            # removal outcome (the deployment was in the "error" state here).
            self.assertEqual(
                result, {"ok": True, "errors": [], "status": "error"},
            )
            self.assertEqual(instance.deployments, [])
            self.assertEqual(json.loads(instance.deployments_path.read_text()), [])

    async def test_remove_orphaned_members_is_locked_and_node_aware(self) -> None:
        instance = Manager.__new__(Manager)
        members = [
            {"node_id": "local", "container_name": "missing-r0"},
            {"node_id": "remote-1", "container_name": "missing-r1"},
        ]
        calls = []

        async def member_action(member, action):
            calls.append((member, action))
            if member["node_id"] == "remote-1":
                raise RuntimeError("Worker agent is offline")
            return {"ok": True}

        instance._member_action = member_action

        result = await instance.remove_orphaned_deployment_members(members)

        self.assertEqual(result, {
            "ok": False, "errors": ["Worker agent is offline"],
        })
        self.assertEqual(calls, [(member, "remove") for member in members])

    async def test_vllm_sharded_launch_generates_coordinated_rank_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings = {
                "cluster_fabric_ip": "169.254.10.1",
                "cluster_fabric_interface": "cx7-local",
            }
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = []
            captured = []

            async def cluster_nodes(local_stats=None):
                return [
                    {
                        "id": "local", "name": "Spark 1", "online": True,
                        "docker_ready": True,
                        "fabric_ip": "169.254.10.1", "fabric_interface": "cx7-local",
                        "interfaces": [],
                    },
                    {
                        "id": "remote-1", "name": "Spark 2", "online": True,
                        "docker_ready": True,
                        "fabric_ip": "169.254.10.2", "fabric_interface": "cx7-remote",
                        "interfaces": [],
                    },
                ]

            async def allocate_port():
                return 8007

            async def create_member(node_id, payload):
                captured.append((node_id, payload))
                return {
                    "id": f"container-{node_id}", "status": "running",
                    "model_source": "public_repository",
                }

            instance.cluster_nodes = cluster_nodes
            instance._allocate_port = allocate_port
            instance._create_member = create_member

            deployment = await instance.create_deployment({
                "model": "deepseek-ai/DeepSeek-V4-Flash",
                "engine": "vllm",
                "shm_size": 64 * 1024 ** 3,
                "infiniband_device": True,
                "environment": {"NCCL_DEBUG": "WARN", "HF_HUB_OFFLINE": "1"},
                "deployment_mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "extra_args": [
                    "--max-model-len", "65536", "--tensor-parallel-size", "4",
                    "--pipeline-parallel-size", "1", "--headless",
                ],
            })

            self.assertEqual(deployment["status"], "starting")
            self.assertEqual(deployment["model_source"], "public_repository")
            self.assertEqual(
                deployment["launch_settings"]["model_source"],
                "public_repository",
            )
            self.assertTrue(all(
                member["model_source"] == "public_repository"
                for member in deployment["members"]
            ))
            self.assertEqual(len(captured), 2)
            self.assertEqual(
                deployment["launch_settings"]["shm_size"], 64 * 1024 ** 3,
            )
            self.assertIs(
                deployment["launch_settings"]["infiniband_device"], True,
            )
            for rank, (node_id, payload) in enumerate(captured):
                args = payload["extra_args"]
                self.assertEqual(args[args.index("--node-rank") + 1], str(rank))
                self.assertEqual(args[args.index("--nnodes") + 1], "2")
                self.assertEqual(args[args.index("--tensor-parallel-size") + 1], "4")
                self.assertEqual(args[args.index("--pipeline-parallel-size") + 1], "1")
                self.assertEqual(args[args.index("--master-addr") + 1], "169.254.10.1")
                self.assertEqual("--headless" in args, rank > 0)
                self.assertEqual(args.count("--enable-prompt-tokens-details"), 1)
                self.assertEqual(args.count("--tensor-parallel-size"), 1)
                self.assertEqual(args.count("--pipeline-parallel-size"), 1)
                self.assertEqual(payload["cluster_member"]["fabric_interface"],
                                 "cx7-local" if node_id == "local" else "cx7-remote")
                self.assertEqual(payload["environment"], {
                    "NCCL_DEBUG": "WARN", "HF_HUB_OFFLINE": "1",
                })
                self.assertEqual(payload["shm_size"], 64 * 1024 ** 3)
                self.assertIs(payload["infiniband_device"], True)

    async def test_vllm_sharded_launch_uses_first_remote_node_as_coordinator(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings = {
                "cluster_fabric_ip": "169.254.10.1",
                "cluster_fabric_interface": "cx7-local",
            }
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = []
            captured = []

            async def cluster_nodes(local_stats=None):
                return [
                    {
                        "id": "local", "name": "Controller", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.1",
                        "fabric_interface": "cx7-local", "interfaces": [],
                    },
                    {
                        "id": "remote-3", "name": "Node 3", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.3",
                        "fabric_interface": "cx7-node-3", "interfaces": [],
                    },
                    {
                        "id": "remote-4", "name": "Node 4", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.4",
                        "fabric_interface": "cx7-node-4", "interfaces": [],
                    },
                ]

            async def create_member(node_id, payload):
                captured.append((node_id, payload))
                return {
                    "id": f"container-{node_id}", "status": "running",
                    "port": 8100 if node_id == "remote-3" else None,
                    "model_source": "public_repository",
                }

            instance.cluster_nodes = cluster_nodes
            instance._create_member = create_member

            deployment = await instance.create_deployment({
                "model": "org/remote-model",
                "engine": "vllm",
                "deployment_mode": "sharded",
                "node_ids": ["remote-3", "remote-4"],
                "extra_args": ["--tensor-parallel-size", "2"],
            })

            self.assertEqual(deployment["node_ids"], ["remote-3", "remote-4"])
            self.assertEqual([node_id for node_id, _ in captured], ["remote-3", "remote-4"])
            for rank, (_, payload) in enumerate(captured):
                args = payload["extra_args"]
                self.assertEqual(args[args.index("--node-rank") + 1], str(rank))
                self.assertEqual(args[args.index("--master-addr") + 1], "169.254.10.3")
            self.assertEqual(captured[0][1]["cluster_member"]["fabric_interface"], "cx7-node-3")

    def test_vllm_prompt_token_details_flag_is_idempotent_and_overridable(self) -> None:
        self.assertEqual(
            Manager._with_vllm_prompt_token_details(["--max-model-len", "1024"]),
            ["--max-model-len", "1024", "--enable-prompt-tokens-details"],
        )
        self.assertEqual(
            Manager._with_vllm_prompt_token_details([
                "--enable-prompt-tokens-details",
            ]),
            ["--enable-prompt-tokens-details"],
        )
        self.assertEqual(
            Manager._with_vllm_prompt_token_details([
                "--no-enable-prompt-tokens-details",
            ]),
            ["--no-enable-prompt-tokens-details"],
        )

    def test_saved_vllm_deployments_are_migrated_for_cache_reporting(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [
            {
                "engine": "vllm",
                "settings_dirty": False,
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": ["--max-model-len", "1024"],
                },
            },
            {
                "engine": "sglang",
                "settings_dirty": False,
                "launch_settings": {"engine": "sglang", "extra_args": []},
            },
        ]

        self.assertTrue(instance._migrate_vllm_prompt_token_details())
        self.assertIn(
            "--enable-prompt-tokens-details",
            instance.deployments[0]["launch_settings"]["extra_args"],
        )
        self.assertTrue(instance.deployments[0]["settings_dirty"])
        self.assertEqual(
            instance.deployments[1]["launch_settings"]["extra_args"], []
        )
        self.assertFalse(instance._migrate_vllm_prompt_token_details())

    async def test_vllm_sharded_launch_rejects_invalid_explicit_parallelism(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {
            "cluster_fabric_ip": "169.254.10.1",
            "cluster_fabric_interface": "cx7-local",
        }
        instance.deployments = []

        async def cluster_nodes(local_stats=None):
            return [
                {
                    "id": "local", "name": "Spark 1", "online": True,
                    "docker_ready": True, "fabric_ip": "169.254.10.1",
                    "fabric_interface": "cx7-local", "interfaces": [],
                },
                {
                    "id": "remote-1", "name": "Spark 2", "online": True,
                    "docker_ready": True, "fabric_ip": "169.254.10.2",
                    "fabric_interface": "cx7-remote", "interfaces": [],
                },
            ]

        instance.cluster_nodes = cluster_nodes

        for tp, pp in ((3, 1), (0, 2)):
            with self.subTest(tp=tp, pp=pp):
                with self.assertRaisesRegex(
                    ValueError, "whole number of ranks per selected node|must be positive"
                ):
                    await instance.create_deployment({
                        "model": "example/Model",
                        "engine": "vllm",
                        "deployment_mode": "sharded",
                        "node_ids": ["local", "remote-1"],
                        "extra_args": [
                            "--tensor-parallel-size", str(tp),
                            "--pipeline-parallel-size", str(pp),
                        ],
                    })

        self.assertEqual(instance.deployments, [])

    async def test_vllm_sharded_launch_rejects_layout_beyond_node_gpus(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {
            "cluster_fabric_ip": "169.254.10.1",
            "cluster_fabric_interface": "cx7-local",
        }
        instance.deployments = []
        inventories = [[{"name": "GB10"}], []]

        async def cluster_nodes(local_stats=None):
            return [
                {
                    "id": "local", "name": "Spark 1", "online": True,
                    "docker_ready": True, "fabric_ip": "169.254.10.1",
                    "fabric_interface": "cx7-local", "interfaces": [],
                    "stats": {"gpus": inventories[0]},
                },
                {
                    "id": "remote-1", "name": "Spark 2", "online": True,
                    "docker_ready": True, "fabric_ip": "169.254.10.2",
                    "fabric_interface": "cx7-remote", "interfaces": [],
                    "stats": {"gpus": inventories[1]},
                },
            ]

        instance.cluster_nodes = cluster_nodes

        for gpus in ([[{"name": "GB10"}], [{"name": "GB10"}]], [[], []]):
            with self.subTest(gpus=gpus):
                inventories[:] = gpus
                with self.assertRaisesRegex(ValueError, "GPU"):
                    await instance.create_deployment({
                        "model": "example/Model",
                        "engine": "vllm",
                        "deployment_mode": "sharded",
                        "node_ids": ["local", "remote-1"],
                        "extra_args": [
                            "--tensor-parallel-size", "4",
                            "--pipeline-parallel-size", "1",
                        ],
                    })

        self.assertEqual(instance.deployments, [])

    async def test_vllm_single_host_parallelism_validates_local_gpu_ranks(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {}
        instance.deployments = []
        local_gpus = [{"name": f"GPU {index}"} for index in range(8)]

        async def cluster_nodes(local_stats=None):
            return [{
                "id": "local", "name": "GPU server", "online": True,
                "docker_ready": True, "interfaces": [],
                "stats": {"gpus": local_gpus},
            }]

        instance.cluster_nodes = cluster_nodes
        instance._allocate_port = mock.AsyncMock(return_value=8000)

        plan = await instance._preflight_deployment_launch({
            "model": "example/Model",
            "engine": "vllm",
            "deployment_mode": "single",
            "node_ids": ["local"],
            "extra_args": ["--tensor-parallel-size", "8"],
        })
        self.assertEqual(plan["node_ids"], ["local"])

        local_gpus.pop()
        with self.assertRaisesRegex(ValueError, "8 GPU.*not enough devices"):
            await instance._preflight_deployment_launch({
                "model": "example/Model",
                "engine": "vllm",
                "deployment_mode": "single",
                "node_ids": ["local"],
                "extra_args": ["--tensor-parallel-size", "8"],
            })

    async def test_sglang_parallelism_preserves_world_size_across_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings = {
                "cluster_fabric_ip": "169.254.10.1",
                "cluster_fabric_interface": "cx7-local",
            }
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = []
            captured = []
            inventories = {
                "local": [{"name": f"GPU {index}"} for index in range(8)],
                "remote-1": [{"name": f"GPU {index}"} for index in range(4)],
            }

            async def cluster_nodes(local_stats=None):
                return [
                    {
                        "id": "local", "name": "Spark 1", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.1",
                        "fabric_interface": "cx7-local", "interfaces": [],
                        "stats": {"gpus": inventories["local"]},
                    },
                    {
                        "id": "remote-1", "name": "Spark 2", "online": True,
                        "docker_ready": True, "fabric_ip": "169.254.10.2",
                        "fabric_interface": "cx7-remote", "interfaces": [],
                        "stats": {"gpus": inventories["remote-1"]},
                    },
                ]

            async def allocate_port():
                return 8008

            async def create_member(node_id, payload):
                captured.append((node_id, payload))
                return {
                    "id": f"container-{node_id}", "status": "running",
                    "model_source": "public_repository",
                }

            instance.cluster_nodes = cluster_nodes
            instance._allocate_port = allocate_port
            instance._create_member = create_member

            single = await instance._preflight_deployment_launch({
                "model": "org/model", "engine": "sglang",
                "deployment_mode": "single", "node_ids": ["local"],
                "sg_tp_size": 8,
            })
            self.assertEqual(single["body"]["sg_tp_size"], 8)
            inventories["local"].pop()
            with self.assertRaisesRegex(ValueError, "8 GPU.*not enough devices"):
                await instance._preflight_deployment_launch({
                    "model": "org/model", "engine": "sglang",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "sg_tp_size": 8,
                })
            inventories["local"] = [
                {"name": f"GPU {index}"} for index in range(4)
            ]

            deployment = await instance.create_deployment({
                "model": "org/model", "engine": "sglang",
                "deployment_mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "sg_tp_size": 8,
            })

            self.assertEqual(deployment["launch_settings"]["sg_tp_size"], 8)
            contract = instance.recipe_deployment_contract(
                deployment["launch_settings"],
            )
            self.assertEqual(contract["required_node_count"], 2)
            self.assertEqual(contract["tensor_parallel_size"], 8)
            self.assertEqual(len(captured), 2)
            for rank, (_, payload) in enumerate(captured):
                self.assertEqual(payload["sg_tp_size"], 8)
                self.assertEqual(
                    payload["extra_args"][
                        payload["extra_args"].index("--nnodes") + 1
                    ],
                    "2",
                )
                self.assertEqual(
                    payload["extra_args"][
                        payload["extra_args"].index("--node-rank") + 1
                    ],
                    str(rank),
                )

            inventories["remote-1"].pop()
            with self.assertRaisesRegex(ValueError, "4 GPU.*not enough devices"):
                await instance._preflight_deployment_launch({
                    "model": "org/model", "engine": "sglang",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "sg_tp_size": 8,
                })

            with self.assertRaisesRegex(ValueError, "divide evenly"):
                await instance._preflight_deployment_launch({
                    "model": "org/model", "engine": "sglang",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "sg_tp_size": 7,
                })

    def test_stopped_deployment_launch_settings_are_saved_and_marked_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "Old name",
                "model": "example/Old",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "api_port": 8000,
                "members": [],
            }]

            updated = instance.update_deployment_settings("deployment-1", {
                "deployment_name": "Faster cluster",
                "model": "example/New",
                "engine": "vllm",
                "deployment_mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "extra_args": [
                    "--max-model-len", "131072",
                    "--max-cudagraph-capture-size", "72",
                    "--tensor-parallel-size", "2",
                    "--pipeline-parallel-size", "1",
                ],
                "image": "example/vllm:test",
                "runtime_file_mounts": [{"source": "/opt/patch.py", "target": "/opt/vllm/patch.py"}],
                "launch_controls": {
                    "context_window": 131072,
                    "max_cudagraph_capture_size": 12,
                    "tensor_parallel_size": 4,
                    "pipeline_parallel_size": 1,
                },
            })

            self.assertTrue(updated["settings_dirty"])
            self.assertEqual(json.loads(instance.deployments_path.read_text())[0]["launch_settings"]["runtime_file_mounts"], [{"source": "/opt/patch.py", "target": "/opt/vllm/patch.py"}])
            self.assertEqual(updated["name"], "Faster cluster")
            self.assertEqual(updated["launch_settings"]["port"], 8000)
            self.assertEqual(
                instance._cli_option(
                    updated["launch_settings"]["extra_args"],
                    {"--max-model-len", "--max-model-length"}, int,
                ),
                131072,
            )
            self.assertEqual(
                instance._cli_option(
                    updated["launch_settings"]["extra_args"],
                    {"--max-cudagraph-capture-size"}, int,
                ),
                12,
            )
            self.assertEqual(
                instance._cli_option(
                    updated["launch_settings"]["extra_args"],
                    {"--tensor-parallel-size", "-tp"}, int,
                ),
                4,
            )
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(persisted[0]["launch_settings"]["image"], "example/vllm:test")
            self.assertEqual(
                instance._cli_option(
                    persisted[0]["launch_settings"]["extra_args"],
                    {"--max-cudagraph-capture-size"}, int,
                ),
                12,
            )

    def test_stopped_update_without_parallel_controls_preserves_topology(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "api_port": 8000,
                "members": [],
                "launch_settings": {
                    "deployment_name": "cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "port": 8000,
                    "extra_args": [
                        "--tensor-parallel-size", "2",
                        "--pipeline-parallel-size", "1",
                    ],
                },
            }]

            # A client that omits the TP/PP keys (e.g. an older frontend)
            # updates only what it sent instead of clearing the layout.
            updated = instance.update_deployment_settings("deployment-1", {
                "launch_controls": {"max_concurrency": 8},
            })

            args = updated["launch_settings"]["extra_args"]
            self.assertEqual(
                instance._cli_option(
                    args, {"--tensor-parallel-size", "-tp"}, int,
                ),
                2,
            )
            self.assertEqual(
                instance._cli_option(args, {"--max-num-seqs"}, int), 8,
            )

    def test_stopped_update_trims_saved_nodes_to_parallel_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1", "remote-2", "remote-3"],
                "status": "stopped",
                "api_port": 8000,
                "members": [],
                "launch_settings": {
                    "deployment_name": "cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1", "remote-2", "remote-3"],
                    "port": 8000,
                    "extra_args": [
                        "--tensor-parallel-size", "4",
                        "--pipeline-parallel-size", "1",
                    ],
                },
            }]

            # TP 4 -> 2 on a four-node deployment: the saved topology is cut
            # down to the first TP x PP nodes instead of failing validation.
            updated = instance.update_deployment_settings("deployment-1", {
                "launch_controls": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
            })

            self.assertEqual(updated["node_ids"], ["local", "remote-1"])
            self.assertEqual(
                updated["launch_settings"]["node_ids"], ["local", "remote-1"],
            )
            args = updated["launch_settings"]["extra_args"]
            self.assertEqual(
                instance._cli_option(
                    args, {"--tensor-parallel-size", "-tp"}, int,
                ),
                2,
            )
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(persisted[0]["node_ids"], ["local", "remote-1"])

    def test_stopped_update_keeps_saved_nodes_for_larger_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "api_port": 8000,
                "members": [],
                "launch_settings": {
                    "deployment_name": "cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "port": 8000,
                    "extra_args": [
                        "--tensor-parallel-size", "2",
                        "--pipeline-parallel-size", "1",
                    ],
                },
            }]

            # TP 2 -> 3 needs more nodes than saved; the save is allowed and
            # placement is deferred to the start-time node selection.
            updated = instance.update_deployment_settings("deployment-1", {
                "launch_controls": {
                    "tensor_parallel_size": 3,
                    "pipeline_parallel_size": 1,
                },
            })

            self.assertEqual(updated["node_ids"], ["local", "remote-1"])
            args = updated["launch_settings"]["extra_args"]
            self.assertEqual(
                instance._cli_option(
                    args, {"--tensor-parallel-size", "-tp"}, int,
                ),
                3,
            )

    def test_stopped_update_rejects_degenerate_sharded_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "api_port": 8000,
                "members": [],
                "launch_settings": {
                    "deployment_name": "cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "port": 8000,
                    "extra_args": [
                        "--tensor-parallel-size", "2",
                        "--pipeline-parallel-size", "1",
                    ],
                },
            }]

            # A sharded deployment cannot shrink to a single rank.
            with self.assertRaisesRegex(ValueError, "whole number of ranks"):
                instance.update_deployment_settings("deployment-1", {
                    "extra_args": ["--tensor-parallel-size", "1"],
                })

    def test_cluster_launch_controls_parse_and_round_trip_dspark_flags(self) -> None:
        instance = Manager.__new__(Manager)
        args = [
            "--max-model-len", "500000",
            "--max-num-seqs", "12",
            "--kv-cache-dtype", "nvfp4_ds_mla",
            "--max-cudagraph-capture-size", "72",
            "--max-num-batched-tokens", "8192",
            "--tensor-parallel-size", "2",
            "--pipeline-parallel-size", "1",
            "--default-chat-template-kwargs", '{"thinking":true,"tools":true}',
            "--speculative-config",
            '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","custom":true}',
            "--image-specific-flag", "kept",
        ]

        parsed = instance._deployment_launch_controls({
            "engine": "vllm", "extra_args": args,
        })

        self.assertEqual(parsed["context_window"], 500000)
        self.assertEqual(parsed["max_concurrency"], 12)
        self.assertEqual(parsed["kv_cache_dtype"], "nvfp4_ds_mla")
        self.assertEqual(parsed["thinking_mode"], "enabled")
        self.assertEqual(parsed["speculative_method"], "dspark")
        self.assertEqual(parsed["draft_sample_method"], "probabilistic")
        self.assertEqual(parsed["dspark_num_speculative_tokens"], 5)
        self.assertEqual(parsed["max_cudagraph_capture_size"], 72)
        self.assertEqual(parsed["max_num_batched_tokens"], 8192)
        self.assertEqual(parsed["tensor_parallel_size"], 2)
        self.assertEqual(parsed["pipeline_parallel_size"], 1)

        updated = instance._apply_deployment_launch_controls(
            args,
            "vllm",
            {
                "context_window": 262144,
                "max_concurrency": 8,
                "kv_cache_dtype": "fp8_per_token_head",
                "thinking_mode": "disabled",
                "speculative_method": "mtp",
                "draft_sample_method": "greedy",
                "dspark_num_speculative_tokens": 3,
                "max_cudagraph_capture_size": 48,
                "max_num_batched_tokens": 4096,
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
            },
        )

        self.assertEqual(
            instance._cli_option(updated, {"--max-model-len"}, int), 262144
        )
        self.assertEqual(instance._cli_option(updated, {"--max-num-seqs"}, int), 8)
        self.assertEqual(
            instance._cli_option(updated, {"--kv-cache-dtype"}),
            "fp8_per_token_head",
        )
        self.assertEqual(
            instance._cli_option(updated, {"--max-cudagraph-capture-size"}, int), 48
        )
        self.assertEqual(
            instance._cli_option(updated, {"--max-num-batched-tokens"}, int), 4096
        )
        self.assertEqual(
            instance._cli_option(updated, {"--tensor-parallel-size", "-tp"}, int), 4
        )
        self.assertEqual(
            instance._cli_option(updated, {"--pipeline-parallel-size", "-pp"}, int), 1
        )
        speculative = json.loads(
            instance._cli_option(updated, {"--speculative-config"})
        )
        self.assertEqual(speculative["num_speculative_tokens"], 3)
        self.assertEqual(speculative["method"], "mtp")
        self.assertEqual(speculative["draft_sample_method"], "greedy")
        self.assertTrue(speculative["custom"])
        template = json.loads(
            instance._cli_option(updated, {"--default-chat-template-kwargs"})
        )
        self.assertFalse(template["thinking"])
        self.assertTrue(template["tools"])
        self.assertEqual(
            instance._cli_option(updated, {"--image-specific-flag"}), "kept"
        )

    def test_launch_controls_edit_environment_backed_speculative_config(self) -> None:
        instance = Manager.__new__(Manager)
        args = [
            "--speculative-config", "${SPECULATIVE_CONFIG}",
            "--enable-prefix-caching",
        ]
        environment = {
            "SPECULATIVE_CONFIG": (
                '{"method":"dspark","num_speculative_tokens":5,'
                '"draft_sample_method":"greedy","custom":true}'
            ),
        }

        parsed = instance._deployment_launch_controls({
            "engine": "vllm",
            "extra_args": args,
            "environment": environment,
        })
        self.assertEqual(parsed["speculative_method"], "dspark")
        self.assertEqual(parsed["draft_sample_method"], "greedy")
        self.assertEqual(parsed["dspark_num_speculative_tokens"], 5)

        updated = instance._apply_deployment_launch_controls(
            args,
            "vllm",
            {
                "speculative_method": "dspark",
                "draft_sample_method": "probabilistic",
                "dspark_num_speculative_tokens": 7,
            },
            environment,
        )

        self.assertEqual(
            instance._cli_option(updated, {"--speculative-config"}),
            "${SPECULATIVE_CONFIG}",
        )
        speculative = json.loads(environment["SPECULATIVE_CONFIG"])
        self.assertEqual(speculative["method"], "dspark")
        self.assertEqual(speculative["draft_sample_method"], "probabilistic")
        self.assertEqual(speculative["num_speculative_tokens"], 7)
        self.assertTrue(speculative["custom"])

    def test_launch_controls_create_missing_environment_backed_speculative_config(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"default_gpu_memory_utilization": 0.9}
        args = ["--speculative-config", "${SPECULATIVE_CONFIG}"]
        environment = {}

        updated = instance._apply_deployment_launch_controls(
            args,
            "vllm",
            {
                "speculative_method": "dspark",
                "draft_sample_method": "probabilistic",
                "dspark_num_speculative_tokens": 5,
            },
            environment,
        )

        self.assertEqual(
            instance._cli_option(updated, {"--speculative-config"}),
            "${SPECULATIVE_CONFIG}",
        )
        self.assertEqual(json.loads(environment["SPECULATIVE_CONFIG"]), {
            "method": "dspark",
            "draft_sample_method": "probabilistic",
            "num_speculative_tokens": 5,
        })

        preview = instance.preview_runtime_flags(
            args,
            "vllm",
            {
                "speculative_method": "dspark",
                "draft_sample_method": "probabilistic",
                "dspark_num_speculative_tokens": 5,
            },
            {},
            managed=True,
        )
        self.assertNotIn("${SPECULATIVE_CONFIG}", preview["command_flags"])
        self.assertIn("--enable-prompt-tokens-details", preview["flags"])
        self.assertEqual(
            json.loads(instance._cli_option(preview["flags"], {"--speculative-config"})),
            {
                "method": "dspark",
                "draft_sample_method": "probabilistic",
                "num_speculative_tokens": 5,
            },
        )

    def test_runtime_flags_preview_includes_generated_sglang_controls(self) -> None:
        instance = Manager.__new__(Manager)

        preview = instance.preview_runtime_flags(
            ["--max-total-tokens", "999", "--enable-metrics"],
            "sglang",
            {"context_window": 120000, "max_concurrency": 10},
            {},
            sg_tp_size=2,
            sg_mem_fraction=0.85,
        )

        self.assertEqual(
            preview["flags"],
            [
                "--tp-size", "2",
                "--context-length", "120000",
                "--mem-fraction-static", "0.85",
                "--max-running-requests", "10",
                "--max-total-tokens", "999",
                "--enable-metrics",
            ],
        )
        self.assertEqual(preview["flags"].count("--max-total-tokens"), 1)
        self.assertNotIn("2400000", preview["flags"])

    def test_sglang_runtime_controls_generate_token_limit_only_without_explicit_value(self) -> None:
        instance = Manager.__new__(Manager)
        flags = instance._with_sglang_runtime_controls([], 120000, 10, 2, 0.85)
        self.assertEqual(instance._cli_option(flags, {"--max-total-tokens"}), "2400000")
        self.assertEqual(flags.count("--max-total-tokens"), 1)
        for raw in (["--max-total-tokens", "1000000"], ["--max-total-tokens=1000000"]):
            with self.subTest(raw=raw):
                flags = instance._with_sglang_runtime_controls(raw, 262144, 10, 2, 0.825)
                self.assertEqual(instance._cli_option(flags, {"--max-total-tokens"}), "1000000")
                self.assertNotIn("5242880", flags)

    def test_sglang_runtime_controls_preserve_standalone_token_limit(self) -> None:
        instance = Manager.__new__(Manager)

        flags = instance._with_sglang_runtime_controls(
            ["--max-total-tokens", "999", "--enable-metrics"],
            None, None, None, None,
        )

        self.assertEqual(
            flags, ["--max-total-tokens", "999", "--enable-metrics"],
        )

    def test_sglang_launch_controls_parse_and_round_trip(self) -> None:
        instance = Manager.__new__(Manager)
        args = [
            "--mem-fraction-static", "0.88",
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-draft-tokens", "6",
            "--cuda-graph-max-bs", "160",
            "--chunked-prefill-size", "8192",
            "--image-specific-flag", "kept",
        ]

        parsed = instance._deployment_launch_controls({
            "engine": "sglang", "extra_args": args,
        })

        self.assertEqual(parsed["sg_speculative_num_draft_tokens"], 6)
        self.assertEqual(parsed["sg_cuda_graph_max_bs"], 160)
        self.assertEqual(parsed["sg_chunked_prefill_size"], 8192)
        # vLLM-only controls do not map onto SGLang flags.
        self.assertIsNone(parsed["dspark_num_speculative_tokens"])
        self.assertIsNone(parsed["max_cudagraph_capture_size"])
        self.assertIsNone(parsed["max_num_batched_tokens"])

        updated = instance._apply_deployment_launch_controls(
            args,
            "sglang",
            {
                "sg_speculative_num_draft_tokens": 4,
                "sg_cuda_graph_max_bs": 96,
                "sg_chunked_prefill_size": 4096,
            },
        )

        self.assertEqual(
            instance._cli_option(updated, {"--speculative-num-draft-tokens"}, int), 4
        )
        self.assertEqual(
            instance._cli_option(updated, {"--cuda-graph-max-bs"}, int), 96
        )
        self.assertEqual(
            instance._cli_option(updated, {"--chunked-prefill-size"}, int), 4096
        )
        self.assertEqual(
            instance._cli_option(updated, {"--speculative-algorithm"}), "NEXTN"
        )
        self.assertEqual(
            instance._cli_option(updated, {"--image-specific-flag"}), "kept"
        )

        cleared = instance._apply_deployment_launch_controls(
            updated,
            "sglang",
            {
                "sg_speculative_num_draft_tokens": None,
                "sg_cuda_graph_max_bs": None,
                "sg_chunked_prefill_size": None,
            },
        )
        self.assertNotIn("--speculative-num-draft-tokens", cleared)
        self.assertNotIn("--cuda-graph-max-bs", cleared)
        self.assertNotIn("--chunked-prefill-size", cleared)

        # An absent key leaves the current flag untouched.
        untouched = instance._apply_deployment_launch_controls(
            args, "sglang", {},
        )
        self.assertEqual(
            instance._cli_option(untouched, {"--cuda-graph-max-bs"}, int), 160
        )

    def test_sglang_launch_controls_stay_out_of_other_engines(self) -> None:
        instance = Manager.__new__(Manager)
        args = [
            "--speculative-num-draft-tokens", "6",
            "--cuda-graph-max-bs", "160",
            "--chunked-prefill-size", "8192",
        ]

        # The SGLang controls are not parsed for vLLM or llama.cpp settings.
        for engine in ("vllm", "llama.cpp"):
            parsed = instance._deployment_launch_controls({
                "engine": engine, "extra_args": args,
            })
            self.assertIsNone(parsed["sg_speculative_num_draft_tokens"])
            self.assertIsNone(parsed["sg_cuda_graph_max_bs"])
            self.assertIsNone(parsed["sg_chunked_prefill_size"])

        # Applying the SGLang controls to a vLLM argv leaves it untouched.
        unchanged = instance._apply_deployment_launch_controls(
            args,
            "vllm",
            {
                "sg_speculative_num_draft_tokens": 4,
                "sg_cuda_graph_max_bs": 96,
                "sg_chunked_prefill_size": 4096,
            },
        )
        self.assertEqual(unchanged, args)

        # Invalid values are rejected with the shared positive-int message.
        with self.assertRaisesRegex(ValueError, "positive integer"):
            instance._apply_deployment_launch_controls(
                args, "sglang", {"sg_chunked_prefill_size": 0},
            )

    def test_sglang_launch_controls_flow_into_runtime_flags_preview(self) -> None:
        instance = Manager.__new__(Manager)

        preview = instance.preview_runtime_flags(
            ["--enable-metrics"],
            "sglang",
            {
                "sg_speculative_num_draft_tokens": 6,
                "sg_cuda_graph_max_bs": 160,
                "sg_chunked_prefill_size": 8192,
            },
            {},
        )

        self.assertEqual(
            instance._cli_option(
                preview["flags"], {"--speculative-num-draft-tokens"}, int
            ),
            6,
        )
        self.assertEqual(
            instance._cli_option(preview["flags"], {"--cuda-graph-max-bs"}, int), 160
        )
        self.assertEqual(
            instance._cli_option(preview["flags"], {"--chunked-prefill-size"}, int),
            8192,
        )
        self.assertIn("--enable-metrics", preview["flags"])

    def test_managed_vllm_preview_includes_launch_defaults_and_identity(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"default_gpu_memory_utilization": 0.91}

        preview = instance.preview_runtime_flags(
            ["--enable-prefix-caching"], "vllm", {}, {}, managed=True,
            model_revision="rev-123", quantization="awq", dtype="bfloat16",
        )

        self.assertEqual(
            instance._cli_option(preview["flags"], {"--gpu-memory-utilization"}),
            "0.91",
        )
        self.assertEqual(
            instance._cli_option(preview["flags"], {"--revision"}), "rev-123",
        )
        self.assertEqual(
            instance._cli_option(preview["flags"], {"--quantization"}), "awq",
        )
        self.assertEqual(
            instance._cli_option(preview["flags"], {"--dtype"}), "bfloat16",
        )

    def test_submitted_empty_controls_remove_missing_speculative_environment(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)

        updated = instance._apply_deployment_launch_controls(
            ["--speculative-config", "${SPECULATIVE_CONFIG}"],
            "vllm",
            {
                "context_window": 65536,
                "speculative_method": None,
                "draft_sample_method": None,
                "dspark_num_speculative_tokens": None,
            },
            {},
        )

        self.assertNotIn("--speculative-config", updated)
        self.assertEqual(
            instance._cli_option(updated, {"--max-model-len"}), "65536",
        )

    def test_launch_controls_reject_invalid_environment_backed_speculative_config(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        args = ["--speculative-config", "${SPECULATIVE_CONFIG}"]

        with self.assertRaisesRegex(
            ValueError, "environment variable SPECULATIVE_CONFIG must contain valid JSON",
        ):
            instance._apply_deployment_launch_controls(
                args,
                "vllm",
                {"speculative_method": "dspark"},
                {"SPECULATIVE_CONFIG": "not-json"},
            )

    def test_launch_controls_reject_fractional_parallel_sizes(self) -> None:
        instance = Manager.__new__(Manager)

        with self.assertRaisesRegex(ValueError, "positive integer"):
            instance._apply_deployment_launch_controls(
                [], "vllm", {"tensor_parallel_size": 1.5},
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            instance._apply_deployment_launch_controls(
                [], "vllm", {"pipeline_parallel_size": 2.5},
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            instance._apply_deployment_launch_controls(
                [], "vllm", {"tensor_parallel_size": True},
            )

    def test_vllm_capacity_log_parser_extracts_safe_full_context_limit(self) -> None:
        reports = Manager._parse_vllm_capacity_log("""
            GPU KV cache size: 2,288,000 tokens
            Maximum concurrency for 400,000 tokens per request: 5.72x
        """)

        self.assertEqual(reports, [{
            "context_tokens": 400_000,
            "maximum_concurrency": 5.72,
            "safe_concurrency": 5,
            "gpu_kv_cache_tokens": 2_288_000,
        }])

    async def test_capacity_tick_records_safe_configuration_without_redeploy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.settings = {"vllm_auto_adjust_concurrency": True}
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "model": "example/Model",
                "engine": "vllm",
                "status": "starting",
                "members": [{"rank": 0}],
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": [
                        "--max-model-len", "400000", "--max-num-seqs", "5",
                    ],
                },
            }
            instance.deployments = [deployment]
            instance._deployment_capacity_reports = mock.AsyncMock(return_value=[
                {"rank": 0, "context_tokens": 400_000,
                 "maximum_concurrency": 5.72, "safe_concurrency": 5,
                 "gpu_kv_cache_tokens": 2_288_000},
            ])
            instance._auto_reduce_vllm_concurrency = mock.AsyncMock()

            await instance._deployment_capacity_tick()

            instance._auto_reduce_vllm_concurrency.assert_not_awaited()
            self.assertEqual(deployment["kv_capacity"]["status"], "within_limit")
            self.assertEqual(
                deployment["kv_capacity"]["reports"][0]["gpu_kv_cache_tokens"],
                2_288_000,
            )

    async def test_capacity_tick_ignores_report_for_another_context_length(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"vllm_auto_adjust_concurrency": True}
        deployment = {
            "id": "deployment-1",
            "engine": "vllm",
            "status": "starting",
            "members": [{"rank": 0}],
            "launch_settings": {
                "engine": "vllm",
                "extra_args": [
                    "--max-model-len", "400000", "--max-num-seqs", "6",
                ],
            },
        }
        instance.deployments = [deployment]
        instance._deployment_capacity_reports = mock.AsyncMock(return_value=[
            {"rank": 0, "context_tokens": 131_072,
             "maximum_concurrency": 2.5, "safe_concurrency": 2,
             "gpu_kv_cache_tokens": 327_680},
        ])
        instance._auto_reduce_vllm_concurrency = mock.AsyncMock()

        await instance._deployment_capacity_tick()

        instance._auto_reduce_vllm_concurrency.assert_not_awaited()
        self.assertNotIn("kv_capacity", deployment)

    async def test_capacity_tick_uses_lowest_rank_and_requests_redeploy(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"vllm_auto_adjust_concurrency": True}
        deployment = {
            "id": "deployment-1",
            "engine": "vllm",
            "status": "starting",
            "members": [{"rank": 0}, {"rank": 1}],
            "launch_settings": {
                "engine": "vllm",
                "extra_args": [
                    "--max-model-len", "400000", "--max-num-seqs", "6",
                ],
            },
        }
        instance.deployments = [deployment]
        instance._deployment_capacity_reports = mock.AsyncMock(return_value=[
            {"rank": 0, "context_tokens": 400_000,
             "maximum_concurrency": 5.72, "safe_concurrency": 5},
            {"rank": 1, "context_tokens": 400_000,
             "maximum_concurrency": 4.98, "safe_concurrency": 4},
        ])
        instance._auto_reduce_vllm_concurrency = mock.AsyncMock()

        await instance._deployment_capacity_tick()

        args = instance._auto_reduce_vllm_concurrency.await_args.args
        self.assertEqual(args[0], "deployment-1")
        self.assertEqual(args[1], 4)
        self.assertEqual(args[2]["maximum_concurrency"], 4.98)

    async def test_capacity_reports_deep_scans_old_deployment_only_once(self) -> None:
        instance = Manager.__new__(Manager)
        deployment = {
            "id": "deployment-1",
            "members": [{"rank": 0, "node_id": "local"}],
        }
        calls = []

        async def member_action(member, action, **kwargs):
            tail = kwargs["log_tail"]
            calls.append(tail)
            if tail == 100_000:
                return {"logs": """
                    GPU KV cache size: 1,229,206 tokens
                    Maximum concurrency for 420,000 tokens per request: 2.93x
                """}
            return {"logs": "recent runtime output"}

        instance._member_action = member_action

        first = await instance._deployment_capacity_reports(deployment)
        second = await instance._deployment_capacity_reports(deployment)

        self.assertEqual(calls, [3000, 100_000, 3000])
        self.assertEqual(first[0]["safe_concurrency"], 2)
        self.assertEqual(first[0]["gpu_kv_cache_tokens"], 1_229_206)
        self.assertEqual(second, [])

    async def test_capacity_redeploy_guard_delays_model_resolution(self) -> None:
        instance = Manager.__new__(Manager)
        instance._capacity_redeploying_models = {"served-model"}
        container = {
            "name": "rank-0",
            "model": "example/Model",
            "served_models": ["served-model"],
            "status": "running",
        }
        instance.list_containers = mock.AsyncMock(return_value=[container])
        instance._check_ready = mock.AsyncMock(return_value=True)
        instance._mark_active = mock.Mock()
        instance._sparkrun_targets = mock.AsyncMock(return_value={})

        resolving = asyncio.create_task(
            instance._resolve_vllm_target("served-model")
        )
        await asyncio.sleep(0.01)

        self.assertFalse(resolving.done())
        instance.list_containers.assert_not_awaited()
        instance._capacity_redeploying_models.clear()
        resolved = await asyncio.wait_for(resolving, timeout=1)

        self.assertIs(resolved, container)
        instance.list_containers.assert_awaited_once()

    async def test_capacity_redeploy_stops_all_ranks_and_saves_lower_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._deployment_action_lock = asyncio.Lock()
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "model": "example/Model",
                "engine": "vllm",
                "status": "starting",
                "settings_dirty": False,
                "members": [
                    {"rank": 0, "node_id": "local", "container_name": "rank-0"},
                    {"rank": 1, "node_id": "remote", "container_name": "rank-1"},
                ],
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": [
                        "--max-model-len", "400000", "--max-num-seqs", "6",
                    ],
                },
            }
            instance.deployments = [deployment]
            actions = []

            async def member_action(member, action, **kwargs):
                self.assertIn(
                    "example/Model", instance._capacity_redeploying_models
                )
                self.assertIn(
                    "served-model", instance._capacity_redeploying_models
                )
                actions.append((action, member["rank"]))
                return {"ok": True}

            replacement = {"id": "deployment-2"}
            instance._member_action = member_action
            instance.list_containers = mock.AsyncMock(return_value=[{
                "name": "rank-0",
                "model": "example/Model",
                "served_models": ["served-model"],
            }])
            instance.cluster_nodes = mock.AsyncMock(return_value=[
                {"id": "local", "online": True, "docker_ready": True},
                {"id": "remote", "online": True, "docker_ready": True},
            ])
            instance._deployment_action_locked = mock.AsyncMock(return_value={
                "ok": True, "deployment": replacement,
            })
            observation = {
                "maximum_concurrency": 4.98,
                "safe_concurrency": 4,
            }

            await instance._auto_reduce_vllm_concurrency(
                "deployment-1", 4, observation,
            )

            controls = instance._deployment_launch_controls(
                deployment["launch_settings"]
            )
            self.assertEqual(controls["max_concurrency"], 4)
            self.assertEqual(actions, [("stop", 0), ("stop", 1)])
            instance._deployment_action_locked.assert_awaited_once_with(
                "deployment-1", "start"
            )
            self.assertEqual(
                replacement["auto_concurrency_adjustment"]["from"], 6
            )
            self.assertEqual(
                replacement["auto_concurrency_adjustment"]["to"], 4
            )
            self.assertEqual(
                replacement["kv_capacity"]["status"], "awaiting_recheck"
            )
            self.assertEqual(instance._capacity_redeploying_models, set())

    async def test_capacity_redeploy_does_not_restart_after_partial_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._deployment_action_lock = asyncio.Lock()
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "engine": "vllm",
                "status": "starting",
                "members": [
                    {"rank": 0, "node_id": "local", "container_name": "rank-0"},
                    {"rank": 1, "node_id": "remote", "container_name": "rank-1"},
                ],
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": [
                        "--max-model-len", "400000", "--max-num-seqs", "6",
                    ],
                },
            }
            instance.deployments = [deployment]

            async def member_action(member, action, **kwargs):
                if member["rank"] == 1:
                    raise RuntimeError("node unavailable")
                return {"ok": True}

            instance._member_action = member_action
            instance.cluster_nodes = mock.AsyncMock(return_value=[
                {"id": "local", "online": True, "docker_ready": True},
                {"id": "remote", "online": True, "docker_ready": True},
            ])
            instance._deployment_action_locked = mock.AsyncMock()

            await instance._auto_reduce_vllm_concurrency(
                "deployment-1", 4, {
                    "maximum_concurrency": 4.98,
                    "safe_concurrency": 4,
                },
            )

            instance._deployment_action_locked.assert_not_awaited()
            self.assertEqual(deployment["status"], "error")
            self.assertIn("no rank was restarted", deployment["error"])

    async def test_capacity_redeploy_skips_retired_replica(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._deployment_action_lock = asyncio.Lock()
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "model": "example/Model",
                "engine": "vllm",
                "status": "starting",
                "members": [
                    {"rank": 0, "node_id": "local", "container_name": "rank-0",
                     "desired_state": "running"},
                    # Retired by node removal: a stop here would raise
                    # "remote node not found" and used to abort the rebuild.
                    {"rank": 1, "node_id": "remote-1", "container_name": "rank-1",
                     "desired_state": "stopped", "status": "stopped"},
                ],
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": [
                        "--max-model-len", "400000", "--max-num-seqs", "6",
                    ],
                },
            }
            instance.deployments = [deployment]
            actions = []

            async def member_action(member, action, **kwargs):
                actions.append((action, member["rank"]))
                if member["node_id"] == "remote-1":
                    raise ValueError("remote node not found")
                return {"ok": True}

            instance._member_action = member_action
            instance.list_containers = mock.AsyncMock(return_value=[])
            instance.cluster_nodes = mock.AsyncMock(return_value=[
                {"id": "local", "online": True, "docker_ready": True},
            ])
            replacement = {"id": "deployment-2"}
            instance._deployment_action_locked = mock.AsyncMock(return_value={
                "ok": True, "deployment": replacement,
            })

            await instance._auto_reduce_vllm_concurrency(
                "deployment-1", 4, {
                    "maximum_concurrency": 4.98,
                    "safe_concurrency": 4,
                },
            )

            self.assertEqual(actions, [("stop", 0)])
            instance._deployment_action_locked.assert_awaited_once_with(
                "deployment-1", "start"
            )
            # The rebuild ran to completion: no stop failure was recorded.
            self.assertIsNone(deployment.get("error"))

    async def test_capacity_redeploy_defers_when_survivor_node_offline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._deployment_action_lock = asyncio.Lock()
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "engine": "vllm",
                "status": "starting",
                "members": [
                    {"rank": 0, "node_id": "node-a", "container_name": "rank-0",
                     "desired_state": "running"},
                    {"rank": 1, "node_id": "remote-1", "container_name": "rank-1",
                     "desired_state": "stopped", "status": "stopped"},
                ],
                "launch_settings": {
                    "engine": "vllm",
                    "extra_args": [
                        "--max-model-len", "400000", "--max-num-seqs", "6",
                    ],
                },
            }
            instance.deployments = [deployment]
            actions = []

            async def member_action(member, action, **kwargs):
                actions.append((action, member["rank"]))
                return {"ok": True}

            instance._member_action = member_action
            instance.cluster_nodes = mock.AsyncMock(return_value=[
                {"id": "node-a", "online": False, "docker_ready": True},
            ])
            instance._deployment_action_locked = mock.AsyncMock()

            await instance._auto_reduce_vllm_concurrency(
                "deployment-1", 4, {
                    "maximum_concurrency": 4.98,
                    "safe_concurrency": 4,
                },
            )

            # The offline survivor would not come back up after the teardown,
            # so nothing is stopped and the tick simply retries later.
            self.assertEqual(actions, [])
            instance._deployment_action_locked.assert_not_awaited()
            self.assertEqual(deployment["status"], "starting")
            self.assertNotIn("kv_capacity", deployment)

    def test_running_deployment_settings_cannot_be_changed(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1", "status": "ready", "members": [],
        }]

        with self.assertRaisesRegex(ValueError, "stop the cluster"):
            instance.update_deployment_settings("deployment-1", {"model": "example/New"})

    async def test_running_deployment_pricing_can_be_changed_without_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "model": "example/Model",
                "status": "ready",
                "settings_dirty": False,
                "launch_settings": {"model": "example/Model"},
            }]

            result = await instance.update_deployment_pricing("deployment-1", {
                "input_cost_per_1m": 1.25,
                "cache_cost_per_1m": 0.1,
                "output_cost_per_1m": 3.5,
            })

            self.assertTrue(result["ok"])
            self.assertFalse(instance.deployments[0]["settings_dirty"])
            saved = json.loads(instance.deployments_path.read_text())[0]
            self.assertEqual(saved["launch_settings"]["input_cost_per_1m"], 1.25)
            self.assertEqual(saved["launch_settings"]["cache_cost_per_1m"], 0.1)
            self.assertEqual(saved["launch_settings"]["output_cost_per_1m"], 3.5)

    def test_variant_tag_ignores_kv_cache_dtype(self) -> None:
        # Two launches of the same model usually agree on the KV cache dtype
        # (explicitly or via the engine default), so it must not split the
        # stats key. Weight precision flags still tag the variant.
        self.assertEqual(
            Manager._variant_from_cmd(
                ["--kv-cache-dtype", "fp8", "--max-model-len", "4096"],
            ),
            "",
        )
        self.assertEqual(
            Manager._variant_from_cmd(
                ["--dtype", "float16", "--kv-cache-dtype", "fp8"],
            ),
            "float16",
        )
        self.assertEqual(
            Manager._variant_from_cmd(
                ["--quantization", "awq", "--kv-cache-dtype", "auto"],
            ),
            "awq",
        )

    def test_stopped_variant_edit_migrates_pricing_identity_and_rates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.unsloth_settings = {}
            instance.deployments = [{
                "id": "deployment-1",
                "name": "Vision",
                "model": "org/model",
                "engine": "vllm",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "pricing_model_key": "org/model [nvfp4_ds_mla]",
                "pricing": {
                    "input_cost_per_1m": 1.25,
                    "cache_cost_per_1m": 0.1,
                    "output_cost_per_1m": 3.5,
                },
                "launch_settings": {
                    "deployment_name": "Vision",
                    "model": "org/model",
                    "engine": "vllm",
                    "deployment_mode": "single",
                    "node_ids": ["local"],
                    "extra_args": ["--dtype", "nvfp4_ds_mla"],
                    "input_cost_per_1m": 1.25,
                    "cache_cost_per_1m": 0.1,
                    "output_cost_per_1m": 3.5,
                },
            }]

            updated = instance.update_deployment_settings("deployment-1", {
                "extra_args": ["--dtype", "fp8"],
            })

            self.assertEqual(updated["pricing_model_key"], "org/model [fp8]")
            self.assertEqual(updated["pricing"], {
                "input_cost_per_1m": 1.25,
                "cache_cost_per_1m": 0.1,
                "output_cost_per_1m": 3.5,
            })
            self.assertEqual(
                instance._deployment_pricing(
                    updated["launch_settings"],
                ),
                updated["pricing"],
            )
            self.assertEqual(
                instance._usage_member_pricing("org/model [fp8]")["deployment_id"],
                "deployment-1",
            )
            self.assertIsNone(
                instance._usage_member_pricing(
                    "org/model [nvfp4_ds_mla]",
                )["deployment_id"]
            )
            cost = instance.calculate_cost("org/model [fp8]", {
                "input": 1_000_000, "cached": 0, "output": 1_000_000,
            })
            self.assertEqual(cost["input_cost_per_1m"], 1.25)
            self.assertEqual(cost["output_cost_per_1m"], 3.5)
            persisted = json.loads(instance.deployments_path.read_text())[0]
            self.assertEqual(persisted["pricing_model_key"], "org/model [fp8]")

    def test_stopped_priced_edit_rejects_conflicting_target_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.unsloth_settings = {}
            moving = {
                "id": "moving",
                "name": "Moving",
                "model": "org/model",
                "engine": "vllm",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "pricing_model_key": "org/model [nvfp4_ds_mla]",
                "launch_settings": {
                    "deployment_name": "Moving",
                    "model": "org/model",
                    "engine": "vllm",
                    "deployment_mode": "single",
                    "node_ids": ["local"],
                    "extra_args": ["--dtype", "nvfp4_ds_mla"],
                    "input_cost_per_1m": 1.25,
                    "cache_cost_per_1m": 0.1,
                    "output_cost_per_1m": 3.5,
                },
            }
            occupied = {
                "id": "occupied",
                "model": "org/model",
                "status": "stopped",
                "pricing_model_key": "org/model [fp8]",
                "launch_settings": {
                    "model": "org/model",
                    "extra_args": ["--dtype", "fp8"],
                    "input_cost_per_1m": 2.0,
                    "cache_cost_per_1m": 0.2,
                    "output_cost_per_1m": 4.0,
                },
            }
            instance.deployments = [moving, occupied]

            with self.assertRaisesRegex(
                ValueError, "already owned.*different recorded rates",
            ):
                instance.update_deployment_settings("moving", {
                    "extra_args": ["--dtype", "fp8"],
                })

            self.assertEqual(moving["pricing_model_key"], "org/model [nvfp4_ds_mla]")
            self.assertEqual(moving["launch_settings"]["extra_args"], [
                "--dtype", "nvfp4_ds_mla",
            ])
            self.assertEqual(
                instance._usage_member_pricing("org/model [fp8]")["deployment_id"],
                "occupied",
            )

    async def test_pricing_recovers_full_legacy_launch_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1", "name": "Legacy", "model": "org/model",
                "engine": "vllm", "mode": "single", "node_ids": ["local"],
                "api_port": 8123, "launch_settings": None,
            }]
            instance.list_containers = mock.AsyncMock(return_value=[{
                "deployment_id": "deployment-1", "rank": 0,
                "image": "vllm/image:tag", "stats_key": "org/model [awq]",
                "load_settings": {
                    "command_flags": "--max-model-len 400000 --quantization awq",
                    "gpu_memory_utilization": 0.8,
                },
            }])

            await instance.update_deployment_pricing(
                "deployment-1", {"output_cost_per_1m": 2.5}
            )

            saved = instance.deployments[0]
            self.assertEqual(saved["launch_settings"]["image"], "vllm/image:tag")
            self.assertIn("--max-model-len", saved["launch_settings"]["extra_args"])
            self.assertEqual(saved["pricing_model_key"], "org/model [awq]")

    def test_running_deployment_can_be_renamed_without_dirtying_launch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-1",
                "name": "example/Model",
                "model": "example/Model",
                "status": "ready",
                "settings_dirty": False,
                "launch_settings": {
                    "deployment_name": "example/Model",
                    "model": "example/Model",
                },
                "members": [],
            }]

            updated = instance.update_deployment_alias(
                "deployment-1", "Production reasoning"
            )

            self.assertEqual(updated["name"], "Production reasoning")
            self.assertEqual(
                updated["launch_settings"]["deployment_name"],
                "Production reasoning",
            )
            self.assertFalse(updated["settings_dirty"])
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(persisted[0]["name"], "Production reasoning")

    async def test_starting_dirty_deployment_rebuilds_every_rank(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Editable cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "sharded",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "settings_dirty": True,
                "members": [
                    {"node_id": "local", "container_name": "old-r0"},
                    {"node_id": "remote-1", "container_name": "old-r1"},
                ],
                "launch_settings": {
                    "deployment_name": "Editable cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "extra_args": ["--tensor-parallel-size", "2"],
                    "port": 8000,
                },
            }
            instance.deployments = [old]
            removed = []
            launched = []

            async def member_action(member, action, **kwargs):
                removed.append((member["container_name"], action))
                return {"ok": True}

            async def create_deployment(body):
                launched.append(body)
                replacement = {
                    "id": "deployment-new", "status": "starting", "members": [],
                }
                instance.deployments.append(replacement)
                return replacement

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            instance.create_deployment = create_deployment

            result = await instance.deployment_action("deployment-old", "start")

            self.assertTrue(result["ok"])
            self.assertEqual(removed, [("old-r0", "remove"), ("old-r1", "remove")])
            self.assertEqual(launched[0]["port"], 8000)
            self.assertEqual([d["id"] for d in instance.deployments], ["deployment-new"])

    async def test_starting_deployment_with_drifted_environment_recreates_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Drifted cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "settings_dirty": False,
                "members": [{"node_id": "local", "container_name": "old-r0"}],
                "launch_settings": {
                    "deployment_name": "Drifted cluster",
                    "model": "example/Model",
                    "engine": "vllm",
                    "deployment_mode": "single",
                    "node_ids": ["local"],
                    "extra_args": [],
                    "environment": {"VLLM_CACHE_ROOT": "/cache/vllm"},
                    "port": 8000,
                },
            }
            instance.deployments = [old]
            removed = []
            launched = []

            async def member_action(member, action, **kwargs):
                removed.append((member["container_name"], action))
                return {"ok": True}

            async def create_deployment(body):
                launched.append(body)
                replacement = {
                    "id": "deployment-new", "status": "starting", "members": [],
                }
                instance.deployments.append(replacement)
                return replacement

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            instance.create_deployment = create_deployment
            instance._deployment_environment_drift = mock.AsyncMock(return_value={
                "old-r0": ["missing:VLLM_CACHE_ROOT"],
            })

            result = await instance.deployment_action("deployment-old", "start")

            self.assertTrue(result["ok"])
            self.assertEqual(removed, [("old-r0", "remove")])
            self.assertEqual(len(launched), 1)
            self.assertEqual(
                instance._deployment_environment_drift.await_count, 1,
            )
            self.assertIn("old-r0", old["status_message"] or "")
            self.assertIn(
                "Recreated containers", result["deployment"]["status_message"],
            )
            self.assertEqual(
                [d["id"] for d in instance.deployments], ["deployment-new"],
            )

    async def test_relocation_preserves_only_reused_strata_volume_pairs(self) -> None:
        """A Strata volume is keyed by (record id, rank). A relocation must
        preserve it only for the (node, rank) pairs the replacement
        recreates; unmatched pairs are unreachable afterwards and their
        volumes must be reclaimed instead of leaked."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Strata cluster",
                "model": "org/model",
                "engine": "strata",
                "mode": "replicated",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "settings_dirty": False,
                "sparkdeck_record_id": "record-7",
                "members": [
                    {"node_id": "local", "rank": 0, "container_name": "old-r0"},
                    {"node_id": "remote-1", "rank": 1, "container_name": "old-r1"},
                ],
                "launch_settings": {
                    "deployment_name": "Strata cluster",
                    "model": "org/model",
                    "engine": "strata",
                    "deployment_mode": "replicated",
                    "node_ids": ["local", "remote-1"],
                    "extra_args": [],
                    "sparkdeck_record_id": "record-7",
                },
            }
            instance.deployments = [old]
            removed = []

            async def member_action(member, action, **kwargs):
                removed.append((
                    member["container_name"], action,
                    kwargs.get("preserve_strata_volumes"),
                ))
                return {"ok": True}

            async def create_deployment(body):
                replacement = {
                    "id": "deployment-new", "status": "starting", "members": [],
                }
                instance.deployments.append(replacement)
                return replacement

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            instance.create_deployment = create_deployment

            result = await instance.deployment_action(
                "deployment-old", "start", ["local", "remote-2"],
            )

            self.assertTrue(result["ok"])
            # Rank 0 still lands on the local node and reuses its prepared
            # volume; rank 1 moves to remote-2, so remote-1's pack is
            # unreachable and is reclaimed with the removal.
            self.assertEqual(
                removed,
                [("old-r0", "remove", True), ("old-r1", "remove", False)],
            )

    async def test_aborted_relocation_reclaims_the_removed_members_volume(self) -> None:
        """When one member is removed and preserved but another removal
        fails, the relaunch aborts; the removed member's container no longer
        carries its volume key, so the preserved volume must be reclaimed
        now or it is unreachable forever."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Strata cluster",
                "model": "org/model",
                "engine": "strata",
                "mode": "replicated",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "settings_dirty": False,
                "sparkdeck_record_id": "record-7",
                "members": [
                    {"node_id": "local", "rank": 0, "container_name": "old-r0"},
                    {"node_id": "remote-1", "rank": 1, "container_name": "old-r1"},
                ],
                "launch_settings": {
                    "deployment_name": "Strata cluster",
                    "model": "org/model",
                    "engine": "strata",
                    "deployment_mode": "replicated",
                    "node_ids": ["local", "remote-1"],
                    "extra_args": [],
                    "sparkdeck_record_id": "record-7",
                },
            }
            instance.deployments = [old]

            async def member_action(member, action, **kwargs):
                if member["container_name"] == "old-r1":
                    raise RuntimeError("Worker agent is offline")
                return {"ok": True}

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})
            instance.prune_strata_member_volumes = prune

            result = await instance.deployment_action(
                "deployment-old", "start", ["local", "remote-2"],
            )

            self.assertFalse(result["ok"])
            prune.assert_awaited_once_with("record-7", [("local", 0)])

    async def test_aborted_relocation_reclaims_an_already_absent_members_volume(self) -> None:
        """A 404 removal is a completed removal: the container's labels are
        gone, so an abort must reclaim that member's volume too."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Strata cluster",
                "model": "org/model",
                "engine": "strata",
                "mode": "replicated",
                "node_ids": ["local", "remote-1"],
                "status": "stopped",
                "settings_dirty": False,
                "sparkdeck_record_id": "record-7",
                "members": [
                    {"node_id": "local", "rank": 0, "container_name": "old-r0"},
                    {"node_id": "remote-1", "rank": 1, "container_name": "old-r1"},
                ],
                "launch_settings": {
                    "deployment_name": "Strata cluster",
                    "model": "org/model",
                    "engine": "strata",
                    "deployment_mode": "replicated",
                    "node_ids": ["local", "remote-1"],
                    "extra_args": [],
                    "sparkdeck_record_id": "record-7",
                },
            }
            instance.deployments = [old]

            async def member_action(member, action, **kwargs):
                if member["container_name"] == "old-r0":
                    # The container was removed outside SparkDeck; its
                    # prepared volume is still on the node with no labels
                    # left to address it.
                    raise ValueError("cluster member not found")
                raise RuntimeError("member removal was rejected")

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})
            instance.prune_strata_member_volumes = prune

            result = await instance.deployment_action(
                "deployment-old", "start", ["local", "remote-2"],
            )

            self.assertFalse(result["ok"])
            prune.assert_awaited_once_with("record-7", [("local", 0)])

    async def test_failed_strata_replacement_reclaims_the_preserved_volumes(self) -> None:
        """After the old members are removed and before the replacement
        creates any container, a launch failure leaves the preserved volumes
        with nothing left to address them; the intended placement must
        reclaim them."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            old = {
                "id": "deployment-old",
                "name": "Strata cluster",
                "model": "org/model",
                "engine": "strata",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "settings_dirty": False,
                "sparkdeck_record_id": "record-7",
                "members": [
                    {"node_id": "local", "rank": 0, "container_name": "old-r0"},
                ],
                "launch_settings": {
                    "deployment_name": "Strata cluster",
                    "model": "org/model",
                    "engine": "strata",
                    "deployment_mode": "single",
                    "node_ids": ["local"],
                    "extra_args": [],
                    "sparkdeck_record_id": "record-7",
                },
            }
            instance.deployments = [old]
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})

            async def member_action(member, action, **kwargs):
                return {"ok": True}

            async def create_deployment(body):
                raise RuntimeError("node rejected the replacement")

            instance._member_action = member_action
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})
            instance.create_deployment = create_deployment
            instance.prune_strata_record_volumes = prune

            with self.assertRaisesRegex(RuntimeError, "node rejected"):
                await instance.deployment_action(
                    "deployment-old", "start", ["local"],
                )

            prune.assert_awaited_once_with("record-7", ["local"])

    async def test_starting_deployment_skips_recreation_when_environment_matches(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "name": "Stable cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "settings_dirty": False,
                "members": [{"node_id": "local", "container_name": "rank-0"}],
                "launch_settings": {
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                    "environment": {"VLLM_CACHE_ROOT": "/cache/vllm"},
                },
            }
            instance.deployments = [deployment]
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock()
            instance._deployment_environment_drift = mock.AsyncMock(return_value=None)

            result = await instance.deployment_action("deployment-1", "start")

            self.assertTrue(result["ok"])
            instance._member_action.assert_awaited_once_with(
                deployment["members"][0], "start",
            )
            instance.create_deployment.assert_not_awaited()
            self.assertEqual(deployment["status"], "starting")
            self.assertIsNone(deployment.get("status_message"))

    async def test_environment_drift_degrades_to_plain_start_when_unavailable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-1",
                "name": "Offline cluster",
                "model": "example/Model",
                "engine": "vllm",
                "mode": "single",
                "node_ids": ["local"],
                "status": "stopped",
                "settings_dirty": False,
                "members": [{"node_id": "local", "container_name": "rank-0"}],
                "launch_settings": {
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                    "environment": {"VLLM_CACHE_ROOT": "/cache/vllm"},
                },
            }
            instance.deployments = [deployment]
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock()
            instance._deployment_environment_drift = mock.AsyncMock(
                side_effect=RuntimeError("docker unavailable"),
            )

            result = await instance.deployment_action("deployment-1", "start")

            self.assertTrue(result["ok"])
            instance._member_action.assert_awaited_once_with(
                deployment["members"][0], "start",
            )
            instance.create_deployment.assert_not_awaited()

    async def test_deployment_environment_drift_aggregates_member_reports(self) -> None:
        instance = Manager.__new__(Manager)
        deployment = {
            "id": "deployment-1",
            "engine": "vllm",
            "members": [
                {"node_id": "local", "container_name": "rank-0"},
                {"node_id": "worker-1", "container_name": "rank-1"},
            ],
            "launch_settings": {
                "engine": "vllm",
                "environment": {"VLLM_CACHE_ROOT": "/cache/vllm"},
            },
        }

        async def local_drift(name, expected):
            self.assertEqual(expected, {"VLLM_CACHE_ROOT": "/cache/vllm"})
            return {"ok": False, "missing": ["VLLM_CACHE_ROOT"], "changed": []}

        instance.container_environment_drift = local_drift
        instance.node_registry = mock.Mock()
        instance.node_registry.request = mock.AsyncMock(
            return_value={"ok": True, "missing": [], "changed": []}
        )

        drifted = await instance._deployment_environment_drift(deployment)

        self.assertEqual(drifted, {"rank-0": ["missing:VLLM_CACHE_ROOT"]})
        instance.node_registry.request.assert_awaited_once_with(
            "worker-1", "POST",
            "/api/agent/containers/rank-1/environment/check",
            json_body={"environment": {"VLLM_CACHE_ROOT": "/cache/vllm"}},
            timeout=60,
        )

        # One unreachable member degrades the whole check so start keeps its
        # plain docker-start behavior.
        instance.node_registry.request = mock.AsyncMock(
            side_effect=RuntimeError("node offline"),
        )
        self.assertIsNone(await instance._deployment_environment_drift(deployment))

    async def test_deployment_environment_drift_ignores_non_vllm_and_empty_settings(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        for deployment in (
            {"engine": "sglang", "members": [], "launch_settings": {
                "engine": "sglang", "environment": {"ANY": "1"},
            }},
            {"engine": "vllm", "members": [], "launch_settings": {
                "engine": "vllm", "environment": {},
            }},
            {"engine": "vllm", "members": [], "launch_settings": None},
        ):
            self.assertIsNone(
                await instance._deployment_environment_drift(deployment),
            )

    async def test_container_environment_drift_compares_only_expected_names(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        container = mock.Mock()
        container.attrs = {
            "Config": {"Env": ["VLLM_CACHE_ROOT=/cache/vllm", "PATH=/usr/bin"]},
        }
        instance.client = mock.Mock()
        instance.client.containers.get.return_value = container

        self.assertEqual(
            await instance.container_environment_drift(
                "rank-0", {"VLLM_CACHE_ROOT": "/cache/vllm"},
            ),
            {"ok": True, "missing": [], "changed": []},
        )
        self.assertEqual(
            await instance.container_environment_drift(
                "rank-0",
                {"VLLM_CACHE_ROOT": "/cache/vllm", "NCCL_NET": "IB"},
            ),
            {"ok": False, "missing": ["NCCL_NET"], "changed": []},
        )
        self.assertEqual(
            await instance.container_environment_drift(
                "rank-0",
                {"VLLM_CACHE_ROOT": "/other", "NCCL_NET": "IB"},
            ),
            {"ok": False, "missing": ["NCCL_NET"], "changed": ["VLLM_CACHE_ROOT"]},
        )
        instance.client.containers.get.assert_called_with("rank-0")

        with self.assertRaisesRegex(ValueError, "environment must be an object"):
            await instance.container_environment_drift("rank-0", {"A": 1})
        instance.client.containers.get.side_effect = docker.errors.NotFound(
            "gone"
        )
        with self.assertRaisesRegex(ValueError, "not found"):
            await instance.container_environment_drift(
                "rank-0", {"VLLM_CACHE_ROOT": "/cache/vllm"},
            )

    async def test_sanitized_malformed_deployment_cannot_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "deployment-bad", "name": "Unsafe", "model": "example/Model",
                "engine": "vllm", "mode": "single", "node_ids": ["local"],
                "status": "error", "settings_dirty": True,
                "error": PERSISTED_DEPLOYMENT_ARGS_ERROR,
                "launch_settings_error": PERSISTED_DEPLOYMENT_ARGS_ERROR,
                "members": [{"node_id": "local", "container_name": "old-r0"}],
                "launch_settings": {
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                },
            }
            instance.deployments = [deployment]
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock()

            stopped = await instance.deployment_action("deployment-bad", "stop")
            with self.assertRaisesRegex(ValueError, "edit extra_args"):
                await instance.deployment_action("deployment-bad", "start")

            self.assertTrue(stopped["ok"])
            instance._member_action.assert_awaited_once_with(
                deployment["members"][0], "stop",
            )
            instance.create_deployment.assert_not_awaited()
            self.assertEqual(deployment["status"], "stopped")
            self.assertEqual(
                deployment["launch_settings_error"],
                PERSISTED_DEPLOYMENT_ARGS_ERROR,
            )

    async def test_explicit_extra_args_repair_allows_dirty_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-bad", "name": "Unsafe", "model": "example/Model",
                "engine": "vllm", "mode": "single", "node_ids": ["local"],
                "status": "error", "settings_dirty": True,
                "error": PERSISTED_DEPLOYMENT_ARGS_ERROR,
                "launch_settings_error": PERSISTED_DEPLOYMENT_ARGS_ERROR,
                "members": [],
                "launch_settings": {
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                },
            }]

            with self.assertRaisesRegex(ValueError, "explicitly repaired"):
                instance.update_deployment_settings(
                    "deployment-bad", {"deployment_name": "Still unsafe"},
                )
            with self.assertRaisesRegex(ValueError, "explicitly repaired"):
                instance.update_deployment_settings(
                    "deployment-bad", {"extra_args": None},
                )
            updated = instance.update_deployment_settings(
                "deployment-bad", {"extra_args": ["--max-model-len", "8192"]},
            )

            self.assertEqual(updated["status"], "stopped")
            self.assertNotIn("launch_settings_error", updated)
            self.assertIsNone(updated["error"])
            self.assertIn("--max-model-len", updated["launch_settings"]["extra_args"])
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertNotIn("launch_settings_error", persisted[0])

            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance._preflight_deployment_launch = mock.AsyncMock(return_value={})

            async def create_deployment(body):
                replacement = {
                    "id": "deployment-new", "status": "starting", "members": [],
                }
                instance.deployments.append(replacement)
                return replacement

            instance.create_deployment = mock.AsyncMock(side_effect=create_deployment)
            result = await instance.deployment_action("deployment-bad", "start")

            self.assertTrue(result["ok"])
            instance.create_deployment.assert_awaited_once()
            launch_body = instance.create_deployment.await_args.args[0]
            self.assertIn("--max-model-len", launch_body["extra_args"])
            self.assertEqual(
                [deployment["id"] for deployment in instance.deployments],
                ["deployment-new"],
            )

    async def test_relaunch_preflight_preserves_ranks_when_worker_has_no_fabric_ip(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.settings = {
                "cluster_fabric_ip": "169.254.10.1",
                "cluster_fabric_interface": "cx7-local",
            }
            old = {
                "id": "deployment-old", "name": "Sharded model",
                "model": "example/Model", "engine": "vllm",
                "mode": "sharded", "node_ids": ["local", "remote-1"],
                "status": "stopped", "settings_dirty": False,
                "members": [
                    {"node_id": "local", "container_name": "old-r0", "rank": 0},
                    {"node_id": "remote-1", "container_name": "old-r1", "rank": 1},
                ],
                "launch_settings": {
                    "deployment_name": "Sharded model",
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "sharded",
                    "node_ids": ["local", "remote-1"],
                    "extra_args": ["--tensor-parallel-size", "2"],
                    "port": 8000,
                },
            }
            instance.deployments = [old]
            instance.cluster_nodes = mock.AsyncMock(return_value=[
                {
                    "id": "local", "name": "Controller", "online": True,
                    "docker_ready": True, "fabric_ip": "169.254.10.1",
                    "fabric_interface": "cx7-local", "interfaces": [],
                },
                {
                    "id": "remote-1", "name": "Worker without fabric",
                    "online": True, "docker_ready": True,
                    "fabric_ip": None, "fabric_interface": None,
                    "interfaces": [],
                },
            ])
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock()
            instance.client = mock.Mock()
            instance.client.containers.list.return_value = []

            with self.assertRaisesRegex(
                ValueError, "could not determine fabric IP for Worker without fabric",
            ):
                await instance.deployment_action(
                    "deployment-old", "start",
                    node_ids=["local", "remote-1"],
                )

            instance._member_action.assert_not_awaited()
            instance.create_deployment.assert_not_awaited()
            self.assertEqual(instance.deployments, [old])
            self.assertEqual(
                [member["container_name"] for member in old["members"]],
                ["old-r0", "old-r1"],
            )
            self.assertEqual(old["status"], "stopped")

    async def test_relaunch_preflight_reuses_only_replaced_deployments_port(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {
            "port_range_start": 8000,
            "port_range_end": 8001,
            "cluster_fabric_ip": None,
            "cluster_fabric_interface": None,
        }
        instance.cluster_nodes = mock.AsyncMock(return_value=[{
            "id": "local", "name": "Controller", "online": True,
            "docker_ready": True, "fabric_ip": None,
            "fabric_interface": None, "interfaces": [],
        }])

        replaced = mock.Mock()
        replaced.labels = {DEPLOYMENT_LABEL: "deployment-old"}
        replaced.ports = {"8000/tcp": [{"HostPort": "8000"}]}
        replaced.status = "exited"
        unrelated = mock.Mock()
        unrelated.labels = {DEPLOYMENT_LABEL: "deployment-other"}
        unrelated.ports = {"8001/tcp": [{"HostPort": "8001"}]}
        unrelated.status = "running"
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = [replaced, unrelated]
        launch_body = {
            "model": "example/Model", "engine": "vllm",
            "deployment_mode": "single", "node_ids": ["local"],
        }

        with self.assertRaisesRegex(
            RuntimeError, "No available ports in configured range",
        ):
            await instance._preflight_deployment_launch(launch_body)

        plan = await instance._preflight_deployment_launch(
            launch_body, exclude_deployment_id="deployment-old",
        )

        self.assertEqual(plan["local_port"], 8000)

    async def test_invalid_environment_is_rejected_before_launch_persistence(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = []

        with self.assertRaisesRegex(ValueError, "managed by SparkDeck"):
            await instance.create_deployment({
                "model": "example/Model", "engine": "vllm",
                "environment": {"HF_TOKEN": "secret"},
            })

        self.assertEqual(instance.deployments, [])

    async def test_relaunch_preflight_allows_fixed_port_owned_by_old_rank(
        self,
    ) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {
            "port_range_start": 8000,
            "port_range_end": 8000,
            "cluster_fabric_ip": None,
            "cluster_fabric_interface": None,
        }
        instance.cluster_nodes = mock.AsyncMock(return_value=[{
            "id": "local", "name": "Controller", "online": True,
            "docker_ready": True, "fabric_ip": None,
            "fabric_interface": None, "interfaces": [],
        }])
        replaced = mock.Mock()
        replaced.labels = {DEPLOYMENT_LABEL: "deployment-old"}
        replaced.ports = {"8000/tcp": [{"HostPort": "8000"}]}
        replaced.status = "exited"
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = [replaced]
        launch_body = {
            "model": "example/Model", "engine": "vllm",
            "deployment_mode": "single", "node_ids": ["local"],
            "port": 8000,
        }

        with self.assertRaisesRegex(RuntimeError, "Port 8000 is already in use"):
            await instance._preflight_deployment_launch(launch_body)

        plan = await instance._preflight_deployment_launch(
            launch_body, exclude_deployment_id="deployment-old",
        )

        self.assertEqual(plan["local_port"], 8000)

    async def test_persisted_launch_reserves_port_before_container_exists(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = [{
            "id": "accepted", "status": "launching", "api_port": 8000,
            "members": [{"node_id": "local", "port": 8000}],
        }]
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        self.assertEqual(await instance._allocate_port(), 8001)
        with self.assertRaisesRegex(RuntimeError, "Port 8000 is already in use"):
            await instance._validate_available_port(8000)
        self.assertEqual(
            await instance._validate_available_port(
                8000, exclude_deployment_id="accepted",
            ),
            8000,
        )
        instance.deployments = [{
            "id": "failed", "status": "error", "api_port": 8000,
            "members": [{"node_id": "local", "port": 8000}],
        }]
        self.assertEqual(await instance._allocate_port(), 8000)

    async def test_remote_only_api_port_does_not_reserve_controller_port(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8000}
        instance.deployments = [{
            "id": "remote-only", "status": "starting", "api_port": 8000,
            "members": [{"node_id": "remote-1", "port": 8000}],
        }]
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        self.assertEqual(await instance._allocate_port(), 8000)
        self.assertEqual(await instance._validate_available_port(8000), 8000)

    async def test_remote_primary_api_port_does_not_mask_local_member_port(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = [{
            "id": "remote-primary", "status": "starting", "api_port": 8000,
            "members": [
                {"node_id": "remote-1", "rank": 0, "port": 8000},
                {"node_id": "local", "rank": 1, "port": 8001},
            ],
        }]
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        self.assertEqual(await instance._allocate_port(), 8000)
        with self.assertRaisesRegex(RuntimeError, "Port 8001 is already in use"):
            await instance._validate_available_port(8001)

    async def test_malformed_primary_rank_falls_back_to_member_order(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = [{
            "id": "legacy", "status": "starting", "api_port": 8000,
            "members": [
                {"node_id": "remote-1", "rank": "corrupt", "port": 8000},
                {"node_id": "local", "rank": 1, "port": 8001},
            ],
        }]
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        self.assertEqual(await instance._allocate_port(), 8000)
        with self.assertRaisesRegex(RuntimeError, "Port 8001 is already in use"):
            await instance._validate_available_port(8001)

    async def test_corrupt_member_does_not_hide_later_local_rank_zero(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = [{
            "id": "legacy", "status": "starting", "api_port": 8000,
            "members": [
                {"node_id": "remote-1", "rank": "9" * 5000, "port": None},
                {"node_id": "local", "rank": 0, "port": None},
            ],
        }]
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        self.assertEqual(await instance._allocate_port(), 8001)
        with self.assertRaisesRegex(RuntimeError, "Port 8000 is already in use"):
            await instance._validate_available_port(8000)

    async def test_legacy_sharded_cmd_port_is_reserved_without_label(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = []
        container = mock.Mock()
        container.labels = {
            DEPLOYMENT_LABEL: "legacy-sharded",
            MODE_LABEL: "sharded",
            SERVICE_PORT_LABEL: "",
        }
        container.ports = {}
        container.status = "exited"
        container.attrs = {
            "Config": {
                "Cmd": [
                    "vllm", "serve", "org/model", "--port=8000", "--headless",
                ],
            },
        }
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = [container]

        self.assertEqual(await instance._allocate_port(), 8001)
        self.assertEqual(
            await instance._allocate_port(exclude_deployment_id="legacy-sharded"),
            8000,
        )

    async def test_sequential_sharded_creates_keep_labeled_host_ports_reserved(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {
            "port_range_start": 8000, "port_range_end": 8001,
            "vllm_image": "vllm/test:latest",
            "default_gpu_memory_utilization": 0.8,
            "hf_cache": "C:/cache", "shm_size": "1g",
        }
        instance.deployments = []
        containers = []
        run_options = []
        instance.client = mock.Mock()
        instance.client.containers.list.side_effect = lambda all=True: list(containers)
        instance.client.images.get.return_value = mock.Mock()
        instance._gpu_total_gb = mock.AsyncMock(return_value=122.0)
        instance._try_fit_new_model = mock.Mock()
        instance._read_gpu_memory_gb = mock.Mock(return_value=(0.0, 0.0))
        instance._cluster_launch_update = mock.Mock()
        instance._build_volumes = mock.Mock(return_value={})
        instance._container_hf_environment = mock.Mock(return_value={})
        instance._created_container_model_source = mock.Mock(
            return_value="public_repository",
        )

        def run_container(options):
            run_options.append(options)
            container = mock.Mock()
            container.labels = dict(options["labels"])
            container.ports = {}
            container.status = "exited"
            container.attrs = {"Config": {"Cmd": options["command"]}}
            container.reload.return_value = None
            containers.append(container)
            return container

        instance._run_managed_container = mock.Mock(side_effect=run_container)
        instance._container_summary = mock.Mock(side_effect=lambda container: {
            "name": container.labels[DEPLOYMENT_LABEL],
            "port": int(container.labels[SERVICE_PORT_LABEL]),
        })

        first = await instance.create_container(
            "org/first", name="first-r1", infiniband_device=False,
            environment={
                "NCCL_DEBUG": "WARN",
                "SPECULATIVE_CONFIG": (
                    '{"method":"dspark","num_speculative_tokens":5,'
                    '"draft_sample_method":"greedy"}'
                ),
            },
            extra_args=["--speculative-config", "${SPECULATIVE_CONFIG}"],
            cluster_member={
                "deployment_id": "first", "node_id": "remote-1", "rank": 1,
                "nnodes": 2, "mode": "sharded",
            },
        )
        with mock.patch("manager.Path") as device_path:
            device_path.return_value.exists.return_value = True
            second = await instance.create_container(
                "org/second", name="second-r1", infiniband_device=True,
                cluster_member={
                    "deployment_id": "second", "node_id": "remote-1", "rank": 1,
                    "nnodes": 2, "mode": "sharded",
                },
            )

        self.assertEqual([first["port"], second["port"]], [8000, 8001])
        self.assertEqual(
            [options["labels"][SERVICE_PORT_LABEL] for options in run_options],
            ["8000", "8001"],
        )
        self.assertTrue(all(options["network_mode"] == "host" for options in run_options))
        self.assertNotIn("devices", run_options[0])
        self.assertEqual(
            run_options[1]["devices"], ["/dev/infiniband:/dev/infiniband"],
        )
        self.assertEqual(run_options[0]["environment"]["NCCL_DEBUG"], "WARN")
        speculative = json.loads(instance._cli_option(
            run_options[0]["command"], {"--speculative-config"},
        ))
        self.assertEqual(speculative["method"], "dspark")
        self.assertEqual(speculative["draft_sample_method"], "greedy")
        self.assertEqual(instance._host_port_reservations, set())

        instance.evict_other_backends = mock.AsyncMock()
        sglang = await instance.create_container(
            "org/sglang", port=9000, engine="sglang", name="sglang-r1",
            cluster_member={
                "deployment_id": "sglang", "node_id": "remote-1", "rank": 1,
                "nnodes": 2, "mode": "sharded",
            },
        )
        self.assertEqual(sglang["port"], 9000)
        self.assertEqual(run_options[-1]["labels"][SERVICE_PORT_LABEL], "9000")
        self.assertEqual(run_options[-1]["network_mode"], "host")

        with mock.patch("manager.Path") as device_path:
            device_path.return_value.exists.return_value = False
            with self.assertRaisesRegex(ValueError, "requires /dev/infiniband"):
                await instance.create_container(
                    "org/missing-device", port=9001,
                    infiniband_device=True,
                    cluster_member={
                        "deployment_id": "missing", "node_id": "remote-1",
                        "rank": 1, "nnodes": 2, "mode": "sharded",
                    },
                )

        # A stopped host-network container still owns its restart port. Once
        # that container is removed from Docker inventory, the port is reusable.
        containers.pop(0)
        self.assertEqual(await instance._allocate_port(), 8000)

    async def test_remote_agent_reserves_ports_across_slow_container_creates(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8001}
        instance.deployments = []
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []
        both_creating = asyncio.Event()
        release = asyncio.Event()
        assigned_ports = []

        async def slow_create(**kwargs):
            assigned_ports.append(kwargs["port"])
            if len(assigned_ports) == 2:
                both_creating.set()
            await release.wait()
            return {"name": kwargs["name"], "port": kwargs["port"]}

        instance._create_container_with_port = slow_create
        first = asyncio.create_task(instance.create_container(
            "org/first", name="first-r0",
            cluster_member={
                "deployment_id": "first", "node_id": "remote-1", "rank": 0,
                "nnodes": 1, "mode": "single",
            },
        ))
        second = asyncio.create_task(instance.create_container(
            "org/second", name="second-r0",
            cluster_member={
                "deployment_id": "second", "node_id": "remote-1", "rank": 0,
                "nnodes": 1, "mode": "single",
            },
        ))
        await asyncio.wait_for(both_creating.wait(), 1)

        self.assertEqual(sorted(assigned_ports), [8000, 8001])
        self.assertEqual(instance._host_port_reservations, {8000, 8001})
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second), 1)

        self.assertEqual(sorted(result["port"] for result in results), [8000, 8001])
        self.assertEqual(instance._host_port_reservations, set())

    async def test_cancelled_remote_create_keeps_port_until_inner_task_finishes(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8000}
        instance.deployments = []
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []
        creating = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def slow_create(**kwargs):
            self.assertEqual(kwargs["port"], 8000)
            creating.set()
            await release.wait()
            finished.set()
            return {"name": kwargs["name"], "port": kwargs["port"]}

        instance._create_container_with_port = slow_create
        launch = asyncio.create_task(instance.create_container(
            "org/model", name="remote-r0",
            cluster_member={
                "deployment_id": "deployment", "node_id": "remote-1", "rank": 0,
                "nnodes": 1, "mode": "single",
            },
        ))
        await asyncio.wait_for(creating.wait(), 1)
        launch.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await launch

        self.assertEqual(instance._host_port_reservations, {8000})
        with self.assertRaisesRegex(RuntimeError, "No available ports"):
            await instance._allocate_port()
        release.set()
        await asyncio.wait_for(finished.wait(), 1)
        await asyncio.sleep(0)

        self.assertEqual(instance._host_port_reservations, set())
        self.assertEqual(await instance._allocate_port(), 8000)

    async def test_failed_remote_create_releases_reserved_port(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"port_range_start": 8000, "port_range_end": 8000}
        instance.deployments = []
        instance.client = mock.Mock()
        instance.client.containers.list.return_value = []

        async def failed_create(**_kwargs):
            raise RuntimeError("container creation failed")

        instance._create_container_with_port = failed_create
        with self.assertRaisesRegex(RuntimeError, "container creation failed"):
            await instance.create_container(
                "org/model", name="remote-r0",
                cluster_member={
                    "deployment_id": "deployment", "node_id": "remote-1",
                    "rank": 0, "nnodes": 1, "mode": "single",
                },
            )

        self.assertEqual(instance._host_port_reservations, set())
        self.assertEqual(await instance._allocate_port(), 8000)

    async def test_interrupted_launch_restarts_with_same_public_link_and_port(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            interrupted = {
                "id": "old-manager-id", "status": "recovering",
                "desired_state": "running", "api_port": 8012,
                "recipe_id": "recipe-1", "sparkdeck_record_id": "public-1",
                "node_ids": ["local"],
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": {
                    "deployment_name": "Model", "model": "org/model",
                    "engine": "vllm", "deployment_mode": "single",
                    "node_ids": ["local"], "extra_args": [], "port": None,
                },
            }
            instance.deployments = [interrupted]
            instance.selected_cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "online": True, "docker_ready": True,
            }])
            instance._member_action = mock.AsyncMock(
                side_effect=ValueError("cluster member not found"),
            )

            async def relaunch(body):
                replacement = {
                    "id": "new-manager-id", "status": "starting",
                    "sparkdeck_record_id": body.get("sparkdeck_record_id"),
                }
                instance.deployments.append(replacement)
                instance._save_deployments()
                return replacement

            instance.create_deployment = mock.AsyncMock(side_effect=relaunch)

            await instance._resume_interrupted_deployment("old-manager-id")

            self.assertEqual(
                [item["id"] for item in instance.deployments], ["new-manager-id"],
            )
            body = instance.create_deployment.await_args.args[0]
            self.assertEqual(body["sparkdeck_record_id"], "public-1")
            self.assertEqual(body["recipe_id"], "recipe-1")
            self.assertEqual(body["port"], 8012)
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(persisted[0]["id"], "new-manager-id")

    async def test_explicit_stop_serializes_before_interrupted_launch_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance._deployment_action_lock = asyncio.Lock()
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = {
                "id": "recovering", "status": "recovering",
                "desired_state": "running", "node_ids": ["local"],
                "members": [{
                    "node_id": "local", "container_name": "recovering-r0",
                    "rank": 0,
                }],
                "launch_settings": {
                    "model": "org/model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                },
            }
            instance.deployments = [deployment]
            stop_entered = asyncio.Event()
            release_stop = asyncio.Event()

            async def member_action(_member, action, **_kwargs):
                self.assertEqual(action, "stop")
                stop_entered.set()
                await release_stop.wait()
                return {"ok": True}

            instance._member_action = member_action
            instance.selected_cluster_nodes = mock.AsyncMock()
            instance.create_deployment = mock.AsyncMock()

            stop_task = asyncio.create_task(
                instance.deployment_action("recovering", "stop")
            )
            await asyncio.wait_for(stop_entered.wait(), 1)
            resume_task = asyncio.create_task(
                instance._resume_interrupted_deployment("recovering")
            )
            await asyncio.sleep(0)

            self.assertFalse(resume_task.done())
            instance.selected_cluster_nodes.assert_not_awaited()
            release_stop.set()
            stop_result, _ = await asyncio.wait_for(
                asyncio.gather(stop_task, resume_task), 1,
            )

            self.assertTrue(stop_result["ok"])
            self.assertEqual(deployment["desired_state"], "stopped")
            self.assertEqual(deployment["status"], "stopped")
            instance.selected_cluster_nodes.assert_not_awaited()
            instance.create_deployment.assert_not_awaited()

    async def test_start_resumes_recovering_launch_and_stop_consumes_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "old-manager-id", "status": "recovering",
                "desired_state": "running", "api_port": 8012,
                "sparkdeck_record_id": "public-1", "node_ids": ["local"],
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": {
                    "model": "org/model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                },
            }]
            first_probe = asyncio.Event()
            probes = 0

            async def selected_nodes(_node_ids):
                nonlocal probes
                probes += 1
                if probes == 1:
                    first_probe.set()
                    raise ValueError("cluster node(s) are offline: Controller")
                return [{"id": "local", "online": True, "docker_ready": True}]

            instance.selected_cluster_nodes = mock.AsyncMock(
                side_effect=selected_nodes,
            )
            instance._deployment_resume_wakeup = asyncio.Event()
            instance._member_action = mock.AsyncMock(
                side_effect=ValueError("cluster member not found"),
            )
            resumed = asyncio.Event()

            async def relaunch(body):
                instance.deployments.append({
                    "id": "new-manager-id", "status": "starting",
                    "sparkdeck_record_id": body["sparkdeck_record_id"],
                })
                resumed.set()
                return instance.deployments[-1]

            instance.create_deployment = mock.AsyncMock(side_effect=relaunch)
            never = asyncio.Event()

            async def monitor_loop():
                await never.wait()

            for name in (
                "_worker_loop", "_idle_monitor_loop", "_cluster_health_monitor_loop",
                "_deployment_capacity_monitor_loop", "_fan_cluster_monitor_loop",
                "_token_usage_sync_loop", "_inference_nudger_loop",
                "_temperature_history_monitor_loop",
            ):
                setattr(instance, name, monitor_loop)
            for field in (
                "worker_task", "idle_task", "cluster_health_task",
                "deployment_capacity_task", "fan_cluster_task",
                "token_usage_sync_task", "deployment_resume_task",
                "inference_nudger_task", "temperature_history_task",
                "temperature_recording_task",
            ):
                setattr(instance, field, None)
            instance.routeros = None
            instance.is_joined_worker = mock.Mock(return_value=False)
            instance.virtual_nas = mock.Mock()
            instance.virtual_nas.stop = mock.AsyncMock()
            instance._start_mem_bw_monitor = mock.Mock()
            instance._stop_mem_bw_monitor = mock.Mock()
            instance.http = mock.Mock()
            instance.http.aclose = mock.AsyncMock()
            instance.fabric_http = mock.Mock()
            instance.fabric_http.aclose = mock.AsyncMock()

            await instance.start()
            resume_task = instance.deployment_resume_task
            await asyncio.wait_for(first_probe.wait(), 1)
            self.assertEqual(instance.deployments[0]["status"], "recovering")
            self.assertFalse(resume_task.done())
            instance._deployment_resume_wakeup.set()
            await asyncio.wait_for(resumed.wait(), 1)
            await instance.stop()

            self.assertTrue(resume_task.done())
            self.assertIsNone(resume_task.exception())
            self.assertEqual(
                [item["id"] for item in instance.deployments], ["new-manager-id"],
            )
            self.assertEqual(
                instance.deployments[0]["sparkdeck_record_id"], "public-1",
            )
            self.assertEqual(probes, 2)
            instance.fabric_http.aclose.assert_awaited_once_with()
            instance.http.aclose.assert_awaited_once_with()

    async def test_resume_retries_transient_failed_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            base_settings = {
                "model": "org/model", "engine": "vllm",
                "deployment_mode": "single", "node_ids": ["local"],
                "extra_args": [],
            }
            instance.deployments = [{
                "id": "old", "status": "recovering",
                "desired_state": "running", "node_ids": ["local"],
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": dict(base_settings),
            }]
            instance.selected_cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "online": True, "docker_ready": True,
            }])
            instance._member_action = mock.AsyncMock(
                side_effect=ValueError("cluster member not found"),
            )
            instance._deployment_resume_wakeup = asyncio.Event()
            first_failed = asyncio.Event()
            attempts = 0

            async def relaunch(body):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    replacement = {
                        "id": "failed-replacement", "status": "error",
                        "desired_state": "running", "node_ids": ["local"],
                        "members": [{
                            "node_id": "local", "container_name": "failed-r0",
                            "rank": 0, "status": "error",
                        }],
                        "launch_settings": dict(base_settings),
                        "automation_run_id": body["automation_run_id"],
                    }
                    instance.deployments.append(replacement)
                    instance._save_deployments()
                    first_failed.set()
                    raise RuntimeError("Controller connection unavailable")
                final = {"id": "final", "status": "starting"}
                instance.deployments.append(final)
                instance._save_deployments()
                return final

            instance.create_deployment = mock.AsyncMock(side_effect=relaunch)
            resume = asyncio.create_task(instance._resume_interrupted_deployments())
            await asyncio.wait_for(first_failed.wait(), 1)
            await asyncio.sleep(0)
            recovering = instance._deployment("failed-replacement")
            self.assertEqual(recovering["status"], "recovering")
            self.assertIsNone(recovering["error"])
            instance._deployment_resume_wakeup.set()
            await asyncio.wait_for(resume, 1)

            self.assertEqual(attempts, 2)
            self.assertEqual(
                [item["id"] for item in instance.deployments], ["final"],
            )

    async def test_resume_keeps_terminal_validation_failure_as_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "invalid", "status": "recovering",
                "desired_state": "running", "node_ids": ["missing-node"],
                "members": [],
                "launch_settings": {
                    "model": "org/model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["missing-node"],
                    "extra_args": [],
                },
            }]
            instance.selected_cluster_nodes = mock.AsyncMock(
                side_effect=ValueError("unknown cluster node(s): missing-node"),
            )
            instance._wait_for_interrupted_launch_retry = mock.AsyncMock()

            await instance._resume_interrupted_deployments()

            self.assertEqual(instance.deployments[0]["status"], "error")
            self.assertIn("unknown cluster node", instance.deployments[0]["error"])
            instance._wait_for_interrupted_launch_retry.assert_not_awaited()

    async def test_resume_reclaims_preserved_strata_volumes_on_terminal_failure(self) -> None:
        """Recovery preserves the prepared Strata volumes for its retry; a
        terminal failure must reclaim them because the surviving metadata
        no longer addresses them."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "old-strata", "status": "recovering",
                "desired_state": "running", "node_ids": ["local"],
                "sparkdeck_record_id": "record-7",
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": {
                    "model": "org/model", "engine": "strata",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [], "sparkdeck_record_id": "record-7",
                },
            }]
            instance.selected_cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "online": True, "docker_ready": True,
            }])
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock(
                side_effect=ValueError("replacement rejected"),
            )
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})
            instance.prune_strata_record_volumes = prune

            await instance._resume_interrupted_deployments()

            prune.assert_awaited_once_with("record-7", ["local"])
            self.assertEqual(instance.deployments[0]["status"], "error")

    async def test_resume_abort_reclaims_the_removed_members_volume(self) -> None:
        """A terminal failure while removing stale members must reclaim the
        volumes preserved for the members that were already removed."""
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "old-strata", "status": "recovering",
                "desired_state": "running", "node_ids": ["local", "remote-2"],
                "sparkdeck_record_id": "record-7",
                "members": [
                    {"node_id": "local", "container_name": "old-r0", "rank": 0},
                    {"node_id": "remote-1", "container_name": "old-r1", "rank": 1},
                ],
                "launch_settings": {
                    "model": "org/model", "engine": "strata",
                    "deployment_mode": "replicated",
                    "node_ids": ["local", "remote-2"],
                    "extra_args": [], "sparkdeck_record_id": "record-7",
                },
            }]
            instance.selected_cluster_nodes = mock.AsyncMock(return_value=[
                {"id": "local", "online": True, "docker_ready": True},
            ])

            async def member_action(member, action, **kwargs):
                if member["container_name"] == "old-r1":
                    raise ValueError("member removal was rejected")
                return {"ok": True}

            instance._member_action = member_action
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})
            instance.prune_strata_member_volumes = prune

            with self.assertRaisesRegex(RuntimeError, "member removal was rejected"):
                await instance._resume_interrupted_deployment("old-strata")

            prune.assert_awaited_once_with("record-7", [("local", 0)])

    async def test_resume_keeps_strata_volumes_while_reconnecting(self) -> None:
        """A reconnect failure stays deferred, so its preserved volumes must
        survive for the retry."""
        from manager import _InterruptedLaunchDeferred

        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "old-strata", "status": "recovering",
                "desired_state": "running", "node_ids": ["local"],
                "sparkdeck_record_id": "record-7",
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": {
                    "model": "org/model", "engine": "strata",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [], "sparkdeck_record_id": "record-7",
                },
            }]
            instance.selected_cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "online": True, "docker_ready": True,
            }])
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock(
                side_effect=RuntimeError("Worker agent is unreachable"),
            )
            prune = mock.AsyncMock(return_value={"ok": True, "errors": []})
            instance.prune_strata_record_volumes = prune

            with self.assertRaises(_InterruptedLaunchDeferred):
                await instance._resume_interrupted_deployment("old-strata")

            prune.assert_not_awaited()

    async def test_relaunch_fixed_port_collision_preserves_old_rank(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.settings = {
                "port_range_start": 8000,
                "port_range_end": 8000,
                "cluster_fabric_ip": None,
                "cluster_fabric_interface": None,
            }
            old = {
                "id": "deployment-old", "name": "Fixed port model",
                "model": "example/Model", "engine": "vllm",
                "mode": "single", "node_ids": ["local"],
                "status": "stopped", "settings_dirty": True,
                "members": [{
                    "node_id": "local", "container_name": "old-r0", "rank": 0,
                }],
                "launch_settings": {
                    "deployment_name": "Fixed port model",
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [], "port": 8000,
                },
            }
            instance.deployments = [old]
            instance.cluster_nodes = mock.AsyncMock(return_value=[{
                "id": "local", "name": "Controller", "online": True,
                "docker_ready": True, "fabric_ip": None,
                "fabric_interface": None, "interfaces": [],
            }])
            replaced = mock.Mock()
            replaced.labels = {DEPLOYMENT_LABEL: "deployment-old"}
            replaced.ports = {"8000/tcp": [{"HostPort": "8000"}]}
            replaced.status = "exited"
            unrelated = mock.Mock()
            unrelated.labels = {DEPLOYMENT_LABEL: "deployment-other"}
            unrelated.ports = {"8000/tcp": [{"HostPort": "8000"}]}
            unrelated.status = "running"
            instance.client = mock.Mock()
            instance.client.containers.list.return_value = [replaced, unrelated]
            instance._member_action = mock.AsyncMock(return_value={"ok": True})
            instance.create_deployment = mock.AsyncMock()

            with self.assertRaisesRegex(
                RuntimeError, "Port 8000 is already in use",
            ):
                await instance.deployment_action("deployment-old", "start")

            instance._member_action.assert_not_awaited()
            instance.create_deployment.assert_not_awaited()
            self.assertEqual(instance.deployments, [old])
            self.assertEqual(old["members"][0]["container_name"], "old-r0")

    def test_explicit_args_repair_preserves_unrelated_deployment_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [{
                "id": "deployment-bad", "name": "Unsafe", "model": "example/Model",
                "engine": "vllm", "mode": "single", "node_ids": ["local"],
                "status": "error", "settings_dirty": True,
                "error": (
                    "worker unavailable; " + PERSISTED_DEPLOYMENT_ARGS_ERROR
                ),
                "launch_settings_error": PERSISTED_DEPLOYMENT_ARGS_ERROR,
                "members": [],
                "launch_settings": {
                    "model": "example/Model", "engine": "vllm",
                    "deployment_mode": "single", "node_ids": ["local"],
                    "extra_args": [],
                },
            }]

            updated = instance.update_deployment_settings(
                "deployment-bad", {"extra_args": ["--max-model-len", "8192"]},
            )

            self.assertEqual(updated["status"], "error")
            self.assertEqual(updated["error"], "worker unavailable")
            self.assertNotIn("launch_settings_error", updated)
            persisted = json.loads(instance.deployments_path.read_text())
            self.assertEqual(persisted[0]["error"], "worker unavailable")

    async def test_idle_monitor_never_stops_one_cluster_member(self) -> None:
        instance = Manager.__new__(Manager)
        instance.settings = {"idle_timeout_seconds": 1}
        instance._activity = {
            "cluster-worker": {"counter": 0, "last_active": 0},
        }
        stopped = []

        async def list_containers():
            return [{
                "name": "cluster-worker",
                "managed": True,
                "status": "running",
                "deployment_id": "deployment-1",
                "phase": {"phase": "ready"},
                "port": 8000,
            }]

        async def read_activity_counter(port):
            self.fail("cluster members should not be polled independently")

        async def stop_container(name):
            stopped.append(name)

        instance.list_containers = list_containers
        instance._read_activity_counter = read_activity_counter
        instance.stop_container = stop_container

        await instance._idle_tick()

        self.assertEqual(stopped, [])

    @staticmethod
    def _health_deployment(status="ready"):
        return {
            "id": "deployment-1",
            "status": status,
            "members": [
                {"node_id": "local", "rank": 0, "container_name": "rank-0"},
                {"node_id": "remote-1", "rank": 1, "container_name": "rank-1"},
            ],
        }

    @staticmethod
    def _health_nodes(rank_0, rank_1):
        return [
            {
                "id": "local", "online": True, "docker_ready": True,
                "containers": [{"name": "rank-0", **rank_0}],
            },
            {
                "id": "remote-1", "online": True, "docker_ready": True,
                "containers": [{"name": "rank-1", **rank_1}],
            },
        ]

    def test_cluster_health_detects_running_and_stopped_split(self) -> None:
        instance = Manager.__new__(Manager)
        issue = instance._cluster_health_issue(
            self._health_deployment(),
            self._health_nodes(
                {"status": "running"},
                {"status": "exited"},
            ),
        )

        self.assertIn("ranks are split", issue)
        self.assertIn("rank 1: exited", issue)

    def test_cluster_health_detects_asymmetric_running_generation(self) -> None:
        instance = Manager.__new__(Manager)
        issue = instance._cluster_health_issue(
            self._health_deployment(),
            self._health_nodes(
                {
                    "status": "running", "restart_count": 1,
                    "started_at": "2026-08-08T18:52:28Z",
                },
                {
                    "status": "running", "restart_count": 0,
                    "started_at": "2026-08-08T16:09:00Z",
                },
            ),
        )

        self.assertIn("different Docker restart generations", issue)

    def test_cluster_health_accepts_aligned_start_after_recovery(self) -> None:
        instance = Manager.__new__(Manager)
        issue = instance._cluster_health_issue(
            self._health_deployment(status="starting"),
            self._health_nodes(
                {
                    "status": "running", "restart_count": 1,
                    "started_at": "2026-08-08T19:00:00Z",
                },
                {
                    "status": "running", "restart_count": 0,
                    "started_at": "2026-08-08T19:00:02Z",
                },
            ),
        )

        self.assertIsNone(issue)

    def test_cluster_health_detects_restart_after_baseline(self) -> None:
        instance = Manager.__new__(Manager)
        deployment = self._health_deployment()
        deployment["health_restart_counts"] = {"rank-0": 1, "rank-1": 0}
        issue = instance._cluster_health_issue(
            deployment,
            self._health_nodes(
                {
                    "status": "running", "restart_count": 2,
                    "started_at": "2026-08-08T19:05:00Z",
                },
                {
                    "status": "running", "restart_count": 0,
                    "started_at": "2026-08-08T19:00:00Z",
                },
            ),
        )

        self.assertEqual(issue, "Docker restarted only part of the cluster")

    async def test_cluster_recovery_stops_all_ranks_before_starting_any(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [self._health_deployment()]
            events = []
            both_stopping = asyncio.Event()
            release_stops = asyncio.Event()

            async def member_action(member, action):
                events.append((action, member["rank"]))
                if action == "stop":
                    if sum(1 for event in events if event[0] == "stop") == 2:
                        both_stopping.set()
                    await release_stops.wait()
                return {"ok": True}

            instance._member_action = member_action
            recovery = asyncio.create_task(instance._recover_cluster_deployment(
                "deployment-1", "cluster ranks are split"
            ))
            await asyncio.wait_for(both_stopping.wait(), 1)
            self.assertFalse(any(action == "start" for action, _ in events))
            release_stops.set()
            await recovery

            first_start = next(i for i, event in enumerate(events) if event[0] == "start")
            self.assertTrue(all(action == "stop" for action, _ in events[:first_start]))
            self.assertEqual(instance.deployments[0]["status"], "starting")
            self.assertIsNone(instance.deployments[0]["error"])

    async def test_cluster_recovery_does_not_start_if_a_rank_cannot_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [self._health_deployment()]
            starts = []

            async def member_action(member, action):
                if action == "stop" and member["rank"] == 1:
                    raise RuntimeError("GPU process did not stop")
                if action == "start":
                    starts.append(member["rank"])
                return {"ok": True}

            instance._member_action = member_action
            await instance._recover_cluster_deployment(
                "deployment-1", "cluster ranks are split"
            )

            self.assertEqual(starts, [])
            self.assertEqual(instance.deployments[0]["status"], "degraded")
            self.assertIn("no rank was restarted", instance.deployments[0]["error"])

    async def test_partial_manual_start_remains_eligible_for_health_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            instance.deployments = [self._health_deployment(status="stopped")]

            async def member_action(member, action):
                if member["rank"] == 1:
                    raise RuntimeError("rank 1 did not start")
                return {"ok": True}

            instance._member_action = member_action
            result = await instance.deployment_action("deployment-1", "start")

            self.assertFalse(result["ok"])
            self.assertEqual(instance.deployments[0]["status"], "degraded")

    async def test_manual_stop_persists_intent_before_stopping_members(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = self._health_deployment()
            instance.deployments = [deployment]
            stop_started = asyncio.Event()
            release_stop = asyncio.Event()

            async def member_action(_member, action):
                self.assertEqual(action, "stop")
                stop_started.set()
                await release_stop.wait()
                return {"ok": True}

            instance._member_action = member_action
            stopping = asyncio.create_task(
                instance.deployment_action("deployment-1", "stop")
            )
            await asyncio.wait_for(stop_started.wait(), 1)

            self.assertEqual(deployment["desired_state"], "stopped")
            saved = json.loads(instance.deployments_path.read_text())
            self.assertEqual(saved[0]["desired_state"], "stopped")
            release_stop.set()
            await stopping

    async def test_manual_stop_reports_stopping_until_members_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = self._health_deployment()
            instance.deployments = [deployment]
            stop_started = asyncio.Event()
            release_stop = asyncio.Event()

            async def member_action(_member, action):
                self.assertEqual(action, "stop")
                stop_started.set()
                await release_stop.wait()
                return {"ok": True}

            instance._member_action = member_action
            stopping = asyncio.create_task(
                instance.deployment_action("deployment-1", "stop")
            )
            await asyncio.wait_for(stop_started.wait(), 1)

            self.assertEqual(deployment["status"], "stopping")
            saved = json.loads(instance.deployments_path.read_text())
            self.assertEqual(saved[0]["status"], "stopping")
            self.assertEqual(saved[0]["desired_state"], "stopped")
            release_stop.set()
            await stopping

            self.assertEqual(deployment["status"], "stopped")

    async def test_startup_finishes_interrupted_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = self._health_deployment(status="stopping")
            deployment["desired_state"] = "stopped"
            instance.deployments = [deployment]
            instance._member_action = mock.AsyncMock(return_value={"ok": True})

            await instance._resume_interrupted_stops()

            self.assertEqual(
                [call.args[1] for call in instance._member_action.await_args_list],
                ["stop", "stop"],
            )
            self.assertEqual(deployment["status"], "stopped")

    async def test_startup_retries_interrupted_stop_after_member_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = self._health_deployment(status="stopping")
            deployment["desired_state"] = "stopped"
            instance.deployments = [deployment]
            instance._wait_for_interrupted_launch_retry = mock.AsyncMock()
            attempts = 0

            async def member_action(_member, action):
                nonlocal attempts
                attempts += 1
                if attempts <= 2:
                    raise RuntimeError("worker unreachable")
                return {"ok": True}

            instance._member_action = member_action
            await instance._resume_interrupted_stops()

            # Both members fail on the first pass; the deployment must stay
            # resumable ("stopping", not "error") until the retry succeeds.
            self.assertEqual(attempts, 4)
            instance._wait_for_interrupted_launch_retry.assert_awaited_once()
            self.assertEqual(deployment["status"], "stopped")

    async def test_failed_manual_stop_remains_explicitly_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            instance = Manager.__new__(Manager)
            instance.deployments_path = Path(directory) / "deployments.json"
            deployment = self._health_deployment()
            instance.deployments = [deployment]
            instance._member_action = mock.AsyncMock(
                side_effect=RuntimeError("Docker did not stop")
            )

            result = await instance.deployment_action("deployment-1", "stop")

            self.assertFalse(result["ok"])
            self.assertEqual(deployment["desired_state"], "stopped")
            self.assertEqual(deployment["status"], "error")

    async def test_stopped_deployment_cannot_be_woken_by_inference(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1",
            "desired_state": "stopped",
            "members": [{
                "rank": 0, "node_id": "local", "container_name": "rank-0",
            }],
        }]
        instance._proxy_cluster_member = mock.AsyncMock()

        with self.assertRaisesRegex(RuntimeError, "deployment is stopped"):
            await instance.proxy_cluster_inference(
                "deployment-1", "example/Model", {"stream": False},
                "chat/completions",
            )

        instance._proxy_cluster_member.assert_not_awaited()

    async def test_stopped_target_resolver_never_calls_ensure_loaded(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1", "desired_state": "stopped",
        }]
        instance._capacity_redeploying_models = set()
        instance.list_containers = mock.AsyncMock()
        instance.ensure_loaded = mock.AsyncMock()

        with self.assertRaisesRegex(LookupError, "deployment is stopped"):
            await instance._resolve_vllm_target(
                "example/Model", deployment_id="deployment-1",
            )

        instance.list_containers.assert_not_awaited()
        instance.ensure_loaded.assert_not_awaited()

    async def test_repository_target_cannot_wake_stopped_deployment(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1", "desired_state": "stopped",
            "members": [{"container_name": "rank-0"}],
        }]
        instance._capacity_redeploying_models = set()
        instance.list_containers = mock.AsyncMock(return_value=[{
            "name": "rank-0", "model": "example/Model", "status": "running",
            "managed": True, "deployment_id": "deployment-1",
        }])
        instance._check_ready = mock.AsyncMock()
        instance.ensure_loaded = mock.AsyncMock()

        with self.assertRaisesRegex(LookupError, "deployment is stopped"):
            await instance._resolve_vllm_target("example/Model")

        instance._check_ready.assert_not_awaited()
        instance.ensure_loaded.assert_not_awaited()

    async def test_inference_health_does_not_wake_stopped_container(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = []
        instance.list_containers = mock.AsyncMock(return_value=[{
            "name": "rank-0", "model": "example/Model", "status": "exited",
        }])
        instance._check_ready = mock.AsyncMock()
        instance.ensure_loaded = mock.AsyncMock()

        ready = await instance.inference_target_health(
            "example/Model", container_name="rank-0",
        )

        self.assertFalse(ready)
        instance._check_ready.assert_not_awaited()
        instance.ensure_loaded.assert_not_awaited()

    async def test_inflight_agent_request_cannot_restart_explicitly_stopped_container(self) -> None:
        instance = Manager.__new__(Manager)
        instance._explicitly_stopped_containers = {"rank-0"}
        instance.client = mock.Mock()

        with self.assertRaisesRegex(RuntimeError, "deployment is stopped"):
            await instance.start_container("rank-0")

        instance.client.containers.get.assert_not_called()

    async def test_explicit_remote_stop_marks_agent_race_guard(self) -> None:
        instance = Manager.__new__(Manager)
        member = {
            "rank": 0, "node_id": "worker", "container_name": "rank-0",
        }
        instance.deployments = [{
            "id": "deployment-1", "desired_state": "stopped",
            "members": [member],
        }]
        instance.node_registry = mock.Mock()
        instance.node_registry.request = mock.AsyncMock(return_value={"ok": True})

        await instance._member_action(member, "stop")

        instance.node_registry.request.assert_awaited_once_with(
            "worker", "POST", "/api/agent/containers/rank-0/stop?explicit=true",
            timeout=120,
        )

    def test_saved_deployment_does_not_block_forgetting_its_node(self) -> None:
        instance = Manager.__new__(Manager)
        member = {
            "rank": 0, "node_id": "remote-1", "status": "exited",
            "desired_state": "stopped",
        }
        deployment = {
            "id": "deployment-1",
            "name": "Qwen cluster",
            "status": "stopped",
            "desired_state": "running",
            "node_ids": ["local", "remote-1"],
            "members": [member],
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(deployment["desired_state"], "stopped")
        instance._save_deployments.assert_called_once()

    def test_unreferenced_deployments_are_untouched_by_retirement(self) -> None:
        instance = Manager.__new__(Manager)
        kept = {
            "id": "deployment-1", "name": "Other cluster",
            "status": "running", "desired_state": "running",
            "node_ids": ["local"], "members": [{"rank": 0, "node_id": "local"}],
        }
        instance.deployments = [kept]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(kept["desired_state"], "running")
        instance._save_deployments.assert_not_called()

    async def test_live_deployment_on_online_node_blocks_node_removal(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1",
            "name": "Qwen cluster",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["local", "remote-1"],
            "members": [
                {"rank": 0, "node_id": "remote-1", "status": "running"},
                {"rank": 1, "node_id": "local", "status": "running"},
            ],
        }]
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.probe = mock.AsyncMock(
            return_value={"online": True, "status": "online"},
        )
        instance.node_registry.request = mock.AsyncMock()
        instance._save_deployments = mock.Mock()

        with self.assertRaisesRegex(ValueError, "stop that deployment first"):
            await instance.detach_cluster_node("remote-1")
        instance.node_registry.remove.assert_not_called()

    async def test_launch_in_flight_blocks_removal_of_its_selected_node(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1",
            "name": "Qwen cluster",
            "status": "launching",
            "desired_state": "running",
            "node_ids": ["remote-1"],
            "members": [],
        }]
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.probe = mock.AsyncMock(
            return_value={"online": True, "status": "online"},
        )

        with self.assertRaisesRegex(ValueError, "stop that deployment first"):
            await instance.detach_cluster_node("remote-1")

    async def test_offline_node_removal_normalizes_stale_live_deployment(self) -> None:
        instance = Manager.__new__(Manager)
        member = {
            "rank": 0, "node_id": "remote-1", "status": "running",
            "desired_state": "running",
        }
        deployment = {
            "id": "deployment-1",
            "name": "Qwen cluster",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["remote-1"],
            "members": [member],
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.probe = mock.AsyncMock(
            return_value={"online": False, "status": "unreachable"},
        )
        instance.node_registry.request = mock.AsyncMock(return_value={"ok": True})
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(await instance.detach_cluster_node("remote-1"))
        self.assertEqual(deployment["status"], "stopped")
        self.assertEqual(deployment["desired_state"], "stopped")
        self.assertEqual(member["status"], "stopped")
        self.assertEqual(member["desired_state"], "stopped")
        instance._save_deployments.assert_called_once()

    def test_retirement_keeps_survivor_groups_running_on_removed_node(self) -> None:
        instance = Manager.__new__(Manager)
        survivor = {
            "rank": 0, "instance_id": 0, "node_id": "local",
            "status": "running", "desired_state": "running",
        }
        retired = {
            "rank": 0, "instance_id": 1, "node_id": "remote-1",
            "status": "stopped", "desired_state": "running",
        }
        deployment = {
            "id": "deployment-1",
            "name": "Replicated cluster",
            "mode": "grouped_sharded",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["local", "remote-1"],
            "members": [survivor, retired],
            "launch_settings": {"tensor_parallel_size": 1},
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(deployment["desired_state"], "running")
        self.assertEqual(deployment["status"], "running")
        self.assertEqual(survivor["desired_state"], "running")
        self.assertEqual(survivor["status"], "running")
        self.assertEqual(retired["desired_state"], "stopped")
        self.assertEqual(retired["status"], "stopped")
        instance._save_deployments.assert_called_once()

    def test_retirement_retires_whole_group_with_lost_rank(self) -> None:
        instance = Manager.__new__(Manager)
        # Instance 0 spans the removed node: its rank 1 lives on remote-1,
        # so the pair is irrecoverable and both ranks retire together.
        lost_group = [
            {"rank": 0, "instance_id": 0, "node_id": "local",
             "status": "running", "desired_state": "running"},
            {"rank": 1, "instance_id": 0, "node_id": "remote-1",
             "status": "running", "desired_state": "running"},
        ]
        intact_group = [
            {"rank": 0, "instance_id": 1, "node_id": "node-a",
             "status": "running", "desired_state": "running"},
            {"rank": 1, "instance_id": 1, "node_id": "node-b",
             "status": "running", "desired_state": "running"},
        ]
        deployment = {
            "id": "deployment-1",
            "name": "Tensor parallel cluster",
            "mode": "grouped_sharded",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["local", "remote-1", "node-a", "node-b"],
            "members": [*lost_group, *intact_group],
            "launch_settings": {"tensor_parallel_size": 2},
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))

        # Without whole-group retirement, rank 0 kept running intent while
        # its partner was forgotten, and grouped recovery then kept trying
        # to restart the lost rank on the removed node forever.
        for member in lost_group:
            self.assertEqual(member["desired_state"], "stopped")
            self.assertEqual(member["status"], "stopped")
        for member in intact_group:
            self.assertEqual(member["desired_state"], "running")
            self.assertEqual(member["status"], "running")
        self.assertEqual(deployment["desired_state"], "running")
        self.assertEqual(deployment["status"], "running")

    def test_retirement_stops_grouped_deployment_when_no_group_survives(self) -> None:
        instance = Manager.__new__(Manager)
        member = {
            "rank": 0, "instance_id": 0, "node_id": "remote-1",
            "status": "running", "desired_state": "running",
            "recreate_pending": True,
        }
        deployment = {
            "id": "deployment-1",
            "name": "Replicated cluster",
            "mode": "grouped_sharded",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["remote-1"],
            "members": [member],
            "launch_settings": {"tensor_parallel_size": 1},
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(deployment["desired_state"], "stopped")
        self.assertEqual(deployment["status"], "stopped")
        self.assertEqual(member["desired_state"], "stopped")
        self.assertNotIn("recreate_pending", member)

    def test_retirement_keeps_survivor_replicas_running_on_removed_node(self) -> None:
        instance = Manager.__new__(Manager)
        survivor = {
            "rank": 0, "node_id": "local", "status": "running",
            "desired_state": "running", "node_status": "online",
        }
        retired = {
            "rank": 1, "node_id": "remote-1", "status": "stopped",
            "desired_state": "running",
        }
        deployment = {
            "id": "deployment-1",
            "name": "Shared replicas",
            "mode": "replicated",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["local", "remote-1"],
            "members": [survivor, retired],
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(deployment["desired_state"], "running")
        self.assertEqual(deployment["status"], "running")
        self.assertEqual(survivor["desired_state"], "running")
        self.assertEqual(retired["desired_state"], "stopped")
        self.assertEqual(retired["status"], "stopped")
        instance._save_deployments.assert_called_once()

    def test_retirement_marks_replicated_deployment_degraded_without_live_replica(self) -> None:
        instance = Manager.__new__(Manager)
        survivor = {
            "rank": 0, "node_id": "local", "status": "exited",
            "desired_state": "running", "node_status": "online",
        }
        deployment = {
            "id": "deployment-1",
            "name": "Shared replicas",
            "mode": "replicated",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["local", "remote-1"],
            "members": [
                survivor,
                {"rank": 1, "node_id": "remote-1", "status": "exited",
                 "desired_state": "stopped"},
            ],
        }
        instance.deployments = [deployment]
        instance.node_registry = mock.Mock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(instance.remove_cluster_node("remote-1"))
        self.assertEqual(deployment["desired_state"], "running")
        self.assertEqual(deployment["status"], "degraded")

    def _retired_replicated_deployment(self) -> tuple[dict, list[dict]]:
        members = [
            {"rank": 0, "node_id": "node-a", "container_name": "rep-0",
             "status": "running", "desired_state": "running",
             "node_status": "online"},
            {"rank": 1, "node_id": "node-b", "container_name": "rep-1",
             "status": "exited", "desired_state": "running",
             "node_status": "online"},
            # Retired by node removal: its node is no longer registered.
            {"rank": 2, "node_id": "remote-1", "container_name": "rep-2",
             "status": "stopped", "desired_state": "stopped"},
        ]
        deployment = {
            "id": "deployment-1", "name": "Shared replicas",
            "mode": "replicated", "status": "running",
            "desired_state": "running", "members": members,
        }
        return deployment, members

    def test_health_issue_ignores_retired_replica_and_detects_survivor_split(self) -> None:
        instance = Manager.__new__(Manager)
        deployment, _ = self._retired_replicated_deployment()
        nodes = [
            {"id": "node-a", "online": True, "docker_ready": True,
             "containers": [{"name": "rep-0", "status": "running",
                             "restart_count": 0}]},
            {"id": "node-b", "online": True, "docker_ready": True,
             "containers": [{"name": "rep-1", "status": "exited",
                             "restart_count": 0}]},
        ]

        issue = instance._cluster_health_issue(deployment, nodes)

        # Without the retired-member exclusion the forgotten node returned
        # None here, permanently disabling monitoring for the survivors.
        self.assertIsNotNone(issue)
        self.assertIn("rank 1: exited", issue)

    async def test_recovery_skips_retired_replicas(self) -> None:
        instance = Manager.__new__(Manager)
        instance._save_deployments = mock.Mock()
        deployment, _ = self._retired_replicated_deployment()
        instance._deployment = mock.Mock(return_value=deployment)
        actions: list[tuple[str, str]] = []

        async def fake_action(member, action, **kwargs):
            actions.append((member["container_name"], action))
            return {"ok": True}

        instance._member_action = fake_action
        await instance._recover_cluster_deployment(
            "deployment-1", "cluster ranks are split (rank 1: exited)",
        )

        self.assertEqual(actions, [
            ("rep-0", "stop"), ("rep-1", "stop"),
            ("rep-0", "start"), ("rep-1", "start"),
        ])
        self.assertEqual(deployment["status"], "starting")

    def test_member_errors_treat_forgotten_node_as_absent(self) -> None:
        error = ValueError("remote node not found")
        self.assertEqual(Manager._member_action_errors([error], "remove"), [])
        self.assertEqual(Manager._member_action_errors([error], "stop"), [])
        # A start can never reach a forgotten node, so the failure is real.
        self.assertEqual(
            Manager._member_action_errors([error], "start"),
            ["remote node not found"],
        )

    async def test_force_forget_skips_the_live_workload_guard(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = [{
            "id": "deployment-1",
            "name": "Qwen cluster",
            "status": "running",
            "desired_state": "running",
            "node_ids": ["remote-1"],
            "members": [{"rank": 0, "node_id": "remote-1", "status": "running"}],
        }]
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.probe = mock.AsyncMock()
        instance.node_registry.request = mock.AsyncMock()
        instance.node_registry.remove.return_value = True
        instance._save_deployments = mock.Mock()

        self.assertTrue(await instance.detach_cluster_node("remote-1", force=True))
        instance.node_registry.probe.assert_not_awaited()
        instance.node_registry.request.assert_not_awaited()
        self.assertEqual(instance.deployments[0]["status"], "stopped")

    async def test_controller_detaches_worker_before_removing_registry_record(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = []
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.probe = mock.AsyncMock(
            return_value={"online": True, "status": "online"},
        )
        instance.node_registry.request = mock.AsyncMock(return_value={"ok": True})
        instance.node_registry.remove.return_value = True

        removed = await instance.detach_cluster_node("remote-1")

        self.assertTrue(removed)
        instance.node_registry.request.assert_awaited_once_with(
            "remote-1", "POST", "/api/agent/onboarding/detach", timeout=10,
        )
        instance.node_registry.remove.assert_called_once_with("remote-1")

    async def test_force_forget_skips_unreachable_worker_detach(self) -> None:
        instance = Manager.__new__(Manager)
        instance.deployments = []
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {"id": "remote-1", "name": "Worker"}
        instance.node_registry.request = mock.AsyncMock()
        instance.node_registry.remove.return_value = True

        removed = await instance.detach_cluster_node("remote-1", force=True)

        self.assertTrue(removed)
        instance.node_registry.request.assert_not_awaited()
        instance.node_registry.remove.assert_called_once_with("remote-1")

    async def test_protocol_v1_worker_without_detach_endpoint_uses_legacy_removal(self) -> None:
        request = httpx.Request("POST", "http://worker/api/agent/onboarding/detach")
        response = httpx.Response(404, request=request)
        missing_endpoint = httpx.HTTPStatusError(
            "not found", request=request, response=response,
        )
        agent_error = RuntimeError("Worker agent error: not found")
        agent_error.__cause__ = missing_endpoint
        instance = Manager.__new__(Manager)
        instance.deployments = []
        instance.node_registry = mock.Mock()
        instance.node_registry.get.return_value = {
            "id": "remote-1",
            "name": "Worker",
            "protocol_version": AGENT_PROTOCOL_VERSION,
        }
        instance.node_registry.probe = mock.AsyncMock(
            return_value={"online": True, "status": "online"},
        )
        instance.node_registry.request = mock.AsyncMock(side_effect=agent_error)
        instance.node_registry.remove.return_value = True

        removed = await instance.detach_cluster_node("remote-1")

        self.assertTrue(removed)
        instance.node_registry.remove.assert_called_once_with("remote-1")


class DeploymentCrashRetryTests(unittest.IsolatedAsyncioTestCase):
    """A deployment that crashed while desired running is restarted
    automatically, up to three attempts five seconds apart. The loop acts on
    the runtime snapshot get_state() publishes into its side table, not the
    launch-time status the action paths leave behind."""

    @staticmethod
    def _crashed_deployment(status="stopped", desired="running", members=2):
        return {
            "id": "deployment-1",
            "name": "sharded-tp2",
            "status": status,
            "desired_state": desired,
            "members": [
                {
                    "node_id": f"node-{index}", "rank": index,
                    "container_name": f"rank-{index}",
                }
                for index in range(members)
            ],
        }

    @staticmethod
    def _grouped_deployment(instances=2, ranks_per_instance=2):
        members = []
        for instance in range(instances):
            for rank in range(ranks_per_instance):
                members.append({
                    "node_id": f"node-{instance}-{rank}",
                    "rank": rank,
                    "instance_id": instance,
                    "container_name": f"i{instance}-r{rank}",
                })
        return {
            "id": "deployment-1",
            "name": "grouped-model",
            "status": "stopped",
            "desired_state": "running",
            "mode": "grouped_sharded",
            "members": members,
        }

    @staticmethod
    def _instance(deployment):
        instance = Manager.__new__(Manager)
        instance.deployments = [deployment]
        return instance

    async def _tick(self, instance):
        # Restart attempts run as fire-and-forget tasks; drain them so each
        # test observes deterministic state.
        await instance._deployment_crash_retry_tick()
        tasks = [
            task for task in asyncio.all_tasks()
            if task is not asyncio.current_task()
        ]
        if tasks:
            await asyncio.gather(*tasks)

    async def _observe(self, instance, deployment, status, definite=True):
        """Feed the loop the runtime snapshot get_state() would publish."""
        instance._crash_retry_state()["runtime"][deployment["id"]] = {
            "status": status,
            "definite": definite,
        }
        await self._tick(instance)

    @staticmethod
    def _backdate(instance):
        state = instance._crash_retry_state()
        state["stamps"]["deployment-1"] -= (
            DEPLOYMENT_CRASH_RETRY_DELAY_SECONDS + 0.01
        )

    async def test_crashed_deployment_is_restarted_once_per_tick(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append((deployment_id, action, kwargs.get("instance")))
            return {"ok": True}

        instance.deployment_action = action
        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        self.assertEqual(starts, [("deployment-1", "start", None)])

    async def test_retry_waits_five_seconds_between_attempts(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": False, "error": "rank 1 did not start"}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")
        await self._tick(instance)
        self.assertEqual(len(starts), 1)

        self._backdate(instance)
        await self._tick(instance)
        self.assertEqual(len(starts), 2)

    async def test_retry_stops_after_three_attempts(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": False, "error": "still failing"}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        for _ in range(DEPLOYMENT_CRASH_RETRY_LIMIT):
            await self._tick(instance)
            self._backdate(instance)

        self.assertEqual(len(starts), DEPLOYMENT_CRASH_RETRY_LIMIT)
        await self._tick(instance)
        self._backdate(instance)
        await self._tick(instance)
        self.assertEqual(len(starts), DEPLOYMENT_CRASH_RETRY_LIMIT)

    async def test_successful_restart_resets_the_episode(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)

        async def action(deployment_id, action, *args, **kwargs):
            # The real start action persists "starting" before the ranks
            # come up; get_state's fold later reports the serving state.
            instance._crash_retry_state()["runtime"][deployment_id] = {
                "status": "starting",
                "definite": True,
            }
            return {"ok": True}

        instance.deployment_action = action
        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        await self._observe(instance, deployment, "running")
        state = instance._crash_retry_state()
        self.assertEqual(state["attempts"].get("deployment-1"), None)

        await self._observe(instance, deployment, "stopped")
        self.assertEqual(state["attempts"].get("deployment-1"), 1)

    async def test_deployment_that_never_served_is_not_retried(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": True}

        instance.deployment_action = action

        await self._observe(instance, deployment, "stopped")

        self.assertEqual(starts, [])

    async def test_explicit_stops_are_never_restarted(self) -> None:
        deployment = self._crashed_deployment(desired="stopped")
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": True}

        instance.deployment_action = action
        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        self.assertEqual(starts, [])
        state = instance._crash_retry_state()
        self.assertNotIn("deployment-1", state["healthy_seen"])

    async def test_restarting_failure_does_not_raise_out_of_the_tick(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)

        async def action(deployment_id, action, *args, **kwargs):
            raise ValueError("saved launch arguments are invalid")

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        state = instance._crash_retry_state()
        self.assertEqual(state["attempts"].get("deployment-1"), 1)

    async def test_failed_single_rank_restart_stays_eligible(self) -> None:
        deployment = self._crashed_deployment(members=1)
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            # The real start action folds a member-action failure into the
            # "degraded" runtime status; the remaining retries must still
            # fire even though the health monitor ignores single ranks.
            instance._crash_retry_state()["runtime"][deployment_id] = {
                "status": "degraded",
                "definite": True,
            }
            return {"ok": False, "error": "rank 0 did not start"}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")
        await self._tick(instance)
        self.assertEqual(len(starts), 1)

        self._backdate(instance)
        await self._tick(instance)
        self.assertEqual(len(starts), 2)

    async def test_degraded_multi_rank_is_left_to_the_health_monitor(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": True}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "degraded")

        self.assertEqual(starts, [])

    async def test_offline_observation_does_not_burn_attempts(self) -> None:
        deployment = self._crashed_deployment()
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append(deployment_id)
            return {"ok": True}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        # Offline nodes fold their members to stopped-looking states.
        await self._observe(instance, deployment, "stopped", definite=False)
        self.assertEqual(starts, [])

        await self._observe(instance, deployment, "stopped")
        self.assertEqual(starts, ["deployment-1"])

    async def test_grouped_deployment_with_all_groups_stopped_is_not_restarted(self) -> None:
        deployment = self._grouped_deployment()
        for member in deployment["members"]:
            member["desired_state"] = "stopped"
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append((deployment_id, kwargs.get("instance")))
            return {"ok": True}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        self.assertEqual(starts, [])

    async def test_grouped_restart_preserves_stopped_group_intent(self) -> None:
        deployment = self._grouped_deployment()
        for member in deployment["members"]:
            if member["instance_id"] == 0:
                member["desired_state"] = "stopped"
            else:
                member["desired_state"] = "running"
        instance = self._instance(deployment)
        starts = []

        async def action(deployment_id, action, *args, **kwargs):
            starts.append((deployment_id, action, kwargs.get("instance")))
            return {"ok": True}

        instance.deployment_action = action

        await self._observe(instance, deployment, "running")
        await self._observe(instance, deployment, "stopped")

        self.assertEqual(
            starts, [("deployment-1", "start", 1)],
        )


class MemberActionIdempotencyTests(unittest.TestCase):
    """A stop whose container is already gone has reached its end state."""

    def test_stop_tolerates_a_rank_that_vanished_before_the_stop(self) -> None:
        errors = Manager._member_action_errors(
            [RuntimeError(
                'gx10-node-2 agent error: HTTP 404: '
                '{"detail":"managed container not found"}'
            )],
            "stop",
        )

        self.assertEqual(errors, [])

    def test_stop_still_reports_a_real_member_failure(self) -> None:
        errors = Manager._member_action_errors(
            [RuntimeError("agent disconnected")], "stop",
        )

        self.assertEqual(errors, ["agent disconnected"])

    def test_start_never_treats_a_missing_container_as_success(self) -> None:
        # A start must recreate or fail loudly; only stops and removals have
        # "the container is absent" as their desired end state.
        errors = Manager._member_action_errors(
            [RuntimeError("managed container not found")], "start",
        )

        self.assertEqual(errors, ["managed container not found"])


if __name__ == "__main__":
    unittest.main()
