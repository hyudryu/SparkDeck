"""Regression tests for production overload, pool isolation, and FD exhaustion hardening."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import cluster
import manager as manager_mod
import server
from sparkdeck.prompt_gate import PromptGate, PromptGates
from sparkdeck.service import SparkDeckService
from sparkdeck.models import Deployment, DeploymentKind, ModelIdentity, RuntimeKind


class SystemdAndServerLimitTests(unittest.TestCase):
    def test_systemd_unit_sets_nofile_and_stop_timeout(self):
        unit = (Path(__file__).resolve().parent.parent / "sparkdeck.service").read_text(
            encoding="utf-8"
        )
        self.assertIn("LimitNOFILE=65536:524288", unit)
        self.assertIn("TimeoutStopSec=15", unit)

    def test_raise_nofile_limit_raises_soft_to_min_of_target_and_hard(self):
        fake_resource = SimpleNamespace(
            RLIMIT_NOFILE=7,
            RLIM_INFINITY=-1,
            getrlimit=MagicMock(return_value=(1024, 524288)),
            setrlimit=MagicMock(),
        )
        with patch.dict("sys.modules", {"resource": fake_resource}):
            soft = server._raise_nofile_limit(65536)
        self.assertEqual(soft, 65536)
        fake_resource.setrlimit.assert_called_once_with(7, (65536, 524288))

    def test_raise_nofile_limit_caps_at_hard_limit(self):
        fake_resource = SimpleNamespace(
            RLIMIT_NOFILE=7,
            RLIM_INFINITY=-1,
            getrlimit=MagicMock(return_value=(1024, 4096)),
            setrlimit=MagicMock(),
        )
        with patch.dict("sys.modules", {"resource": fake_resource}):
            soft = server._raise_nofile_limit(65536)
        self.assertEqual(soft, 4096)
        fake_resource.setrlimit.assert_called_once_with(7, (4096, 4096))

    def test_resolve_uvicorn_concurrency_limit_scales_below_nofile(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SPARKDECK_MAX_CONCURRENT_REQUESTS", None)
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(1024), 384)
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(65536), 2048)
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(None), 512)
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(0), 512)
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(200), 64)

    def test_resolve_uvicorn_concurrency_limit_honors_env_override(self):
        with patch.dict(os.environ, {"SPARKDECK_MAX_CONCURRENT_REQUESTS": "300"}):
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(65536), 300)
        with patch.dict(os.environ, {"SPARKDECK_MAX_CONCURRENT_REQUESTS": "not-an-int"}):
            self.assertEqual(server._resolve_uvicorn_concurrency_limit(65536), 2048)


class ControlPlaneIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_manager_separates_inference_and_control_http_pools(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = manager_mod.Manager(Path(tmp))
            try:
                self.assertIsNot(mgr.http, mgr.control_http)
                self.assertIs(mgr.node_registry.control_http, mgr.control_http)
                self.assertIs(mgr.node_registry.http, mgr.http)
                self.assertEqual(
                    mgr.http._transport._pool._max_connections,
                    manager_mod.INFERENCE_HTTP_LIMITS.max_connections,
                )
                self.assertEqual(
                    mgr.control_http._transport._pool._max_connections,
                    manager_mod.CONTROL_HTTP_LIMITS.max_connections,
                )
                self.assertIs(mgr._control_http(), mgr.control_http)

                # Overriding mgr.http in tests transparently redirects _control_http().
                override = MagicMock()
                mgr.http = override
                self.assertIs(mgr._control_http(), override)
            finally:
                mgr.http = mgr._default_http
                await mgr.control_http.aclose()
                await mgr.fabric_http.aclose()
                await mgr.http.aclose()

    async def test_check_ready_uses_control_http_not_inference_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = manager_mod.Manager(Path(tmp))
            try:
                mgr.http.get = AsyncMock(
                    side_effect=AssertionError("inference pool must not be used for /health")
                )
                mgr.control_http.get = AsyncMock(
                    return_value=httpx.Response(200, request=httpx.Request("GET", "http://localhost:8000/health"))
                )
                ok = await mgr._check_ready({"port": 8000}, strict_health=True)
                self.assertTrue(ok)
                mgr.control_http.get.assert_awaited_once_with(
                    "http://localhost:8000/health", timeout=2,
                )
            finally:
                await mgr.control_http.aclose()
                await mgr.fabric_http.aclose()
                await mgr.http.aclose()

    async def test_node_registry_routes_control_requests_through_control_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_http = MagicMock(spec=httpx.AsyncClient)
            data_http.request = AsyncMock(
                side_effect=AssertionError("data-plane pool must not be used for control RPC")
            )
            control_http = MagicMock(spec=httpx.AsyncClient)
            control_http.request = AsyncMock(
                return_value=httpx.Response(
                    200,
                    json={"ok": True},
                    request=httpx.Request("GET", "http://10.0.0.2:7878/api/agent/health"),
                )
            )
            registry = cluster.NodeRegistry(
                Path(tmp), data_http, controller_id="ctrl-1", control_http=control_http,
            )
            registry.nodes = [{
                "id": "n1",
                "name": "node-1",
                "agent_url": "http://10.0.0.2:7878",
                "agent_token": "tok",
                "enabled": True,
            }]
            res = await registry.request("n1", "GET", "/api/agent/health", timeout=3)
            self.assertEqual(res, {"ok": True})
            control_http.request.assert_awaited_once()

    def test_retrying_docker_client_raises_max_pool_size(self):
        fake_docker_client = MagicMock()
        with patch.object(manager_mod.docker, "from_env", return_value=fake_docker_client) as mock_from_env:
            wrapper = manager_mod._RetryingDockerClient()
            _ = wrapper.containers
        mock_from_env.assert_called_once_with(
            max_pool_size=manager_mod.DOCKER_MAX_POOL_SIZE,
        )


class SingleFlightContainerAndCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_list_containers_coalesces_single_docker_scan(self):
        mgr = manager_mod.Manager.__new__(manager_mod.Manager)
        started = threading.Event()
        release = threading.Event()
        call_count = 0

        def fake_list(all=True):
            nonlocal call_count
            call_count += 1
            started.set()
            release.wait(timeout=2.0)
            return [SimpleNamespace(id="abc")]

        mgr.client = SimpleNamespace(containers=SimpleNamespace(list=fake_list))
        mgr._container_summary = lambda c: {"name": f"c-{c.id}", "status": "running", "managed": False}

        tasks = [
            asyncio.create_task(mgr.list_containers(with_phase=False))
            for _ in range(15)
        ]
        await asyncio.to_thread(started.wait, 2.0)
        await asyncio.sleep(0.02)
        release.set()
        results = await asyncio.gather(*tasks)

        self.assertEqual(call_count, 1)
        self.assertEqual(len(results), 15)
        # Returned dicts must be independent copies so callers cannot race.
        results[0][0]["status"] = "mutated"
        self.assertEqual(results[1][0]["status"], "running")

        # Subsequent sequential call hits Docker fresh (0ms TTL).
        fresh = await mgr.list_containers(with_phase=False)
        self.assertEqual(call_count, 2)
        self.assertEqual(fresh[0]["status"], "running")

    async def test_deployments_does_not_fan_out_when_cached_state_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_manager = SimpleNamespace(
                deployments=[{
                    "id": "dep-1",
                    "name": "qwen4",
                    "model": "Qwen/Qwen4-35B-A3B-FP8",
                    "engine": "vllm",
                    "mode": "single",
                    "desired_state": "running",
                    "status": "starting",
                    "node_ids": ["local"],
                    "members": [{
                        "node_id": "local",
                        "container_name": "cluster-dep-1-r0",
                        "port": 8000,
                        "status": "running",
                    }],
                }],
                cached_state=AsyncMock(side_effect=RuntimeError("state refresh failed")),
                cluster_nodes=AsyncMock(side_effect=AssertionError("must not fan out cluster_nodes")),
                list_containers=AsyncMock(side_effect=AssertionError("must not fan out list_containers")),
                active_requests=lambda: [],
                http=MagicMock(),
            )
            service = SparkDeckService(fake_manager, Path(tmp))
            try:
                service.store.add_deployment(Deployment(
                    id="rec-1",
                    alias="qwen4-35b",
                    kind=DeploymentKind.MANAGED,
                    runtime=RuntimeKind.VLLM,
                    desired_state="running",
                    model=ModelIdentity("Qwen/Qwen4-35B-A3B-FP8"),
                    settings={"manager_deployment_id": "dep-1", "node_ids": ["local"]},
                ))

                listed = await service.deployments()
                self.assertEqual(len(listed), 1)
                fake_manager.cached_state.assert_awaited_once()
                fake_manager.cluster_nodes.assert_not_awaited()
                fake_manager.list_containers.assert_not_awaited()
            finally:
                service.store.close()


class PromptGateTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_gate_acquire_times_out_and_cleans_up_waiter(self):
        gate = PromptGate(lambda: 1)
        lease = await gate.acquire()
        cancel = asyncio.Event()
        try:
            with self.assertRaises(TimeoutError):
                await gate.acquire(cancel=cancel, timeout=0.05)
            # Timed-out waiter must be removed from the queue.
            self.assertEqual(len(gate._waiting), 0)
            self.assertEqual(gate.active, 1)
        finally:
            lease.release()

        # Gate remains healthy for subsequent callers after timeout.
        self.assertEqual(gate.active, 0)
        lease2 = await gate.acquire(cancel=cancel, timeout=0.5)
        self.assertEqual(gate.active, 1)
        lease2.release()
        self.assertEqual(gate.active, 0)

    async def test_prompt_gates_run_passes_timeout(self):
        gates = PromptGates(lambda: 1)
        hold = asyncio.Event()
        entered = asyncio.Event()

        async def first_factory():
            entered.set()
            await hold.wait()
            return "done"

        first_task = asyncio.create_task(gates.run("g1", first_factory))
        await entered.wait()
        try:
            with self.assertRaises(TimeoutError):
                await gates.run("g1", lambda: asyncio.sleep(0), timeout=0.05)
        finally:
            hold.set()
            self.assertEqual(await first_task, "done")


if __name__ == "__main__":
    unittest.main()
