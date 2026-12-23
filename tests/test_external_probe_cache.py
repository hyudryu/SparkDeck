"""External endpoint probe caching regressions.

``SparkDeckService.deployments()`` sits on the hot path of ``/v1/models`` and
``/v1/chat/completions``. Probing every registered external endpoint inline
without caching caused a single unreachable external deployment to add its full
health-check timeout to every request. These tests verify caching,
stale-while-revalidate, single-flight deduplication, non-blocking proxy
routing, and invalidation on delete/close.
"""

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

from sparkdeck.models import Deployment, DeploymentKind, ModelIdentity, RuntimeKind
from sparkdeck.service import (
    EXTERNAL_PROBE_STALE_SECONDS,
    EXTERNAL_PROBE_TTL_SECONDS,
    SparkDeckService,
)


class _FakeManager:
    def __init__(self, containers: list[dict] | None = None):
        self.http = httpx.AsyncClient()
        self.deployments: list[dict] = []
        self._containers = list(containers or [])
        self.list_containers = AsyncMock(side_effect=lambda: list(self._containers))
        self.embedding_models = AsyncMock(return_value={"models": []})
        self._unsloth_loaded_model = Mock(return_value=None)
        self._vllm_chat = AsyncMock(return_value={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "deepseek-v4.1-flash",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "OK"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        })

    async def aclose(self) -> None:
        await self.http.aclose()


def _external_deployment(dep_id: str, alias: str, model: str = "org/ext") -> Deployment:
    return Deployment(
        id=dep_id,
        alias=alias,
        runtime=RuntimeKind.SGLANG,
        kind=DeploymentKind.EXTERNAL,
        model=ModelIdentity(model),
        base_url_set=True,
    )


class ExternalProbeCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_unreachable_external_verdict_is_cached_across_deployments_and_models(self):
        health = AsyncMock(side_effect=RuntimeError("timed out"))
        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager()
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("dead-ext", "dead-ext"),
                "http://10.0.0.99:8000",
            )
            with patch.object(
                service.registry, "get",
                Mock(return_value=SimpleNamespace(health=health)),
            ):
                first = await service.deployments()
                second = await service.deployments()
                await service.models()

            self.assertEqual(health.await_count, 1)
            self.assertEqual(first[0]["status"], "error")
            self.assertEqual(first[0]["last_error"], "Endpoint health check failed")
            self.assertEqual(second[0]["status"], "error")
            await service.close()
            await manager.aclose()

    async def test_stale_verdict_serves_cache_immediately_and_refreshes_in_background(self):
        gate = asyncio.Event()
        calls = 0

        async def health(_http, _base_url, _cred):
            nonlocal calls
            calls += 1
            await gate.wait()

        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager()
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("ext-1", "ext-1"),
                "http://10.0.0.50:8000",
            )
            key = ("ext-1", "http://10.0.0.50:8000", "sglang", None, None)
            stale_at = time.monotonic() - (EXTERNAL_PROBE_TTL_SECONDS + 1.0)
            self.assertLess(time.monotonic() - stale_at, EXTERNAL_PROBE_STALE_SECONDS)
            service._external_probe_cache[key] = (stale_at, False)

            with patch.object(
                service.registry, "get",
                Mock(return_value=SimpleNamespace(health=health)),
            ):
                # Must return the cached error verdict without waiting on gate.
                during_refresh = await asyncio.wait_for(service.deployments(), timeout=1.5)
                self.assertEqual(during_refresh[0]["status"], "error")
                self.assertIn(key, service._external_probe_tasks)

                # Once the background probe finishes, the next call sees recovery.
                gate.set()
                await asyncio.wait_for(service._external_probe_tasks[key], timeout=1.0)
                recovered = await service.deployments()
                self.assertEqual(recovered[0]["status"], "running")
                self.assertEqual(calls, 1)

            await service.close()
            await manager.aclose()

    async def test_concurrent_cold_deployments_share_single_inflight_probe(self):
        gate = asyncio.Event()
        calls = 0

        async def health(_http, _base_url, _cred):
            nonlocal calls
            calls += 1
            await gate.wait()

        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager()
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("ext-shared", "ext-shared"),
                "http://10.0.0.51:8000",
            )
            with patch.object(
                service.registry, "get",
                Mock(return_value=SimpleNamespace(health=health)),
            ):
                t1 = asyncio.create_task(service.deployments())
                t2 = asyncio.create_task(service.deployments())
                await asyncio.sleep(0.02)
                gate.set()
                r1, r2 = await asyncio.gather(t1, t2)

            self.assertEqual(calls, 1)
            self.assertEqual(r1[0]["status"], "running")
            self.assertEqual(r2[0]["status"], "running")
            await service.close()
            await manager.aclose()

    async def test_proxy_never_blocks_on_cold_slow_unrelated_external_endpoint(self):
        stuck = asyncio.Event()
        probe_urls: list[str] = []

        async def health(_http, base_url, _cred):
            probe_urls.append(base_url)
            if "10.0.0.99" in base_url:
                await stuck.wait()

        def transport_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            )

        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager(containers=[{
                "id": "abc123",
                "name": "white-whale",
                "status": "running",
                "model": "diffbot/DeepSeek-V4.1-Flash",
                "served_model": "deepseek-v4.1-flash",
                "served_models": ["deepseek-v4.1-flash"],
                "port": 8001,
                "managed": False,
                "engine": "vllm",
                "phase": {"phase": "ready", "progress": 1.0, "message": "vLLM API ready"},
            }])
            await manager.http.aclose()
            manager.http = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("dead-ext", "dead-ext", "org/dead"),
                "http://10.0.0.99:8000",
            )

            try:
                with patch.object(
                    service.registry, "get",
                    Mock(return_value=SimpleNamespace(health=health)),
                ):
                    # Even on a cold cache, proxying to white-whale must not wait
                    # for dead-ext's hung probe.
                    result = await asyncio.wait_for(
                        service.proxy(
                            {
                                "model": "deepseek-v4.1-flash",
                                "messages": [{"role": "user", "content": "Reply with OK."}],
                                "stream": False,
                            },
                            "chat/completions",
                        ),
                        timeout=1.5,
                    )

                self.assertEqual(result["choices"][0]["message"]["content"], "OK")
            finally:
                await service.close()
                await manager.aclose()
            self.assertTrue(all(t.done() for t in service._external_probe_tasks.values()))

    async def test_delete_deployment_invalidates_probe_cache_and_cancels_refresh(self):
        stuck = asyncio.Event()

        async def health(_http, _base_url, _cred):
            await stuck.wait()

        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager()
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("ext-del", "ext-del"),
                "http://10.0.0.77:8000",
            )
            key = ("ext-del", "http://10.0.0.77:8000", "sglang", None, None)
            service._external_probe_cache[key] = (
                time.monotonic() - (EXTERNAL_PROBE_TTL_SECONDS + 1.0),
                False,
            )
            with patch.object(
                service.registry, "get",
                Mock(return_value=SimpleNamespace(health=health)),
            ):
                await service.deployments()
                task = service._external_probe_tasks.get(key)
                self.assertIsNotNone(task)

                await service.delete_deployment("ext-del")
                await asyncio.sleep(0)

            self.assertNotIn(key, service._external_probe_cache)
            self.assertNotIn(key, service._external_probe_tasks)
            self.assertTrue(task.cancelled())
            await service.close()
            await manager.aclose()

    async def test_invalidation_during_cold_probe_does_not_cancel_waiting_caller(self):
        started = asyncio.Event()
        stuck = asyncio.Event()

        async def health(_http, _base_url, _cred):
            started.set()
            await stuck.wait()

        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager()
            service = SparkDeckService(manager, Path(directory))
            service.store.add_deployment(
                _external_deployment("ext-race", "ext-race"),
                "http://10.0.0.88:8000",
            )
            try:
                with patch.object(
                    service.registry, "get",
                    Mock(return_value=SimpleNamespace(health=health)),
                ):
                    waiter = asyncio.create_task(service.deployments())
                    await asyncio.wait_for(started.wait(), timeout=1.5)
                    key = ("ext-race", "http://10.0.0.88:8000", "sglang", None, None)
                    probe_task = service._external_probe_tasks[key]

                    await service.delete_deployment("ext-race")
                    result = await asyncio.wait_for(waiter, timeout=1.5)

                self.assertIsInstance(result, list)
                self.assertTrue(probe_task.cancelled())
            finally:
                await service.close()
                await manager.aclose()

    async def test_discovered_container_restart_does_not_reuse_pre_stop_healthy_verdict(self):
        healthy_now = True

        async def health(_http, _base_url, _cred):
            if not healthy_now:
                raise RuntimeError("connection refused")

        container = {
            "id": "abc123",
            "name": "white-whale",
            "status": "running",
            "model": "diffbot/DeepSeek-V4.1-Flash",
            "served_model": "deepseek-v4.1-flash",
            "served_models": ["deepseek-v4.1-flash"],
            "port": 8001,
            "managed": False,
            "engine": "vllm",
            "started_at": "2026-12-23T01:00:00Z",
            "phase": {"phase": "ready", "progress": 1.0, "message": "vLLM API ready"},
        }
        with tempfile.TemporaryDirectory() as directory:
            manager = _FakeManager(containers=[container])
            service = SparkDeckService(manager, Path(directory))
            try:
                with patch.object(
                    service.registry, "get",
                    Mock(return_value=SimpleNamespace(health=health)),
                ):
                    # 1. Container is healthy and cached.
                    first = await service.deployments()
                    self.assertEqual(first[0]["status"], "running")

                    # 2. Container restarts (new started_at, still loading weights, port closed).
                    healthy_now = False
                    manager._containers = [{
                        **container,
                        "status": "running",
                        "started_at": "2026-12-23T02:00:00Z",
                        "phase": {"phase": "loading", "progress": 0.2, "message": "Loading weights"},
                    }]
                    restarted = await service.deployments()
                    self.assertEqual(restarted[0]["status"], "starting")

                    # 3. Even without started_at changing, observing a stopped container
                    # invalidates any cached healthy verdict before it starts again.
                    healthy_now = True
                    manager._containers = [{
                        **container,
                        "started_at": None,
                        "created": None,
                        "status": "running",
                        "phase": {"phase": "ready", "progress": 1.0, "message": "vLLM API ready"},
                    }]
                    self.assertEqual((await service.deployments())[0]["status"], "running")

                    manager._containers = [{
                        **container,
                        "started_at": None,
                        "created": None,
                        "status": "exited",
                        "phase": {"phase": "stopped", "progress": 0.0, "message": "Stopped"},
                    }]
                    self.assertEqual((await service.deployments())[0]["status"], "stopped")

                    healthy_now = False
                    manager._containers = [{
                        **container,
                        "started_at": None,
                        "created": None,
                        "status": "running",
                        "phase": {"phase": "loading", "progress": 0.1, "message": "Loading weights"},
                    }]
                    restarted_again = await service.deployments()
                    self.assertEqual(restarted_again[0]["status"], "starting")
            finally:
                await service.close()
                await manager.aclose()
