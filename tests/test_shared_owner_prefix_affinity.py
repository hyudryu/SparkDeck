"""Regression tests for prefix-cache affinity across independent shared-model deployments."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from unittest.mock import AsyncMock

from tests.test_model_routing_policies import build_service, live_rows


def _chat_prompt(task: str, turn: int = 1, *, stream: bool = False) -> dict:
    messages = [
        {"role": "system", "content": "Shared code review system prompt"},
        {"role": "user", "content": f"Review task: {task}"},
    ]
    if turn >= 2:
        messages += [
            {"role": "assistant", "content": "Let me inspect the diff."},
            {"role": "user", "content": "Continue with step 2."},
        ]
    if turn >= 3:
        messages += [
            {"role": "assistant", "content": "Checked file A."},
            {"role": "user", "content": "Now verify edge cases."},
        ]
    return {"model": "shared-name", "messages": messages, "stream": stream}


class SharedOwnerPrefixAffinityTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiturn_continuation_sticks_to_warm_single_deployment(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            started = []

            async def cluster_inference(manager_id, *args, **kwargs):
                started.append(manager_id)
                return {"model": "shared-name", "choices": [], "usage": {}}

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                service.deployments = AsyncMock(return_value=rows)

                # Turn 1 lands on cluster-one; turns 2 and 3 MUST stay on cluster-one
                # instead of alternating 50/50 across cluster-one and cluster-two.
                await service.proxy(_chat_prompt("PR #42", turn=1), "chat/completions")
                await service.proxy(_chat_prompt("PR #42", turn=2), "chat/completions")
                await service.proxy(_chat_prompt("PR #42", turn=3), "chat/completions")
                self.assertEqual(started, ["cluster-one", "cluster-one", "cluster-one"])

                # A brand-new unrelated conversation with identical system prompt
                # must NOT falsely pin to cluster-one — it rotates to cluster-two,
                # and its own follow-up sticks to cluster-two!
                await service.proxy(_chat_prompt("PR #99", turn=1), "chat/completions")
                await service.proxy(_chat_prompt("PR #99", turn=2), "chat/completions")
                self.assertEqual(
                    started,
                    ["cluster-one", "cluster-one", "cluster-one", "cluster-two", "cluster-two"],
                )
            finally:
                await manager.http.aclose()
                await service.close()

    async def test_concurrent_jitter_stays_sticky_until_lead_limit_then_spills(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            started = []

            async def cluster_inference(manager_id, *args, **kwargs):
                started.append(manager_id)
                return {"model": "shared-name", "choices": [], "usage": {}}

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                service.deployments = AsyncMock(return_value=rows)

                # Warm conversation on record-one (cluster-one).
                await service.proxy(_chat_prompt("conv-A", turn=1), "chat/completions")
                self.assertEqual(started[-1], "cluster-one")

                # Simulate normal concurrency jitter: record-one has +3 more active
                # requests than record-two (13 vs 10; lead limit at least=10 is 5).
                service._model_routing_inflight["record-one"] = 13
                service._model_routing_inflight["record-two"] = 10
                await service.proxy(_chat_prompt("conv-A", turn=2), "chat/completions")
                self.assertEqual(started[-1], "cluster-one")

                # Exceed lead limit (15 vs 10 -> diff=5 >= lead_limit=5): must spill!
                service._model_routing_inflight["record-one"] = 15
                service._model_routing_inflight["record-two"] = 10
                await service.proxy(_chat_prompt("conv-A", turn=2), "chat/completions")
                self.assertEqual(started[-1], "cluster-two")
            finally:
                await manager.http.aclose()
                await service.close()

    async def test_saturated_cached_owner_yields_to_sibling_with_free_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            started = []

            async def cluster_inference(manager_id, *args, **kwargs):
                started.append(manager_id)
                return {"model": "shared-name", "choices": [], "usage": {}}

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                rows[0]["settings"] = {**rows[0]["settings"], "max_concurrency": 4}
                rows[1]["settings"] = {**rows[1]["settings"], "max_concurrency": 4}
                service.deployments = AsyncMock(return_value=rows)

                await service.proxy(_chat_prompt("conv-sat", turn=1), "chat/completions")
                self.assertEqual(started[-1], "cluster-one")

                # record-one is at its concurrency cap (4/4), record-two has free slots (3/4).
                service._model_routing_inflight["record-one"] = 4
                service._model_routing_inflight["record-two"] = 3
                await service.proxy(_chat_prompt("conv-sat", turn=2), "chat/completions")
                self.assertEqual(started[-1], "cluster-two")
            finally:
                await manager.http.aclose()
                await service.close()

    async def test_streaming_remembers_only_clean_done_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            started = []

            async def ok_stream():
                yield 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                yield "data: [DONE]\n\n"

            async def err_stream():
                yield 'data: {"error":{"message":"boom"}}\n\n'
                yield "data: [DONE]\n\n"

            async def truncated_stream():
                yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'

            responses = [err_stream(), {"model": "shared-name", "choices": [], "usage": {}},
                         truncated_stream(), {"model": "shared-name", "choices": [], "usage": {}},
                         ok_stream(), {"model": "shared-name", "choices": [], "usage": {}}]

            async def cluster_inference(manager_id, *args, **kwargs):
                started.append(manager_id)
                return responses.pop(0)

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                service.deployments = AsyncMock(return_value=rows)

                # 1) Errored stream does NOT teach affinity -> follow-up rotates to sibling
                s = await service.proxy(_chat_prompt("err-conv", turn=1, stream=True), "chat/completions")
                async for _ in s:
                    pass
                await service.proxy(_chat_prompt("err-conv", turn=2), "chat/completions")
                self.assertEqual(started[:2], ["cluster-one", "cluster-two"])

                # 2) Truncated stream (missing [DONE]) does NOT teach affinity -> rotates
                s2 = await service.proxy(_chat_prompt("trunc-conv", turn=1, stream=True), "chat/completions")
                async for _ in s2:
                    pass
                await service.proxy(_chat_prompt("trunc-conv", turn=2), "chat/completions")
                self.assertEqual(started[2:4], ["cluster-one", "cluster-two"])

                # 3) Clean [DONE] stream DOES teach affinity -> follow-up sticks!
                s3 = await service.proxy(_chat_prompt("good-conv", turn=1, stream=True), "chat/completions")
                async for _ in s3:
                    pass
                await service.proxy(_chat_prompt("good-conv", turn=2), "chat/completions")
                self.assertEqual(started[4:6], ["cluster-one", "cluster-one"])
            finally:
                await manager.http.aclose()
                await service.close()

    async def test_redeploy_and_caller_boundary_invalidate_shared_owner_affinity(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            started = []

            async def cluster_inference(manager_id, *args, **kwargs):
                started.append(manager_id)
                return {"model": "shared-name", "choices": [], "usage": {}}

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                service.deployments = AsyncMock(return_value=rows)

                await service.proxy(_chat_prompt("iso-conv", turn=1), "chat/completions", caller_ip="10.0.0.1")
                # Different caller_ip must NOT inherit caller 10.0.0.1's cache hint.
                await service.proxy(_chat_prompt("iso-conv", turn=2), "chat/completions", caller_ip="10.0.0.2")
                self.assertEqual(started[:2], ["cluster-one", "cluster-two"])

                # Same caller_ip after a redeploy (last_deployed_at changed) must invalidate old hint.
                rows[0]["last_deployed_at"] = "2026-10-12T00:00:00Z"
                rows[1]["last_deployed_at"] = "2026-10-13T00:00:00Z"
                await service.proxy(_chat_prompt("iso-conv", turn=2), "chat/completions", caller_ip="10.0.0.1")
                self.assertEqual(started[-1], "cluster-two")
            finally:
                await manager.http.aclose()
                await service.close()

    async def test_40_concurrent_alternating_sessions_stay_sticky_and_balanced(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, service = build_service(directory)
            first_owner: dict[str, str] = {}
            sticky_hits = 0
            sticky_total = 0

            async def cluster_inference(manager_id, *args, **kwargs):
                await asyncio.sleep(0.001)
                return {"model": "shared-name", "choices": [], "usage": {}}

            manager.proxy_cluster_inference = cluster_inference
            try:
                rows = live_rows()
                rows[0]["last_deployed_at"] = "2026-10-10T00:00:00Z"
                service.deployments = AsyncMock(return_value=rows)

                # Turn 1 for 40 independent sessions
                for i in range(40):
                    key = f"session-{i}"
                    before = list(service._model_routing_inflight.items())
                    # Observe which deployment was picked by wrapping proxy_cluster_inference
                    picked = []

                    async def rec(manager_id, *args, **kwargs):
                        picked.append(manager_id)
                        return {"model": "shared-name", "choices": [], "usage": {}}

                    manager.proxy_cluster_inference = rec
                    await service.proxy(_chat_prompt(key, turn=1), "chat/completions")
                    first_owner[key] = picked[0]

                # Must spread 20/20 across the two deployments on Turn 1
                self.assertEqual(sum(1 for v in first_owner.values() if v == "cluster-one"), 20)
                self.assertEqual(sum(1 for v in first_owner.values() if v == "cluster-two"), 20)

                # Turns 2 and 3 interleaved across all 40 sessions must stay 100% sticky!
                for turn in (2, 3):
                    for i in range(40):
                        key = f"session-{i}"
                        picked = []

                        async def rec2(manager_id, *args, **kwargs):
                            picked.append(manager_id)
                            return {"model": "shared-name", "choices": [], "usage": {}}

                        manager.proxy_cluster_inference = rec2
                        await service.proxy(_chat_prompt(key, turn=turn), "chat/completions")
                        sticky_total += 1
                        if picked[0] == first_owner[key]:
                            sticky_hits += 1
                self.assertEqual(sticky_hits, sticky_total)
            finally:
                await manager.http.aclose()
                await service.close()
