import json
import unittest
from unittest import mock

import manager as manager_module
from manager import Manager


def sse(choice: dict) -> str:
    return f"data: {json.dumps({'choices': [choice]})}"


class StreamTokenRateTests(unittest.TestCase):
    @staticmethod
    def recording_manager() -> Manager:
        instance = Manager.__new__(Manager)
        instance.token_stats = {}
        instance.session_token_stats = {}
        instance.hourly_token_stats = {}
        instance.token_usage_sync = None
        instance._record_speed_sample = mock.Mock()
        instance._save_token_stats = mock.Mock()
        instance._save_hourly_token_stats = mock.Mock()
        instance._queue_speed_samples_save = mock.Mock()
        return instance

    def test_records_session_prompt_processing_speed_inputs(self) -> None:
        instance = self.recording_manager()

        instance._record_tokens(
            "model", 1_200, 100, gen_time_s=2.0, cached_tokens=1_000,
            pp_time_s=0.5,
        )

        session = instance.session_token_stats["model"]
        self.assertEqual(session["pp_tokens"], 200)
        self.assertEqual(session["pp_time_s"], 0.5)
        self.assertEqual(session["pp_tokens"] / session["pp_time_s"], 400)

    def test_records_vllm_prompt_token_detail_cache_hits(self) -> None:
        instance = self.recording_manager()

        instance._record_usage("model", {
            "prompt_tokens": 1_200,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 1_000},
        }, pp_time_s=0.5)

        session = instance.session_token_stats["model"]
        self.assertEqual(session["input"], 1_200)
        self.assertEqual(session["cached"], 1_000)
        self.assertEqual(session["pp_tokens"], 200)

    def test_cache_detail_must_be_explicit_for_prompt_speed(self) -> None:
        self.assertFalse(Manager._usage_has_cached_prompt_tokens({
            "prompt_tokens": 216_000,
        }))
        self.assertTrue(Manager._usage_has_cached_prompt_tokens({
            "prompt_tokens": 216_000,
            "prompt_tokens_details": {"cached_tokens": 214_000},
        }))

    def test_counts_all_mtp_token_ids_in_one_chunk(self) -> None:
        line = sse({
            "delta": {"content": " several tokens"},
            "token_ids": [10, 11, 12],
        })

        self.assertEqual(Manager._sse_chunk_token_counts(line), (0, 3))

    def test_recognizes_vllm_reasoning_field(self) -> None:
        line = sse({
            "delta": {"reasoning": "Thinking"},
            "token_ids": [20, 21],
        })

        self.assertEqual(Manager._sse_chunk_token_counts(line), (2, 0))

    def test_falls_back_to_one_token_when_ids_are_unavailable(self) -> None:
        line = sse({
            "delta": {"reasoning_content": "Thinking"},
            "token_ids": None,
        })

        self.assertEqual(Manager._sse_chunk_token_counts(line), (1, 0))

    def test_counts_tool_call_and_buffered_token_id_chunks_as_output(self) -> None:
        tool_with_ids = sse({
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"name": "read_file", "arguments": '{"path":'},
                }],
            },
            "token_ids": [101, 102],
        })
        tool_without_ids = sse({
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"arguments": '"a.py"}'},
                }],
            },
            "token_ids": None,
        })
        buffered_ids_only = sse({
            "delta": {},
            "token_ids": [201, 202, 203],
        })
        empty_role_chunk = sse({
            "delta": {"role": "assistant", "content": ""},
            "token_ids": [],
        })

        self.assertEqual(Manager._sse_chunk_token_counts(tool_with_ids), (0, 2))
        self.assertEqual(Manager._sse_chunk_token_counts(tool_without_ids), (0, 1))
        self.assertEqual(Manager._sse_chunk_token_counts(buffered_ids_only), (0, 3))
        self.assertEqual(Manager._sse_chunk_token_counts(empty_role_chunk), (0, 0))

    def test_decode_time_accumulates_wall_clock_union_not_sum_across_concurrent_streams(self) -> None:
        instance = self.recording_manager()
        # Simulate 16 overlapping 480s streams ending at t=1480 (wall time 480s,
        # NOT 16 * 480 = 7680s / 2.1 hr), plus an out-of-order enclosing stream
        # [900, 1500] and a disjoint stream [2000, 2030].
        timestamps = [1480.0] * 16 + [1500.0, 2030.0]
        with mock.patch.object(manager_module.time, "time", side_effect=timestamps):
            for _ in range(16):
                instance._record_tokens("model", 100, 200, gen_time_s=480.0)
            instance._record_tokens("model", 100, 200, gen_time_s=600.0)
            instance._record_tokens("model", 100, 50, gen_time_s=30.0)

        rec = instance.token_stats["model"]
        # Legacy gen_time_s retains the per-request sum; decode_time_s tracks
        # union([1000, 1480], [900, 1500], [2000, 2030]) = 600 + 30 = 630s.
        self.assertAlmostEqual(rec["gen_time_s"], 16 * 480.0 + 600.0 + 30.0)
        self.assertAlmostEqual(rec["decode_time_s"], 630.0)
        self.assertAlmostEqual(instance.session_token_stats["model"]["decode_time_s"], 630.0)

    def test_decode_time_handles_staggered_and_out_of_order_completions(self) -> None:
        instance = self.recording_manager()
        # Short inner stream [1010, 1020] finishes first, then enclosing
        # stream [1000, 1100], then partially overlapping stream [1080, 1130].
        with mock.patch.object(
            manager_module.time, "time", side_effect=[1020.0, 1100.0, 1130.0],
        ):
            instance._record_tokens("model", 10, 10, gen_time_s=10.0)
            instance._record_tokens("model", 10, 100, gen_time_s=100.0)
            instance._record_tokens("model", 10, 50, gen_time_s=50.0)

        self.assertAlmostEqual(instance.token_stats["model"]["decode_time_s"], 130.0)

    def test_decode_time_backfills_pre_upgrade_inflated_gen_time_from_speed_samples(self) -> None:
        instance = self.recording_manager()
        # Pre-upgrade data: 16 concurrent 480s streams produced gen_time_s=7680
        # (2.13 hr) and 160k tokens, all present in speed_samples.
        instance.token_stats = {
            "model": {
                "input": 16_000, "output": 160_000, "cached": 0, "requests": 16,
                "gen_tokens": 160_000, "gen_time_s": 7680.0,
            },
        }
        instance.speed_samples = {
            "model": [
                {"tokens": 10_000, "started_at": 1000.0, "ended_at": 1480.0}
                for _ in range(16)
            ],
        }

        # Reading before any new request already returns exact 480s (8.0 min).
        self.assertAlmostEqual(instance.active_decode_time_s(["model"]), 480.0)

        # Next request overlapping 10s of [1000, 1480] adds only 20s -> 500s.
        with mock.patch.object(manager_module.time, "time", return_value=1500.0):
            instance._record_tokens("model", 100, 500, gen_time_s=30.0)

        self.assertAlmostEqual(instance.token_stats["model"]["decode_time_s"], 500.0)

    def test_decode_time_backfill_scales_pre_window_history_when_over_sample_cap(self) -> None:
        instance = self.recording_manager()
        # 2M total tokens at 10x concurrency: 2000s raw gen_time_s (200s wall).
        # Retained 1M window has 1000s raw across 10 concurrent 100s streams.
        instance.token_stats = {
            "model": {
                "input": 2_000_000, "output": 2_000_000, "cached": 0,
                "requests": 20, "gen_tokens": 2_000_000, "gen_time_s": 2000.0,
            },
        }
        instance.speed_samples = {
            "model": [
                {"tokens": 100_000, "started_at": 1000.0, "ended_at": 1100.0}
                for _ in range(10)
            ],
        }

        self.assertAlmostEqual(instance.active_decode_time_s(["model"]), 200.0)

    def test_merged_models_preserve_overlap_after_speed_sample_eviction(self) -> None:
        instance = self.recording_manager()
        instance.speed_samples = {}
        instance._record_speed_sample = Manager._record_speed_sample.__get__(instance, Manager)
        # Two models decode concurrently for 10s over [1000, 1010].
        with mock.patch.object(manager_module.time, "time", side_effect=[1010.0, 1010.0, 2001.0]):
            instance._record_tokens("model-a", 100, 100, gen_time_s=10.0)
            instance._record_tokens("model-b", 100, 200, gen_time_s=10.0)
            self.assertAlmostEqual(
                instance.active_decode_time_s(["model-a", "model-b"]), 10.0,
            )
            # A disjoint 1s 1M-token request on model-a evicts [1000, 1010]
            # from speed_samples["model-a"]. Lifetime decode time for the
            # merged group must stay 11s, not jump to 21s.
            instance._record_tokens("model-a", 100, 1_000_000, gen_time_s=1.0)

        self.assertEqual(len(instance.speed_samples["model-a"]), 1)
        self.assertAlmostEqual(
            instance.active_decode_time_s(["model-a", "model-b"]), 11.0,
        )

    def test_live_request_reports_pp_speed_after_first_token(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0
        instance.inference_admission = lambda: {}

        with mock.patch.object(manager_module.time, "monotonic", return_value=100.0):
            request_id = instance._track_start("model", streaming=True)
            instance._track_prompt_processing(request_id, 1_200, 0.5)
            rates = instance.active_requests()

        self.assertEqual(rates["model"]["pp_tok_s"], 2_400.0)
        self.assertEqual(rates["model"]["pp_measuring"], 0)

    def test_live_request_marks_pp_as_measuring_during_prefill(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0
        instance.inference_admission = lambda: {}

        instance._track_start("model", streaming=True)
        rates = instance.active_requests()

        self.assertEqual(rates["model"]["pp_measuring"], 1)
        self.assertIsNone(rates["model"]["pp_tok_s"])

    def test_non_streaming_request_remains_active_until_track_end(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0
        instance.inference_admission = lambda: {}

        request_id = instance._track_start("model", streaming=False)

        self.assertEqual(instance.active_requests()["model"]["connections"], 1)
        self.assertIn(request_id, instance._active_reqs)

        instance._track_end(request_id)
        self.assertNotIn("model", instance.active_requests())

    def test_live_requests_are_grouped_by_caller_ip(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0
        instance.inference_admission = lambda: {}

        first = instance._track_start("model", caller_ip="192.0.2.10")
        instance._track_start("model", caller_ip="192.0.2.10")
        instance._track_start("model", caller_ip="2001:db8::20")

        self.assertEqual(instance.active_requests()["model"]["caller_ips"], {
            "192.0.2.10": 2,
            "2001:db8::20": 1,
        })

        instance._track_end(first)
        self.assertEqual(instance.active_requests()["model"]["caller_ips"], {
            "192.0.2.10": 1,
            "2001:db8::20": 1,
        })

    def test_cluster_request_records_last_used_at_start_and_end(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0
        instance.deployments = [{"id": "cluster-a", "members": []}]
        instance._deployment_last_used_saved_at = {}
        instance._save_deployments = mock.Mock()

        with mock.patch.object(manager_module.time, "time", side_effect=[100.0, 125.0]):
            request_id = instance._track_start(
                "model", streaming=True, deployment_id="cluster-a"
            )
            self.assertEqual(instance.deployments[0]["last_used_at"], 100.0)
            instance._track_end(request_id)

        self.assertEqual(instance.deployments[0]["last_used_at"], 125.0)
        self.assertEqual(instance._save_deployments.call_count, 2)

    def test_live_rate_uses_token_count_not_event_count(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0

        with mock.patch.object(manager_module.time, "monotonic", return_value=100.0):
            request_id = instance._track_start("model", streaming=True)
            instance._track_output(request_id, 99.0, "output", count=3)
            rates = instance.active_requests()

        self.assertEqual(rates["model"]["output_tok_s"], 3.0)
        self.assertEqual(rates["model"]["decoded_tokens"], 3)

    def test_live_decoded_tokens_include_reasoning_and_visible_output(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0

        with mock.patch.object(manager_module.time, "monotonic", return_value=100.0):
            request_id = instance._track_start("model", streaming=True)
            instance._track_output(request_id, 99.0, "thinking", count=5)
            instance._track_output(request_id, 99.5, "output", count=2)
            rates = instance.active_requests()

        self.assertEqual(rates["model"]["decoded_tokens"], 7)

    def test_paused_replay_stream_is_not_reported_as_running(self) -> None:
        instance = Manager.__new__(Manager)
        instance._req_seq = 0
        instance._active_reqs = {}
        instance._trailing_window = 5.0

        running = instance._track_start("model", streaming=True)
        paused = instance._track_start("model", streaming=True)
        instance._active_reqs[paused]["paused"] = True

        rates = instance.active_requests()

        self.assertEqual(rates["model"]["connections"], 1)
        self.assertEqual(rates["model"]["decoded_tokens"], 0)
        self.assertIn(running, instance._active_reqs)
        self.assertIn(paused, instance._active_reqs)


class VllmStreamUsageTests(unittest.IsolatedAsyncioTestCase):
    async def test_continuous_usage_populates_live_pp_and_records_only_final_snapshot(self) -> None:
        first_usage = {
            "prompt_tokens": 1_200,
            "completion_tokens": 1,
        }
        final_usage = {
            **first_usage,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 1_000},
        }
        lines = [
            f"data: {json.dumps({'choices': [{'delta': {'content': 'a'}, 'token_ids': [1]}], 'usage': first_usage})}",
            f"data: {json.dumps({'choices': [{'delta': {'content': 'b'}, 'token_ids': [2]}], 'usage': final_usage})}",
            "data: [DONE]",
        ]

        class Response:
            status_code = 200

            async def aiter_lines(self):
                for line in lines:
                    yield line
                raise AssertionError("terminal DONE must finish without waiting for EOF")

        class StreamContext:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *_args):
                return None

        class Http:
            def __init__(self):
                self.body = None

            def stream(self, _method, _url, *, json, timeout):
                self.body = json
                return StreamContext()

        instance = Manager.__new__(Manager)
        instance.http = Http()
        instance._active_reqs = {}
        instance._track_start = mock.Mock(return_value=7)
        instance._track_output = mock.Mock()
        instance._track_prompt_processing = mock.Mock()
        instance._record_usage = mock.Mock()
        instance._track_end = mock.Mock()
        instance._release_inference_slot = mock.Mock()

        stream = instance._vllm_stream(
            "http://localhost/v1/chat/completions",
            {"model": "model", "stream": True},
            "model",
        )
        first_chunk = await stream.__anext__()
        self.assertIn('"completion_tokens": 1', first_chunk)
        # The real vLLM early snapshot has no cached-token detail. Treating
        # that as zero cache hits would briefly report all 1,200 tokens as
        # newly processed and wildly inflate live PP speed.
        instance._track_prompt_processing.assert_not_called()
        remaining = [chunk async for chunk in stream]

        self.assertTrue(remaining)
        self.assertTrue(
            instance.http.body["stream_options"]["continuous_usage_stats"]
        )
        pp_args = instance._track_prompt_processing.call_args.args
        self.assertEqual(pp_args[:2], (7, 200))
        self.assertGreater(pp_args[2], 0)
        instance._record_usage.assert_called_once()
        usage_args = instance._record_usage.call_args.args
        self.assertEqual(usage_args[:2], ("model", final_usage))
        self.assertGreaterEqual(usage_args[2], 0)
        self.assertGreater(usage_args[3], 0)

    async def test_vllm_stream_measures_decode_time_for_tool_call_chunks(self) -> None:
        final_usage = {
            "prompt_tokens": 500,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 100},
        }
        lines = [
            (101.0, f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'ls', 'arguments': ''}}]}, 'token_ids': [1, 2]}]})}"),
            (103.5, f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{\"path\": \".\"}'}}]}, 'token_ids': [3, 4]}], 'usage': final_usage})}"),
            (103.5, "data: [DONE]"),
        ]
        clock = [100.0]

        class Response:
            status_code = 200

            async def aiter_lines(self):
                for ts, line in lines:
                    clock[0] = ts
                    yield line

        class StreamContext:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *_args):
                return None

        class Http:
            def stream(self, _method, _url, *, json, timeout):
                return StreamContext()

        instance = Manager.__new__(Manager)
        instance.http = Http()
        instance._active_reqs = {}
        instance._track_start = mock.Mock(return_value=9)
        instance._track_output = mock.Mock()
        instance._track_prompt_processing = mock.Mock()
        instance._record_usage = mock.Mock()
        instance._track_end = mock.Mock()
        instance._release_inference_slot = mock.Mock()

        with mock.patch.object(
            manager_module.time, "monotonic", side_effect=lambda: clock[0],
        ):
            stream = instance._vllm_stream(
                "http://localhost/v1/chat/completions",
                {"model": "model", "stream": True},
                "model",
            )
            _ = [chunk async for chunk in stream]

        instance._record_usage.assert_called_once()
        usage_args = instance._record_usage.call_args.args
        self.assertEqual(usage_args[:2], ("model", final_usage))
        self.assertAlmostEqual(usage_args[2], 2.5)
        self.assertAlmostEqual(usage_args[3], 1.0)

    async def test_unsloth_stream_records_only_final_usage_snapshot(self) -> None:
        early_usage = {"prompt_tokens": 100, "completion_tokens": 1}
        final_usage = {"prompt_tokens": 100, "completion_tokens": 4}
        lines = [
            (11.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'a'}}], 'usage': early_usage})}"),
            (14.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'b'}}], 'usage': final_usage})}"),
            (14.0, "data: [DONE]"),
        ]
        clock = [10.0]

        class Response:
            status_code = 200

            async def aiter_lines(self):
                for ts, line in lines:
                    clock[0] = ts
                    yield line

        class StreamContext:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *_args):
                return None

        class Http:
            def stream(self, _method, _url, *, json, timeout):
                return StreamContext()

        instance = Manager.__new__(Manager)
        instance.http = Http()
        instance._active_reqs = {}
        instance._track_start = mock.Mock(return_value=11)
        instance._track_output = mock.Mock()
        instance._track_prompt_processing = mock.Mock()
        instance._record_usage = mock.Mock()
        instance._track_end = mock.Mock()

        with mock.patch.object(
            manager_module.time, "monotonic", side_effect=lambda: clock[0],
        ):
            chunks = [
                chunk async for chunk in instance._unsloth_stream(
                    "http://127.0.0.1:8080/v1/chat/completions",
                    {"model": "model", "stream": True},
                    "model",
                )
            ]

        self.assertEqual(len(chunks), 3)
        instance._record_usage.assert_called_once()
        usage_args = instance._record_usage.call_args.args
        self.assertEqual(usage_args[:2], ("model", final_usage))
        self.assertAlmostEqual(usage_args[2], 3.0)
        self.assertAlmostEqual(usage_args[3], 1.0)

    async def test_unsloth_stream_finalizes_usage_at_done_before_trailing_transport_error(self) -> None:
        final_usage = {"prompt_tokens": 100, "completion_tokens": 4}
        lines = [
            (11.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'a'}}]})}"),
            (13.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'b'}}], 'usage': final_usage})}"),
            (13.0, "data: [DONE]"),
        ]
        clock = [10.0]

        class Response:
            status_code = 200

            async def aiter_lines(self):
                for ts, line in lines:
                    clock[0] = ts
                    yield line
                raise RuntimeError("trailing transport disconnect after DONE")

        class StreamContext:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *_args):
                return None

        class Http:
            def stream(self, _method, _url, *, json, timeout):
                return StreamContext()

        instance = Manager.__new__(Manager)
        instance.http = Http()
        instance._active_reqs = {}
        instance._track_start = mock.Mock(return_value=12)
        instance._track_output = mock.Mock()
        instance._track_prompt_processing = mock.Mock()
        instance._record_usage = mock.Mock()
        instance._track_end = mock.Mock()

        with mock.patch.object(
            manager_module.time, "monotonic", side_effect=lambda: clock[0],
        ):
            chunks = [
                chunk async for chunk in instance._unsloth_stream(
                    "http://127.0.0.1:8080/v1/chat/completions",
                    {"model": "model", "stream": True},
                    "model",
                )
            ]

        self.assertEqual(len(chunks), 3)
        instance._record_usage.assert_called_once()
        usage_args = instance._record_usage.call_args.args
        self.assertEqual(usage_args[:2], ("model", final_usage))
        self.assertAlmostEqual(usage_args[2], 2.0)
        self.assertAlmostEqual(usage_args[3], 1.0)

    async def test_delayed_terminal_event_anchors_decode_interval_to_last_output_chunk(self) -> None:
        # Stream 1 decodes [1000, 1010] but its terminal [DONE] is delayed to 1020.
        # Stream 2 decodes [1010, 1020] and finishes at 1020.
        # Combined decode time must be 20s, not 10s.
        usage = {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        stream1_lines = [
            (1000.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'a'}, 'token_ids': [1]}]})}"),
            (1010.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'b'}, 'token_ids': [2]}], 'usage': usage})}"),
            (1020.0, "data: [DONE]"),
        ]
        stream2_lines = [
            (1010.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'c'}, 'token_ids': [3]}]})}"),
            (1020.0, f"data: {json.dumps({'choices': [{'delta': {'content': 'd'}, 'token_ids': [4]}], 'usage': usage})}"),
            (1020.0, "data: [DONE]"),
        ]
        clock = [999.0]

        def make_http(timed_lines):
            class Response:
                status_code = 200

                async def aiter_lines(self):
                    for ts, line in timed_lines:
                        clock[0] = ts
                        yield line

            class StreamContext:
                async def __aenter__(self):
                    return Response()

                async def __aexit__(self, *_args):
                    return None

            class Http:
                def stream(self, _method, _url, *, json, timeout):
                    return StreamContext()

            return Http()

        instance = StreamTokenRateTests.recording_manager()
        instance.speed_samples = {}
        instance._record_speed_sample = Manager._record_speed_sample.__get__(instance, Manager)
        instance._active_reqs = {}
        instance._track_start = mock.Mock(return_value=1)
        instance._track_output = mock.Mock()
        instance._track_prompt_processing = mock.Mock()
        instance._track_end = mock.Mock()
        instance._release_inference_slot = mock.Mock()

        with mock.patch.object(
            manager_module.time, "monotonic", side_effect=lambda: clock[0],
        ), mock.patch.object(
            manager_module.time, "time", side_effect=lambda: clock[0],
        ):
            instance.http = make_http(stream1_lines)
            _ = [chunk async for chunk in instance._vllm_stream(
                "http://localhost/v1/chat/completions",
                {"model": "model", "stream": True},
                "model",
            )]
            clock[0] = 1009.0
            instance.http = make_http(stream2_lines)
            _ = [chunk async for chunk in instance._vllm_stream(
                "http://localhost/v1/chat/completions",
                {"model": "model", "stream": True},
                "model",
            )]

        self.assertAlmostEqual(instance.token_stats["model"]["decode_time_s"], 20.0)
        self.assertAlmostEqual(instance.active_decode_time_s(["model"]), 20.0)


if __name__ == "__main__":
    unittest.main()
