# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""Asynchronous scheduling admission/retirement against the installed native AsyncScheduler."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import msgspec
import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as NativeAsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.helpers.beam_requests import make_batch_request
from tests.helpers.gr_config import publish_test_limits
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import (
    PREFILL_BUDGET_EXCEEDED_CODE,
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    admission_rejected,
)
from vllm_gr.v1.beam.dispatch import (
    GR_BATCH_RESULT_ATTR,
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRRetireResult,
    GRWorkerResult,
)
from vllm_gr.v1.core.sched.beam_async_scheduler import consume_gr_retirement
from vllm_gr.v1.core.sched.beam_session import GRResourceStatus
from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin
from vllm_gr.v1.worker.outputs import GRModelRunnerOutput

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def scheduler(tmp_path, request):
    return _make_scheduler(tmp_path, prefix_caching=getattr(request, "param", False))


def _scheduler_config() -> SchedulerConfig:
    return SchedulerConfig(
        max_model_len=64,
        is_encoder_decoder=False,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        async_scheduling=True,
        enable_chunked_prefill=False,
    )


def _scheduler_inputs(
    tmp_path: Path, *, beam: bool = True, prefix_caching: bool = False, scheduler_config: Any = None
) -> tuple[Any, Any, Any]:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "vocab_size": 16,
                "max_position_embeddings": 64,
            }
        )
    )
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            max_model_len=64,
            enforce_eager=True,
            dtype="half",
        ),
        cache_config=CacheConfig(enable_prefix_caching=prefix_caching),
        scheduler_config=scheduler_config if scheduler_config is not None else _scheduler_config(),
        additional_config={"vllm_gr": {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}},
    )
    # CPU platform setup disables asynchronous model execution. These tests
    # instantiate AsyncScheduler directly and exercise its host-only state machine.
    config.scheduler_config.async_scheduling = True
    # The model executor is simulated; admission still needs its CUDA identity.
    config.device_config.device = torch.device("cuda")
    # Match the small host-only block table and request hasher below.
    config.cache_config.block_size = 16
    publish_test_limits(config, "cuda")
    kv = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {
                    "layer": FullAttentionManager.layer_config(
                        AttentionSpec(
                            block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16
                        )
                    )
                }
            )
        ],
    )
    config.cache_config.num_gpu_blocks = 8
    structured_output = SimpleNamespace(should_advance=lambda _: False)
    structured_output.accept_tokens = MethodType(
        StructuredOutputManager.accept_tokens, structured_output
    )
    if not beam:
        config.additional_config = {}
    return config, kv, structured_output


def _make_scheduler(tmp_path: Path, **kwargs: Any) -> Any:
    config, kv, structured_output = _scheduler_inputs(tmp_path, **kwargs)
    select_gr_scheduler(config)
    scheduler_cls = config.scheduler_config.get_scheduler_cls()
    return scheduler_cls(config, kv, structured_output, block_size=16)


class _ProfilingScheduler(NativeAsyncScheduler):
    calls = 0

    def schedule(self, throttle_prefills=False):
        self.calls += 1
        return super().schedule(throttle_prefills=throttle_prefills)


class _ProfiledGRScheduler(GRSchedulerMixin, _ProfilingScheduler):
    pass


def _first_direct_engine_core(tmp_path, case):
    from unittest.mock import Mock, patch

    import vllm.plugins as plugins
    import vllm.v1.engine.core as core

    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler
    from vllm_gr.v1.engine.core import GREngineCore
    from vllm_gr.v1.engine.wire import check_gr_wire_values

    config, kv, structured = _scheduler_inputs(tmp_path)
    original = config.scheduler_config
    assert original.scheduler_cls is None
    original_init = core.EngineCore.__init__

    executor = Mock()
    if case == "platform":
        original.scheduler_cls = _ProfilingScheduler
    elif case == "user-kv":
        config.additional_config["vllm_gr"]["gr"]["user_kv"] = {
            "enabled": True,
            "namespace": "test",
            "max_users": 1,
            "max_blocks": 8,
        }
        config.scheduler_config.enable_chunked_prefill = True
    elif case != "supported":
        from vllm.v1.core.sched.scheduler import Scheduler

        original.scheduler_cls = Scheduler
    if case == "shutdown-error":
        original.scheduler_cls = None
        structured.clear_backend = Mock()
        executor.shutdown.side_effect = RuntimeError("shutdown failed")

    factory = Mock(return_value=executor)
    platform = get_current_gr_platform(required=False)
    # Run the wire check only inside the native constructor.
    with (
        patch.object(plugins, "plugins_loaded", False),
        patch.object(platform, "validate_user_kv_startup") as validate_user_kv,
        patch.object(
            platform,
            "get_gr_scheduler_cls",
            return_value=_ProfiledGRScheduler if case == "platform" else None,
        ),
        patch.object(
            plugins,
            "load_plugins_by_group",
            return_value={"gr": check_gr_wire_values},
        ),
        patch.object(core.EngineCore, "_initialize_kv_caches", lambda self, vllm_config: kv),
        patch.object(core.EngineCore, "_initialize_effective_attention_block_size"),
        patch.object(core, "StructuredOutputManager", return_value=structured),
        patch.object(core, "measure_encoder_output_widths"),
        patch(
            "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness", return_value=2
        ) as ready,
    ):
        if case == "shutdown-error":
            ready.side_effect = RuntimeError("readiness failed")
            with pytest.raises(RuntimeError, match="readiness failed"):
                GREngineCore(config, factory, collect_stats=False)
            executor.shutdown.assert_called_once_with()
            return
        if case not in ("supported", "platform"):
            error = (
                "enable_chunked_prefill" if case == "user-kv" else "GR Beam requires the standard"
            )
            with pytest.raises(ValueError, match=error):
                GREngineCore(config, factory, collect_stats=False)
            if case == "user-kv":
                validate_user_kv.assert_called_once_with(config)
            factory.assert_not_called()
            return
        engine = GREngineCore(config, factory, collect_stats=False)
    executor.shutdown.assert_not_called()
    assert core.EngineCore.__init__ is original_init
    factory.assert_called_once_with(config)
    ready.assert_called_once_with(engine)
    assert engine.scheduler.gr_trie_count == 2
    assert type(engine.scheduler) is (
        _ProfiledGRScheduler if case == "platform" else GRAsyncScheduler
    )
    assert original.scheduler_cls is (_ProfilingScheduler if case == "platform" else None)
    engine.add_request(_beam_request("first", n=1))
    assert "first" in engine.scheduler._gr_v1_sessions
    engine.add_request(_beam_request("second", n=1))
    scheduled = engine.scheduler.schedule()
    assert list(getattr(scheduled, GR_STAGE_OUTPUT_ATTR)) == ["first"]
    if case == "platform":
        assert engine.scheduler.calls == 1
    engine.scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)
    engine.scheduler.update_from_output(scheduled, receipt(scheduled))
    assert not engine.scheduler._gr_v1_sessions


@pytest.mark.l2
@pytest.mark.parametrize(
    "case",
    ["supported", "platform", "unsupported", "shutdown-error", "user-kv"],
)
def test_first_direct_engine_core_in_fresh_process(tmp_path, case):
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pool.submit(_first_direct_engine_core, tmp_path, case).result(timeout=120)


@pytest.mark.parametrize("beam_first", [True, False])
def test_mixed_engines_select_independent_classes_in_either_order(tmp_path, beam_first):
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler

    native_schedule = AsyncScheduler.schedule
    shared = _scheduler_config()
    engines = {
        beam: _make_scheduler(tmp_path, beam=beam, scheduler_config=shared)
        for beam in (beam_first, not beam_first)
    }
    assert engines[False].scheduler_config is shared
    assert shared.scheduler_cls is None
    assert shared.get_scheduler_cls() is AsyncScheduler
    assert engines[True].scheduler_config is not shared
    assert type(engines[True]) is GRAsyncScheduler
    assert type(engines[False]) is AsyncScheduler
    assert not hasattr(engines[False], "add_gr_session")
    add(engines[True], "beam")
    assert engines[True].schedule().num_scheduled_tokens == {"beam": 7}
    assert not engines[False].schedule().num_scheduled_tokens
    assert AsyncScheduler.schedule is native_schedule


def _beam_request(name, prompt=7, n=3):
    batch = make_batch_request(n)
    batch.items[0].request.request_id = name
    batch.items[0].request.prompt_token_ids = np.full(prompt, 1, dtype=np.int64)
    batch.items[0].request.sampling_params.ignore_eos = True
    batch.items[0].request.sampling_params.stop_token_ids = []
    batch = msgspec.structs.replace(batch, batch_id=name)
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)

    native = Request.from_engine_core_request(
        packed_request(batch.items[0].request), block_hasher=get_request_block_hasher(16, sha256)
    )
    native.gr_batch_request = batch
    return native


def add(scheduler, name, prompt=7, n=3):
    scheduler.add_request(_beam_request(name, prompt, n))
    return scheduler._gr_v1_sessions[name]


def packed_request(request: EngineCoreRequest) -> EngineCoreRequest:
    return msgspec.structs.replace(
        request, prompt_token_ids=request.prompt_token_ids.astype(np.int32)
    )


def receipt(scheduled, *, finished=None, released=None):
    mapping = getattr(scheduled, GR_STAGE_OUTPUT_ATTR, {})
    ids, results = [], {}
    sampled: list[list[int]] = []
    for name, m in mapping.items():
        ids.extend(m.request_ids)
        sampled.extend([0] if m.produces_output else [] for _ in m.request_ids)
        worker_finished = m.is_last_stage if finished is None else finished
        resources_released = (
            bool(worker_finished and m.is_last_stage) if released is None else released
        )
        results[name] = GRWorkerResult(
            name,
            m.dispatch_id,
            m.stage_index,
            int(m.produces_output),
            m.output_device_state,
            worker_finished,
            resources_released=resources_released,
            owner_generation=m.owner_generation,
        )
    out = GRModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
    setattr(out, GR_WORKER_RESULT_ATTR, results)
    return out


def release_receipt(scheduled):
    m = getattr(scheduled, GR_RETIRE_OUTPUT_ATTR)
    out = GRModelRunnerOutput(req_ids=[])
    setattr(
        out,
        GR_RETIRE_RESULT_ATTR,
        GRRetireResult(m.session_id, m.owner_generation, m.retire_id, True),
    )
    return out


@pytest.mark.l1
@pytest.mark.parametrize("block_size", [16, 128])
def test_native_dense_group_allocates_and_releases_across_page_boundary(block_size):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=32, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    group = KVCacheGroup.from_layers({"layer-0": layer, "layer-1": layer})
    manager = KVCacheManager(
        KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[group]),
        max_model_len=4 * block_size,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=False,
    )
    free = manager.block_pool.get_num_free_blocks()
    batch = make_batch_request(prompt_token_ids=[1] * (block_size + 1))
    request = Request.from_engine_core_request(
        packed_request(batch.items[0].request), block_hasher=None
    )
    blocks = manager.allocate_slots(request, num_new_tokens=block_size + 1)
    assert blocks is not None and len(blocks.blocks) == 1 and len(blocks.blocks[0]) == 2
    assert manager.block_pool.get_num_free_blocks() == free - 2
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == free


def test_beam_only_admission(scheduler):
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError

    config = scheduler.vllm_config
    gr = GRConfig.from_vllm_config(config)
    assert not gr.deployment.beam_only
    replace(gr, deployment=replace(gr.deployment, beam_only=True)).write_to_vllm_config(config)
    request = Request.from_engine_core_request(
        packed_request(make_batch_request().items[0].request), block_hasher=None
    )
    with pytest.raises(GRAdmissionError, match="beam_only"):
        scheduler.add_request(request)
    assert not scheduler.requests
    assert add(scheduler, "beam") is not None


@pytest.mark.parametrize("throttle_prefills", [False, True])
@pytest.mark.parametrize("capacity_bound", [False, True])
def test_native_prefill_throttle_preserves_decode_progress(
    scheduler, throttle_prefills, capacity_bound
):
    """The GR wrapper must preserve native admission of ordinary requests."""
    for name in ("decode", "prefill"):
        request = make_batch_request().items[0].request
        request.request_id = name
        scheduler.add_request(
            Request.from_engine_core_request(packed_request(request), block_hasher=None)
        )
        if name == "decode":
            first = scheduler.schedule()
            scheduler.update_from_output(
                first,
                ModelRunnerOutput(req_ids=[name], sampled_token_ids=[[3]]),
            )

    scheduler.prefill_capacity_bound = capacity_bound
    scheduled = scheduler.schedule(throttle_prefills)
    assert scheduled.num_scheduled_tokens["decode"] == 1
    deferred = throttle_prefills and not capacity_bound
    assert ("prefill" in scheduled.num_scheduled_tokens) is not deferred
    assert scheduled.gr_stage_metadata == {}
    if deferred:
        assert scheduler.requests["prefill"].status is RequestStatus.WAITING
        assert scheduler.schedule(False).num_scheduled_tokens["prefill"] == 3


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR])
def test_native_finish_returns_original_requests_and_cleans_queues(scheduler, running, status):
    request = Request.from_engine_core_request(
        packed_request(make_batch_request().items[0].request), block_hasher=None
    )
    request.client_index = 7
    scheduler.add_request(request)
    if running:
        scheduler.schedule()
    finished = scheduler.finish_requests(None, status)
    assert finished == [request]
    assert finished[0] is request
    assert finished[0].client_index == 7
    assert request.status is status
    assert not scheduler.requests
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.async_kv_waiting
    assert not scheduler.deferred_waiting
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    assert scheduler.finish_requests(request.request_id, status) == []


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("has_waiter", [False, True])
@pytest.mark.parametrize("decode", [False, True])
def test_reentrant_arrival_waits_for_native_pass(
    scheduler: Any,
    monkeypatch: pytest.MonkeyPatch,
    raises: bool,
    has_waiter: bool,
    decode: bool,
) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    add(scheduler, "A")
    if decode:
        scheduler.schedule()
    if has_waiter:
        add(scheduler, "B")
    native = AsyncScheduler.schedule

    def inject(self: Any, throttle_prefills: bool = False) -> Any:
        add(self, "C")
        assert "C" in self.requests
        assert [r.request_id for r in self.waiting] == ([] if decode else ["A"])
        assert "add_request" not in vars(self.waiting)
        if raises:
            raise RuntimeError("interrupted pass")
        return native(self, throttle_prefills=throttle_prefills)

    monkeypatch.setattr(AsyncScheduler, "schedule", inject)
    if raises:
        with pytest.raises(RuntimeError, match="interrupted pass"):
            scheduler.schedule()
    else:
        assert scheduler.schedule().num_scheduled_tokens == {"A": 1 if decode else 7}
    expected = (["A"] if raises and not decode else []) + (["B"] if has_waiter else []) + ["C"]
    assert [r.request_id for r in scheduler.waiting] == expected


@pytest.mark.l2
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_selection_keeps_all_waiters_tallied(tmp_path, policy, interrupted):
    from contextlib import nullcontext

    from vllm_gr.v1.core.sched.beam_session import GRSessionState
    from vllm_gr.v1.core.sched.session_waiting import select_waiting

    config, kv, structured = _scheduler_inputs(tmp_path)
    config.scheduler_config.policy = policy
    config.observability_config.enable_logging_iteration_details = True
    select_gr_scheduler(config)
    scheduler = config.scheduler_config.get_scheduler_cls()(
        config, kv, structured, block_size=16, collect_stats=True
    )
    tally = scheduler.queued_workload_tally
    assert tally is not None
    queues = (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting)
    members = [_beam_request(f"owner-{i}", prompt=5) for i in range(3)]
    batch = msgspec.structs.replace(
        members[0].gr_batch_request,
        items=tuple(
            msgspec.structs.replace(r.gr_batch_request.items[0], item_index=i)
            for i, r in enumerate(members)
        ),
    )
    session = GRSessionState(batch.batch_id, batch, 2)
    expected = []
    for index, (queue, owner) in enumerate(zip(queues, members)):
        hidden = _beam_request(f"hidden-{index}", prompt=3)
        owner.gr_batch_request = batch
        owner.priority = -1
        for request in (hidden, owner):
            scheduler.requests[request.request_id] = request
            queue.add_request(request)
        expected.append(list(queue))
    before = tally.summary()
    assert before.num_prefill_requests == 6
    with pytest.raises(RuntimeError, match="interrupted") if interrupted else nullcontext():
        with select_waiting(scheduler, session):
            assert tally.summary() == before
            assert all(len(queue) == 1 and queue.peek_request().priority == -1 for queue in queues)
            if interrupted:
                raise RuntimeError("interrupted")
    assert queues == (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting)
    assert [list(queue) for queue in queues] == expected
    assert tally.summary() == before
    for queue in queues:
        queue.pop_request()
        queue.pop_request()
    assert tally.summary().num_prefill_requests == 0


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("tallied", [False, True])
@pytest.mark.parametrize("reuse_id", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_cancel_hidden_waiter_during_schedule(
    scheduler: Any,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    tallied: bool,
    reuse_id: bool,
    raises: bool,
) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally

    from vllm_gr.v1.core.sched.session_waiting import create_session_queue

    tally = QueuedWorkloadTally() if tallied else None
    scheduler.scheduler_config.policy = policy
    scheduler.policy = SchedulingPolicy(policy)
    scheduler.waiting = create_session_queue(scheduler.policy, tally)
    add(scheduler, "A", n=1)
    add(scheduler, "B", n=1)
    cancelled = scheduler.requests["B"]
    native = AsyncScheduler.schedule

    def cancel(self: Any, throttle_prefills: bool = False) -> Any:
        assert cancelled not in self.waiting
        self.finish_requests("B", RequestStatus.FINISHED_ABORTED)
        if reuse_id:
            add(self, "B", n=1)
            assert self.requests["B"] not in self.waiting
            if tally is not None:
                assert tally.summary().num_prefill_requests == 2
        if raises:
            raise RuntimeError("interrupted pass")
        return native(self, throttle_prefills=throttle_prefills)

    with monkeypatch.context() as patch:
        patch.setattr(AsyncScheduler, "schedule", cancel)
        if raises:
            with pytest.raises(RuntimeError, match="interrupted pass"):
                scheduler.schedule()
        else:
            first = scheduler.schedule()

    expected = [scheduler.requests["A"]] if raises else []
    if reuse_id:
        assert scheduler.requests["B"] is not cancelled
        expected.append(scheduler.requests["B"])
    assert list(scheduler.waiting) == expected
    if tally is not None:
        assert tally.summary().num_prefill_requests == len(expected)

    if raises:
        first = scheduler.schedule()
    scheduler.update_from_output(first, receipt(first))
    if reuse_id:
        second = scheduler.schedule()
        assert second.num_scheduled_tokens == {"B": 7}
        scheduler.update_from_output(second, receipt(second))
    assert not scheduler.has_requests()


@pytest.mark.parametrize("deferred", [False, True], ids=["hidden", "deferred"])
def test_cancel_async_kv_waiter_during_schedule(
    scheduler: Any, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    add(scheduler, "A", n=1)
    if not deferred:
        add(scheduler, "B", n=1)
        waiter = scheduler.requests["B"]
        scheduler.waiting.remove_request(waiter)
        waiter.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.async_kv_waiting.add_request(waiter)
    native = AsyncScheduler.schedule

    def cancel(self: Any, throttle_prefills: bool = False) -> Any:
        if deferred:
            add(self, "B", n=1)
            self.requests["B"].status = RequestStatus.WAITING_FOR_REMOTE_KVS
        waiter = self.requests["B"]
        assert not self.async_kv_waiting
        self.finish_requests("B", RequestStatus.FINISHED_ABORTED)
        # The remote load keeps the finished request registered until cleanup.
        assert self.requests["B"] is waiter
        assert waiter.is_finished()
        return native(self, throttle_prefills=throttle_prefills)

    monkeypatch.setattr(AsyncScheduler, "schedule", cancel)
    scheduler.schedule()
    assert not scheduler.async_kv_waiting
    assert not scheduler.waiting


@pytest.mark.l1
def test_single_owner_reuses_waiting_queues(scheduler: Any) -> None:
    queues = scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting
    add(scheduler, "A")
    assert scheduler.schedule().num_scheduled_tokens == {"A": 7}
    assert scheduler.schedule().num_scheduled_tokens == {"A": 1}
    assert queues == (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting)


@pytest.mark.l2
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_session_view_keeps_native_registration_and_tally(tmp_path, policy):
    from vllm_gr.v1.core.sched.session_waiting import select_waiting

    config, kv, structured = _scheduler_inputs(tmp_path)
    config.scheduler_config.policy = policy
    config.observability_config.enable_logging_iteration_details = True
    select_gr_scheduler(config)
    scheduler = config.scheduler_config.get_scheduler_cls()(
        config, kv, structured, block_size=16, collect_stats=True
    )
    for name in ("A", "B", "C"):
        add(scheduler, name)
    assert set(scheduler.requests) == {"A", "B", "C"}
    assert scheduler.get_request_counts() == (0, 3)
    tally = scheduler.queued_workload_tally
    with select_waiting(scheduler, None):
        assert not scheduler.waiting
    with select_waiting(scheduler, scheduler._gr_v1_sessions["A"]):
        assert list(scheduler.waiting) == [scheduler.requests["A"]]
        assert tally.summary().num_prefill_requests == 3
        scheduler.finish_requests("B", RequestStatus.FINISHED_ABORTED)
        assert tally.summary().num_prefill_requests == 2
    assert scheduler.get_request_counts() == (0, 2)
    assert scheduler.schedule().num_scheduled_tokens == {"A": 7}
    assert scheduler.schedule().num_scheduled_tokens == {"A": 1}
    assert list(scheduler.waiting) == [scheduler.requests["C"]]
    assert scheduler.get_request_counts() == (1, 1)
    assert tally.summary().num_prefill_requests == 1


@pytest.mark.l2
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_session_view_counts_actual_mutations_when_tally_raises(policy):
    from unittest.mock import Mock

    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    from vllm_gr.v1.core.sched.session_waiting import (
        SessionWaitingQueue,
        TalliedSessionWaitingQueue,
    )

    tally = Mock()
    queue = TalliedSessionWaitingQueue(SessionWaitingQueue(SchedulingPolicy(policy)), tally)
    a, b = _beam_request("A"), _beam_request("B")
    queue.add_request(a)
    # TalliedRequestQueue mutates the native queue before reporting the event.
    tally.add.side_effect = RuntimeError("after insert")
    with pytest.raises(RuntimeError, match="after insert"):
        queue.add_request(b)
    queue.remove_requests([b])
    assert len(queue) == 1 and queue.peek_request() is a
    with pytest.raises(ValueError):
        queue.remove_request(b)
    tally.discard.side_effect = RuntimeError("after pop")
    with pytest.raises(RuntimeError, match="after pop"):
        queue.pop_request()
    assert not queue and not list(queue)
    tally.add.side_effect = tally.discard.side_effect = None
    queue.prepend_request(b)
    queue.remove_request(b)
    assert not queue


@pytest.mark.l2
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_session_view_reuses_working_queue_and_preserves_skip_order(policy, monkeypatch):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    from vllm_gr.v1.core.sched import session_waiting
    from vllm_gr.v1.core.sched.beam_session import GRSessionState

    def unexpected(*args, **kwargs):
        pytest.fail("neither registration nor a successful pass needs a per-session queue")

    queue = session_waiting.SessionWaitingQueue(SchedulingPolicy(policy))
    monkeypatch.setattr(session_waiting, "create_request_queue", unexpected)
    a, b = _beam_request("A"), _beam_request("B")
    a.priority, b.priority = 1, 2
    batch = msgspec.structs.replace(
        a.gr_batch_request,
        items=(
            a.gr_batch_request.items[0],
            msgspec.structs.replace(b.gr_batch_request.items[0], item_index=1),
        ),
    )
    a.gr_batch_request = b.gr_batch_request = batch
    owner = GRSessionState(batch.batch_id, batch, 2)
    hidden = _beam_request("other")
    lookup = {r.request_id: r for r in (a, b, hidden)}
    for request in (a, hidden, b):
        queue.add_request(request)
    with queue.select(session_waiting.session_members(owner, lookup)):
        assert queue.pop_request() is a
        assert queue.pop_request() is b
        assert not queue
        queue.prepend_requests([a, b])
        assert list(queue) == ([b, a] if policy == "fcfs" else [a, b])
        queue.remove_requests([hidden])
        queue.pop_request()
        queue.pop_request()
    assert not queue
    # After preemption the next pass must use actual queue order and exclude
    # the member moved to a different queue, even with an unchanged status.
    queue.prepend_request(a)
    queue.prepend_request(b)
    with queue.select(session_waiting.session_members(owner, lookup)):
        assert queue.peek_request() is (b if policy == "fcfs" else a)
        queue.remove_request(b)
        assert queue.pop_request() is a
    assert not queue


def test_fifo_owner_handoffs_on_terminal_receipt_without_retirement(scheduler):
    a = add(scheduler, "A")
    b = add(scheduler, "B")
    c = add(scheduler, "C")
    first, second = scheduler.schedule(), scheduler.schedule()
    assert list(first.num_scheduled_tokens) == list(second.num_scheduled_tokens) == ["A"]
    assert a._in_flight_dispatches == {0, 1}
    assert b.resource_status is c.resource_status is GRResourceStatus.WAITING
    assert scheduler.schedule().total_num_scheduled_tokens == 0
    assert [r.request_id for r in scheduler.waiting] == ["B", "C"]
    scheduler.finish_requests("B", RequestStatus.FINISHED_ABORTED)
    assert b.resource_status is GRResourceStatus.CLOSED
    scheduler.update_from_output(first, receipt(first))
    third = scheduler.schedule()
    assert list(third.num_scheduled_tokens) == ["A"]
    scheduler.update_from_output(second, receipt(second))
    scheduler.update_from_output(third, receipt(third))
    assert a.resource_status is GRResourceStatus.CLOSED
    assert a._terminal_emitted
    assert list(scheduler.schedule().num_scheduled_tokens) == ["C"]


def test_early_terminal_releases_on_last_lookahead_receipt(scheduler):
    session = add(scheduler, "A")
    add(scheduler, "B")
    first, successor = scheduler.schedule(), scheduler.schedule()

    scheduler.update_from_output(first, receipt(first, finished=True, released=False))
    assert session.resource_status is GRResourceStatus.DRAINING
    assert session._in_flight_dispatches

    scheduler.update_from_output(successor, receipt(successor, finished=True, released=True))
    assert session.resource_status is GRResourceStatus.CLOSED
    assert session._terminal_emitted
    next_output = scheduler.schedule()
    assert getattr(next_output, GR_RETIRE_OUTPUT_ATTR, None) is None
    assert list(next_output.num_scheduled_tokens) == ["B"]


def test_chunked_prefill_configuration_rejected_without_ghost_session(scheduler):
    scheduler.scheduler_config.enable_chunked_prefill = True
    with pytest.raises(ValueError, match="enable_chunked_prefill=False"):
        add(scheduler, "A", prompt=49)
    assert not scheduler.requests
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    scheduler.scheduler_config.enable_chunked_prefill = False
    session = add(scheduler, "B", prompt=49)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"B": 49}
    assert session.issued_stages == 1


def test_last_cancelled_request_keeps_work_until_release(scheduler):
    session = add(scheduler, "A")
    first, second = scheduler.schedule(), scheduler.schedule()
    scheduler.finish_requests("A", RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(first, receipt(first))
    assert session.resource_status is GRResourceStatus.DRAINING
    assert getattr(scheduler.schedule(), GR_RETIRE_OUTPUT_ATTR, None) is None
    scheduler.update_from_output(second, receipt(second))
    assert scheduler.has_requests()
    retirement = scheduler.schedule()
    scheduler.update_from_output(retirement, release_receipt(retirement))
    assert session.resource_status is GRResourceStatus.CLOSED
    assert not scheduler.has_requests()


def test_wrong_and_duplicate_retirement_cannot_release_another_owner(scheduler):
    a = add(scheduler, "A", n=1)
    add(scheduler, "B")
    first = scheduler.schedule()
    scheduler.update_from_output(first, receipt(first, released=False))
    retire = scheduler.schedule()
    out = release_receipt(retire)
    correct = getattr(out, GR_RETIRE_RESULT_ATTR)
    setattr(
        out, GR_RETIRE_RESULT_ATTR, replace(correct, owner_generation=correct.owner_generation + 1)
    )
    with pytest.raises(RuntimeError, match="prove release"):
        consume_gr_retirement(scheduler, retire, out)
    assert scheduler._gr_owner == "A"
    scheduler.update_from_output(retire, release_receipt(retire))
    scheduler.schedule()
    consume_gr_retirement(scheduler, retire, release_receipt(retire))
    assert a.resource_status is GRResourceStatus.CLOSED
    assert scheduler._gr_owner == "B"


def test_oversized_request_fails_before_owner_or_worker_allocation(scheduler):
    scheduler.kv_cache_manager.max_model_len = 256
    with pytest.raises(ValueError, match="total native KV capacity"):
        add(scheduler, "too-large", prompt=129)
    assert not getattr(scheduler, "_gr_v1_sessions", {})
    assert getattr(scheduler, "_gr_owner", None) is None


def test_temporary_kv_shortage_applies_backpressure(scheduler):
    pool = scheduler.kv_cache_manager.block_pool
    held = pool.get_new_blocks(6)
    session = add(scheduler, "A", prompt=33)
    assert scheduler.schedule().total_num_scheduled_tokens == 0
    assert not session.worker_resources_allocated
    pool.free_blocks(held)
    assert scheduler.schedule().num_scheduled_tokens == {"A": 33}
    assert len(scheduler.kv_cache_manager.get_blocks("A").blocks[0]) == 3


def test_native_batch_queue_submits_successor_before_consuming_receipt(scheduler):
    from collections import deque
    from concurrent.futures import Future
    from contextlib import nullcontext

    from vllm.v1.engine.core import EngineCore

    events = []

    class Deferred(Future[ModelRunnerOutput]):
        def __init__(self, output, identity):
            super().__init__()
            self.output, self.identity = output, identity

        def result(self, timeout=None):
            events.append(("consume", self.identity))
            return self.output

    class Executor:
        def execute_model(self, output, non_block):
            assert non_block
            self.current = output
            m = getattr(output, GR_STAGE_OUTPUT_ATTR, {}).get("A")
            identity = m.dispatch_id if m is not None else "cleanup"
            events.append(("execute", identity))
            result = (
                release_receipt(output)
                if hasattr(output, GR_RETIRE_OUTPUT_ATTR)
                else receipt(output)
            )
            return Deferred(result, identity)

        def sample_tokens(self, grammar, non_block):
            m = getattr(self.current, GR_STAGE_OUTPUT_ATTR)["A"]
            events.append(("sample", m.dispatch_id))
            return Deferred(receipt(self.current), m.dispatch_id)

    core = SimpleNamespace(
        scheduler=scheduler,
        batch_queue=deque(),
        batch_queue_size=2,
        deferred_step=None,
        num_executed_steps=0,
        _wait_for_new_request=lambda _: False,
        _untimed_iteration_details=lambda _: None,
        is_ec_consumer=True,
        is_mm_encoder_only=False,
        is_pooling_model=False,
        model_executor=Executor(),
        _should_throttle_prefills=lambda: False,
        log_error_detail=lambda _: nullcontext(),
        _attach_iteration_details=lambda *_: None,
        _attach_weight_version=lambda *_: None,
        _process_aborts_queue=lambda: None,
        _wait_for_output=lambda future: future.result(),
    )
    add(scheduler, "A")
    first, ran = EngineCore.step_with_batch_queue(core)
    assert first is None and ran
    EngineCore.step_with_batch_queue(core)
    assert events[:5] == [
        ("execute", 0),
        ("sample", 0),
        ("execute", 1),
        ("sample", 1),
        ("consume", 0),
    ]
    for _ in range(10):
        if not scheduler.has_requests() and not core.batch_queue:
            break
        EngineCore.step_with_batch_queue(core)
    assert not scheduler.has_requests() and not core.batch_queue


@pytest.mark.parametrize("kv_state", ["absent", "empty", "finished"])
def test_async_output_failure_reaches_native_multiproc_failure_channel(monkeypatch, kv_state):
    from unittest.mock import Mock

    from vllm.v1.executor.multiproc_executor import WorkerProc
    from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput

    from vllm_gr import patch

    beam_patches = Mock(return_value=0)
    monkeypatch.setattr(patch, "_apply_gr_beam_patches", beam_patches)
    integration = Mock()
    integration.prepare_gr_engine.return_value = 0
    patch.re_apply_patches(integration=integration)
    beam_patches.assert_called_once_with(integration)
    kv_output = None
    if kv_state == "empty":
        kv_output = KVConnectorOutput()
    elif kv_state == "finished":
        kv_output = KVConnectorOutput(finished_sending={"request-1"})

    class BrokenD2H(AsyncModelRunnerOutput):
        def get_kv_connector_output(self):
            return kv_output

        def get_output(self):
            raise RuntimeError("injected D2H failure")

    responses: list[tuple[int, Any, object]] = []
    worker = SimpleNamespace(worker_response_mq=SimpleNamespace(enqueue=responses.append))
    WorkerProc.enqueue_output(worker, BrokenD2H(), call_id=7)
    WorkerProc.enqueue_output(worker, "next output")
    if kv_state == "finished":
        assert responses[0] == (7, WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT, kv_output)
    else:
        assert responses[0] == (7, WorkerProc.ResponseStatus.FAILURE, "injected D2H failure")
    assert responses[1:] == [(0, WorkerProc.ResponseStatus.SUCCESS, "next output")]


@pytest.mark.parametrize("scheduler", [True], indirect=True)
def test_prefix_cache_hit_reuses_only_full_prompt_blocks(scheduler):
    add(scheduler, "A", prompt=33, n=1)
    while True:
        output = scheduler.schedule()
        scheduler.update_from_output(output, receipt(output))
        if "A" not in scheduler._gr_v1_sessions:
            break
    add(scheduler, "B", prompt=33, n=3)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"B": 1}
    assert output.scheduled_new_reqs[0].num_computed_tokens == 32
    m = getattr(output, GR_STAGE_OUTPUT_ATTR)["B"]
    assert m.produces_output and m.stage_index == 0
    assert len(scheduler.kv_cache_manager.get_blocks("B").blocks[0]) == 3


@pytest.mark.parametrize("n", [1, 2, 3])
def test_native_progress_retains_request_and_suppresses_placeholders(scheduler, n):
    from tests.v1.engine.test_gr_admission_queue import worker_receipt

    session = add(scheduler, "A", prompt=17, n=n)
    native = scheduler.requests["A"]
    pending: list[Any] = []
    stages = []
    terminal: list[Any] = []
    while scheduler.has_requests() or pending:
        scheduled = scheduler.schedule()
        if scheduled.total_num_scheduled_tokens:
            assert scheduler.requests["A"] is native
            m = scheduled.gr_stage_metadata["A"]
            stages.append(m.stage_index)
            assert native.num_computed_tokens == 17 + m.stage_index
            assert scheduled.num_scheduled_tokens["A"] == (17 if m.stage_index == 0 else 1)
            pending.append(scheduled)
        if pending and (len(pending) == 2 or not scheduled.total_num_scheduled_tokens):
            consumed = pending.pop(0)
            result = scheduler.update_from_output(consumed, worker_receipt(scheduler, consumed))
            for outputs in result.values():
                assert all(output.new_token_ids == [] for output in outputs.outputs)
                terminal.extend(output for output in outputs.outputs if output.finished)
    assert stages == list(range(n))
    assert len(terminal) == 1
    assert terminal[0].kv_transfer_params["gr_batch_result"].failure is None
    assert session.resource_status is GRResourceStatus.CLOSED
    assert not session._kv_dispatch_leases


def _successful_stage_receipt(scheduled):
    (stage,) = getattr(scheduled, GR_STAGE_OUTPUT_ATTR).values()
    request = stage.session_init
    sequences = tuple(
        BeamOutputSequence((4 + rank,), -float(rank), (0,), "length", None)
        for rank in range(request.output_options.num_return_sequences)
    )
    terminal = BeamBatchResult(
        request.protocol_version,
        request.batch_id,
        BeamBatchOutput((BeamRequestOutput(0, stage.session_id, sequences),)),
        failure=None,
    )
    output = receipt(scheduled, released=False)
    results = getattr(output, GR_WORKER_RESULT_ATTR)
    results[stage.session_id] = replace(results[stage.session_id], terminal_result=terminal)
    return output


def _transport_receipts(stage, retirement):
    output = _successful_stage_receipt(stage)
    (result,) = getattr(output, GR_WORKER_RESULT_ATTR).values()
    setattr(output, GR_BATCH_RESULT_ATTR, {result.session_id: result.terminal_result})
    setattr(
        output, GR_RETIRE_RESULT_ATTR, getattr(release_receipt(retirement), GR_RETIRE_RESULT_ATTR)
    )
    return output


@pytest.mark.l2
def test_spawned_worker_round_trips_dispatch_and_retirement(scheduler):
    session = add(scheduler, "A", n=1)
    stage = scheduler.schedule()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        resolved = pool.submit(scheduler.scheduler_config.get_scheduler_cls).result(timeout=120)
        assert resolved is type(scheduler)
        output = pool.submit(_successful_stage_receipt, stage).result(timeout=120)
        pending = scheduler.update_from_output(stage, output)
        assert not any(out.finished for group in pending.values() for out in group.outputs)
        assert not session._terminal_emitted
        retirement = scheduler.schedule()
        release = pool.submit(release_receipt, retirement).result(timeout=120)
        combined = pool.submit(_transport_receipts, stage, retirement).result(timeout=120)
        assert getattr(combined, GR_WORKER_RESULT_ATTR) == getattr(output, GR_WORKER_RESULT_ATTR)
        assert getattr(combined, GR_BATCH_RESULT_ATTR) == {
            "A": getattr(output, GR_WORKER_RESULT_ATTR)["A"].terminal_result
        }
        assert getattr(combined, GR_RETIRE_RESULT_ATTR) == getattr(release, GR_RETIRE_RESULT_ATTR)
        published = scheduler.update_from_output(retirement, release)
    (out,) = [out for group in published.values() for out in group.outputs]
    assert out.finish_reason == FinishReason.LENGTH and out.request_id == "A"
    result = out.kv_transfer_params["gr_batch_result"]
    assert result.batch_id == "A" and result.failure is None
    (item,) = result.output.items
    assert (item.item_index, item.request_id) == (0, "A")
    assert [(seq.token_ids, seq.cumulative_logprob) for seq in item.sequences] == [
        ((4,), 0.0),
        ((5,), -1.0),
        ((6,), -2.0),
        ((7,), -3.0),
    ]
    assert session._terminal_emitted
    assert session.resource_status is GRResourceStatus.CLOSED


def test_duplicate_and_old_generation_do_not_consume_new_placeholders(scheduler):
    first_owner = add(scheduler, "A", n=1)
    old = scheduler.schedule()
    old_receipt = receipt(old)
    scheduler.update_from_output(old, old_receipt)
    assert first_owner.resource_status is GRResourceStatus.CLOSED
    second_owner = add(scheduler, "A", n=3)
    new = scheduler.schedule()
    native = scheduler.requests["A"]
    assert native.num_in_flight_tokens == new.num_scheduled_tokens["A"]
    before = (
        native.num_computed_tokens,
        native.num_output_placeholders,
        native.num_output_tokens,
        native.num_in_flight_tokens,
    )
    assert scheduler.update_from_output(old, old_receipt) == {}
    assert before == (
        native.num_computed_tokens,
        native.num_output_placeholders,
        native.num_output_tokens,
        native.num_in_flight_tokens,
    )
    assert second_owner._in_flight_dispatches == {0}
    scheduler.update_from_output(new, receipt(new))
    assert native.num_in_flight_tokens == 0
    before = (
        native.num_computed_tokens,
        native.num_output_placeholders,
        native.num_output_tokens,
        native.num_in_flight_tokens,
    )
    assert scheduler.update_from_output(new, receipt(new)) == {}
    assert before == (
        native.num_computed_tokens,
        native.num_output_placeholders,
        native.num_output_tokens,
        native.num_in_flight_tokens,
    )


@pytest.mark.parametrize("fault", ["missing", "generation", "dispatch", "prefill_budget"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_active_receipt_failure_requires_retirement_and_preserves_cancel(
    scheduler, fault, cancelled
):
    from vllm_gr.v1.core.sched.beam_session import GRSessionStatus

    session = add(scheduler, "A", n=1)
    scheduled = scheduler.schedule()
    out = receipt(scheduled)
    result = getattr(out, GR_WORKER_RESULT_ATTR)["A"]
    if fault == "missing":
        setattr(out, GR_WORKER_RESULT_ATTR, {})
    elif fault == "prefill_budget":
        terminal = admission_rejected("A", "prefill budget", code=PREFILL_BUDGET_EXCEEDED_CODE)
        setattr(out, GR_WORKER_RESULT_ATTR, {"A": replace(result, terminal_result=terminal)})
    else:
        attr = "owner_generation" if fault == "generation" else "dispatch_id"
        setattr(
            out, GR_WORKER_RESULT_ATTR, {"A": replace(result, **{attr: getattr(result, attr) + 1})}
        )
    native = scheduler.requests["A"]
    if cancelled:
        scheduler.finish_requests("A", RequestStatus.FINISHED_ABORTED)
    assert scheduler.update_from_output(scheduled, out) == {}
    assert native.num_output_tokens == 0
    if not cancelled:
        assert native.num_in_flight_tokens == 0
    assert session.worker_resources_allocated
    assert session.resource_status is GRResourceStatus.DRAINING
    assert not session._in_flight_dispatches and not session._kv_dispatch_leases
    retirement = scheduler.schedule()
    assert retirement.total_num_scheduled_tokens == 0
    final = scheduler.update_from_output(retirement, release_receipt(retirement))
    assert session.resource_status is GRResourceStatus.CLOSED
    assert not scheduler.has_requests()
    outputs = [output for client in final.values() for output in client.outputs]
    if cancelled:
        assert session.status is GRSessionStatus.ABORTED
        assert outputs == []
    else:
        assert len(outputs) == 1
        assert (
            outputs[0].kv_transfer_params["gr_batch_result"].failure.code == "worker_protocol_error"
        )
    assert scheduler.update_from_output(retirement, release_receipt(retirement)) == {}


def test_worker_input_isolates_retained_nested_objects(scheduler):
    from vllm.sampling_params import StructuredOutputsParams

    from vllm_gr.v1.worker.gr_execution import worker_input

    add(scheduler, "A")
    scheduled = scheduler.schedule()
    native = scheduler.requests["A"]
    native.sampling_params.skip_clone = True
    native.sampling_params.stop_token_ids = [2]
    native.sampling_params.logit_bias = {7: -1.0}
    native.sampling_params.allowed_token_ids = [7, 8]
    native.sampling_params.extra_args = {
        "stop_ids": native.sampling_params.stop_token_ids,
        "bias": native.sampling_params.logit_bias,
    }
    native.sampling_params.structured_outputs = StructuredOutputsParams(choice=["yes"])
    # StructuredOutputsParams validates/copies constructor lists. Establish
    # the actual cross-field alias after that normalization.
    native.sampling_params.stop = native.sampling_params.structured_outputs.choice
    native.sampling_params._bad_words_token_ids = [[7, 8]]
    native.sampling_params.all_stop_token_ids.add(2)
    native.sampling_params.retained_metadata = {"values": [1]}
    local = worker_input(scheduled)
    local.num_scheduled_tokens["A"] = 128
    local.finished_req_ids.add("A")
    owned = local.scheduled_new_reqs[0]
    owned.prompt_token_ids[0] = 9
    owned.block_ids[0].append(99)
    owned.sampling_params.max_tokens = 99
    owned.sampling_params.stop_token_ids.append(3)
    owned.sampling_params.logit_bias[7] = -2.0
    owned.sampling_params.allowed_token_ids.append(9)
    owned.sampling_params.structured_outputs.choice.append("no")
    owned.sampling_params.bad_words_token_ids[0].append(9)
    owned.sampling_params.all_stop_token_ids.add(3)
    owned.sampling_params.retained_metadata["values"].append(2)
    assert scheduled.num_scheduled_tokens == {"A": 7}
    assert not scheduled.finished_req_ids
    np.testing.assert_array_equal(native.prompt_token_ids, np.ones(7, dtype=np.int64))
    assert native.sampling_params.max_tokens == 3
    assert native.sampling_params.stop_token_ids == [2]
    assert native.sampling_params.stop == ["yes"]
    assert native.sampling_params.logit_bias == {7: -1.0}
    assert native.sampling_params.allowed_token_ids == [7, 8]
    assert native.sampling_params.extra_args == {"stop_ids": [2], "bias": {7: -1.0}}
    assert owned.sampling_params.extra_args["stop_ids"] is owned.sampling_params.stop_token_ids
    assert owned.sampling_params.extra_args["bias"] is owned.sampling_params.logit_bias
    assert owned.sampling_params.structured_outputs.choice is owned.sampling_params.stop
    assert native.sampling_params.structured_outputs.choice == ["yes"]
    assert native.sampling_params.bad_words_token_ids == [[7, 8]]
    assert native.sampling_params.all_stop_token_ids == {2}
    assert native.sampling_params.retained_metadata == {"values": [1]}
    assert 99 not in scheduled.scheduled_new_reqs[0].block_ids[0]
    assert local.gr_stage_metadata is scheduled.gr_stage_metadata
    assert local.scheduled_cached_reqs is scheduled.scheduled_cached_reqs
