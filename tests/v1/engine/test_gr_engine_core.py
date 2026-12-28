# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host coverage for explicit GR Core startup and shutdown."""

from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from vllm.v1.engine.core import EngineCore, EngineCoreProc

from tests.helpers.worker_readiness import config, worker_with_attention
from tests.v1.engine.test_async_scheduling_scheduler import (
    _make_scheduler,
    _ProfiledGRScheduler,
    _ProfilingScheduler,
    _scheduler_inputs,
)
from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend
from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler
from vllm_gr.v1.engine import startup as worker_readiness
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.core_proc import GREngineCoreProc

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def test_cooperative_core_initialization(tmp_path: Path) -> None:
    assert GREngineCoreProc.__mro__[1:4] == (EngineCoreProc, GREngineCore, EngineCore)
    for platform in (False, True):
        runtime, kv, structured = _scheduler_inputs(tmp_path)
        if platform:
            runtime.scheduler_config.scheduler_cls = _ProfilingScheduler
        executor = Mock()
        factory = Mock(return_value=executor)
        callback = Mock()
        with (
            patch(
                "vllm_gr.platforms.interface.GRPlatform.get_gr_scheduler_cls",
                return_value=_ProfiledGRScheduler if platform else None,
            ),
            patch.object(EngineCore, "_initialize_kv_caches", return_value=kv),
            patch.object(EngineCore, "_initialize_effective_attention_block_size"),
            patch("vllm.v1.engine.core.StructuredOutputManager", return_value=structured),
            patch("vllm.v1.engine.core.measure_encoder_output_widths"),
            patch.object(
                worker_readiness, "verify_engine_backend_readiness", return_value=3
            ) as ready,
            # Leave timeout overrides visible to other engines in the test process.
            patch("vllm.v1.engine.core.enable_envs_cache"),
            patch("vllm.v1.engine.core.freeze_gc_heap"),
            patch.object(EngineCore, "shutdown") as shutdown,
        ):
            core = GREngineCore(runtime, factory, False, callback, True)
            factory.assert_called_once_with(runtime)
            executor.register_failure_callback.assert_called_once_with(callback)
            ready.assert_called_once_with(core)
            assert type(core.scheduler) is (_ProfiledGRScheduler if platform else GRAsyncScheduler)
            assert core.scheduler.gr_trie_count == 3
            assert core.scheduler.gr_progress == 0
            assert core.is_gr_session_retired("unknown")
            assert core.service_status().checkpoint_valid
            with (
                patch.object(EngineCore, "pause_scheduler", return_value=None) as pause,
                patch.object(EngineCore, "resume_scheduler") as resume,
            ):
                assert core.pause() == {"ok": True}
                pause.assert_called_once_with("wait", True)
                assert core.resume() == {"ok": True}
                resume.assert_called_once_with()
            assert core.reload_trie("", "")["error_type"] == "invalid"
            core.shutdown()
            core.shutdown()
            shutdown.assert_called_once_with()


def test_explicit_core_requires_resolved_configuration() -> None:
    factory = Mock()
    with pytest.raises(ValueError, match="resolved GR"):
        GREngineCore(SimpleNamespace(additional_config={}), factory, False)
    factory.assert_not_called()


def test_custom_attention_uses_one_readiness_rpc_without_beam() -> None:
    value = config()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(value)
    worker = worker_with_attention(value, BeamAttentionBackend)
    executor = Mock()
    executor.collective_rpc.side_effect = lambda method: [method(worker)]

    def native(core: Any, runtime: Any, *args: Any) -> None:
        core.vllm_config = runtime
        core.model_executor = executor
        core.scheduler = SimpleNamespace()

    with (
        patch.object(EngineCore, "__init__", native),
        patch("vllm_gr.v1.beam.admission.engine_request_validator", return_value=None),
    ):
        core = GREngineCore(value, Mock(), False)
    executor.collective_rpc.assert_called_once_with(worker_readiness.worker_backend_readiness)
    assert not hasattr(core.scheduler, "gr_trie_count")


def test_failed_executor_creation_skips_process_cleanup(tmp_path: Path) -> None:
    runtime, _, _ = _scheduler_inputs(tmp_path)
    with (
        patch("vllm.v1.engine.core.cleanup_dist_env_and_memory") as cleanup,
        pytest.raises(RuntimeError, match="executor failed"),
    ):
        GREngineCore(runtime, Mock(side_effect=RuntimeError("executor failed")), False)
    cleanup.assert_not_called()


def test_legacy_core_kv_failure_still_releases_executor(tmp_path: Path) -> None:
    runtime, _, _ = _scheduler_inputs(tmp_path)
    executor = Mock()

    def legacy_init(core: Any, config: Any, factory: Any, *_: Any) -> None:
        core.model_executor = factory(config)
        core._initialize_kv_caches(config)

    with (
        patch("vllm_gr.v1.engine.core.__version_tuple__", (0, 34, 0)),
        patch.object(EngineCore, "__init__", legacy_init),
        patch.object(EngineCore, "_initialize_kv_caches", side_effect=ValueError("kv failed")),
        patch("vllm.v1.engine.core.cleanup_dist_env_and_memory") as cleanup,
        pytest.raises(ValueError, match="kv failed"),
    ):
        GREngineCore(runtime, lambda _: executor, False)
    executor.shutdown.assert_called_once_with()
    cleanup.assert_called_once_with()


def test_callback_registration_failure_releases_executor_once(tmp_path: Path) -> None:
    for shutdown_fails in (False, True):
        _check_startup_failure(tmp_path, "callback", shutdown_fails)


def test_output_manager_failure_releases_executor_once(tmp_path: Path) -> None:
    for shutdown_fails in (False, True):
        _check_startup_failure(tmp_path, "manager", shutdown_fails)


def test_native_startup_failure_releases_only_acquired_resources(tmp_path: Path) -> None:
    for stage in ("encoder", "kv", "scheduler"):
        for shutdown_fails in (False, True):
            _check_startup_failure(tmp_path, stage, shutdown_fails)


def _check_startup_failure(tmp_path: Path, stage: str, shutdown_fails: bool) -> None:
    runtime, kv, _ = _scheduler_inputs(tmp_path)
    failure = ValueError(f"{stage} failed")
    executor = Mock()
    callback = Mock()
    if shutdown_fails:
        executor.shutdown.side_effect = RuntimeError("cleanup failed")
    with (
        patch("vllm.v1.engine.core.measure_encoder_output_widths") as measure,
        patch.object(EngineCore, "_initialize_kv_caches", return_value=kv) as init_kv,
        patch("vllm.v1.engine.core.StructuredOutputManager") as manager,
        patch.object(GRAsyncScheduler, "__init__", return_value=None) as init_scheduler,
        patch.object(EngineCore, "shutdown") as shutdown,
        patch("vllm.v1.engine.core.cleanup_dist_env_and_memory") as cleanup,
    ):
        if shutdown_fails:
            cleanup.side_effect = RuntimeError("distributed cleanup failed")
        failing_call = {
            "callback": executor.register_failure_callback,
            "encoder": measure,
            "kv": init_kv,
            "manager": manager,
            "scheduler": init_scheduler,
        }[stage]
        failing_call.side_effect = failure
        with pytest.raises(ValueError) as caught:
            GREngineCore(runtime, lambda _: executor, False, callback)

    assert caught.value is failure
    cleanup.assert_called_once_with()
    executor.register_failure_callback.assert_called_once_with(callback)
    executor.shutdown.assert_called_once_with()
    shutdown.assert_not_called()
    if stage == "scheduler":
        manager.return_value.clear_backend.assert_called_once_with()
    else:
        manager.return_value.clear_backend.assert_not_called()


def test_readiness_failure_closes_core_once(tmp_path: Path) -> None:
    runtime, _, _ = _scheduler_inputs(tmp_path)
    for fault in ("rpc", "invalid", "bind"):
        executor = Mock()
        if fault == "rpc":
            executor.collective_rpc.side_effect = RuntimeError("rpc")
        elif fault == "invalid":
            executor.collective_rpc.return_value = []
        scheduler = Mock()
        scheduler.bind_gr_trie_count.side_effect = RuntimeError("bind")

        def native(core: Any, value: Any, *args: Any) -> None:
            core.vllm_config = value
            core.scheduler = scheduler
            core.model_executor = executor
            core.batch_queue = deque(maxlen=2)
            core.batch_queue_size = 2

        with (
            patch.object(EngineCore, "__init__", native),
            patch("vllm.v1.engine.core.cleanup_dist_env_and_memory") as cleanup,
            pytest.raises(RuntimeError, match="worker reports" if fault == "invalid" else fault),
        ):
            if fault == "bind":
                with patch.object(
                    worker_readiness, "verify_engine_backend_readiness", return_value=1
                ):
                    GREngineCore(runtime, Mock(), False)
            else:
                GREngineCore(runtime, Mock(), False)
        executor.shutdown.assert_called_once_with()
        scheduler.shutdown.assert_called_once_with()
        cleanup.assert_called_once_with()


def test_readiness_failure_attempts_every_cleanup_once(tmp_path: Path) -> None:
    runtime, _, _ = _scheduler_inputs(tmp_path)
    for fault in ("manager", "executor", "scheduler", "distributed"):
        core = object.__new__(GREngineCore)
        core.vllm_config = runtime
        core.structured_output_manager = Mock()
        core.model_executor = Mock()
        core.scheduler = Mock()
        failure = RuntimeError("readiness failed")
        with (
            patch.object(EngineCore, "__init__", return_value=None),
            patch.object(core, "_bind_gr_runtime", side_effect=failure),
            patch("vllm.v1.engine.core.cleanup_dist_env_and_memory") as cleanup,
        ):
            steps = {
                "manager": core.structured_output_manager.clear_backend,
                "executor": core.model_executor.shutdown,
                "scheduler": core.scheduler.shutdown,
                "distributed": cleanup,
            }
            steps[fault].side_effect = RuntimeError("teardown failed")
            with pytest.raises(RuntimeError) as caught:
                GREngineCore.__init__(core, runtime, Mock(), False)
            assert caught.value is failure
            core.shutdown()
            for step in steps.values():
                step.assert_called_once_with()


def test_trie_capacity_is_required_and_stable(tmp_path: Path) -> None:
    scheduler = _make_scheduler(tmp_path)
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = scheduler.gr_trie_count
    for invalid in (False, True, 0, -1):
        with pytest.raises(RuntimeError, match="Invalid"):
            scheduler.bind_gr_trie_count(invalid)
    scheduler.bind_gr_trie_count(2)
    scheduler.bind_gr_trie_count(2)
    with pytest.raises(RuntimeError, match="cannot change"):
        scheduler.bind_gr_trie_count(1)
    assert scheduler.gr_trie_count == 2


def test_reject_unsupported_scheduler_before_allocating_executor(tmp_path: Path) -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    runtime, _, _ = _scheduler_inputs(tmp_path)
    runtime.scheduler_config.scheduler_cls = Scheduler
    factory = Mock()
    with pytest.raises(ValueError, match="GR Beam requires the standard"):
        GREngineCore(runtime, factory, False)
    factory.assert_not_called()


def test_plain_native_core_skips_gr_startup() -> None:
    from vllm_gr.patch import install_engine_session_hooks

    original = vars(EngineCore).copy()
    proc = vars(EngineCoreProc).copy()
    install_engine_session_hooks()
    assert vars(EngineCore) == original
    assert all(vars(EngineCoreProc)[k] is v for k, v in proc.items() if k != "run_engine_core")
    assert not hasattr(EngineCore, "submit_gr_session")


def test_native_scheduler_keeps_its_own_step() -> None:
    engine = object.__new__(GREngineCoreProc)
    engine.scheduler = SimpleNamespace()
    with patch.object(EngineCoreProc, "_process_engine_step", return_value=True) as native:
        assert engine._process_engine_step() is True
    native.assert_called_once_with()
