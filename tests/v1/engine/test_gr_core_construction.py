# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call"
"""GR construction leaves native Core classes and shutdown ownership intact."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from vllm.v1.engine import core as native_core
from vllm.v1.engine import utils as native_utils

from tests.helpers.gr_config import config_host
from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.core import uses_gr_core, validate_gr_core_runtime
from vllm_gr.v1.engine import factory, gr_engine_core
from vllm_gr.v1.engine.gr_engine_core import GREngineCore, GREngineCoreProc
from vllm_gr.v1.engine.process import GRCoreEngineProcManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def config(*, beam=False, custom=False):
    runtime = config_host()
    GRConfig(
        beam_max_width=4 if beam else None,
        attention_backend=GRAttentionBackend.CUSTOM if custom else None,
    ).write_to_vllm_config(runtime)
    runtime.shutdown_timeout = 0
    return runtime


@pytest.mark.parametrize(
    "beam,custom,expected",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_core_selection_preserves_attention_only_readiness(beam, custom, expected):
    assert uses_gr_core(config(beam=beam, custom=custom)) is expected


@pytest.mark.parametrize("version", [None, "0.32.0", "0.33.1", "0.35.0"])
def test_old_or_unvalidated_runtime_rejected_before_construction(monkeypatch, version):
    monkeypatch.setattr("vllm_gr.platforms.compat.installed_version", lambda _: version)
    with pytest.raises(ValueError, match="vLLM 0.34 runtime APIs"):
        validate_gr_core_runtime(config(beam=True))
    validate_gr_core_runtime(config())


@pytest.mark.parametrize(
    "setting,value,reason",
    [
        ("data_parallel_size", 2, "data parallel"),
        ("use_ray", True, "Ray"),
        ("distributed_executor_backend", "ray", "Ray"),
    ],
)
def test_unsupported_process_modes_fail_before_client_allocation(
    monkeypatch, setting, value, reason
):
    runtime = config(custom=True)
    setattr(runtime.parallel_config, setting, value)
    allocate = Mock()
    monkeypatch.setattr(factory, "_native_make_async_mp_client", allocate)
    with pytest.raises(ValueError, match=reason):
        factory.make_async_mp_client(runtime, object, False)
    allocate.assert_not_called()


def test_native_client_factory_keeps_native_config_and_arguments(monkeypatch):
    runtime = config()
    allocate = Mock(return_value=object())
    monkeypatch.setattr(factory, "_native_make_client", allocate)
    assert factory.make_client(False, False, runtime, object, True) is allocate.return_value
    allocate.assert_called_once_with(False, False, runtime, object, True, None)


def test_gr_inproc_factory_selects_owned_core_before_initialization(monkeypatch):
    from vllm_gr.v1.engine import core_client

    runtime = config(beam=True)
    allocate = Mock(return_value=object())
    monkeypatch.setattr(core_client, "GRInprocClient", allocate)
    assert factory.make_client(False, False, runtime, object, False) is allocate.return_value
    allocate.assert_called_once_with(runtime, object, False)


@pytest.mark.parametrize("beam", [False, True])
def test_manager_selects_entry_and_preserves_native_startup_cleanup(monkeypatch, beam):
    runtime = config(beam=beam)
    runtime.parallel_config.assigned_physical_gpu_ids = None
    events = []
    process = SimpleNamespace(exitcode=None, start=lambda: events.append("start"))
    construct = Mock(return_value=process)
    monkeypatch.setattr(native_utils, "get_mp_context", lambda: SimpleNamespace(Process=construct))
    monkeypatch.setattr(
        native_utils, "_configure_uniproc_startup_threads", lambda *args: nullcontext()
    )
    monkeypatch.setattr(
        native_utils.numa_utils, "configure_subprocess", lambda *args, **kwargs: nullcontext()
    )
    shutdown = Mock()
    monkeypatch.setattr(native_utils, "shutdown", shutdown)
    manager = GRCoreEngineProcManager(1, 0, 0, runtime, True, "handshake", object, False)
    assert events == ["start"]
    expected = GREngineCoreProc if beam else native_core.EngineCoreProc
    assert construct.call_args.kwargs["target"] is expected.run_engine_core
    assert construct.call_args.kwargs["kwargs"]["vllm_config"] is runtime
    assert manager._finalizer.alive and not manager.manager_stopped.is_set()
    manager.shutdown()
    assert manager.manager_stopped.is_set() and not manager._finalizer.alive
    shutdown.assert_called_once()


@pytest.mark.parametrize("during_init", [False, True])
def test_owned_entry_preserves_signals_during_construction_and_cleanup(monkeypatch, during_init):
    runtime = config(beam=True)
    runtime.watchdog_config = object()
    runtime.parallel_config.numa_bind = False
    runtime.parallel_config.reconfigure_for_independent_dp_rank = Mock()
    events: list[str | tuple[str, str]] = []
    handlers: dict[int, Any] = {}
    watchdog = SimpleNamespace(handle_failure=lambda name: events.append(("watchdog", name)))
    monkeypatch.setattr(native_core, "get_watch_dog", lambda: watchdog)
    monkeypatch.setattr(
        native_core, "start_watch_dog", lambda *args: events.append("start_watchdog")
    )
    monkeypatch.setattr(
        native_core.signal, "signal", lambda number, handler: handlers.__setitem__(number, handler)
    )
    for name in (
        "maybe_register_config_serialize_by_value",
        "set_process_title",
        "maybe_init_worker_tracer",
        "decorate_logs",
    ):
        monkeypatch.setattr(native_core, name, Mock())
    callback = SimpleNamespace(
        stop=lambda: events.append("stop_callback"), trigger=lambda: events.append("wake")
    )
    monkeypatch.setattr(native_core, "SignalCallback", lambda wake: callback)
    entry = GREngineCoreProc.run_engine_core
    request_type = native_core.EngineCoreRequest

    class Process:
        def __init__(self, **kwargs):
            assert native_core.EngineCoreRequest is request_type
            assert kwargs["vllm_config"] is runtime
            self.vllm_config = runtime
            self.shutdown_state = native_core.EngineShutdownState.RUNNING
            self.input_queue = SimpleNamespace(put_nowait=Mock())
            events.append("construct")
            if during_init:
                handlers[native_core.signal.SIGTERM](native_core.signal.SIGTERM, None)

        def run_busy_loop(self):
            expected = (
                native_core.EngineShutdownState.REQUESTED
                if during_init
                else native_core.EngineShutdownState.RUNNING
            )
            assert self.shutdown_state is expected
            self.shutdown_state = native_core.EngineShutdownState.SHUTTING_DOWN
            events.append("loop")
            raise SystemExit(0)

        def has_work(self):
            return False

        def shutdown(self):
            events.append("shutdown")

    monkeypatch.setattr(gr_engine_core, "GREngineCoreProc", Process)
    monkeypatch.setattr(native_core, "EngineCoreRequest", native_core.EngineCoreRequest)
    with pytest.raises(SystemExit) as stopped:
        entry(vllm_config=runtime)
    assert stopped.value.code == 0
    assert events[-4:] == ["start_watchdog", "loop", "stop_callback", "shutdown"]
    assert handlers[native_core.signal.SIGTERM] is native_core.signal.SIG_DFL
    assert handlers[native_core.signal.SIGINT] is native_core.signal.SIG_DFL
    if during_init:
        assert ("watchdog", "SIGTERM") in events


def test_gr_readiness_failure_keeps_native_core_methods(monkeypatch):
    runtime = config(custom=True)
    events = []
    original = native_core.EngineCore.__init__

    def initialize(self, received):
        assert received is runtime
        events.append("native")
        self.vllm_config = received

    monkeypatch.setattr(native_core.EngineCore, "__init__", initialize)

    def fail(core):
        events.append("readiness")
        raise ValueError("worker readiness failed before READY")

    monkeypatch.setattr("vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness", fail)
    with pytest.raises(ValueError, match="before READY"):
        GREngineCore(runtime)
    assert events == ["native", "readiness"]
    assert original is not GREngineCore.__init__
