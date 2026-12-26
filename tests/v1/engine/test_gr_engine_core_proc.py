# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-rank child routing, signals and ownership at startup and exit."""

import multiprocessing
import signal
import threading
from contextlib import contextmanager
from functools import wraps
from queue import Queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as native

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.engine import core_proc
from vllm_gr.v1.engine.compat import creation as entry

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def _config() -> Any:
    return SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {}}},
        parallel_config=Mock(data_parallel_size=1, numa_bind=False),
        shutdown_timeout=0,
        watchdog_config=None,
    )


def test_gr_entry_prepares_vendor_once_without_calling_vendor_main() -> None:
    config = _config()
    GRConfig(beam_max_width=2).write_to_vllm_config(config)
    events: list[str] = []
    vendor = Mock()

    class Vendor:
        def prepare_gr_engine_child(self) -> Mock:
            events.append("prepare")
            native.EngineCoreProc.run_engine_core = staticmethod(vendor)
            return vendor

    platform = Vendor()
    with (
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(entry.run_engine_core)),
        patch.object(entry.run_engine_core, "_original_run_engine_core", Mock(), create=True),
        patch("vllm_gr.v1.engine.protocol.check_gr_wire_values") as install,
        patch.object(entry, "_run_gr_core") as launch,
    ):
        entry.run_engine_core("address", vllm_config=config)
        assert events == ["prepare"]
        install.assert_called_once_with()
        launch.assert_called_once_with(
            platform, "address", dp_rank=0, local_dp_rank=0, vllm_config=config
        )
        vendor.assert_not_called()
        assert native.EngineCoreProc.run_engine_core is entry.run_engine_core
        assert entry.validate_engine_core_entrypoint_patch() is None
        for size, rank in ((2, 0), (1, 1)):
            config.parallel_config.data_parallel_size = size
            with pytest.raises(ValueError, match="data_parallel_size"):
                entry.run_engine_core(vllm_config=config, dp_rank=rank)
        launch.assert_called_once()


def test_unmatched_platform_delegates_ordinary_child_to_native() -> None:
    from vllm_gr import platforms
    from vllm_gr.platforms.interface import UnspecifiedGRPlatform

    config = SimpleNamespace(additional_config={})
    delegate = Mock()
    with (
        patch("vllm.platforms.current_platform", SimpleNamespace()),
        patch.object(platforms, "_current_gr_platform", None),
        patch.object(platforms, "_native_platform", None),
        patch.object(platforms.metadata, "entry_points", return_value=()),
        patch.object(platforms, "BUILTIN_PROBES", {}),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(delegate)),
    ):
        entry.run_engine_core(vllm_config=config)
        assert isinstance(platforms.get_current_gr_platform(required=False), UnspecifiedGRPlatform)
        delegate.assert_called_once_with(vllm_config=config, dp_rank=0, local_dp_rank=0)


def test_native_dp_with_disabled_beam_preserves_rank_and_delegate() -> None:
    config = _config()
    config.parallel_config.data_parallel_size = 2
    GRConfig().write_to_vllm_config(config)
    delegate = Mock()
    with (
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=GRPlatform()),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(delegate)),
        patch("vllm_gr.v1.engine.protocol.check_gr_wire_values") as install,
        patch.object(entry, "_run_gr_core") as launch,
    ):
        for rank in (0, 1):
            result = entry.run_engine_core(
                "address", vllm_config=config, dp_rank=rank, local_dp_rank=0
            )
            assert result is delegate.return_value
            delegate.assert_called_once_with(
                "address", vllm_config=config, dp_rank=rank, local_dp_rank=0
            )
            delegate.reset_mock()
        install.assert_not_called()
        launch.assert_not_called()


def test_custom_attention_dp_keeps_gr_readiness_and_native_rank_identity() -> None:
    for rank in (0, 1):
        config = _config()
        config.parallel_config.data_parallel_size = 2
        config.model_config = SimpleNamespace(is_moe=False)
        config.kv_transfer_config = SimpleNamespace(engine_id="kv")
        GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
        vendor = Mock()
        platform = Mock(prepare_gr_engine_child=Mock(return_value=vendor))
        with (
            _child() as (proc, create, _),
            patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform),
            patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(vendor)),
            patch("vllm_gr.v1.engine.protocol.check_gr_wire_values"),
            patch.object(native, "SignalCallback"),
        ):
            entry.run_engine_core(vllm_config=config, dp_rank=rank, local_dp_rank=0)
            vendor.assert_not_called()
            platform.prepare_gr_core_config.assert_called_once_with(config)
            config.parallel_config.reconfigure_for_independent_dp_rank.assert_called_once_with()
            assert config.parallel_config.data_parallel_index == rank
            assert config.parallel_config.data_parallel_rank_local == 0
            assert config.kv_transfer_config.engine_id == f"kv_dp{rank}"
            create.assert_called_once_with(engine_index=rank, vllm_config=config)
            proc.run_busy_loop.assert_called_once_with()
            proc.shutdown.assert_called_once_with()


def test_custom_attention_dp_does_not_treat_moe_as_independent_ranks() -> None:
    config = _config()
    config.parallel_config.data_parallel_size = 2
    config.model_config = SimpleNamespace(is_moe=True)
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="MoE"):
        entry._use_gr_core(config, 0)
    with pytest.raises(ValueError, match="dp_rank"):
        entry._use_gr_core(config, 2)


def test_vendor_wrapper_is_not_implicitly_safe_to_bypass() -> None:
    events: list[str] = []

    def vendor(**kwargs: Any) -> None:
        events.append("vendor")

    @wraps(vendor)
    def outer(**kwargs: Any) -> None:
        events.append("outer")
        vendor(**kwargs)

    platform = Mock(prepare_gr_engine_child=Mock(return_value=vendor))
    with (
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(outer)),
        patch.object(entry, "_run_gr_core") as launch,
    ):
        with pytest.raises(RuntimeError, match="unrecognized"):
            entry.run_engine_core(vllm_config=_config())
        launch.assert_not_called()
        assert not events
        entry.run_engine_core(vllm_config=SimpleNamespace(additional_config={"gr": {}}))
        assert events == ["outer", "vendor"]


def test_unknown_vendor_and_recursive_target_fail_before_gr_launch() -> None:
    with (
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=GRPlatform()),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(Mock())),
        patch.object(entry, "_run_gr_core") as launch,
    ):
        with pytest.raises(RuntimeError, match="unrecognized"):
            entry.run_engine_core(vllm_config=_config())
        with (
            patch.object(
                native.EngineCoreProc,
                "run_engine_core",
                staticmethod(lambda **kwargs: entry.run_engine_core(**kwargs)),
            ),
            pytest.raises(RuntimeError, match="re-entry"),
        ):
            entry.run_engine_core()
        assert not entry._run_engine_core_active
        launch.assert_not_called()


def test_child_hook_cannot_authorize_an_unrelated_entry() -> None:
    for claimed in (None, Mock()):
        platform = Mock(prepare_gr_engine_child=Mock(return_value=claimed))
        unknown = Mock()
        with (
            patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform),
            patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(unknown)),
            patch.object(entry, "_run_gr_core") as launch,
        ):
            with pytest.raises(RuntimeError, match="unrecognized"):
                entry.run_engine_core(vllm_config=_config())
            launch.assert_not_called()
            unknown.assert_not_called()
            entry.run_engine_core()
            unknown.assert_called_once()


def test_failed_child_preparation_restores_outer_entry() -> None:
    platform = Mock(prepare_gr_engine_child=Mock(side_effect=ValueError("vendor failed")))
    original = Mock()
    with (
        patch("vllm_gr.platforms.get_current_gr_platform", return_value=platform),
        patch.object(native.EngineCoreProc, "run_engine_core", staticmethod(entry.run_engine_core)),
        patch.object(entry.run_engine_core, "_original_run_engine_core", original, create=True),
    ):
        with pytest.raises(ValueError, match="vendor failed"):
            entry.run_engine_core(vllm_config=_config())
        assert native.EngineCoreProc.run_engine_core is entry.run_engine_core
        assert entry.validate_engine_core_entrypoint_patch() is None
        original.assert_not_called()


def test_child_inherits_gr_session_and_service_methods() -> None:
    from vllm_gr.v1.engine import hot_update
    from vllm_gr.v1.engine.core import GREngineCore

    for name in ("submit_gr_session", "is_gr_session_retired"):
        assert getattr(core_proc.GREngineCoreProc, name) is vars(GREngineCore)[name]
    for name in ("service_status", "pause", "resume", "reload_trie"):
        for owner in (GREngineCore, core_proc.GREngineCoreProc):
            assert getattr(owner, name) is getattr(hot_update, name)
    for name in ("_handle_client_request", "_process_engine_step", "pause_scheduler"):
        assert callable(vars(core_proc.GREngineCoreProc)[name])


@contextmanager
def _child() -> Any:
    proc = Mock(shutdown_state=native.EngineShutdownState.RUNNING, input_queue=Queue())
    proc.has_work.return_value = False
    dog = Mock()
    with (
        patch.object(core_proc, "GREngineCoreProc", return_value=proc) as create,
        patch.multiple(
            native,
            set_process_title=Mock(),
            decorate_logs=Mock(),
            maybe_init_worker_tracer=Mock(),
            maybe_register_config_serialize_by_value=Mock(),
            get_watch_dog=Mock(return_value=dog),
            start_watch_dog=Mock(),
        ),
    ):
        yield proc, create, dog


def _exercise_signals() -> None:
    # Use real handlers in an isolated spawn child, never in the pytest process.
    state = native.EngineShutdownState
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        for window in ("construction", "arming", "idle"):
            with _child() as (proc, create, dog):
                config = _config()
                callback = native.SignalCallback

                def construct(**kwargs: Any) -> Any:
                    assert config.parallel_config.data_parallel_index == 0
                    if window == "construction":
                        signal.raise_signal(sig)
                    return proc

                def arm(wakeup: Any) -> Any:
                    if window == "arming":
                        signal.raise_signal(sig)
                    return callback(wakeup)

                def run() -> None:
                    if window == "idle":
                        signal.raise_signal(sig)
                        assert proc.input_queue.get(timeout=5) == (
                            EngineCoreRequestType.WAKEUP,
                            None,
                        )
                    assert proc.shutdown_state == state.REQUESTED
                    proc.shutdown_state = state.SHUTTING_DOWN
                    signal.raise_signal(sig)
                    assert proc.shutdown_state == state.SHUTTING_DOWN
                    raise SystemExit(0)

                create.side_effect = construct
                proc.run_busy_loop.side_effect = run
                with patch.object(native, "SignalCallback", arm), pytest.raises(SystemExit) as exc:
                    entry._run_gr_core(GRPlatform(), vllm_config=config)
                assert exc.value.code == 0
                assert proc.input_queue.empty()
                assert dog.handle_failure.call_count == int(sig == signal.SIGTERM)
                proc.shutdown.assert_called_once_with()
                proc._send_engine_dead.assert_not_called()
                assert all(signal.getsignal(s) == handler for s, handler in previous.items())
                for thread in threading.enumerate():
                    if thread.name == "signal-callback":
                        thread.join(timeout=5)
                        assert not thread.is_alive()


def test_spawn_signal_handoff_and_repeated_shutdown() -> None:
    child = multiprocessing.get_context("spawn").Process(target=_exercise_signals)
    child.start()
    try:
        child.join(timeout=120)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def test_shutdown_waits_for_inflight_batch_even_after_scheduler_drains() -> None:
    for timeout in (0, 10):
        proc = object.__new__(core_proc.GREngineCoreProc)
        proc.vllm_config = _config()
        proc.vllm_config.shutdown_timeout = timeout
        proc.vllm_config.aux_output_config = SimpleNamespace(enabled=False)
        proc.shutdown_state = native.EngineShutdownState.REQUESTED
        proc.engines_running = False
        proc.batch_queue = [object()]
        proc.scheduler = Mock()
        proc.scheduler.pause_state = PauseState.UNPAUSED
        proc.scheduler.has_requests.return_value = False
        proc.scheduler.get_num_unfinished_requests.return_value = 0
        proc.scheduler.finish_requests.return_value = []
        assert proc._handle_shutdown()
        assert proc.shutdown_state == native.EngineShutdownState.SHUTTING_DOWN
        proc.batch_queue.clear()
        assert not proc._handle_shutdown()
        assert proc.scheduler.finish_requests.call_count == int(timeout == 0)
        proc.scheduler.abort_pending_gr_sessions.assert_not_called()


def test_cleanup_failure_surfaces_after_successful_loop() -> None:
    with _child() as (proc, _, _), patch.object(native, "SignalCallback") as callback:
        callback.return_value.stop.side_effect = RuntimeError("callback failed")
        proc.shutdown.side_effect = RuntimeError("later failure")
        with pytest.raises(RuntimeError, match="callback failed"):
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        proc.shutdown.assert_called_once_with()


@pytest.mark.parametrize("code", [None, 0])  # type: ignore[misc]
def test_normal_system_exit_surfaces_shutdown_failure(code: int | None) -> None:
    with _child() as (proc, _, _), patch.object(native, "SignalCallback") as callback:
        proc.shutdown_state = native.EngineShutdownState.SHUTTING_DOWN
        proc.run_busy_loop.side_effect = SystemExit(code)
        proc.shutdown.side_effect = RuntimeError("shutdown failed")
        with pytest.raises(RuntimeError, match="shutdown failed"):
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        callback.return_value.stop.assert_called_once_with()
        proc.shutdown.assert_called_once_with()
        proc._send_engine_dead.assert_not_called()


def test_runtime_failure_survives_notification_and_teardown_errors() -> None:
    with _child() as (proc, create, _), patch.object(native, "SignalCallback") as callback:
        proc.run_busy_loop.side_effect = ValueError("model failed")
        proc._send_engine_dead.side_effect = RuntimeError("no socket")
        callback.return_value.stop.side_effect = RuntimeError("callback failed")
        proc.shutdown.side_effect = RuntimeError("shutdown failed")
        with pytest.raises(ValueError, match="model failed"):
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        proc._send_engine_dead.assert_called_once_with()
        callback.return_value.stop.assert_called_once_with()
        proc.shutdown.assert_called_once_with()


def test_startup_error_and_nonzero_exit_keep_original_status() -> None:
    with _child() as (proc, create, _):
        create.side_effect = ValueError("handshake")
        with pytest.raises(ValueError, match="handshake"):
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        proc.shutdown.assert_not_called()
        create.side_effect = None
        proc.run_busy_loop.side_effect = SystemExit(7)
        proc.shutdown.side_effect = RuntimeError("shutdown failed")
        with pytest.raises(SystemExit) as exc:
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        assert exc.value.code == 7
        proc._send_engine_dead.assert_not_called()
        proc.shutdown.assert_called_once_with()


def test_partial_signal_install_restores_first_handler() -> None:
    with _child() as (_, create, _), patch.object(signal, "signal") as install:
        install.side_effect = [signal.SIG_DFL, RuntimeError("register"), None]
        with pytest.raises(RuntimeError, match="register"):
            entry._run_gr_core(GRPlatform(), vllm_config=_config())
        assert install.call_args.args == (signal.SIGTERM, signal.SIG_DFL)
        create.assert_not_called()


def test_handshake_failure_stops_io_and_releases_ready_core_once() -> None:
    def output(self: Any) -> None:
        self.output_queue.get(timeout=10)

    def handshake(self: Any) -> None:
        self._gr_shutdown_started = False
        self._gr_core_ready = True
        self.output_queue = core_proc._OutputQueue()
        self.output_thread = threading.Thread(target=self.process_output_sockets)
        self._gr_input_thread = threading.Thread(target=self._gr_stop_input.wait, args=(10,))
        self.output_thread.start()
        self._gr_input_thread.start()
        raise RuntimeError("READY failed")

    with (
        patch.object(native.EngineCoreProc, "__init__", handshake),
        patch.object(native.EngineCoreProc, "process_output_sockets", output),
        patch.object(native.EngineCore, "shutdown") as shutdown,
    ):
        proc = object.__new__(core_proc.GREngineCoreProc)
        with pytest.raises(RuntimeError, match="READY failed"):
            proc.__init__()
        proc.shutdown()
        shutdown.assert_called_once_with()
        assert not proc.output_thread.is_alive()
        assert proc._gr_input_thread is not None and not proc._gr_input_thread.is_alive()
