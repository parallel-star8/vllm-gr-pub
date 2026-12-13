# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR Core ownership through static subclasses of the pinned native Core."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as native_core

from vllm_gr.config import GRConfig
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
from vllm_gr.v1.core.sched.beam_async_scheduler import has_active_gr_sessions
from vllm_gr.v1.engine.core import (
    _admit_gr_session,
    _handle_submit_gr_session,
    is_gr_session_retired,
    loaded_constraint_trie_count,
    send_gr_rejection,
)
from vllm_gr.v1.engine.core_socket import process_input_sockets
from vllm_gr.v1.engine.hot_update import pause, reload_trie, resume, service_status
from vllm_gr.v1.engine.requests import GRRequestType, validate_gr_request_type

if TYPE_CHECKING:
    from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin


def _check_pause(core: Any, mode: str, clear_cache: bool) -> None:
    if mode == "keep" and clear_cache and has_active_gr_sessions(core.scheduler):
        raise ValueError(
            "Cannot clear the KV cache while keeping active GR Beam sessions. "
            "Use clear_cache=False to keep them, or mode='wait' where supported to drain them."
        )


class GREngineCore(native_core.EngineCore):
    is_gr_session_retired = is_gr_session_retired
    _handle_submit_gr_session = _handle_submit_gr_session
    service_status = service_status
    pause = pause
    resume = resume
    reload_trie = reload_trie

    def __init__(self, vllm_config, *args, **kwargs):
        from vllm_gr.config.core import validate_gr_core_runtime

        config = GRConfig.from_vllm_config(vllm_config)
        if config.user_kv.enabled:
            from vllm_gr.config.execution import validate_user_kv_startup
            from vllm_gr.platforms import get_current_gr_platform

            validate_user_kv_startup(vllm_config, get_current_gr_platform(required=False))
        validate_gr_core_runtime(vllm_config)
        validate_gr_request_type()
        select_gr_scheduler(vllm_config)
        super().__init__(vllm_config, *args, **kwargs)
        from vllm_gr.v1.engine.worker_readiness import verify_engine_backend_readiness

        # This verifier shuts the executor down on its own failure, including
        # attention-only CUSTOM configurations with no GR Beam scheduler.
        verify_engine_backend_readiness(self)
        try:
            if config.user_kv.enabled:
                from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache

                init_user_kv_cache(self, config)
            if config.beam_max_width is not None:
                counts = self.model_executor.collective_rpc(loaded_constraint_trie_count)
                if not counts or any(type(n) is not int or n < 1 or n != counts[0] for n in counts):
                    raise RuntimeError("Workers disagree on the loaded constraint table Trie count")
                self._gr_trie_count = counts[0]
                cast("GRSchedulerMixin", self.scheduler)._gr_trie_count = counts[0]
        except Exception:
            try:
                self.model_executor.shutdown()
            except Exception:  # noqa: BLE001 - retain the original startup failure
                native_core.logger.exception(
                    "Failed to shut down executor after GR readiness failure"
                )
            raise

    def pause_scheduler(self, mode="abort", clear_cache=True, reset_connector=True):
        _check_pause(self, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, reset_connector)


class GREngineCoreProc(native_core.EngineCoreProc, GREngineCore):
    """Keep independent GR submission and the native batch queue/output wait."""

    process_input_sockets = process_input_sockets

    def pause_scheduler(self, mode="abort", clear_cache=True, reset_connector=True):
        # Native Proc mutates its pause flags before delegating to Core.
        _check_pause(self, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, reset_connector)

    def _handle_client_request(self, request_type, request):
        if request_type is GRRequestType.SUBMIT_GR_SESSION:
            if not request.items:
                native_core.logger.error("Rejecting an empty beam_search batch")
                return
            native_request = request.items[0].request
            if self._reject_add_in_shutdown(native_request):
                return
            try:
                _admit_gr_session(self, request)
            except GRAdmissionError as error:
                native_core.logger.warning("Rejecting GR batch %s: %s", request.batch_id, error)
                send_gr_rejection(self, native_request, str(error))
            return
        if request_type is EngineCoreRequestType.ADD:
            try:
                return super()._handle_client_request(request_type, request)
            except GRAdmissionError as error:
                native_request, _wave = request
                native_core.logger.warning(
                    "Rejecting request %s: %s", native_request.request_id, error
                )
                send_gr_rejection(self, native_request, str(error))
                return
        return super()._handle_client_request(request_type, request)

    def _process_engine_step(self) -> bool:
        native_core.get_watch_dog().feed()
        progress_before = getattr(self.scheduler, "_gr_progress", 0)
        outputs, model_executed = self.step_fn()
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
        self.post_step(model_executed)
        if (
            not model_executed
            and self.scheduler.has_requests()
            and getattr(self.scheduler, "_gr_progress", 0) == progress_before
            and not getattr(self, "batch_queue", None)
        ):
            time.sleep(0.001)
        return model_executed

    @staticmethod
    def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
        """Launch EngineCore busy loop in background process."""
        vllm_config: native_core.VllmConfig = kwargs["vllm_config"]
        from vllm_gr.config.core import validate_gr_core_runtime

        validate_gr_core_runtime(vllm_config)
        if dp_rank != 0 or local_dp_rank != 0:
            raise ValueError("GR Core scheduling requires one local EngineCore rank")
        from vllm.platforms import current_platform

        if current_platform.device_type == "npu":
            from vllm_gr.platforms.ascend.config_compat import (
                install_ascend_config_filter,
            )

            install_ascend_config_filter()
            from vllm_ascend.ascend_config import init_ascend_config

            init_ascend_config(vllm_config)
        if logging_config := getattr(vllm_config, "logging_config", None):
            native_core.configure_logging(logging_config)
        native_core.maybe_register_config_serialize_by_value()
        engine_core: GREngineCoreProc | None = None
        signal_callback: native_core.SignalCallback | None = None
        clean_shutdown = False
        try:
            parallel_config: native_core.ParallelConfig = vllm_config.parallel_config
            process_title = "EngineCore"
            native_core.set_process_title(process_title)
            native_core.maybe_init_worker_tracer("vllm.engine_core", "engine_core", process_title)
            native_core.decorate_logs()
            if parallel_config.numa_bind:
                native_core.numa_utils.log_current_affinity_state(process_title)
            engine_core = None
            shutdown_requested = False

            def wakeup_engine():
                assert engine_core is not None
                engine_core.input_queue.put_nowait((native_core.EngineCoreRequestType.WAKEUP, None))

            def signal_handler(signum, frame):
                nonlocal shutdown_requested
                signal_name = native_core.signal.Signals(signum).name
                native_core.logger.info(
                    "[shutdown] EngineCore: trigger received signal=%s", signal_name
                )
                if signum == native_core.signal.SIGTERM:
                    native_core.get_watch_dog().handle_failure(signal_name)
                shutdown_requested = True
                if engine_core is not None:
                    engine_core.shutdown_state = native_core.EngineShutdownState.REQUESTED
                if signal_callback is not None:
                    signal_callback.trigger()

            native_core.signal.signal(native_core.signal.SIGTERM, signal_handler)
            native_core.signal.signal(native_core.signal.SIGINT, signal_handler)
            parallel_config.data_parallel_index = dp_rank
            parallel_config.reconfigure_for_independent_dp_rank()
            engine_core = GREngineCoreProc(*args, engine_index=dp_rank, **kwargs)
            assert engine_core is not None
            if shutdown_requested:
                engine_core.shutdown_state = native_core.EngineShutdownState.REQUESTED
            signal_callback = native_core.SignalCallback(wakeup_engine)
            native_core.start_watch_dog(
                f"engine_{dp_rank}", vllm_config.watchdog_config, native_core.logger
            )
            engine_core.run_busy_loop()
        except SystemExit as e:
            native_core.logger.info_once("[shutdown] EngineCore: exiting busy loop")
            clean_shutdown = (
                e.code in (None, 0)
                and engine_core is not None
                and (engine_core.shutdown_state == native_core.EngineShutdownState.SHUTTING_DOWN)
                and (not engine_core.has_work())
                and (engine_core.vllm_config.shutdown_timeout == 0)
            )
            raise
        except Exception:
            if engine_core is None:
                native_core.logger.exception("EngineCore failed to start.")
            else:
                native_core.logger.exception("EngineCore encountered a fatal error.")
                engine_core._send_engine_dead()
            raise
        finally:
            native_core.signal.signal(native_core.signal.SIGTERM, native_core.signal.SIG_DFL)
            native_core.signal.signal(native_core.signal.SIGINT, native_core.signal.SIG_DFL)
            if signal_callback is not None:
                signal_callback.stop()
            if engine_core is not None:
                engine_core.shutdown()
            if clean_shutdown:
                from vllm.platforms import current_platform

                if current_platform.is_rocm():
                    native_core.gc.freeze()
