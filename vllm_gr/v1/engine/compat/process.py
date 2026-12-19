# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Start a GR child with the vLLM 0.34 lifecycle and native busy loop."""

import gc
import signal

from vllm.logger import init_logger

logger = init_logger(__name__)


def _run_gr_core(integration, *args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    """Mirror vLLM 0.34 independent rank startup. Keep its handshake and busy loop."""
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine import core as native

    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    config = kwargs["vllm_config"]
    if logging_config := getattr(config, "logging_config", None):
        native.configure_logging(logging_config)
    native.maybe_register_config_serialize_by_value()
    parallel = config.parallel_config
    title = "EngineCore"
    if parallel.data_parallel_size > 1:
        parallel.data_parallel_rank_local = local_dp_rank
        title = f"EngineCore_DP{dp_rank}"
        if config.kv_transfer_config is not None:
            transfer = config.kv_transfer_config
            transfer.engine_id = f"{transfer.engine_id}_dp{dp_rank}"
    native.set_process_title(title)
    native.maybe_init_worker_tracer("vllm.engine_core", "engine_core", title)
    native.decorate_logs()
    if parallel.numa_bind:
        native.numa_utils.log_current_affinity_state(title)

    proc: GREngineCoreProc | None = None
    callback = None
    normal_exit: SystemExit | None = None
    requested = clean_shutdown = False
    previous = {}
    cleanup_errors = []

    def wakeup():
        if proc is not None:
            proc.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

    def request_shutdown(signum, frame):
        nonlocal requested
        if requested:
            return
        requested = True
        if signum == signal.SIGTERM and hasattr(native, "get_watch_dog"):
            native.get_watch_dog().handle_failure(signal.Signals(signum).name)
        if proc is not None and proc.shutdown_state == native.EngineShutdownState.RUNNING:
            proc.shutdown_state = native.EngineShutdownState.REQUESTED
        if callback is not None:
            callback.trigger()

    def cleanup(action, *params):
        try:
            action(*params)
        except BaseException as exc:
            logger.exception("GR process cleanup failed for %s", action)
            cleanup_errors.append(exc)

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, request_shutdown)
        integration.prepare_gr_core_config(config)
        parallel.data_parallel_index = dp_rank
        parallel.reconfigure_for_independent_dp_rank()
        proc = GREngineCoreProc(*args, engine_index=dp_rank, **kwargs)
        if requested:
            proc.shutdown_state = native.EngineShutdownState.REQUESTED
        callback = native.SignalCallback(wakeup)
        if hasattr(native, "start_watch_dog"):
            native.start_watch_dog(f"engine_{dp_rank}", config.watchdog_config, logger)
        proc.run_busy_loop()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
        # vLLM signals normal loop completion with SystemExit. Defer it until
        # cleanup has succeeded so a teardown failure reaches the parent.
        normal_exit = exc
        clean_shutdown = (
            proc is not None
            and proc.shutdown_state == native.EngineShutdownState.SHUTTING_DOWN
            and not proc.has_work()
            and config.shutdown_timeout == 0
        )
    except Exception:
        if proc is None:
            logger.exception("GR EngineCore failed to start")
        else:
            logger.exception("GR EngineCore encountered a fatal error")
            try:
                proc._send_engine_dead()
            except Exception:
                logger.exception("Unable to notify the client of GR EngineCore failure")
        raise
    finally:
        for sig, handler in previous.items():
            cleanup(signal.signal, sig, handler)
        if callback is not None:
            cleanup(callback.stop)
        if proc is not None:
            cleanup(proc.shutdown)
        if clean_shutdown:
            from vllm.platforms import current_platform

            if current_platform.is_rocm():
                cleanup(gc.freeze)
    if cleanup_errors:
        raise cleanup_errors[0]
    if normal_exit is not None:
        raise normal_exit
