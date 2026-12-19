# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""Select the GR process at the single native launch point."""

from __future__ import annotations

import gc
import signal
from inspect import unwrap

from vllm.logger import init_logger

from vllm_gr.v1.engine.wire import (
    register_engine_core_request_types as register_engine_core_request_types,
)

logger = init_logger(__name__)
_run_engine_core_active = False


def _has_gr_entrypoint(entrypoint: object) -> bool:
    return (
        callable(entrypoint)
        and unwrap(entrypoint, stop=lambda entry: entry is run_engine_core) is run_engine_core
    )


def _check_delegate(delegate):
    if not callable(delegate) or _has_gr_entrypoint(delegate):
        raise RuntimeError("EngineCore process entrypoint has no callable native delegate")
    return delegate


def patch_engine_core_process_entrypoint() -> None:
    """Keep one importable spawn target and any later cooperative wrapper."""
    from vllm.v1.engine.core import EngineCoreProc

    current = EngineCoreProc.run_engine_core
    if _has_gr_entrypoint(current):
        return
    setattr(run_engine_core, "_original_run_engine_core", _check_delegate(current))
    EngineCoreProc.run_engine_core = staticmethod(run_engine_core)


def _resolve_child_entrypoint(platform):
    """Expose the native delegate while a vendor imports its process hooks."""
    from vllm.v1.engine.core import EngineCoreProc

    current = EngineCoreProc.run_engine_core
    installed = _has_gr_entrypoint(current)
    if installed:
        # Ascend and other wrappers capture the current target at import.
        original = _check_delegate(getattr(run_engine_core, "_original_run_engine_core", None))
        EngineCoreProc.run_engine_core = staticmethod(original)
    try:
        vendor_entry = platform.prepare_gr_engine_child()
        delegate = EngineCoreProc.run_engine_core
        if _has_gr_entrypoint(delegate):
            delegate = getattr(run_engine_core, "_original_run_engine_core", None)
        delegate = _check_delegate(delegate)
        if installed:
            setattr(run_engine_core, "_original_run_engine_core", delegate)
        return delegate, vendor_entry
    finally:
        if installed:
            EngineCoreProc.run_engine_core = staticmethod(current)


def _use_gr_core(config, dp_rank: int) -> bool:
    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.v1.engine.core import has_gr_config

    if not has_gr_config(config):
        return False
    size = config.parallel_config.data_parallel_size
    if size == 1 and dp_rank == 0:
        return True

    gr = GRConfig.from_vllm_config(config)
    if gr.beam_max_width is not None or gr.user_kv.enabled:
        raise ValueError("GR Beam requires data_parallel_size=1 and dp_rank=0")
    if gr.attention_backend is not GRAttentionBackend.CUSTOM:
        return False
    # Dense DP runs independent Cores. Delegating CUSTOM to native vLLM
    # would skip the GR Worker readiness check on each rank.
    if not 0 <= dp_rank < size:
        raise ValueError("GR CUSTOM dp_rank must be within data_parallel_size")
    if config.model_config.is_moe:
        raise ValueError("GR CUSTOM does not support coordinated MoE data parallelism")
    return True


def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    """Resolve vendor hooks locally before selecting exactly one child entry."""
    global _run_engine_core_active
    if _run_engine_core_active:
        raise RuntimeError("run_engine_core re-entry detected")

    _run_engine_core_active = True
    try:
        from vllm_gr.platforms import get_current_gr_platform

        integration = get_current_gr_platform(required=False)
        delegate, vendor_entry = _resolve_child_entrypoint(integration)
        config = kwargs.get("vllm_config")
        if not _use_gr_core(config, dp_rank):
            return delegate(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)

        from vllm.v1.engine import core as native

        from vllm_gr.patch import initialize_engine_core_beam_patches

        # A platform hook alone does not establish that an unrelated wrapper
        # is safe to skip. Require the exact vendor entry it prepared.
        is_native = (
            getattr(delegate, "__globals__", None) is vars(native)
            and delegate.__qualname__ == "EngineCoreProc.run_engine_core"
        )
        if not is_native and delegate is not vendor_entry:
            raise RuntimeError("GR cannot bypass an unrecognized EngineCore process entrypoint")

        initialize_engine_core_beam_patches()
        _run_gr_core(integration, *args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)
    finally:
        _run_engine_core_active = False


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


def validate_engine_core_entrypoint_patch() -> str | None:
    from vllm.v1.engine.core import EngineCoreProc

    if not isinstance(
        vars(EngineCoreProc).get("run_engine_core"), staticmethod
    ) or not _has_gr_entrypoint(EngineCoreProc.run_engine_core):
        return "EngineCore process entrypoint wrapper is not installed"
    delegate = getattr(run_engine_core, "_original_run_engine_core", None)
    if not callable(delegate) or _has_gr_entrypoint(delegate):
        return "Invalid EngineCore process entrypoint delegate"
    return None


def validate_engine_core_request_patch() -> str | None:
    from vllm_gr.v1.engine import hot_update
    from vllm_gr.v1.engine.core import GREngineCore
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc
    from vllm_gr.v1.engine.core_socket import process_input_sockets

    for name in ("submit_gr_session", "is_gr_session_retired"):
        method = vars(GREngineCore).get(name)
        if not callable(method) or getattr(GREngineCoreProc, name, None) is not method:
            return f"Missing GR Core method: {name}"
    methods = {
        "service_status": hot_update.service_status,
        "pause": hot_update.pause,
        "resume": hot_update.resume,
        "reload_trie": hot_update.reload_trie,
    }
    if not all(
        getattr(cls, key, None) is fn
        for cls in (GREngineCore, GREngineCoreProc)
        for key, fn in methods.items()
    ):
        return "GR Core service methods are not fully installed"
    if GREngineCoreProc.process_input_sockets is not process_input_sockets or not all(
        callable(vars(GREngineCoreProc).get(key))
        for key in ("_handle_client_request", "_process_engine_step", "pause_scheduler")
    ):
        return "GR Core process dispatch is incomplete"
    return None


def validate_engine_core_request_group() -> str | None:
    from vllm_gr.v1.engine.wire import validate_request_types_patch

    return validate_request_types_patch() or validate_engine_core_request_patch()
