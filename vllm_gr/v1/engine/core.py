# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR EngineCore lifecycle, session admission and socket transport."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from typing import Any

import numpy as np
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.core import EngineCore

from vllm_gr.config import GRConfig
from vllm_gr.config.parser import GR_CONFIG_KEY
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchResult,
    GRAdmissionError,
    admission_rejected,
)
from vllm_gr.v1.engine import hot_update
from vllm_gr.v1.engine.core_socket import process_input_sockets as process_input_sockets
from vllm_gr.v1.engine.prompt_hash_memo import preprocess_gr_prompt

logger = init_logger(__name__)


def validate_gr_batch_queue(engine: Any) -> None:
    """Check the native queue and its configured limit before dispatching Beam work."""
    queue = getattr(engine, "batch_queue", None)
    size = getattr(engine, "batch_queue_size", 0)
    if queue is None or size < 2:
        raise RuntimeError(
            "beam_search requires a non-blocking EngineCore batch queue with at least two slots"
        )
    capacity = getattr(queue, "maxlen", None)
    if capacity is not None and capacity < size:
        raise RuntimeError(
            f"EngineCore batch queue capacity {capacity} is smaller than batch_queue_size {size}"
        )


def has_gr_config(runtime: Any) -> bool:
    additional = getattr(runtime, "additional_config", None)
    return isinstance(additional, Mapping) and GR_CONFIG_KEY in additional


def _bind_gr_runtime(engine: Any) -> None:
    from vllm_gr.v1.engine.worker_readiness import verify_engine_backend_readiness

    config = GRConfig.from_vllm_config(engine.vllm_config)
    trie_count = verify_engine_backend_readiness(engine)
    if config.user_kv.enabled:
        from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache

        init_user_kv_cache(engine, config)
    if config.beam_max_width is not None:
        engine.scheduler.bind_gr_trie_count(trie_count)


def _release_partial_core(engine: Any) -> None:
    # Native shutdown expects all three objects. Construction can fail
    # after executor creation but before the scheduler has been assigned.
    for attr, method in (
        ("structured_output_manager", "clear_backend"),
        ("model_executor", "shutdown"),
        ("scheduler", "shutdown"),
    ):
        resource = getattr(engine, attr, None)
        if resource is not None:
            try:
                getattr(resource, method)()
            except Exception:
                logger.exception("Could not release %s after Core startup failure", attr)


@contextmanager
def gr_core_startup(engine: Any, runtime: Any) -> Iterator[None]:
    """Share one initialization boundary with the current native creation paths."""
    if GRConfig.from_vllm_config(runtime).user_kv.enabled:
        from vllm_gr.config.execution import validate_user_kv_startup
        from vllm_gr.platforms import get_current_gr_platform

        validate_user_kv_startup(runtime, get_current_gr_platform(required=False))
    select_gr_scheduler(runtime)
    engine._gr_scheduler_checked = True

    try:
        yield
    except BaseException:
        _release_partial_core(engine)
        raise

    try:
        _bind_gr_runtime(engine)
    except BaseException:
        # Neither the client finalizer nor the child entry point owns this
        # instance until construction has returned.
        try:
            engine.shutdown()
        except Exception:
            logger.exception("Failed to close Core after GR startup failure")
        raise


def check_gr_pause(scheduler: Any, mode: str, clear_cache: bool) -> None:
    from vllm_gr.v1.core.sched.beam_async_scheduler import has_active_gr_sessions

    if mode == "keep" and clear_cache and has_active_gr_sessions(scheduler):
        raise ValueError(
            "Cannot clear the KV cache while keeping active GR Beam sessions. "
            "Use clear_cache=False to keep them, or mode='wait' where supported to drain them."
        )


def is_gr_session_retired(self: Any, session_id: str) -> bool:
    """Ordered Core-thread query; never block the thread that drains BatchQueue."""
    return self.scheduler.is_gr_session_retired(session_id)


def send_gr_rejection(
    engine: Any, engine_request: Any, message: str, *, error: RequestError | None = None
) -> None:
    """Answer a refused GR session with the terminal payload it never produced.

    Upstream's error output carries no ``gr_batch_result``, and a frontend can
    only read that absence as a broken engine. Sending the failure the session
    would have reported keeps the reason, and its status class, intact.
    """
    request_id = engine_request.request_id
    if error is not None and error.code == "engine_paused":
        result = BeamBatchResult(
            BEAM_BATCH_PROTOCOL_VERSION,
            request_id,
            None,
            BeamBatchFailure(error.code, message, None),
        )
    else:
        result = admission_rejected(request_id, message)
    output = EngineCoreOutput(request_id, [], finish_reason=FinishReason.ERROR, error=error)
    output.kv_transfer_params = {"gr_batch_result": result}
    engine.output_queue.put_nowait(
        (
            engine_request.client_index,
            EngineCoreOutputs(outputs=[output], finished_requests=[request_id]),
        )
    )


def _handle_submit_gr_session(self, batch_request) -> None:
    """Keep a caller-formed batch atomic across the input-thread boundary."""
    if not batch_request.items:
        logger.error("Rejecting an empty beam_search batch")
        return
    try:
        from vllm_gr.v1.engine.beam_admission import validate_gr_request

        validate_gr_request(
            batch_request,
            config=getattr(self, "vllm_config", None),
            trie_count=self.scheduler.gr_trie_count,
        )
    except ValueError as error:
        # A malformed batch is a request rejection, not a preprocessing fault.
        if getattr(self, "output_queue", None) is None:
            raise GRAdmissionError(str(error)) from error
        send_gr_rejection(self, batch_request.items[0].request, str(error))
        return
    except Exception:
        handler = getattr(self, "_handle_request_preproc_error", None)
        if handler is None:
            raise
        handler(batch_request.items[0].request)
        return
    if hasattr(self, "input_queue"):
        self.input_queue.put_nowait((EngineCoreRequestType.SUBMIT_GR_SESSION, batch_request))
        return
    _admit_gr_session(self, batch_request)


def _admit_gr_session(self, batch_request) -> None:
    """Preprocess and admit one complete GR session on the core thread."""
    if not batch_request.items:
        logger.error("Rejecting an empty beam_search batch")
        return
    engine_requests = tuple(item.request for item in batch_request.items)
    if getattr(self, "reject_new_requests", False):
        error = RequestError(
            code="engine_paused",
            message="Generation is paused. Please retry after it resumes.",
            retryable=True,
        )
        if getattr(self, "output_queue", None) is None:
            raise error.to_exception()
        send_gr_rejection(self, engine_requests[0], error.message, error=error)
        return
    try:
        from vllm_gr.config.execution import validate_gr_execution_config
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.v1.engine.beam_admission import (
            validate_gr_device_config,
            validate_gr_request,
        )

        validate_gr_request(
            batch_request,
            config=getattr(self, "vllm_config", None),
            trie_count=self.scheduler.gr_trie_count,
        )
    except ValueError as error:
        # The request is answerable, so it must not take the preprocessing
        # error path: that one logs a traceback and sends a bare
        # FinishReason.ERROR, which the frontend can only read as a fault.
        # In-process callers have no output socket, so the rejection travels
        # to them as the exception the multiprocess handler encodes.
        if getattr(self, "output_queue", None) is None:
            raise GRAdmissionError(str(error)) from error
        send_gr_rejection(self, engine_requests[0], str(error))
        return
    try:
        # Deployment configuration stays on the preprocessing error path: an
        # engine started with the wrong settings is a server fault, not
        # something the caller can fix by resending.
        validate_gr_execution_config(self.vllm_config)
        validate_gr_device_config(self.vllm_config, batch_request)
        validate_platform_request = getattr(self, "_gr_validate_platform_request", None)
        if validate_platform_request is not None:
            validate_platform_request(batch_request)
        validate_gr_batch_queue(self)
        preprocessed_batch = []
        for engine_request in engine_requests:
            tokens = engine_request.prompt_token_ids
            if tokens.max() > np.iinfo(np.int32).max:
                raise GRAdmissionError("GR prompt token IDs must fit in signed int32")
            owned_request = copy(engine_request)
            owned_request.prompt_token_ids = tokens.astype(np.int32)
            if engine_request.block_hashes is not None:
                owned_request.block_hashes = engine_request.block_hashes.copy()
            # Native Request construction only reads nested sampling fields. GR
            # replaces stop_token_ids below; it never mutates the original list.
            # The Worker separately detaches every mutable field it retains.
            owned_request.sampling_params = copy(engine_request.sampling_params)
            preprocessed_batch.append(preprocess_gr_prompt(self, owned_request))
    except (GRAdmissionError, GRDeviceRequestError) as error:
        # Device-specific request limits have the same answerable rejection
        # contract as shared validation. Deployment faults still use the
        # preprocessing handler below.
        if getattr(self, "output_queue", None) is None:
            raise GRAdmissionError(str(error)) from error
        send_gr_rejection(self, engine_requests[0], str(error))
        return
    except VLLMValidationError as error:
        if getattr(self, "output_queue", None) is None:
            raise
        request_error = RequestError(code="validation_error", message=str(error))
        send_gr_rejection(self, engine_requests[0], str(error), error=request_error)
        return
    except Exception:
        handler = getattr(self, "_handle_request_preproc_error", None)
        if handler is None:
            raise  # InprocClient has no output-socket error handler.
        # The batch has one external result channel, owned by the first item.
        handler(engine_requests[0])
        return
    for member_index, preprocessed in enumerate(preprocessed_batch):
        native_request = preprocessed[0]
        # GR owns stop-token/EOS handling. Native tokens are placeholders for
        # the device-owned batch state and cannot terminate members alone.
        native_request.sampling_params.ignore_eos = True
        native_request.sampling_params.stop_token_ids = []
        native_request.gr_batch_request = batch_request
        native_request.gr_batch_member_index = member_index
        # SUBMIT_GR_SESSION reaches this handler as one busy-loop message, so
        # native scheduling cannot observe a partially inserted batch.
        self.add_request(*preprocessed)


# ---------------------------------------------------------------------------
# Narrow GR input dispatch (socket adapter + busy-loop fallback)
# ---------------------------------------------------------------------------


def dispatch_gr_engine_core_input(self, request_type, payload) -> bool:
    """Handle vLLM-GR EngineCore request types.

    Returns True when the type is owned by GR and has been consumed, so
    callers skip upstream ADD/ABORT/generic enqueue.  Used by the socket
    adapter and by the ``_handle_client_request`` wrap so GR messages are
    never logged as unrecognized.
    """
    from vllm.v1.engine import EngineCoreRequestType

    if request_type == EngineCoreRequestType.SUBMIT_GR_SESSION:
        _admit_gr_session(self, payload)
        return True
    return False


class GREngineCore(EngineCore):
    """GR lifecycle for an explicitly constructed Core with a resolved GR config."""

    _handle_submit_gr_session = _handle_submit_gr_session
    is_gr_session_retired = is_gr_session_retired
    service_status = hot_update.service_status
    pause = hot_update.pause
    resume = hot_update.resume
    reload_trie = hot_update.reload_trie

    def __init__(
        self,
        vllm_config,
        executor_class,
        log_stats,
        executor_fail_callback=None,
        include_finished_set=False,
    ):
        if not has_gr_config(vllm_config):
            raise ValueError("GREngineCore requires a resolved GR configuration")
        self._gr_shutdown_started = False
        with gr_core_startup(self, vllm_config):
            super().__init__(
                vllm_config, executor_class, log_stats, executor_fail_callback, include_finished_set
            )

    def pause_scheduler(self, mode="abort", clear_cache=True, reset_connector=True):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(
            mode=mode, clear_cache=clear_cache, reset_connector=reset_connector
        )

    def shutdown(self) -> None:
        if not self._gr_shutdown_started:
            self._gr_shutdown_started = True
            super().shutdown()
