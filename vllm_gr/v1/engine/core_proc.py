# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR extensions to the native single-engine process and socket protocol."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine import core as native

from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
    admission_rejected,
)
from vllm_gr.v1.engine.core import (
    GREngineCore,
    check_gr_pause,
)
from vllm_gr.v1.engine.core_socket import process_input_sockets
from vllm_gr.v1.engine.wire import GRRequestType

logger = init_logger(__name__)


def send_gr_rejection(
    engine: Any, engine_request: Any, message: str, *, error: RequestError | None = None
) -> None:
    """Answer a refused GR session with the terminal payload it never produced.

    Upstream's error output carries no ``gr_batch_result``, and a frontend can
    only read that absence as a broken engine. Sending the failure the session
    would have reported keeps the reason, and its status class, intact.
    """
    request_id = engine_request.request_id
    logger.warning("Rejected GR request %s: %s", request_id, message)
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


class _OutputStopped(Exception):
    """End the native output loop locally without sending ENGINE_CORE_DEAD."""


class _OutputQueue(queue.Queue):
    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        if item is None:
            raise _OutputStopped
        return item


class GREngineCoreProc(native.EngineCoreProc, GREngineCore):
    """Complete GR startup inside the native HELLO/INIT/READY handshake."""

    process_input_sockets = process_input_sockets

    def __init__(self, *args, **kwargs):
        self._gr_stop_input = threading.Event()
        self._gr_input_thread: threading.Thread | None = None
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A failure after Core readiness (I/O setup or final handshake)
            # happens before the child entry point owns a complete Proc.
            if getattr(self, "_gr_core_ready", False):
                try:
                    self.shutdown()
                except Exception:
                    logger.exception("Failed to close GR Core after handshake failure")
            raise

    def _bind_gr_runtime(self) -> None:
        super()._bind_gr_runtime()
        # The upstream producer has not started yet. Its output loop blocks
        # on get() and has only a fatal wire sentinel. Allow a local stop too.
        self.output_queue = _OutputQueue()

    def process_output_sockets(self, *args, **kwargs):
        try:
            super().process_output_sockets(*args, **kwargs)
        except _OutputStopped:
            return

    def shutdown(self) -> None:
        if self._gr_shutdown_started:
            return
        try:
            self._gr_stop_input.set()
            output = getattr(self, "output_thread", None)
            if output is not None and output.is_alive():
                self.output_queue.put_nowait(None)
            for thread in (self._gr_input_thread, output):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5)
                    if thread.is_alive():
                        logger.error("GR socket thread did not stop: %s", thread.name)
        finally:
            super().shutdown()

    def pause_scheduler(self, mode="abort", clear_cache=True, *args, **kwargs):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, *args, **kwargs)

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        if not batch_request.items:
            return super().submit_gr_session(batch_request)
        leader = batch_request.items[0].request
        if self.reject_new_requests:
            error = RequestError(
                code="engine_paused",
                message="Generation is paused. Please retry after it resumes.",
                retryable=True,
            )
            send_gr_rejection(self, leader, error.message, error=error)
            return

        try:
            entries = self._prepare_gr_batch(batch_request)
        except (GRAdmissionError, VLLMValidationError):
            raise  # The dispatch handler reports these for both phases.
        except Exception:
            self._handle_request_preproc_error(leader)
            return

        # Admission and rollback failures must escape the preprocessing handler.
        self._admit_gr_batch(batch_request, entries)

    def _handle_client_request(self, request_type, request):
        if request_type == GRRequestType.SUBMIT_GR_SESSION:
            if not request.items:
                return self.submit_gr_session(request)
            leader = request.items[0].request
            if self._reject_add_in_shutdown(leader):
                return
            try:
                self.submit_gr_session(request)
            except GRAdmissionError as exc:
                send_gr_rejection(self, leader, str(exc))
            except VLLMValidationError as exc:
                error = RequestError(code="validation_error", message=str(exc))
                send_gr_rejection(self, leader, error.message, error=error)
            return

        # Keep native pause, shutdown, utility and abort handling. Only
        # expected ADD admission failures are per-request rejections.
        try:
            return super()._handle_client_request(request_type, request)
        except GRAdmissionError as error:
            if request_type != EngineCoreRequestType.ADD:
                raise
            native_request, _wave = request
            reason = RequestError(code="validation_error", message=str(error))
            logger.warning("Rejected GR request %s: %s", native_request.request_id, reason.message)
            self._send_finish_outputs_to_client(
                [native_request.request_id],
                native_request.client_index,
                FinishReason.ERROR,
                reason,
            )

    def _process_engine_step(self) -> bool:
        if not hasattr(self.scheduler, "gr_progress"):
            return super()._process_engine_step()
        native.get_watch_dog().feed()
        progress_before = self.scheduler.gr_progress
        outputs, model_executed = self.step_fn()
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
        self.post_step(model_executed)
        if (
            not model_executed
            and self.scheduler.has_requests()
            and self.scheduler.gr_progress == progress_before
            and not self.batch_queue
        ):
            time.sleep(0.001)
        return model_executed
