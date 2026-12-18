# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR extensions to the native single-engine process and socket protocol."""

from __future__ import annotations

import queue
import threading
import time

from vllm.logger import init_logger
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as native

from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
from vllm_gr.v1.engine.core import (
    GREngineCore,
    check_gr_pause,
    dispatch_gr_engine_core_input,
    send_gr_rejection,
)
from vllm_gr.v1.engine.core_socket import process_input_sockets

logger = init_logger(__name__)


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

    def pause_scheduler(self, mode="abort", clear_cache=True, reset_connector=True):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(
            mode=mode, clear_cache=clear_cache, reset_connector=reset_connector
        )

    def _handle_client_request(self, request_type, request):
        if request_type == EngineCoreRequestType.SUBMIT_GR_SESSION:
            if request.items and self._reject_add_in_shutdown(request.items[0].request):
                return
            try:
                dispatch_gr_engine_core_input(self, request_type, request)
            except GRAdmissionError as error:
                send_gr_rejection(self, request.items[0].request, str(error))
            return

        # Keep native pause, shutdown, utility and abort handling. Only
        # expected ADD admission failures are per-request rejections.
        try:
            return super()._handle_client_request(request_type, request)
        except GRAdmissionError as error:
            if request_type != EngineCoreRequestType.ADD:
                raise
            native_request, _wave = request
            send_gr_rejection(self, native_request, str(error))

    def _process_engine_step(self) -> bool:
        if not hasattr(self.scheduler, "gr_progress"):
            return super()._process_engine_step()
        if hasattr(native, "get_watch_dog"):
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
