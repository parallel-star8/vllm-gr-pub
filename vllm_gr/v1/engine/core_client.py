# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import logging
import traceback
import weakref
from collections.abc import Callable
from typing import Any, cast

from vllm.config import VllmConfig
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core_client import AsyncMPClient, InprocClient, SyncMPClient
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor import Executor

from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.protocol import GRRequestType

logger = logging.getLogger(__name__)

# vLLM 0.34 annotates _send_input with the native enum. Both MP clients
# serialize only .value. Keep that version dependency local to the senders.
_SUBMIT_FRAME = cast(EngineCoreRequestType, GRRequestType.SUBMIT_GR_SESSION)


async def async_mp_submit_gr_session(
    client: AsyncMPClient, batch_request: BeamBatchRequest
) -> None:
    """Submit the whole GR session once; Decode stages stay inside EngineCore."""
    requests = tuple(item.request for item in batch_request.items)
    if not requests:
        raise ValueError("GR batch session must not be empty")
    for request in requests:
        request.client_index = client.client_index
        if hasattr(client, "current_wave"):
            request.current_wave = client.current_wave
    ensure_stats_task = getattr(client, "_ensure_stats_update_task", None)
    if ensure_stats_task is not None:
        ensure_stats_task()
    engine = None
    if hasattr(client, "get_core_engine_for_request"):
        engine = client.get_core_engine_for_request(requests[0])
    to_await = client._send_input(_SUBMIT_FRAME, batch_request, engine)
    if hasattr(client, "first_req_send_socket") and not client.engines_running:
        import msgspec

        await client.first_req_send_socket.send(msgspec.msgpack.encode(("FIRST_REQ", engine)))
    await to_await
    client._ensure_output_queue_task()


def sync_mp_submit_gr_session(client: SyncMPClient, batch_request: BeamBatchRequest) -> None:
    requests = tuple(item.request for item in batch_request.items)
    if not requests:
        raise ValueError("GR batch session must not be empty")
    for request in requests:
        request.client_index = getattr(client, "client_index", 0)
        if hasattr(client, "current_wave"):
            request.current_wave = client.current_wave
    if getattr(client, "is_dp", False):
        client.engines_running = True
    client._send_input(_SUBMIT_FRAME, batch_request)


def inproc_engine_failure(client: Any) -> BaseException | None:
    """Return the exception that ended an in-process EngineCore, if any."""
    return getattr(client, "_gr_engine_failure", None)


def _release_failure_frames(failure: BaseException) -> None:
    # The recorded failure keeps its traceback, and every frame on it keeps its
    # locals, such as the logits of the step that ran out of memory. Clearing
    # the frames drops those locals; messages, causes and the formatted
    # traceback (file and line) stay intact.
    seen: set[int] = set()
    pending: list[BaseException | None] = [failure]
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)
        pending.extend((exc.__cause__, exc.__context__))


class GRInprocClient(InprocClient):
    """Use the native in-process protocol with one explicitly constructed GR Core."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        *,
        executor_fail_callback: Callable[[], None] | None = None,
    ) -> None:
        # InprocClient.__init__ hardcodes EngineCore and would load a second model.
        self.engine_core = GREngineCore(
            vllm_config, executor_class, log_stats, executor_fail_callback=executor_fail_callback
        )
        try:
            # The callback must not retain the client. Native shutdown detaches it.
            self._finalizer = weakref.finalize(self, self.engine_core.shutdown)
        except BaseException:
            try:
                self.engine_core.shutdown()
            except Exception:
                logger.exception("Failed to close GR Core after finalizer registration failed")
            raise

    def _ensure_alive(self) -> None:
        failure = inproc_engine_failure(self)
        if failure is not None:
            raise EngineDeadError() from failure

    def get_output(self) -> EngineCoreOutputs:
        self._ensure_alive()
        try:
            return super().get_output()
        except EngineDeadError as exc:
            self._gr_engine_failure = exc
            raise
        except Exception as exc:
            # As in MP, a failed step is fatal. Its pending dispatches cannot drain.
            self._gr_engine_failure = exc
            raise EngineDeadError() from exc

    def add_request(self, request: EngineCoreRequest) -> None:
        self._ensure_alive()
        super().add_request(request)

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        self._ensure_alive()
        from vllm_gr.v1.core.sched.gr_scheduler import GRBatchRollbackError

        try:
            self.engine_core.submit_gr_session(batch_request)
        except GRBatchRollbackError as exc:
            self._gr_engine_failure = exc
            raise EngineDeadError() from exc

    def abort_requests(self, request_ids: list[str]) -> None:
        if inproc_engine_failure(self) is None:
            super().abort_requests(request_ids)

    def shutdown(self, timeout: float | None = None) -> None:
        try:
            super().shutdown(timeout)
        finally:
            failure = inproc_engine_failure(self)
            if failure is not None:
                _release_failure_frames(failure)
