# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Submit, wait for, and clean up EngineCore-owned beam-search sessions."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any

from vllm.exceptions import (
    EngineFaultedError,
    GracefulHTTPError,
    MaxQueuedTokensError,
    QueueOverflowError,
    RetryableRequestError,
    VLLMValidationError,
)
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_gr.entrypoints.beam_search.exceptions import failure_exception
from vllm_gr.entrypoints.beam_search.input_processor import BeamSearchInputProcessor
from vllm_gr.entrypoints.beam_search.output_processor import (
    BeamSearchOutputProcessor,
)
from vllm_gr.entrypoints.beam_search.protocol import (
    AsyncGRSessionHandle,
    BeamSearchSession,
    OfflineBeamSearchRequest,
    OnlineBeamSearchRequest,
)
from vllm_gr.logger import init_logger
from vllm_gr.v1.beam.admission import validate_gr_submission_route
from vllm_gr.v1.beam.batch_contracts import (
    ADMISSION_REJECTED_CODE,
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
    GRDuplicateRequestError,
    GRLocalAdmissionError,
    materialize_beam_result,
)
from vllm_gr.v1.beam.result import read_terminal_result
from vllm_gr.v1.engine.compat.frontend import (
    abort_beam_route,
    ensure_beam_members,
    forget_beam_members,
    has_beam_queue_accounting,
    track_beam_members,
)

logger = init_logger(__name__)

# Only the Core guarantees that GRAdmissionError precedes acceptance.
_HTTP_REFUSALS = (EngineFaultedError, QueueOverflowError, MaxQueuedTokensError)
_CORE_REFUSALS = (GRAdmissionError, *_HTTP_REFUSALS)

# Clients are created per request. Keep cleanup alive even after the request
# and its client have been dropped; asyncio.shield alone only holds weak refs.
_ASYNC_CLEANUP_TASKS: set[asyncio.Task[None]] = set()


async def drain_async_cleanup() -> None:
    """Wait for retained Beam cleanup tasks on the current serving loop."""
    loop = asyncio.get_running_loop()
    while pending := [task for task in tuple(_ASYNC_CLEANUP_TASKS) if task.get_loop() is loop]:
        # Cancelling a shutdown waiter must leave cleanup owned by the client.
        await asyncio.wait(pending)


def _run_sync_cleanup(cleanup: Callable[[], None], session_id: str) -> None:
    # The synchronous transport belongs to the calling thread. Keep ownership
    # here until acknowledgement instead of moving its RPCs to another thread.
    delay = 0.1
    while True:
        try:
            cleanup()
            return
        except EngineDeadError:
            raise
        except Exception:
            logger.exception("GR session %s cleanup failed; retrying", session_id)
            time.sleep(delay)
            delay = min(delay * 2, 5.0)


def _start_async_cleanup(
    cleanup: Callable[[], Awaitable[None]], session_id: str
) -> tuple[asyncio.Task[None], asyncio.Future[None]]:
    first_attempt: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def retry_cleanup() -> None:
        delay = 0.1
        while True:
            try:
                await cleanup()
            except EngineDeadError as exc:
                if not first_attempt.done():
                    first_attempt.set_exception(exc)
                raise
            except (Exception, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    # A cancelled RPC future does not cancel the retained cleanup task.
                    task = asyncio.current_task()
                    if task is None or task.cancelling():
                        raise
                    exc = RuntimeError("GR cleanup RPC was cancelled")
                if not first_attempt.done():
                    first_attempt.set_exception(exc)
                logger.exception("GR session %s cleanup failed; retrying", session_id)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)
            else:
                if not first_attempt.done():
                    first_attempt.set_result(None)
                return

    # A cancelled caller may never retrieve the first attempt's error.
    first_attempt.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    task = asyncio.create_task(retry_cleanup())
    _ASYNC_CLEANUP_TASKS.add(task)

    def cleanup_done(done: asyncio.Task[None]) -> None:
        _ASYNC_CLEANUP_TASKS.discard(done)
        if not first_attempt.done():
            first_attempt.cancel()
        if not done.cancelled() and (exc := done.exception()) is not None:
            logger.error("GR session %s cleanup failed", session_id, exc_info=exc)

    task.add_done_callback(cleanup_done)
    return task, first_attempt


def _validate_frontend_route(
    engine: Any, request: BeamBatchRequest, *, online: bool = False
) -> bool:
    """Validate the route and return whether to track extra queue usage."""
    from vllm.v1.engine.core_client import MPClient

    config = getattr(engine, "vllm_config", None)
    validate_gr_submission_route(request, config)
    core = getattr(engine, "engine_core", None)
    if core is None:
        raise GRLocalAdmissionError("Native Beam submission requires engine_core")
    if isinstance(core, MPClient):
        # A custom frontend can wrap a native-only MP Core.
        core_config = getattr(core, "vllm_config", None)
        if core_config is not config:
            validate_gr_submission_route(request, core_config)
    # Native OutputProcessor registers only the leader, but a Core abort by
    # any member ID would cancel that member's entire batch.
    processor = getattr(engine, "output_processor", None)
    for method in ("add_request", "abort_requests"):
        if not callable(getattr(processor, method, None)):
            raise GRLocalAdmissionError(f"GR Beam submission requires output_processor.{method}")
    if online:
        for method in ("check_admission", "_run_output_handler"):
            if not callable(getattr(engine, method, None)):
                raise GRLocalAdmissionError(f"GR Beam submission requires engine.{method}")
    tracked = False
    if len(request.items) > 1:
        if online:
            scheduler = getattr(engine, "scheduler_config", None)
            if scheduler is None:
                raise GRLocalAdmissionError("GR Beam batch requires scheduler_config")
            for field in ("max_num_queued_reqs", "max_num_queued_tokens"):
                if not hasattr(scheduler, field):
                    raise GRLocalAdmissionError(
                        f"GR Beam submission requires scheduler_config.{field}"
                    )
            tracked = (
                scheduler.max_num_queued_reqs is not None
                or scheduler.max_num_queued_tokens is not None
            )
        if not has_beam_queue_accounting(processor, count=tracked):
            raise GRLocalAdmissionError("GR Beam batch requires output_processor accounting hooks")
    states = getattr(processor, "request_states", {})
    members = (
        ensure_beam_members(processor) if online else getattr(processor, "_gr_beam_members", {})
    )
    if states or members:
        if request.batch_id in states or request.batch_id in members:
            raise GRDuplicateRequestError(f"GR request already exists: {request.batch_id}")
        for item in request.items:
            request_id = item.request.request_id
            if request_id in states or request_id in members:
                raise GRDuplicateRequestError(f"GR request already exists: {request_id}")
    if request.batch_id != request.items[0].request.request_id:
        raise GRLocalAdmissionError("batch_id and the first native request_id must match")
    return tracked


def _require_core_method(core: Any, name: str, *, stub: Callable[..., Any] | None = None) -> None:
    method = getattr(core, name, None)
    # EngineCoreClient's default abort methods are callable but raise NotImplementedError.
    if not callable(method) or (stub is not None and getattr(method, "__func__", method) is stub):
        raise GRLocalAdmissionError(f"GR Beam submission requires an implementation of {name}")


def _register_beam_route(processor: Any, request: BeamBatchRequest, collector: Any = None) -> Any:
    # Duplicate checks and registration run without yielding to another submission.
    leader = request.items[0].request
    try:
        if collector is None:
            processor.add_request(leader, None)
        else:
            processor.add_request(leader, None, queue=collector)
            if len(request.items) == 1:
                # Only single requests use the native queue to identify their route.
                state = getattr(processor, "request_states", {}).get(leader.request_id)
                collector = getattr(state, "queue", collector)
        track_beam_members(processor, request, collector)
        return collector
    except BaseException:
        if leader.request_id in getattr(processor, "request_states", {}):
            processor.abort_requests([leader.request_id], internal=True)
        raise


def submit_gr_session_sync(engine: Any, request: BeamBatchRequest) -> BeamBatchRequest:
    _validate_frontend_route(engine, request)
    if not callable(getattr(engine, "step", None)):
        raise GRLocalAdmissionError("Synchronous Beam submission requires engine.step")
    native_request = request.items[0].request
    from vllm.v1.engine.core_client import EngineCoreClient, SyncMPClient

    from vllm_gr.v1.engine.core_client import GRInprocClient, send_beam_batch

    core = engine.engine_core
    if not isinstance(core, SyncMPClient):
        _require_core_method(core, "submit_gr_session")
        _require_core_method(core, "abort_requests", stub=EngineCoreClient.abort_requests)
        # Match the retirement path used by abort_gr_session_sync.
        if hasattr(core, "engine_core"):
            _require_core_method(core.engine_core, "is_gr_session_retired")
        else:
            _require_core_method(core, "call_utility")
    _register_beam_route(engine.output_processor, request)
    try:
        if isinstance(core, SyncMPClient):
            send_beam_batch(core, request)
        else:
            core.submit_gr_session(request)
    except BaseException as exc:
        # In-process admission has already unwound synchronously.
        if (
            isinstance(exc, Exception)
            and not isinstance(exc, (EngineDeadError, *_CORE_REFUSALS))
            and not isinstance(core, GRInprocClient)
        ):
            _run_sync_cleanup(
                lambda: abort_gr_session_sync(engine, request.batch_id), request.batch_id
            )
        else:
            engine.output_processor.abort_requests([native_request.request_id], internal=True)
        raise
    return request


def wait_gr_session_sync(engine: Any, session_id: str, handle: object) -> BeamBatchResult:
    if not isinstance(handle, BeamBatchRequest) or handle.batch_id != session_id:
        raise ValueError("GR session handle does not match session_id")
    native_request = handle.items[0].request
    output_id = getattr(native_request, "external_req_id", None) or session_id
    while True:
        for output in engine.step():
            if output.request_id == output_id and output.finished:
                return read_terminal_result(handle, output)


def abort_gr_session_sync(engine: Any, session_id: str) -> None:
    # A retry must reach Core even after frontend routing has been removed.
    engine.output_processor.abort_requests([session_id], internal=True)
    core = engine.engine_core
    if hasattr(core, "engine_core"):
        from vllm_gr.v1.engine.core_client import inproc_engine_failure

        if inproc_engine_failure(core) is not None:
            # EngineCore failed during a step. Its in-flight dispatches will
            # never drain, so the session cannot retire; the caller already
            # holds the EngineDeadError that carries the failure as its cause.
            return
    core.abort_requests([session_id])
    if hasattr(core, "engine_core"):
        while not core.engine_core.is_gr_session_retired(session_id):
            engine.step()
    else:
        while not core.call_utility("is_gr_session_retired", session_id):
            time.sleep(0.001)


class _UncertainCoreSend(Exception):
    """The Core may have accepted the batch before the send failed."""

    def __init__(
        self, error: Exception | asyncio.CancelledError, handle: AsyncGRSessionHandle
    ) -> None:
        super().__init__(error)
        self.error = error
        self.handle = handle


async def submit_gr_session_async(engine: Any, request: BeamBatchRequest) -> AsyncGRSessionHandle:
    from vllm.v1.engine.core_client import AsyncMPClient, EngineCoreClient
    from vllm.v1.engine.exceptions import EngineDeadError
    from vllm.v1.engine.output_processor import RequestOutputCollector

    from vllm_gr.v1.engine.compat.frontend import (
        add_beam_queue_usage,
        remove_beam_queue_usage,
    )
    from vllm_gr.v1.engine.core_client import send_beam_batch_async

    tracked = _validate_frontend_route(engine, request, online=True)
    count = len(request.items)
    native_request = request.items[0].request
    core = engine.engine_core
    if not isinstance(core, AsyncMPClient):
        _require_core_method(core, "submit_gr_session_async")
        _require_core_method(
            core, "abort_requests_async", stub=EngineCoreClient.abort_requests_async
        )
        _require_core_method(core, "call_utility_async")
    if native_request.sampling_params is None:
        raise GRLocalAdmissionError("Beam submission requires sampling_params")
    engine.check_admission(count, native_request.request_id)
    engine._run_output_handler()
    collector = RequestOutputCollector(native_request.sampling_params.output_kind, request.batch_id)
    if tracked:
        # Native admission checks current queue pressure. Account for the
        # full admitted batch before the next request checks that pressure.
        add_beam_queue_usage(
            engine.output_processor,
            native_request.request_id,
            count,
            sum(len(item.request.prompt_token_ids) for item in request.items[1:]),
        )
    try:
        route_owner = _register_beam_route(engine.output_processor, request, collector)
    except BaseException:
        if tracked:
            remove_beam_queue_usage(engine.output_processor, native_request.request_id)
        raise
    handle = AsyncGRSessionHandle(request, collector, route_owner)
    try:
        if isinstance(core, AsyncMPClient):
            await send_beam_batch_async(core, request)
        else:
            await core.submit_gr_session_async(request)
    except (EngineDeadError, *_CORE_REFUSALS):
        # The ID may have changed hands during the send. A definite refusal
        # needs only local cleanup and has no Core retirement to wait for.
        abort_beam_route(
            engine.output_processor, request.batch_id, handle.route_owner, reserve_ids=False
        )
        raise
    except (Exception, asyncio.CancelledError) as exc:
        raise _UncertainCoreSend(exc, handle) from exc
    return handle


async def wait_gr_session_async(engine: Any, session_id: str, handle: object) -> BeamBatchResult:
    if not isinstance(handle, AsyncGRSessionHandle) or handle.request.batch_id != session_id:
        raise ValueError("GR session handle does not match session_id")
    while True:
        output = await handle.output_collector.get()
        if output.finished:
            return read_terminal_result(handle.request, output)


async def abort_gr_session_async(engine: Any, session_id: str, collector: Any = None) -> None:
    processor = engine.output_processor
    core = engine.engine_core
    try:
        if not abort_beam_route(processor, session_id, collector, reserve_ids=True):
            return
        await core.abort_requests_async([session_id])
        while not await core.call_utility_async("is_gr_session_retired", session_id):
            await asyncio.sleep(0.001)
    except EngineDeadError:
        # A dead Core cannot acknowledge retirement or receive another abort.
        forget_beam_members(processor, session_id)
        raise
    forget_beam_members(processor, session_id)


def _session_transport(engine: Any) -> Any | None:
    """Validate an explicit transport once, before it can accept a session."""
    if not hasattr(engine, "submit_gr_session"):
        return None
    for name in ("submit_gr_session", "abort_gr_session", "release_gr_session", "wait_gr_session"):
        if not callable(getattr(engine, name, None)):
            raise NotImplementedError(f"Missing transport method {name}")
    return engine


def _create_failure_result(batch_id: str, code: str, exc: Exception) -> BeamBatchResult:
    return BeamBatchResult(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=batch_id,
        output=None,
        failure=BeamBatchFailure(code=code, message=str(exc), item_index=None),
    )


def _submission_failure(exc: Exception) -> BeamBatchFailure:
    """Classify a submission that never became a session.

    Async scheduling refuses a request it cannot run before registering
    anything, which makes the exception a description of the request rather
    than of the engine. Anything else here is the transport failing.
    """
    code = ADMISSION_REJECTED_CODE if isinstance(exc, GRAdmissionError) else "submit_failed"
    return BeamBatchFailure(code=code, message=str(exc), item_index=None)


class BeamSearchClient:
    """Offline session owner for native engines and explicit transports."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.engine = llm.llm_engine
        self._transport = _session_transport(self.engine)
        self._boundary_tokens: tuple[str, tuple[int | None, int | None]] | None = None
        self._original_prompt_token_ids: tuple[tuple[int, ...], ...] | None = None
        self._compact_batch_id: str | None = None

    def prepare_request(self, call: OfflineBeamSearchRequest) -> BeamBatchRequest:
        processor = BeamSearchInputProcessor(self.engine)
        request = processor.process_offline_inputs(self.llm, call)
        self._boundary_tokens = (request.batch_id, processor.boundary_token_ids)
        self._original_prompt_token_ids = processor.original_prompt_token_ids
        self._compact_batch_id = request.batch_id if call.output_mode == "compact" else None
        return request

    def submit_once(self, request: BeamBatchRequest) -> BeamSearchSession:
        try:
            handle = (
                submit_gr_session_sync(self.engine, request)
                if self._transport is None
                else self._transport.submit_gr_session(request)
            )
        except EngineDeadError:
            raise
        except Exception as exc:
            from vllm_gr.v1.engine.core_client import GRInprocClient

            if (
                self._transport is not None
                and not isinstance(exc, GRLocalAdmissionError)
                and not isinstance(getattr(self.engine, "engine_core", None), GRInprocClient)
            ):
                _run_sync_cleanup(lambda: self._abort_session(request.batch_id), request.batch_id)
            raise failure_exception(_submission_failure(exc)) from exc
        return BeamSearchSession(batch_id=request.batch_id, handle=handle)

    def wait_final(self, session: BeamSearchSession) -> BeamBatchResult:
        try:
            result = (
                wait_gr_session_sync(self.engine, session.batch_id, session.handle)
                if self._transport is None
                else self._transport.wait_gr_session(session.batch_id, session.handle)
            )
            if not isinstance(result, BeamBatchResult):
                raise TypeError("EngineCore returned a non-BeamBatchResult terminal value")
            session.terminal = True
            if session.batch_id == self._compact_batch_id:
                # The compact converter consumes validated columns directly.
                return result
            return materialize_beam_result(result)
        except EngineDeadError:
            raise
        except Exception as exc:  # noqa: BLE001 - EngineCore failure boundary
            return _create_failure_result(session.batch_id, "execution_failed", exc)

    def build_output(
        self,
        call: OfflineBeamSearchRequest,
        request: BeamBatchRequest,
        result: BeamBatchResult,
    ) -> list[Any]:
        if result.failure is not None:
            raise failure_exception(result.failure)
        prepared = self._boundary_tokens
        boundaries = (
            prepared[1] if prepared is not None and prepared[0] == request.batch_id else None
        )
        original_prompts = (
            self._original_prompt_token_ids
            if prepared is not None and prepared[0] == request.batch_id
            else None
        )
        return BeamSearchOutputProcessor(
            self.llm.get_tokenizer(),
            boundary_token_ids=boundaries,
            original_prompt_token_ids=original_prompts,
        ).process_outputs(call, request, result)

    def abort(self, session: BeamSearchSession) -> None:
        if session.terminal or session.closed:
            return
        self.close(session)

    def close(self, session: BeamSearchSession) -> None:
        if session.closed:
            return
        if session.terminal and self._transport is None:
            session.closed = True
            return
        _run_sync_cleanup(lambda: self._close_session(session), session.batch_id)

    def _abort_session(self, session_id: str) -> None:
        if self._transport is None:
            abort_gr_session_sync(self.engine, session_id)
        else:
            self._transport.abort_gr_session(session_id)

    def _close_session(self, session: BeamSearchSession) -> None:
        # The native scheduler retires a terminal session after queued stages drain.
        if not session.terminal:
            self._abort_session(session.batch_id)
        elif self._transport is not None:
            self._transport.release_gr_session(session.batch_id)
        session.closed = True


class AsyncBeamSearchClient:
    """Online session owner using the same request and EngineCore session ID."""

    def __init__(self, serving: Any = None, *, engine_client: Any = None) -> None:
        if (serving is None) == (engine_client is None):
            raise ValueError("provide exactly one of serving or engine_client")
        self.serving = serving
        self.engine = serving.engine_client if serving is not None else engine_client
        self._transport = _session_transport(self.engine)
        self._boundary_tokens: tuple[str, tuple[int | None, int | None]] | None = None
        self._close_tasks: dict[int, asyncio.Task[None]] = {}

    async def prepare_request(self, call: OnlineBeamSearchRequest) -> BeamBatchRequest:
        if self.serving is None:
            raise ValueError("engine-only client accepts prepared BeamBatchRequest inputs")
        processor = BeamSearchInputProcessor(self.engine)
        request = await processor.process_online_inputs(self.serving, call)
        self._boundary_tokens = (request.batch_id, processor.boundary_token_ids)
        return request

    async def submit_once(self, request: BeamBatchRequest) -> BeamSearchSession:
        submission: asyncio.Future[object] | None = None
        try:
            handle = (
                submit_gr_session_async(self.engine, request)
                if self._transport is None
                else self._transport.submit_gr_session(request)
            )
            if inspect.isawaitable(handle):
                submission = asyncio.ensure_future(handle)
                handle = await asyncio.shield(submission)
        except asyncio.CancelledError:
            await self._rollback_submission(request.batch_id, submission)
            raise
        except (EngineDeadError, GracefulHTTPError):
            raise
        except Exception as exc:
            if isinstance(exc, _UncertainCoreSend):
                await self._rollback_submission(request.batch_id, submission)
                if isinstance(exc.error, (GracefulHTTPError, asyncio.CancelledError)):
                    raise exc.error from None
                exc = exc.error
            elif self._transport is not None:
                if not isinstance(exc, GRLocalAdmissionError):
                    await self._rollback_submission(request.batch_id, submission)
            elif not isinstance(exc, GRAdmissionError):
                # Local preparation failed before the Core handoff.
                raise
            raise failure_exception(_submission_failure(exc)) from exc
        return BeamSearchSession(batch_id=request.batch_id, handle=handle)

    async def _rollback_submission(
        self, session_id: str, submission: asyncio.Future[object] | None
    ) -> None:
        async def cleanup() -> None:
            # Fence acceptance before aborting. Request cancellation must not
            # cancel the transport while it may still be accepting the session.
            handle = None
            if submission is not None:
                try:
                    handle = await submission
                except (GRLocalAdmissionError, *_HTTP_REFUSALS):
                    return
                except EngineDeadError:
                    raise
                except (Exception, asyncio.CancelledError) as exc:
                    # A cancelled caller must also respect the handoff boundary.
                    if isinstance(exc, _UncertainCoreSend):
                        handle = exc.handle
                    elif self._transport is None:
                        return
            await self._abort_session(session_id, handle)

        _, first_attempt = _start_async_cleanup(cleanup, session_id)
        try:
            await asyncio.shield(first_attempt)
        except EngineDeadError:
            raise
        except Exception:
            # The retained task owns retries before the original submission
            # exception returns to a caller that has no session handle.
            pass

    async def wait_final(
        self, session: BeamSearchSession, *, materialize: bool = True
    ) -> BeamBatchResult:
        try:
            result = (
                wait_gr_session_async(self.engine, session.batch_id, session.handle)
                if self._transport is None
                else self._transport.wait_gr_session(session.batch_id, session.handle)
            )
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, BeamBatchResult):
                raise TypeError("EngineCore returned a non-BeamBatchResult terminal value")
            session.terminal = True
            if materialize:
                return materialize_beam_result(result)
            return result
        except EngineDeadError:
            raise
        except (RetryableRequestError, VLLMValidationError):
            session.terminal = True
            raise
        except Exception as exc:  # noqa: BLE001 - EngineCore failure boundary
            return _create_failure_result(session.batch_id, "execution_failed", exc)

    def build_output(
        self,
        call: OnlineBeamSearchRequest,
        request: BeamBatchRequest,
        result: BeamBatchResult,
    ) -> list[Any]:
        if result.failure is not None:
            raise failure_exception(result.failure)
        if self.serving is None:
            raise ValueError("engine-only client returns raw BeamBatchResult outputs")
        tokenizer = self.serving.input_processor.tokenizer
        if tokenizer is None:
            raise VLLMValidationError(
                "beam_search requires tokenizer initialization",
                parameter="skip_tokenizer_init",
                value=True,
            )
        prepared = self._boundary_tokens
        boundaries = (
            prepared[1] if prepared is not None and prepared[0] == request.batch_id else None
        )
        return BeamSearchOutputProcessor(
            tokenizer, boundary_token_ids=boundaries
        ).process_online_outputs(call, request, result)

    async def abort(self, session: BeamSearchSession) -> None:
        if session.terminal or session.closed:
            return
        await self.close(session)

    async def _abort_session(self, session_id: str, handle: object) -> None:
        if self._transport is None:
            collector = handle.route_owner if isinstance(handle, AsyncGRSessionHandle) else None
            await abort_gr_session_async(self.engine, session_id, collector)
            return
        result = self._transport.abort_gr_session(session_id)
        if inspect.isawaitable(result):
            await result

    async def close(self, session: BeamSearchSession) -> None:
        if session.closed:
            return
        # Two handles may outlive successive uses of the same batch ID.
        key = id(session)
        task = self._close_tasks.get(key)
        if task is not None:
            await asyncio.shield(task)
            return
        if session.terminal and self._transport is None:
            session.closed = True
            return
        # A local ABORT can wake wait_final and set terminal before Core
        # retirement. Retries must finish the operation selected here.
        abort = not session.terminal
        task, first_attempt = _start_async_cleanup(
            lambda: self._close_session(session, abort=abort), session.batch_id
        )
        self._close_tasks[key] = task
        task.add_done_callback(lambda _: self._close_tasks.pop(key, None))
        await asyncio.shield(first_attempt)

    async def _close_session(self, session: BeamSearchSession, *, abort: bool) -> None:
        if abort:
            await self._abort_session(session.batch_id, session.handle)
        elif self._transport is not None:
            result = self._transport.release_gr_session(session.batch_id)
            if inspect.isawaitable(result):
                await result
        session.closed = True
