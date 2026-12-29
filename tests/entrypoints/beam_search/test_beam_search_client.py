# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from types import SimpleNamespace
from typing import Any, NoReturn, cast
from unittest.mock import AsyncMock, Mock

import pytest
from vllm.exceptions import VLLMValidationError

from vllm_gr.entrypoints.beam_search import (
    run_beam_search,
    run_beam_search_async,
)
from vllm_gr.entrypoints.beam_search.client import (
    AsyncBeamSearchClient,
    BeamSearchClient,
    drain_async_cleanup,
)
from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
from vllm_gr.entrypoints.beam_search.protocol import (
    BeamSearchSession,
    OfflineBeamSearchRequest,
    OnlineBeamSearchRequest,
)
from vllm_gr.v1.beam.batch_contracts import (
    ADMISSION_REJECTED_CODE,
    BEAM_BATCH_PROTOCOL_VERSION,
    BeamBatchFailure,
    BeamBatchRequest,
    BeamBatchResult,
    GRAdmissionError,
)
from vllm_gr.v1.engine import beam_session_client as sessions


class _Backend:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.engine_core = object()
        self.output_processor = object()
        monkeypatch.setattr(sessions, "submit_gr_session_async", type(self).submit_gr_session)
        monkeypatch.setattr(sessions, "wait_gr_session_async", type(self).wait_gr_session)
        monkeypatch.setattr(sessions, "abort_gr_session_async", type(self).abort_gr_session)
        self.active: set[str] = set()
        self.submit_started = asyncio.Event()
        self.allow_submit = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.allow_cleanup = asyncio.Event()
        self.cleanup_finished = asyncio.Event()
        self.cleanup_calls: list[tuple[str, str]] = []
        self.cleanup_cancelled = False
        self.submit_error = False
        self.cleanup_error = False

    async def submit_gr_session(self, request: BeamBatchRequest) -> object:
        self.active.add(request.batch_id)
        self.submit_started.set()
        await self.allow_submit.wait()
        if self.submit_error:
            raise RuntimeError("submission failed after acceptance")
        return object()

    async def wait_gr_session(self, session_id: str, handle: object) -> BeamBatchResult:
        raise AssertionError("unexpected wait")

    async def _cleanup(self, method: str, session_id: str) -> None:
        self.cleanup_calls.append((method, session_id))
        self.cleanup_started.set()
        try:
            await self.allow_cleanup.wait()
        except asyncio.CancelledError:
            self.cleanup_cancelled = True
            raise
        if self.cleanup_error:
            raise RuntimeError("cleanup failed")
        self.active.remove(session_id)
        self.cleanup_finished.set()

    async def abort_gr_session(self, session_id: str) -> None:
        await self._cleanup("abort", session_id)


async def _cancel(task: asyncio.Task[object]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_close_survives_cancellation_and_joins_existing_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        backend = _Backend(monkeypatch)
        backend.active.add("session-1")
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=backend))
        session = BeamSearchSession(
            batch_id="session-1", session_id="session-1", handle=object(), terminal=False
        )

        closing = asyncio.create_task(client.close(session))
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        await _cancel(closing)

        assert not backend.cleanup_cancelled
        assert not session.closed
        assert backend.active == {"session-1"}

        draining = asyncio.create_task(drain_async_cleanup())
        await asyncio.sleep(0)
        assert not draining.done()
        await _cancel(draining)
        assert not backend.cleanup_cancelled

        retry_started = asyncio.Event()

        async def retry_close() -> None:
            retry_started.set()
            await client.close(session)

        retry = asyncio.create_task(retry_close())
        await retry_started.wait()
        await _cancel(retry)
        assert not backend.cleanup_cancelled
        assert not session.closed

        backend.allow_cleanup.set()
        await asyncio.wait_for(drain_async_cleanup(), timeout=2)
        await client.close(session)
        assert session.closed
        assert not backend.active
        assert backend.cleanup_calls == [("abort", "session-1")]

    asyncio.run(run())


@pytest.mark.parametrize("submit_error", [False, True])  # type: ignore[misc]
def test_submission_rollback_survives_repeated_cancellation(
    submit_error: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        backend = _Backend(monkeypatch)
        backend.submit_error = submit_error
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=backend))
        # Only the transport boundary is exercised; request preparation is independent.
        request = cast(BeamBatchRequest, SimpleNamespace(batch_id="session-1"))
        submitting = asyncio.create_task(client.submit_once(request))
        await asyncio.wait_for(backend.submit_started.wait(), timeout=2)
        if not submit_error:
            submitting.cancel()
        backend.allow_submit.set()
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        await _cancel(submitting)

        assert not backend.cleanup_cancelled
        assert backend.active == {"session-1"}
        backend.allow_cleanup.set()
        await asyncio.wait_for(backend.cleanup_finished.wait(), timeout=2)
        assert not backend.active
        assert backend.cleanup_calls == [("abort", "session-1")]

    asyncio.run(run())


@pytest.mark.parametrize("cancel_request", [False, True])  # type: ignore[misc]
def test_failed_submission_rollback_retries_after_request_disappears(
    cancel_request: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Backend(_Backend):
        cleanup_waiter: weakref.ReferenceType[asyncio.Future[None]]

        def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
            super().__init__(monkeypatch)
            self.retry_started = asyncio.Event()

        async def abort_gr_session(self, session_id: str) -> None:
            self.cleanup_calls.append(("abort", session_id))
            if len(self.cleanup_calls) == 1:
                self.cleanup_started.set()
                await self.allow_cleanup.wait()
            if len(self.cleanup_calls) <= 2:
                raise RuntimeError("transient abort RPC failure")
            # Neither the request nor a transport object keeps this waiter alive.
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self.cleanup_waiter = weakref.ref(waiter)
            self.retry_started.set()
            await waiter
            self.active.remove(session_id)
            self.cleanup_finished.set()

    async def run() -> None:
        backend = Backend(monkeypatch)
        backend.submit_error = True
        backend.allow_submit.set()
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=backend))
        request = cast(BeamBatchRequest, SimpleNamespace(batch_id="session-1"))
        submitting = asyncio.create_task(client.submit_once(request))
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        if cancel_request:
            await _cancel(submitting)
        backend.allow_cleanup.set()
        if not cancel_request:
            with pytest.raises(BeamSearchEngineError, match="submission failed after acceptance"):
                await asyncio.wait_for(submitting, timeout=2)
        del client, submitting
        # Captured exception tracebacks must not act as accidental cleanup owners.
        caplog.clear()
        gc.collect()

        await asyncio.wait_for(backend.retry_started.wait(), timeout=2)
        caplog.clear()
        gc.collect()
        waiter = backend.cleanup_waiter()
        assert waiter is not None and not waiter.done()
        assert backend.active == {"session-1"}
        assert backend.cleanup_calls == [("abort", "session-1")] * 3
        waiter.set_result(None)
        await asyncio.wait_for(backend.cleanup_finished.wait(), timeout=2)
        assert not backend.active

    asyncio.run(run())


def test_missing_native_route_never_starts_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.entrypoints.beam_search import client

    unexpected = Mock(side_effect=AssertionError("no transport to abort"))
    monkeypatch.setattr(client, "_run_sync_cleanup", unexpected)
    monkeypatch.setattr(client, "_start_async_cleanup", unexpected)
    monkeypatch.setattr(sessions, "submit_gr_session_sync", unexpected)
    monkeypatch.setattr(sessions, "submit_gr_session_async", unexpected)
    request = make_batch_request()
    for missing in ("engine_core", "output_processor"):
        engine = SimpleNamespace(engine_core=Mock(), output_processor=Mock())
        delattr(engine, missing)
        with pytest.raises(BeamSearchEngineError, match="EngineCore client") as sync_error:
            BeamSearchClient(SimpleNamespace(llm_engine=engine)).submit_once(request)
        with pytest.raises(BeamSearchEngineError, match="EngineCore client") as async_error:
            asyncio.run(AsyncBeamSearchClient(engine_client=engine).submit_once(request))
        assert sync_error.value.failure.code == async_error.value.failure.code == "submit_failed"
    unexpected.assert_not_called()


def test_close_skips_abort_when_wait_wins_before_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        client = AsyncBeamSearchClient(engine_client=object())
        session = BeamSearchSession("id", "id", object())
        result = BeamBatchResult(BEAM_BATCH_PROTOCOL_VERSION, "id", None, None)
        abort = AsyncMock()
        monkeypatch.setattr(sessions, "abort_gr_session_async", abort)
        monkeypatch.setattr(sessions, "wait_gr_session_async", AsyncMock(return_value=result))

        closing = asyncio.create_task(client.close(session))
        # close queues its cleanup behind this task on the ready queue.
        await asyncio.sleep(0)
        assert "id" in client._close_tasks
        abort.assert_not_called()
        assert await client.wait_final(session, materialize=False) is result
        await closing

        abort.assert_not_called()
        assert session.closed and session.terminal and not session.failed

    asyncio.run(run())


def test_close_joins_abort_after_local_terminal_output() -> None:
    from tests.helpers.beam_requests import make_batch_request

    async def run() -> None:
        request = make_batch_request()
        outputs: asyncio.Queue[Any] = asyncio.Queue()
        handle = sessions.AsyncGRSessionHandle(request, outputs)
        session = BeamSearchSession(request.batch_id, request.batch_id, handle)
        acknowledged = asyncio.Event()

        def abort_local(ids: list[str], *, internal: bool) -> None:
            assert internal and ids == [session.session_id]
            outputs.put_nowait(SimpleNamespace(finished=True))

        async def retired(method: str, sid: str) -> bool:
            assert method == "is_gr_session_retired" and sid == session.session_id
            await acknowledged.wait()
            return True

        core = SimpleNamespace(abort_requests_async=AsyncMock(), call_utility_async=retired)
        engine = SimpleNamespace(
            engine_core=core, output_processor=SimpleNamespace(abort_requests=abort_local)
        )
        client = AsyncBeamSearchClient(engine_client=engine)
        first = asyncio.create_task(client.close(session))
        await asyncio.wait_for(client.wait_final(session), timeout=2)
        assert session.terminal and not session.closed
        second = asyncio.create_task(client.close(session))
        await asyncio.sleep(0)
        try:
            assert not first.done() and not second.done()
            assert not session.closed
        finally:
            acknowledged.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
        assert session.closed and session.failed
        core.abort_requests_async.assert_awaited_once_with([session.session_id])

    asyncio.run(run())


def test_close_retries_started_abort_despite_terminal_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client = AsyncBeamSearchClient(engine_client=object())
        session = BeamSearchSession("id", "id", object())

        async def abort(engine: Any, session_id: str) -> None:
            if not session.terminal:
                session.terminal = True
                raise RuntimeError("lost acknowledgement")

        attempts = AsyncMock(side_effect=abort)
        monkeypatch.setattr(sessions, "abort_gr_session_async", attempts)
        with pytest.raises(RuntimeError, match="lost acknowledgement"):
            await client.close(session)
        await asyncio.wait_for(drain_async_cleanup(), timeout=2)
        assert attempts.await_count == 2
        assert session.closed and session.failed

    asyncio.run(run())


def test_native_terminal_close_needs_no_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.entrypoints.beam_search import client

    unexpected = Mock(side_effect=AssertionError("a terminal native session is already retired"))
    monkeypatch.setattr(client, "_run_sync_cleanup", unexpected)
    monkeypatch.setattr(client, "_start_async_cleanup", unexpected)
    engine = SimpleNamespace(engine_core=object())
    offline = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    sync_session = BeamSearchSession("sync", "sync", object(), terminal=True)
    offline.close(sync_session)
    offline.close(sync_session)
    assert sync_session.closed

    async def run() -> None:
        online = AsyncBeamSearchClient(engine_client=engine)
        session = BeamSearchSession("async", "async", object(), terminal=True)
        await online.close(session)
        await online.close(session)
        assert session.closed
        assert not online._close_tasks

    asyncio.run(run())
    unexpected.assert_not_called()


def test_close_retries_after_entrypoint_and_client_exit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Backend(_Backend):
        cleanup_waiter: weakref.ReferenceType[asyncio.Future[None]]

        async def wait_gr_session(self, session_id: str, handle: object) -> BeamBatchResult:
            raise RuntimeError("execution failed")

        async def _cleanup(self, method: str, session_id: str) -> None:
            self.cleanup_calls.append((method, session_id))
            if len(self.cleanup_calls) == 1:
                raise RuntimeError("transient cleanup failure")
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self.cleanup_waiter = weakref.ref(waiter)
            self.cleanup_started.set()
            await waiter
            self.active.remove(session_id)
            self.cleanup_finished.set()

    class Client(AsyncBeamSearchClient):  # type: ignore[misc]
        async def prepare_request(self, call: OnlineBeamSearchRequest) -> BeamBatchRequest:
            return _request()

    async def run() -> None:
        backend = Backend(monkeypatch)
        backend.allow_submit.set()
        client = Client(SimpleNamespace(engine_client=backend))
        with pytest.raises(RuntimeError):
            await run_beam_search_async(
                client, OnlineBeamSearchRequest(([1, 2],), "request-1", object())
            )
        del client
        caplog.clear()
        gc.collect()
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        caplog.clear()
        gc.collect()
        waiter = backend.cleanup_waiter()
        assert waiter is not None and not waiter.done()
        assert backend.active == {"session-1"}
        assert backend.cleanup_calls == [("abort", "session-1")] * 2
        waiter.set_result(None)
        await asyncio.wait_for(backend.cleanup_finished.wait(), timeout=2)
        assert not backend.active

    asyncio.run(run())


def _request() -> BeamBatchRequest:
    return cast(
        BeamBatchRequest,
        SimpleNamespace(
            batch_id="session-1",
            items=[SimpleNamespace(request=SimpleNamespace(data_parallel_rank=None))],
        ),
    )


@pytest.mark.parametrize("operation", ["rollback", "abort"])  # type: ignore[misc]
def test_sync_entrypoint_retries_cleanup_before_exiting(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    active: set[str] = set()
    cleanup_calls = []
    thread_id = threading.get_ident()

    def submit(engine: Any, request: BeamBatchRequest) -> object:
        active.add(request.batch_id)
        if operation == "rollback":
            raise RuntimeError("submission failed after acceptance")
        return object()

    def wait(engine: Any, session_id: str, handle: object) -> BeamBatchResult:
        raise RuntimeError("execution failed")

    def cleanup(method: str, session_id: str) -> None:
        assert threading.get_ident() == thread_id
        cleanup_calls.append((method, session_id))
        if len(cleanup_calls) == 1:
            raise RuntimeError("transient cleanup failure")
        active.remove(session_id)

    class Client(BeamSearchClient):  # type: ignore[misc]
        def prepare_request(self, call: OfflineBeamSearchRequest) -> BeamBatchRequest:
            return _request()

        def close(self, session: BeamSearchSession) -> None:
            super().close(session)
            assert session.closed
            super().close(session)

    engine = SimpleNamespace(engine_core=object(), output_processor=object())
    monkeypatch.setattr(sessions, "submit_gr_session_sync", submit)
    monkeypatch.setattr(sessions, "wait_gr_session_sync", wait)
    monkeypatch.setattr(
        sessions, "abort_gr_session_sync", lambda engine, sid: cleanup("abort", sid)
    )
    with pytest.raises(RuntimeError):
        run_beam_search(
            Client(SimpleNamespace(llm_engine=engine)), OfflineBeamSearchRequest([[1, 2]], object())
        )
    assert not active
    assert cleanup_calls == [("abort", "session-1")] * 2


@pytest.mark.parametrize("operation", ["abort", "rollback"])  # type: ignore[misc]
def test_cleanup_outlives_request_and_client(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Backend(_Backend):
        cleanup_waiter: weakref.ReferenceType[asyncio.Future[None]]

        async def _cleanup(self, method: str, session_id: str) -> None:
            # No event or transport object roots this future/task. The client
            # must retain its own cleanup owner after the request disappears.
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self.cleanup_waiter = weakref.ref(waiter)
            self.cleanup_started.set()
            await waiter
            self.active.remove(session_id)
            self.cleanup_finished.set()

    async def run() -> None:
        backend = Backend(monkeypatch)
        backend.submit_error = True
        backend.allow_submit.set()

        async def request_lifetime() -> None:
            client = AsyncBeamSearchClient(SimpleNamespace(engine_client=backend))
            if operation == "rollback":
                request = cast(BeamBatchRequest, SimpleNamespace(batch_id="session-1"))
                await client.submit_once(request)
            else:
                backend.active.add("session-1")
                session = BeamSearchSession(
                    batch_id="session-1",
                    session_id="session-1",
                    handle=object(),
                    terminal=False,
                )
                await client.close(session)

        request_task = asyncio.create_task(request_lifetime())
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        await _cancel(request_task)
        del request_task
        gc.collect()

        waiter = backend.cleanup_waiter()
        assert waiter is not None and not waiter.done()
        waiter.set_result(None)
        await asyncio.wait_for(backend.cleanup_finished.wait(), timeout=2)
        assert not backend.active

    asyncio.run(run())


def test_submission_rollback_fences_delayed_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    class Backend(_Backend):
        acceptance: asyncio.Task[object]

        async def submit_gr_session(self, request: BeamBatchRequest) -> object:
            async def accept() -> object:
                await self.allow_submit.wait()
                self.active.add(request.batch_id)
                return object()

            # Model a transport where local cancellation cannot retract a send.
            self.acceptance = asyncio.create_task(accept())
            self.submit_started.set()
            return await asyncio.shield(self.acceptance)

    async def run() -> None:
        backend = Backend(monkeypatch)
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=backend))
        request = cast(BeamBatchRequest, SimpleNamespace(batch_id="session-1"))
        submitting = asyncio.create_task(client.submit_once(request))
        await asyncio.wait_for(backend.submit_started.wait(), timeout=2)
        submitting.cancel()
        # Let submit_once enter rollback before cancelling it a second time.
        await asyncio.sleep(0)
        await _cancel(submitting)
        assert not backend.cleanup_started.is_set()

        backend.allow_submit.set()
        await asyncio.wait_for(backend.cleanup_started.wait(), timeout=2)
        assert backend.active == {"session-1"}
        backend.allow_cleanup.set()
        await asyncio.wait_for(backend.cleanup_finished.wait(), timeout=2)
        assert not backend.active
        assert backend.cleanup_calls == [("abort", "session-1")]

    asyncio.run(run())


@pytest.mark.parametrize("online", [False, True])  # type: ignore[misc]
def test_terminal_failure_precedes_tokenizer_access(online: bool) -> None:
    failure = BeamBatchFailure("beam_device_error", "original device failure", 0)
    result = BeamBatchResult(BEAM_BATCH_PROTOCOL_VERSION, "session-1", None, failure)
    with pytest.raises(BeamSearchEngineError) as caught:
        if online:
            client = AsyncBeamSearchClient(SimpleNamespace(engine_client=object()))
            call = OnlineBeamSearchRequest(([1, 2],), "external", object())
        else:
            client = BeamSearchClient(SimpleNamespace(llm_engine=object()))
            call = OfflineBeamSearchRequest([[1, 2]], object())
        client.build_output(call, _request(), result)
    assert caught.value.failure is failure


@pytest.mark.parametrize("online", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("admission", [False, True])  # type: ignore[misc]
def test_submission_failure_classification(
    online: bool, admission: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.beam_requests import make_batch_request

    error = GRAdmissionError("capacity exceeded") if admission else RuntimeError("transport failed")
    engine = SimpleNamespace(engine_core=object(), output_processor=object())
    suffix = "async" if online else "sync"
    mock = AsyncMock if online else Mock
    abort = mock()
    monkeypatch.setattr(sessions, f"submit_gr_session_{suffix}", mock(side_effect=error))
    monkeypatch.setattr(sessions, f"abort_gr_session_{suffix}", abort)
    request = make_batch_request()
    with pytest.raises(VLLMValidationError if admission else BeamSearchEngineError) as caught:
        if online:
            asyncio.run(
                AsyncBeamSearchClient(SimpleNamespace(engine_client=engine)).submit_once(request)
            )
        else:
            BeamSearchClient(SimpleNamespace(llm_engine=engine)).submit_once(request)

    assert caught.value.__cause__ is error
    assert str(caught.value) == str(error)
    if isinstance(caught.value, BeamSearchEngineError):
        assert caught.value.failure.code == "submit_failed"
    abort.assert_called_once_with(engine, request.batch_id)


@pytest.mark.parametrize("online", [False, True])  # type: ignore[misc]
def test_admission_rejection_is_a_client_error_after_a_terminal_result(online: bool) -> None:
    """A rejection the engine sends back is the request being answered.

    The terminal payload has one shape, so the code is the whole difference
    between telling the caller what to change and reporting a server fault for
    a session that never ran.
    """
    failure = BeamBatchFailure(ADMISSION_REJECTED_CODE, "beam_width must equal 128", None)
    result = BeamBatchResult(BEAM_BATCH_PROTOCOL_VERSION, "session-1", None, failure)
    if online:
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=object()))
        call = OnlineBeamSearchRequest(([1, 2],), "external", object())
    else:
        client = BeamSearchClient(SimpleNamespace(llm_engine=object()))
        call = OfflineBeamSearchRequest([[1, 2]], object())

    with pytest.raises(VLLMValidationError) as caught:
        client.build_output(call, _request(), result)

    assert str(caught.value) == "beam_width must equal 128"


@pytest.mark.parametrize("operation", ["submit", "wait", "close"])  # type: ignore[misc]
def test_engine_dead_propagates_without_sync_cleanup_retries(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.helpers.beam_requests import make_batch_request

    calls = []

    def dead(*args: Any) -> NoReturn:
        calls.append(args)
        raise EngineDeadError()

    engine = SimpleNamespace(engine_core=object(), output_processor=object())
    for method in ("submit", "wait", "abort"):
        monkeypatch.setattr(sessions, f"{method}_gr_session_sync", dead)
    client = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    session = BeamSearchSession(batch_id="A", session_id="A", handle=object())
    with pytest.raises(EngineDeadError):
        if operation == "submit":
            client.submit_once(make_batch_request())
        elif operation == "wait":
            client.wait_final(session)
        else:
            client.close(session)
    assert len(calls) == 1


def test_inproc_step_failure_reaches_the_caller_with_its_cause() -> None:
    """A failed in-process step ends the call; cleanup must neither hang nor mask it.

    This is the path that hung: cleanup aborted the session and stepped the
    engine until it retired, which never happens after a failed dispatch. It
    also checks that the ``finally`` cleanup does not replace the
    EngineDeadError carrying the step failure with a new one.
    """
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.engine.core_client import GRInprocClient

    oom = RuntimeError("CUDA out of memory (test)")
    calls = {"steps": 0, "retired_checks": 0}

    def step_fn() -> NoReturn:
        calls["steps"] += 1
        raise oom

    def is_gr_session_retired(session_id: str) -> bool:
        del session_id
        calls["retired_checks"] += 1
        if calls["retired_checks"] > 10:
            raise AssertionError("cleanup is waiting for a session that cannot retire")
        return False

    from tests.helpers.gr_config import worker_config
    from vllm_gr.config import GRConfig

    core_client = object.__new__(GRInprocClient)
    core_client.engine_core = SimpleNamespace(
        submit_gr_session=lambda batch: None,
        step_fn=step_fn,
        post_step=lambda model_executed: None,
        abort_requests=lambda ids: None,
        is_gr_session_retired=is_gr_session_retired,
    )
    engine = SimpleNamespace(
        engine_core=core_client,
        vllm_config=worker_config(GRConfig(beam_max_width=4)),
        output_processor=SimpleNamespace(
            add_request=lambda request, prompt: None,
            abort_requests=lambda ids, internal: [],
        ),
    )
    engine.step = lambda: core_client.get_output().outputs
    frontend = BeamSearchClient(SimpleNamespace(llm_engine=engine))
    frontend.prepare_request = lambda call: make_batch_request()
    with pytest.raises(EngineDeadError) as raised:
        run_beam_search(frontend, OfflineBeamSearchRequest([[1, 2]], object()))

    assert raised.value.__cause__ is oom
    assert calls == {"steps": 1, "retired_checks": 0}


@pytest.mark.parametrize("operation", ["submit", "wait", "close"])  # type: ignore[misc]
def test_engine_dead_propagates_and_ends_async_cleanup(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.entrypoints.beam_search.client import _ASYNC_CLEANUP_TASKS

    async def run() -> None:
        calls = []

        async def dead(*args: Any) -> NoReturn:
            calls.append(args)
            raise EngineDeadError()

        engine = SimpleNamespace(engine_core=object(), output_processor=object())
        for method in ("submit", "wait", "abort"):
            monkeypatch.setattr(sessions, f"{method}_gr_session_async", dead)
        client = AsyncBeamSearchClient(SimpleNamespace(engine_client=engine))
        session = BeamSearchSession(batch_id="A", session_id="A", handle=object())
        before = set(_ASYNC_CLEANUP_TASKS)
        with pytest.raises(EngineDeadError):
            if operation == "submit":
                await client.submit_once(make_batch_request())
            elif operation == "wait":
                await client.wait_final(session)
            else:
                await client.close(session)
        await asyncio.sleep(0)
        assert len(calls) == 1
        assert _ASYNC_CLEANUP_TASKS == before

    asyncio.run(run())


def test_engine_only_client_ignores_legacy_session_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
    from vllm_gr.v1.beam.batch_contracts import BeamBatchResult

    async def run() -> None:
        result = BeamBatchResult(
            protocol_version=BEAM_BATCH_PROTOCOL_VERSION, batch_id="id", output=None, failure=None
        )
        engine = Mock()
        submit = AsyncMock(return_value="handle")
        wait = AsyncMock(return_value=result)
        abort = AsyncMock()
        monkeypatch.setattr(sessions, "submit_gr_session_async", submit)
        monkeypatch.setattr(sessions, "wait_gr_session_async", wait)
        monkeypatch.setattr(sessions, "abort_gr_session_async", abort)
        client = AsyncBeamSearchClient(engine_client=engine)
        request = SimpleNamespace(
            batch_id="id",
            items=[
                SimpleNamespace(
                    request=SimpleNamespace(data_parallel_rank=None),
                )
            ],
        )
        session = await client.submit_once(request)
        assert await client.wait_final(session) is result
        await client.close(session)
        assert session.closed
        submit.assert_awaited_once_with(engine, request)
        wait.assert_awaited_once_with(engine, "id", "handle")
        abort.assert_not_called()
        assert not engine.method_calls
        with pytest.raises(ValueError, match="prepared"):
            await client.prepare_request(None)

    asyncio.run(run())


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
