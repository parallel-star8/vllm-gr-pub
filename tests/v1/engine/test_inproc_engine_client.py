# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""In-process EngineCore failures must end the engine, as they do across processes."""

from __future__ import annotations

import asyncio
import gc
import weakref
from types import SimpleNamespace
from typing import Any, NoReturn
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytest.importorskip("vllm")

from vllm.v1.engine.core_client import EngineCoreClient, InprocClient  # noqa: E402
from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

from tests.helpers.gr_config import worker_config
from vllm_gr.config import GRConfig
from vllm_gr.v1.engine.compat.creation import apply_engine_client_patches
from vllm_gr.v1.engine.core_client import GRInprocClient, inproc_engine_failure


class _FakeCore:
    """EngineCore stand-in whose every step raises ``error`` when one is given."""

    def __init__(self, error: BaseException | None) -> None:
        self.error = error
        self.steps = 0
        self.added: list[Any] = []
        self.aborted: list[Any] = []
        self.submitted: list[Any] = []

    def step_fn(self) -> tuple[Any, bool]:
        self.steps += 1
        if self.error is not None:
            raise self.error
        return {}, True

    def post_step(self, model_executed: bool) -> None:
        del model_executed

    def preprocess_add_request(self, request: Any) -> tuple[Any, int]:
        return request, 0

    def add_request(self, request: Any, request_wave: int = 0) -> None:
        del request_wave
        self.added.append(request)

    def abort_requests(self, request_ids: Any) -> None:
        self.aborted.append(request_ids)

    def submit_gr_session(self, batch_request: Any) -> None:
        self.submitted.append(batch_request)

    def is_gr_session_retired(self, session_id: str) -> bool:
        return True

    def shutdown(self) -> None:
        self.shut_down = True


def _client(
    error: BaseException | None, core_type: type[_FakeCore] = _FakeCore
) -> tuple[Any, _FakeCore]:
    core = core_type(error)
    with patch("vllm_gr.v1.engine.core_client.GREngineCore", return_value=core):
        client = GRInprocClient(Mock(), Mock(), False)
    return client, core


def test_a_failed_step_marks_the_inproc_engine_dead() -> None:
    oom = RuntimeError("CUDA out of memory (test)")
    client, core = _client(oom)

    with pytest.raises(EngineDeadError) as raised:
        client.get_output()
    assert raised.value.__cause__ is oom
    assert inproc_engine_failure(client) is oom
    assert core.steps == 1

    # Every later entry point fails fast, keeps the root cause, and never
    # reaches EngineCore again.
    for call in (
        client.get_output,
        lambda: client.add_request(SimpleNamespace(request_id="next")),
        lambda: client.submit_gr_session(object()),
    ):
        with pytest.raises(EngineDeadError) as raised:
            call()
        assert raised.value.__cause__ is oom
    # Like SyncMPClient, abort on a dead engine sends nothing and does not raise.
    assert client.abort_requests(["session-0"]) is None
    assert core.steps == 1
    assert core.added == core.aborted == core.submitted == []


def test_a_healthy_inproc_engine_is_unchanged() -> None:
    client, core = _client(None)

    client.get_output()
    client.get_output()
    client.add_request(SimpleNamespace(request_id="next"))
    client.abort_requests(["session-0"])
    client.abort_requests([])
    batch = object()
    client.submit_gr_session(batch)

    assert core.steps == 2
    assert [request.request_id for request in core.added] == ["next"]
    # An empty abort stays a no-op, as in the native clients.
    assert core.aborted == [["session-0"]]
    assert core.submitted == [batch]
    assert inproc_engine_failure(client) is None


def test_a_dead_engine_does_not_affect_another_client() -> None:
    dead, _ = _client(RuntimeError("boom"))
    healthy, healthy_core = _client(None)

    with pytest.raises(EngineDeadError):
        dead.get_output()
    healthy.get_output()

    assert inproc_engine_failure(dead) is not None
    assert inproc_engine_failure(healthy) is None
    assert healthy_core.steps == 1


def test_installing_the_patches_twice_wraps_each_method_once() -> None:
    native = dict(vars(InprocClient))
    apply_engine_client_patches()
    factory = vars(EngineCoreClient)["make_client"]
    apply_engine_client_patches()
    assert vars(EngineCoreClient)["make_client"] is factory
    assert vars(InprocClient) == native
    assert not hasattr(InprocClient, "submit_gr_session")

    client, core = _client(RuntimeError("boom"))
    with pytest.raises(EngineDeadError):
        client.get_output()
    assert core.steps == 1


class _Probe:
    """Stands in for a tensor that a failing step holds as a local variable."""


def test_shutdown_releases_the_failure_frames_but_keeps_the_cause() -> None:
    probe_ref: list[weakref.ref[_Probe]] = []

    class _LeakyCore(_FakeCore):
        def step_fn(self) -> tuple[Any, bool]:
            logits = _Probe()  # noqa: F841 - kept alive only by this frame
            probe_ref.append(weakref.ref(logits))
            raise RuntimeError("CUDA out of memory (test)")

    client, _ = _client(None, _LeakyCore)
    try:
        client.get_output()
    except EngineDeadError:
        pass
    gc.collect()
    # The recorded failure keeps the failing frame, and its locals, alive.
    assert probe_ref[0]() is not None

    client.shutdown()
    gc.collect()
    assert probe_ref[0]() is None
    assert client.engine_core.shut_down
    # The cause survives with its message; only the frame locals are gone.
    with pytest.raises(EngineDeadError) as raised:
        client.get_output()
    assert str(raised.value.__cause__) == "CUDA out of memory (test)"


def _install_beam_queue_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.engine.output_processor import OutputProcessor

    from vllm_gr.v1.engine.compat.frontend import install_beam_queue_accounting

    for method in (
        "get_num_unfinished_requests",
        "get_num_queued_tokens",
        "_finish_request",
        "abort_requests",
    ):
        monkeypatch.setattr(OutputProcessor, method, getattr(OutputProcessor, method))
    install_beam_queue_accounting()


def _frontend_engine(core: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    from vllm.v1.engine.output_processor import OutputProcessor

    _install_beam_queue_hooks(monkeypatch)
    processor = OutputProcessor(None, collect_stats=False)
    register = processor.add_request

    def add_request(request: Any, prompt: Any, queue: Any = None) -> None:
        request.external_req_id = request.request_id
        register(request, prompt, queue=queue)

    processor.add_request = add_request
    engine = SimpleNamespace(
        engine_core=core,
        vllm_config=worker_config(GRConfig(beam_max_width=4)),
        output_processor=processor,
        step=lambda: [],
        _run_output_handler=lambda: None,
        scheduler_config=SimpleNamespace(max_num_queued_reqs=None, max_num_queued_tokens=None),
        check_admission=lambda *_: None,
    )
    return engine, processor.request_states


def _dead_inproc_client() -> Any:
    client, _ = _client(RuntimeError("boom"))
    with pytest.raises(EngineDeadError):
        client.get_output()
    return client


def _dead_mp_client() -> Any:
    def send(batch_request: Any) -> None:
        raise EngineDeadError()

    return SimpleNamespace(submit_gr_session=send, abort_requests=Mock(), call_utility=Mock())


@pytest.mark.parametrize("make_core", [_dead_inproc_client, _dead_mp_client])  # type: ignore[misc]
def test_a_rejected_submission_leaves_no_frontend_state(
    make_core: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.entrypoints.beam_search.client import submit_gr_session_sync

    engine, states = _frontend_engine(make_core(), monkeypatch)
    for _ in range(3):
        with pytest.raises(EngineDeadError):
            submit_gr_session_sync(engine, make_batch_request())
    assert states == {}


def test_a_rejected_async_submission_leaves_no_frontend_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.entrypoints.beam_search.client import submit_gr_session_async

    async def dead(batch_request: Any) -> None:
        raise EngineDeadError()

    engine, states = _frontend_engine(
        SimpleNamespace(
            submit_gr_session_async=dead,
            abort_requests_async=AsyncMock(),
            call_utility_async=AsyncMock(),
        ),
        monkeypatch,
    )

    async def run() -> None:
        for _ in range(3):
            with pytest.raises(EngineDeadError):
                await submit_gr_session_async(engine, make_batch_request())

    asyncio.run(run())
    assert states == {}


def _beam_queue_engine(monkeypatch: pytest.MonkeyPatch) -> Any:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import OutputProcessor

    _install_beam_queue_hooks(monkeypatch)
    stats = Mock()
    processor = OutputProcessor(None, collect_stats=False, admission_stats=stats)
    scheduler = SimpleNamespace(max_num_queued_reqs=3, max_num_queued_tokens=4)
    send = AsyncMock()
    engine = SimpleNamespace(
        output_processor=processor,
        scheduler_config=scheduler,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False)),
        admission_stats=None,
        get_num_unfinished_requests=processor.get_num_unfinished_requests,
        get_num_queued_tokens=processor.get_num_queued_tokens,
        _record_admission_rejection=lambda _: None,
        _run_output_handler=lambda: None,
        engine_core=SimpleNamespace(
            submit_gr_session_async=send,
            abort_requests_async=AsyncMock(),
            call_utility_async=AsyncMock(),
        ),
    )
    engine.check_admission = lambda count, request_id: AsyncLLM.check_admission(
        engine, count, request_id
    )
    worker_config(GRConfig(beam_max_width=4), engine.vllm_config)
    return engine


class TestBeamFallback:
    pytestmark = pytest.mark.l2

    @pytest.mark.parametrize(  # type: ignore[misc]
        "method",
        [
            "_finish_request",
            "abort_requests",
            "get_num_unfinished_requests",
            "get_num_queued_tokens",
        ],
    )
    def test_unwrapped_processor_method(self, monkeypatch: pytest.MonkeyPatch, method: str) -> None:
        import inspect

        from vllm.exceptions import VLLMValidationError
        from vllm.v1.engine.output_processor import OutputProcessor

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
        from vllm_gr.v1.beam.batch_contracts import GRLocalAdmissionError

        engine = _beam_queue_engine(monkeypatch)

        native = inspect.unwrap(getattr(OutputProcessor, method))
        CustomProcessor = type("CustomProcessor", (OutputProcessor,), {method: native})
        processor = engine.output_processor = CustomProcessor(None, collect_stats=False)
        client = AsyncBeamSearchClient(engine_client=engine)
        batch = make_multi_batch_request()
        batch.items[0].request.external_req_id = batch.batch_id
        with pytest.raises(VLLMValidationError, match="output_processor") as error:
            asyncio.run(client.submit_once(batch))
        assert isinstance(error.value.__cause__, GRLocalAdmissionError)
        assert not processor.request_states
        assert not getattr(processor, "_gr_beam_members", None)
        assert not getattr(processor, "_gr_beam_queue_usage", None)
        engine.engine_core.submit_gr_session_async.assert_not_called()
        engine.engine_core.abort_requests_async.assert_not_called()

    def test_copied_hook_marker_does_not_hide_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from functools import wraps

        from vllm.v1.engine.output_processor import OutputProcessor

        from vllm_gr.v1.engine.compat.frontend import has_beam_queue_accounting

        processor = _beam_queue_engine(monkeypatch).output_processor

        @wraps(OutputProcessor.get_num_queued_tokens)
        def count_tokens() -> int:
            return 0

        processor.get_num_queued_tokens = count_tokens
        assert has_beam_queue_accounting(processor, count=False)
        assert not has_beam_queue_accounting(processor, count=True)

    def test_reinstall_preserves_unmarked_token_wrapper(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm.exceptions import VLLMValidationError
        from vllm.v1.engine.output_processor import OutputProcessor

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
        from vllm_gr.v1.engine.compat.frontend import install_beam_queue_accounting

        async def run() -> None:
            engine = _beam_queue_engine(monkeypatch)
            engine.engine_core.call_utility_async.return_value = True
            client = AsyncBeamSearchClient(engine_client=engine)
            batch = make_multi_batch_request()
            batch.items[0].request.external_req_id = batch.batch_id
            session = await client.submit_once(batch)
            previous = OutputProcessor.get_num_queued_tokens

            def instrumented(self: Any) -> int:
                tokens: int = previous(self)
                return tokens

            try:
                assert engine.output_processor.get_num_queued_tokens() == 5
                monkeypatch.setattr(OutputProcessor, "get_num_queued_tokens", instrumented)
                install_beam_queue_accounting()
                assert engine.output_processor.get_num_queued_tokens() == 5
                assert OutputProcessor.get_num_queued_tokens is instrumented
            finally:
                await client.close(session)
            with pytest.raises(VLLMValidationError, match="accounting hooks"):
                await client.submit_once(batch)
            engine.engine_core.submit_gr_session_async.assert_awaited_once()

        asyncio.run(run())

    def test_class_replacement_cannot_copy_hook_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from functools import wraps
        from inspect import unwrap

        from vllm.exceptions import VLLMValidationError
        from vllm.v1.engine.output_processor import OutputProcessor

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import AsyncBeamSearchClient
        from vllm_gr.v1.engine.compat.frontend import install_beam_queue_accounting

        engine = _beam_queue_engine(monkeypatch)
        native = unwrap(OutputProcessor.abort_requests)

        @wraps(OutputProcessor.abort_requests)
        def replacement(self: Any, request_ids: Any, internal: bool) -> Any:
            return native(self, request_ids, internal)

        monkeypatch.setattr(OutputProcessor, "abort_requests", replacement)
        install_beam_queue_accounting()
        client = AsyncBeamSearchClient(engine_client=engine)
        batch = make_multi_batch_request()
        batch.items[0].request.external_req_id = batch.batch_id
        with pytest.raises(VLLMValidationError, match="accounting hooks"):
            asyncio.run(client.submit_once(batch))
        assert not engine.output_processor.request_states
        engine.engine_core.submit_gr_session_async.assert_not_called()
        engine.engine_core.abort_requests_async.assert_not_called()

    def test_http_error_before_and_after_registration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from http import HTTPStatus

        from vllm.exceptions import GracefulHTTPError

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import (
            AsyncBeamSearchClient,
            drain_async_cleanup,
        )

        async def run() -> None:
            engine = _beam_queue_engine(monkeypatch)
            processor = engine.output_processor
            core = engine.engine_core
            core.call_utility_async.return_value = True
            client = AsyncBeamSearchClient(engine_client=engine)
            batch = make_multi_batch_request()
            batch.items[0].request.external_req_id = batch.batch_id
            error = GracefulHTTPError("custom refusal", HTTPStatus.SERVICE_UNAVAILABLE)
            with patch.object(engine, "check_admission", side_effect=error):
                with pytest.raises(GracefulHTTPError) as caught:
                    await client.submit_once(batch)
                assert caught.value is error
                core.submit_gr_session_async.assert_not_called()
                core.abort_requests_async.assert_not_called()

            core.submit_gr_session_async.side_effect = [error, None]
            with pytest.raises(GracefulHTTPError) as caught:
                await client.submit_once(batch)
            assert caught.value is error and caught.value.http_status == 503
            await drain_async_cleanup()
            core.abort_requests_async.assert_awaited_once_with([batch.batch_id])
            assert not processor.request_states and not processor._gr_beam_members
            assert not processor._gr_beam_queue_usage
            assert processor.get_num_unfinished_requests() == processor.get_num_queued_tokens() == 0
            retry = await client.submit_once(batch)
            await client.close(retry)
            await drain_async_cleanup()

        asyncio.run(run())

    def test_sync_requires_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vllm.exceptions import VLLMValidationError

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
        from vllm_gr.v1.beam.batch_contracts import GRLocalAdmissionError

        engine = _beam_queue_engine(monkeypatch)
        core = engine.engine_core = Mock()
        engine.output_processor.add_request = Mock()
        client = BeamSearchClient(SimpleNamespace(llm_engine=engine))
        with pytest.raises(VLLMValidationError, match="step") as error:
            client.submit_once(make_multi_batch_request())
        assert isinstance(error.value.__cause__, GRLocalAdmissionError)
        engine.output_processor.add_request.assert_not_called()
        core.submit_gr_session.assert_not_called()
        core.abort_requests.assert_not_called()

    def test_sync_refusal_preserves_shared_owner(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vllm.exceptions import (
            EngineFaultedError,
            MaxQueuedTokensError,
            QueueOverflowError,
            VLLMValidationError,
        )

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import BeamSearchClient
        from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
        from vllm_gr.v1.beam.batch_contracts import GRAdmissionError

        core = SimpleNamespace(submit_gr_session=Mock(), abort_requests=Mock(), call_utility=Mock())

        def frontend() -> BeamSearchClient:
            engine = _beam_queue_engine(monkeypatch)
            engine.engine_core = core
            engine.step = lambda: []
            return BeamSearchClient(SimpleNamespace(llm_engine=engine))

        first, second = frontend(), frontend()
        batch = make_multi_batch_request()
        batch.items[0].request.external_req_id = batch.batch_id
        owner = first.submit_once(batch)
        for error in (QueueOverflowError(), MaxQueuedTokensError(), EngineFaultedError()):
            core.submit_gr_session.side_effect = error
            with pytest.raises(BeamSearchEngineError) as caught:
                second.submit_once(batch)
            assert caught.value.__cause__ is error
            assert not second.engine.output_processor.request_states
            assert owner.batch_id in first.engine.output_processor.request_states
            core.abort_requests.assert_not_called()
        core.submit_gr_session.side_effect = GRAdmissionError("GR request already exists")
        with pytest.raises(VLLMValidationError, match="already exists"):
            second.submit_once(batch)
        assert not second.engine.output_processor.request_states
        assert owner.batch_id in first.engine.output_processor.request_states
        core.abort_requests.assert_not_called()
        first.close(owner)
        core.abort_requests.assert_called_once_with([batch.batch_id])

        core.abort_requests.reset_mock()
        core.submit_gr_session.side_effect = RuntimeError("uncertain send")
        with pytest.raises(BeamSearchEngineError, match="uncertain send"):
            second.submit_once(batch)
        core.abort_requests.assert_called_once_with([batch.batch_id])


class TestCustomCoreRefusal:
    pytestmark = pytest.mark.l2

    def test_rejection_releases_beam_route(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vllm.exceptions import (
            EngineFaultedError,
            MaxQueuedTokensError,
            QueueOverflowError,
        )

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import (
            AsyncBeamSearchClient,
            drain_async_cleanup,
        )

        engine = _beam_queue_engine(monkeypatch)
        engine.scheduler_config.max_num_queued_reqs = 4
        processor = engine.output_processor
        core = engine.engine_core
        client = AsyncBeamSearchClient(engine_client=engine)
        batch = make_multi_batch_request()
        batch.items[0].request.external_req_id = batch.batch_id

        async def run() -> None:
            refusals = (QueueOverflowError(), MaxQueuedTokensError(), EngineFaultedError())
            for error in refusals:
                core.submit_gr_session_async.side_effect = error
                with pytest.raises(type(error)) as caught:
                    await client.submit_once(batch)
                assert caught.value is error and error.http_status == 503
                assert not processor.request_states and not processor._gr_beam_members
                assert not processor._gr_beam_queue_usage
                assert (
                    processor.get_num_unfinished_requests()
                    == processor.get_num_queued_tokens()
                    == 0
                )
                engine.check_admission(4, "other")

            core.abort_requests_async.assert_not_called()
            core.submit_gr_session_async.side_effect = None
            session = await client.submit_once(batch)
            assert core.submit_gr_session_async.await_count == len(refusals) + 1
            await client.close(session)
            await drain_async_cleanup()
            core.abort_requests_async.assert_awaited_once_with([batch.batch_id])

        asyncio.run(run())

    def test_cancelled_fault_refusal_preserves_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vllm.v1.engine.core_client import AsyncMPClient

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import (
            AsyncBeamSearchClient,
            drain_async_cleanup,
        )

        async def run() -> None:
            engine = _beam_queue_engine(monkeypatch)
            core = engine.engine_core = Mock(spec=AsyncMPClient, client_index=0)
            core.vllm_config = engine.vllm_config
            core._send_input = AsyncMock()
            core.call_utility_async = AsyncMock(return_value=True)
            core.engine_status = {"status": "faulted"}
            engine.vllm_config.parallel_config.enable_fault_tolerance = True
            checked = asyncio.Event()
            check = engine.check_admission

            def check_and_signal(count: int, request_id: str) -> None:
                checked.set()
                check(count, request_id)

            engine.check_admission = check_and_signal
            client = AsyncBeamSearchClient(engine_client=engine)
            batch = make_multi_batch_request()
            batch.items[0].request.external_req_id = batch.batch_id
            first = asyncio.create_task(client.submit_once(batch))
            # Resume before the shield forwards the refusal to the caller.
            async with asyncio.timeout(2):
                await checked.wait()
            core._send_input.assert_not_called()
            assert first.cancel()
            core.engine_status = {"status": "healthy"}
            retry = await client.submit_once(batch)
            with pytest.raises(asyncio.CancelledError):
                await first
            await asyncio.wait_for(drain_async_cleanup(), timeout=2)
            core._send_input.assert_awaited_once()
            core.abort_requests_async.assert_not_called()
            assert batch.batch_id in engine.output_processor.request_states
            await client.close(retry)

        asyncio.run(run())

    def test_cancel_during_refusal_does_not_abort_by_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vllm.exceptions import QueueOverflowError

        from tests.helpers.beam_requests import make_multi_batch_request
        from vllm_gr.entrypoints.beam_search.client import (
            AsyncBeamSearchClient,
            drain_async_cleanup,
        )

        async def run() -> None:
            started, release = asyncio.Event(), asyncio.Event()

            async def reject(request: Any) -> None:
                started.set()
                await release.wait()
                raise QueueOverflowError()

            engine = _beam_queue_engine(monkeypatch)
            engine.engine_core.submit_gr_session_async.side_effect = reject
            client = AsyncBeamSearchClient(engine_client=engine)
            batch = make_multi_batch_request()
            batch.items[0].request.external_req_id = batch.batch_id
            task = asyncio.create_task(client.submit_once(batch))
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(drain_async_cleanup(), timeout=2)
            engine.engine_core.abort_requests_async.assert_not_called()
            assert not engine.output_processor.request_states
            assert not engine.output_processor._gr_beam_members
            assert not engine.output_processor._gr_beam_queue_usage

        asyncio.run(run())


def test_async_beam_queue_admission_counts_all_members(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.exceptions import MaxQueuedTokensError, QueueOverflowError

    from tests.helpers.beam_requests import make_multi_batch_request
    from vllm_gr.entrypoints.beam_search.client import submit_gr_session_async

    engine = _beam_queue_engine(monkeypatch)
    processor = engine.output_processor
    stats = processor.admission_stats
    scheduler = engine.scheduler_config
    send = engine.engine_core.submit_gr_session_async
    batch = make_multi_batch_request()
    leader = batch.items[0].request
    leader.external_req_id = batch.batch_id

    async def run() -> None:
        from vllm_gr.v1.beam.admission import validate_gr_request

        parallel = engine.vllm_config.parallel_config
        parallel.data_parallel_size = 1
        parallel.data_parallel_size_local = 1
        for first, second in ((None, 0), (0, False), (0, 0.0), (-1, -1), (1, 1), (2, 2)):
            parallel.local_engines_only = first == 2
            parallel.data_parallel_size = 4 if parallel.local_engines_only else 1
            leader.data_parallel_rank = first
            batch.items[1].request.data_parallel_rank = second
            with pytest.raises(ValueError, match="data_parallel_rank"):
                await submit_gr_session_async(engine, batch)
            with pytest.raises(ValueError, match="data_parallel_rank"):
                validate_gr_request(batch, config=engine.vllm_config)
            send.assert_not_awaited()
            assert not processor.request_states
            assert processor.get_num_unfinished_requests() == processor.get_num_queued_tokens() == 0

        parallel.data_parallel_size = 1
        parallel.local_engines_only = False
        leader.data_parallel_rank = batch.items[1].request.data_parallel_rank = 0
        # Native admission permits a whole batch when the queue is empty.
        await submit_gr_session_async(engine, batch)
        assert processor.get_num_unfinished_requests() == 2
        assert processor.get_num_queued_tokens() == 5

        class NoScan(dict[str, object]):
            def values(self) -> NoReturn:
                raise AssertionError("unfinished request count scanned native states")

        with monkeypatch.context() as patch:
            patch.setattr(processor, "request_states", NoScan(processor.request_states))
            assert processor.get_num_unfinished_requests() == 2
        import msgspec

        from vllm_gr.v1.beam.batch_contracts import GRDuplicateRequestError

        owner = processor.request_states[batch.batch_id]
        with pytest.raises(GRDuplicateRequestError):
            await submit_gr_session_async(engine, batch)
        assert processor.request_states[batch.batch_id] is owner
        assert processor.get_num_unfinished_requests() == 2
        assert processor.get_num_queued_tokens() == 5

        other = msgspec.structs.replace(make_multi_batch_request(), batch_id="other")
        other.items[0].request.request_id = "other"
        with pytest.raises(GRDuplicateRequestError):
            await submit_gr_session_async(engine, other)
        other.items[1].request.request_id = "other:1"
        with pytest.raises(QueueOverflowError):
            await submit_gr_session_async(engine, other)
        scheduler.max_num_queued_reqs = 4
        with pytest.raises(MaxQueuedTokensError):
            await submit_gr_session_async(engine, other)
        send.assert_awaited_once_with(batch)
        stats.set_num_requests.reset_mock()
        processor.abort_requests([leader.external_req_id], internal=False)
        assert not processor._gr_beam_members
        stats.set_num_requests.assert_called_once_with(0)
        assert processor.get_num_unfinished_requests() == processor.get_num_queued_tokens() == 0
        with monkeypatch.context() as patch:
            patch.setattr(processor, "request_states", NoScan(ordinary=object()))
            assert processor.get_num_unfinished_requests() == 1
        await submit_gr_session_async(engine, batch)
        assert send.await_count == 2
        state = processor.request_states[leader.request_id]
        state.is_prefilling = False
        assert processor.get_num_queued_tokens() == 0
        assert processor.get_num_unfinished_requests() == 2
        processor._finish_request(state)
        assert processor.get_num_unfinished_requests() == 0
        assert processor._gr_beam_queue_usage == {}
        assert not processor._gr_beam_members

        send.side_effect = EngineDeadError()
        with pytest.raises(EngineDeadError):
            await submit_gr_session_async(engine, batch)
        assert processor.get_num_unfinished_requests() == 0
        assert processor.get_num_queued_tokens() == 0
        assert processor._gr_beam_queue_usage == {}
        assert not processor._gr_beam_members

    asyncio.run(run())


def _ordinary_request() -> Any:
    """A native request before vLLM assigns its external and internal IDs."""
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    return EngineCoreRequest(
        request_id="session-0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _input_processor() -> Any:
    from vllm.config import VllmConfig
    from vllm.v1.engine.input_processor import InputProcessor

    processor = object.__new__(InputProcessor)
    processor.vllm_config = object.__new__(VllmConfig)
    processor.vllm_config.watermark_config = None
    processor.vllm_config.lora_config = None
    return processor


def _output_processor() -> Any:
    from vllm.v1.engine.output_processor import OutputProcessor

    return OutputProcessor(None, collect_stats=False)


def _frontend_state(processor: Any) -> tuple[int, int, int]:
    return (
        len(processor.request_states),
        len(processor.external_req_ids),
        len(processor.parent_requests),
    )


def _dead_mp_core() -> Any:
    def add_request(request: Any) -> None:
        raise EngineDeadError()

    async def add_request_async(request: Any) -> None:
        raise EngineDeadError()

    return SimpleNamespace(
        add_request=add_request, add_request_async=add_request_async, shutdown=lambda **kwargs: None
    )


@pytest.mark.parametrize("n", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("make_core", [_dead_inproc_client, _dead_mp_core])  # type: ignore[misc]
def test_ordinary_requests_to_a_dead_engine_leave_no_frontend_state(make_core: Any, n: int) -> None:
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.compat.frontend import apply_frontend_patches

    apply_frontend_patches()
    engine = object.__new__(LLMEngine)
    engine.output_processor = _output_processor()
    engine.input_processor = _input_processor()
    engine.vllm_config = engine.input_processor.vllm_config
    engine.engine_core = make_core()

    for _ in range(3):
        request = _ordinary_request()
        request.sampling_params.n = n
        with pytest.raises(EngineDeadError):
            engine.add_request(request.request_id, request, request.sampling_params)
        assert _frontend_state(engine.output_processor) == (0, 0, 0)


def test_ordinary_async_requests_to_a_dead_engine_leave_no_frontend_state() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_gr.v1.engine.compat.frontend import apply_frontend_patches

    apply_frontend_patches()
    engine = object.__new__(AsyncLLM)
    engine.output_processor = _output_processor()
    engine.engine_core = _dead_mp_core()
    engine.scheduler_config = SimpleNamespace(max_num_queued_reqs=None, max_num_queued_tokens=None)
    engine.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_fault_tolerance=False)
    )
    engine.log_requests = False

    async def run() -> None:
        for _ in range(3):
            request = _ordinary_request()
            _input_processor().assign_request_id(request)
            with pytest.raises(EngineDeadError):
                await engine._add_request(request, None, None, 0, None)
            assert _frontend_state(engine.output_processor) == (0, 0, 0)

    asyncio.run(run())


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("admission", [True, False])  # type: ignore[misc]
def test_frontend_rollback_on_admission_error(admission: bool) -> None:
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.compat.frontend import apply_frontend_patches

    def reject(request: Any) -> None:
        if admission:
            raise GRAdmissionError("beam only")
        raise ValueError("other error")

    apply_frontend_patches()
    engine = object.__new__(LLMEngine)
    engine.output_processor = _output_processor()
    engine.input_processor = _input_processor()
    engine.vllm_config = engine.input_processor.vllm_config
    engine.engine_core = SimpleNamespace(add_request=reject)
    request = _ordinary_request()
    with pytest.raises(ValueError, match="beam only" if admission else "other error"):
        engine.add_request(request.request_id, request, request.sampling_params)
    assert _frontend_state(engine.output_processor) == ((0, 0, 0) if admission else (1, 1, 0))


pytestmark = pytest.mark.cpu_test
