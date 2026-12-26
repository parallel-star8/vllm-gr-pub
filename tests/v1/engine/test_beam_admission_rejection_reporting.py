# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Route ordinary ADD refusals through native collectors and preserve SyncMP results."""

import asyncio
from queue import Queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.v1.beam.batch_contracts import (
    BEAM_BATCH_PROTOCOL_VERSION,
    GR_BATCH_RESULT_PARAM,
    BeamBatchFailure,
    BeamBatchResult,
    GRAdmissionError,
    admission_rejected,
    admission_rejection,
)
from vllm_gr.v1.engine.core_proc import GREngineCoreProc

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
REASON = "gr.beam_only accepts only GR Beam requests"
ENGINE_FAULT = BeamBatchResult(
    BEAM_BATCH_PROTOCOL_VERSION,
    "cmpl-1",
    None,
    BeamBatchFailure("worker_protocol_error", "worker died", None),
)


def error_output(request_id: str, params: dict[str, Any] | None = None) -> EngineCoreOutput:
    """The terminal output a refused request ends on."""
    output = EngineCoreOutput(request_id, [], finish_reason=FinishReason.ERROR)
    output.kv_transfer_params = params
    return output


def carrying(payload: Any, request_id: str = "cmpl-1") -> EngineCoreOutput:
    return error_output(request_id, {GR_BATCH_RESULT_PARAM: payload})


def refusal(request_id: str = "cmpl-1") -> EngineCoreOutput:
    return carrying(admission_rejected(request_id, REASON), request_id)


@pytest.mark.parametrize(  # type: ignore[misc]
    "output",
    [
        pytest.param(error_output("cmpl-1"), id="no-kv-transfer-params"),
        pytest.param(error_output("cmpl-1", {}), id="no-terminal-result"),
        pytest.param(carrying(None), id="null-terminal-result"),
        pytest.param(carrying(ENGINE_FAULT), id="another-failure-code"),
        pytest.param(
            carrying(msgspec.structs.astuple(ENGINE_FAULT)), id="another-code-on-the-wire"
        ),
        pytest.param(carrying("not-a-result"), id="not-a-terminal-result"),
        pytest.param(carrying([1, 2, 3]), id="unparsable-wire-shape"),
    ],
)
def test_only_a_refusal_carries_a_reason(output: EngineCoreOutput) -> None:
    assert admission_rejection(output) is None


def test_a_refusal_carries_its_reason_in_process() -> None:
    assert admission_rejection(refusal()) == REASON


def test_a_refusal_carries_its_reason_across_the_wire() -> None:
    """``kv_transfer_params`` is untyped IPC, so the Struct arrives as a list."""
    wire = msgspec.structs.astuple(admission_rejected("cmpl-1", REASON))

    assert admission_rejection(carrying(wire)) == REASON


def _reject(request_id: str, message: str) -> EngineCoreOutput:
    proc: Any = object.__new__(GREngineCoreProc)
    proc.output_queue = Queue()
    proc._reject_add_in_shutdown = Mock(return_value=False)
    proc._reject_add_while_paused = Mock(return_value=False)
    proc.add_request = Mock(side_effect=GRAdmissionError(message))
    request = make_batch_request(request_id=request_id).items[0].request
    request.client_index = 3
    proc._handle_client_request(EngineCoreRequestType.ADD, (request, 0))
    client, envelope = proc.output_queue.get_nowait()
    assert client == 3
    decoded: EngineCoreOutputs = msgspec.msgpack.decode(
        msgspec.msgpack.encode(envelope), type=EngineCoreOutputs
    )
    assert list(decoded.finished_requests or ()) == [request_id]
    return decoded.outputs[0]


@pytest.mark.parametrize("kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY])  # type: ignore[misc]
def test_native_collectors_isolate_refusals_with_the_same_external_id(
    kind: RequestOutputKind,
) -> None:
    processor = OutputProcessor(None, collect_stats=False)
    queues = {}
    for internal in ("cmpl-1", "cmpl-10"):
        request = make_batch_request(request_id=internal).items[0].request
        request.external_req_id = "same-caller-id"
        queues[internal] = RequestOutputCollector(kind, internal)
        processor.add_request(request, None, queue=queues[internal])
    processor.process_outputs([_reject("cmpl-10", "other"), _reject("cmpl-1", REASON)])
    for internal, reason in (("cmpl-1", REASON), ("cmpl-10", "other")):
        with pytest.raises(VLLMValidationError) as exc:
            queues[internal].get_nowait()
        response = create_error_response(exc.value)
        assert response.error.code == 400
        assert response.error.message == reason
        assert queues[internal].get_nowait() is None
    assert not processor.request_states
    assert not processor.external_req_ids


def test_sync_mp_preserves_terminal_payload_without_collector() -> None:
    processor = OutputProcessor(None, collect_stats=False)
    request = make_batch_request().items[0].request
    request.external_req_id = "caller"
    processor.add_request(request, None)
    output = _reject(request.request_id, REASON)
    assert output.finish_reason == FinishReason.ERROR
    results = processor.process_outputs([output]).request_outputs
    assert len(results) == 1
    assert admission_rejection(results[0]) == REASON
    assert not processor.request_states


def test_child_refusal_cleans_up_parallel_sampling_siblings() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.parallel_sampling import ParentRequest

    processor = OutputProcessor(None, collect_stats=False)
    request = make_batch_request().items[0].request
    request.external_req_id = "caller"
    params = SamplingParams(n=2)
    request.sampling_params = params
    parent = ParentRequest(request)
    queue = RequestOutputCollector(params.output_kind, request.request_id)
    children = []
    for i in range(2):
        child_id, sampling = parent.get_child_info(i)
        children.append(child_id)
        child = msgspec.structs.replace(request, request_id=child_id, sampling_params=sampling)
        processor.add_request(child, None, parent, i, queue)

    processor.process_outputs([_reject(children[0], REASON)])
    abort = AsyncMock()
    engine: Any = SimpleNamespace(
        output_processor=processor,
        engine_core=SimpleNamespace(abort_requests_async=abort),
        add_request=AsyncMock(return_value=queue),
        log_requests=False,
    )
    engine.abort = AsyncLLM.abort.__get__(engine)

    async def generate() -> None:
        with pytest.raises(VLLMValidationError, match=REASON):
            await anext(AsyncLLM.generate(engine, request, params, request.request_id))

    asyncio.run(generate())
    abort.assert_awaited_once_with([children[1]])
    assert not processor.request_states
    assert not processor.parent_requests
    assert not processor.external_req_ids


def test_internal_failure_after_refusal_keeps_server_status() -> None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing

    output = _reject("reused", REASON)
    assert output.error is not None
    assert create_error_response(output.error.to_exception()).error.code == 400
    with pytest.raises(GenerationError) as exc:
        GenerateBaseServing._raise_if_error(Mock(), "error", output.request_id)
    assert create_error_response(exc.value).error.code == 500
