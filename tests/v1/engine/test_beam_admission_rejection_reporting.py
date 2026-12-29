# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise native error delivery for ordinary ADD refusals."""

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
from vllm.outputs import RequestError, RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
from vllm_gr.v1.engine.core_proc import GREngineCoreProc
from vllm_gr.v1.engine.wire import register_engine_core_request_types

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
REASON = "gr.beam_only accepts only GR Beam requests"


def _reject(request_id: str, message: str) -> EngineCoreOutput:
    register_engine_core_request_types()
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
    assert proc.output_queue.empty()
    assert len(decoded.outputs) == 1
    assert list(decoded.finished_requests or ()) == [request_id]
    return decoded.outputs[0]


def test_native_collectors_isolate_refusals_with_the_same_external_id() -> None:
    processor = OutputProcessor(None, collect_stats=False)
    queues = {}
    for internal, kind in (
        ("cmpl-1", RequestOutputKind.DELTA),
        ("cmpl-10", RequestOutputKind.FINAL_ONLY),
    ):
        request = make_batch_request(request_id=internal).items[0].request
        request.external_req_id = "same-caller-id"
        request.sampling_params = SamplingParams(output_kind=kind)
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


def test_ordinary_add_returns_only_native_validation_error() -> None:
    output = _reject("ordinary", REASON)
    assert output.request_id == "ordinary"
    assert output.finish_reason == FinishReason.ERROR
    assert output.error == RequestError(code="validation_error", message=REASON)
    assert output.kv_transfer_params is None


def test_sync_mp_uses_native_error_output_without_collector() -> None:
    processor = OutputProcessor(None, collect_stats=False)
    request = make_batch_request().items[0].request
    request.external_req_id = "caller"
    processor.add_request(request, None)
    output = _reject(request.request_id, REASON)
    assert output.finish_reason == FinishReason.ERROR
    results = processor.process_outputs([output]).request_outputs
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, RequestOutput)
    assert result.request_id == "caller"
    assert result.finished
    assert result.outputs[0].finish_reason == "error"
    assert not result.outputs[0].token_ids
    assert result.kv_transfer_params is None
    assert not processor.request_states
    assert not processor.external_req_ids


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

    rejected = _reject(children[0], REASON)
    assert rejected.error is not None
    processor.process_outputs([rejected])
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

    processor = OutputProcessor(None, collect_stats=False)
    request = make_batch_request(request_id="reused").items[0].request
    request.external_req_id = "caller"
    queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request.request_id)
    processor.add_request(request, None, queue=queue)
    processor.process_outputs([_reject(request.request_id, REASON)])
    with pytest.raises(VLLMValidationError):
        queue.get_nowait()

    processor.add_request(request, None, queue=queue)
    fault = EngineCoreOutput(request.request_id, [], finish_reason=FinishReason.ERROR)
    processor.process_outputs([fault])
    output = queue.get_nowait()
    assert output is not None
    with pytest.raises(GenerationError) as exc:
        GenerateBaseServing._raise_if_error(
            Mock(), output.outputs[0].finish_reason, output.request_id
        )
    assert create_error_response(exc.value).error.code == 500


def test_frontend_keeps_native_error_routing() -> None:
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.entrypoints.serve.engine.serving import BaseServing

    from vllm_gr.patch import initialize_required_beam_patches

    targets = (
        (OutputProcessor, "add_request"),
        (OutputProcessor, "process_outputs"),
        (BaseServing, "_base_request_id"),
        (GenerateBaseServing, "_raise_if_error"),
    )
    original = {(owner, name): getattr(owner, name) for owner, name in targets}
    initialize_required_beam_patches()
    for (owner, name), method in original.items():
        assert getattr(owner, name) is method
        # Initialization may also have run before this test through plugin discovery.
        assert not method.__globals__["__name__"].startswith("vllm_gr.")
