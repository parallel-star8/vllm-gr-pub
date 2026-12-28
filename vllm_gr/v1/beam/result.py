# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Read and write the terminal Beam payload on native engine outputs."""

from __future__ import annotations

from typing import Any

import msgspec

from vllm_gr.v1.beam.batch_contracts import (
    GR_BATCH_RESULT_PARAM,
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchRequest,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    validate_terminal_beam_batch_result,
)


def _normalize_inproc_result(result: BeamBatchResult) -> BeamBatchResult:
    # Strip only Struct wrappers before typed conversion. Token/parent tuples
    # stay intact, and convert still validates their elements and constraints.
    # Unexpected container shapes retain the ordinary typed wire boundary.
    try:
        if type(result) is not BeamBatchResult:
            raise TypeError
        output = result.output
        if type(output) is not BeamBatchOutput or result.failure is not None:
            raise TypeError
        if type(output.items) is not tuple:
            raise TypeError
        items = []
        astuple = msgspec.structs.astuple
        for item in output.items:
            if type(item) is not BeamRequestOutput or type(item.sequences) is not tuple:
                raise TypeError
            sequences = []
            for sequence in item.sequences:
                if type(sequence) is not BeamOutputSequence:
                    raise TypeError
                sequences.append(astuple(sequence))
            items.append((item.item_index, item.request_id, sequences))
        return msgspec.convert(
            (result.protocol_version, result.batch_id, (items,), None), type=BeamBatchResult
        )
    except TypeError:
        return msgspec.msgpack.decode(msgspec.msgpack.encode(result), type=BeamBatchResult)


def read_terminal_result(request: BeamBatchRequest, output: Any) -> BeamBatchResult:
    params = getattr(output, "kv_transfer_params", None) or {}
    result = params.get(GR_BATCH_RESULT_PARAM)
    # kv_transfer_params is an untyped IPC field, so array-like msgspec
    # structs arrive as plain lists after a multiprocess round trip.
    # msgspec.convert trusts constructed Structs. Strip those wrappers before
    # typed conversion so inproc values receive the same nested validation.
    if isinstance(result, BeamBatchResult):
        result = _normalize_inproc_result(result)
    elif isinstance(result, (list, tuple)):
        result = msgspec.convert(result, type=BeamBatchResult)
    if isinstance(result, BeamBatchResult):
        validate_terminal_beam_batch_result(request, result)
        return result
    return BeamBatchResult(
        protocol_version=request.protocol_version,
        batch_id=request.batch_id,
        output=None,
        failure=BeamBatchFailure(
            code="worker_result_unavailable",
            message="EngineCore did not attach gr_batch_result to the terminal output",
            item_index=None,
        ),
    )


def attach_terminal_result(output: Any, result: BeamBatchResult) -> None:
    params = dict(output.kv_transfer_params or {})
    params[GR_BATCH_RESULT_PARAM] = result
    output.kv_transfer_params = params
