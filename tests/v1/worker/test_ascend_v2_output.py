# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""CPU coverage of the Ascend V2 terminal wire result."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.beam.batch_contracts import BeamOutputOptions
from vllm_gr.v1.worker.npu.v2.async_output import format_terminal

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_stop_aware_result_ranks_before_truncation_without_exposing_scores() -> None:
    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(
            ignore_stop_tokens=False, stop_token_ids=(99,), length_penalty=1.0
        ),
        output_options=BeamOutputOptions(2, False, False, True),
        num_prompt_tokens_by_request=(1,),
        num_prompt_tokens=1,
        session_id="request",
    )
    tokens = torch.tensor([[[99, 2, 3], [4, 99, 6], [7, 8, 9]]], dtype=torch.int32)
    parents = torch.zeros_like(tokens)
    scores = torch.tensor([[[-2.5], [-3.1], [-3.0]]], dtype=torch.float32).view(torch.int32)
    validity = torch.ones_like(scores)
    payload = torch.cat((tokens, parents, scores, validity), dim=-1)

    result = format_terminal(payload, metadata, ("item",), 3)
    assert result.failure is None
    assert result.output is not None
    sequences = result.output.items[0].sequences
    assert isinstance(sequences, tuple)
    assert [sequence.token_ids for sequence in sequences] == [(7, 8, 9), (4,)]
    assert [sequence.finish_reason for sequence in sequences] == ["length", "stop"]
    assert [sequence.stop_token_id for sequence in sequences] == [None, 99]
    assert all(sequence.cumulative_logprob is None for sequence in sequences)
    assert sequences[1].parent_beam_indices == (0,)


@pytest.mark.parametrize("width", [2, 63, 64, 128])
@pytest.mark.parametrize("include_scores", [True, False])
@pytest.mark.parametrize("include_parents", [True, False])
@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize("batch", [1, 4])
def test_terminal_wire_options(
    width: int, include_scores: bool, include_parents: bool, stop: bool, batch: int
) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamSequenceColumns,
        materialize_beam_result,
    )

    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(
            ignore_stop_tokens=not stop, stop_token_ids=(99,), length_penalty=1.0
        ),
        output_options=BeamOutputOptions(width, False, include_scores, include_parents),
        num_prompt_tokens_by_request=tuple(range(1, batch + 1)),
        session_id="batch",
    )
    # Ties are deliberately in the original Beam order. Use distinct per-request tokens.
    rows = torch.arange(batch * width, dtype=torch.int32).reshape(batch, width) + 100
    tokens = torch.stack((rows, torch.full_like(rows, 99)), dim=-1)
    parents = torch.stack((torch.zeros_like(rows), rows % width), dim=-1)
    scores = torch.full((batch, width, 1), -1.0)
    fields = [tokens]
    if include_parents:
        fields.append(parents)
    if include_scores or stop:
        fields.append(scores.view(torch.int32))
    payload = torch.cat([*fields, torch.ones_like(scores, dtype=torch.int32)], dim=-1)
    ids = tuple(f"item-{i}" for i in range(batch))
    result = format_terminal(payload, metadata, ids, 2)
    assert result.failure is None
    for item in result.output.items:
        assert isinstance(item.sequences, BeamSequenceColumns) == (width >= 64 and not stop)
    payload.zero_()
    for i, item in enumerate(materialize_beam_result(result).output.items):
        assert item.request_id == ids[i] and item.item_index == i
        for j, sequence in enumerate(item.sequences):
            token = int(rows[i, j])
            assert sequence.token_ids == ((token,) if stop else (token, 99))
            assert sequence.cumulative_logprob == (-1.0 if include_scores else None)
            parents_expected = (0,) if stop else (0, token % width)
            assert sequence.parent_beam_indices == (parents_expected if include_parents else ())
            assert sequence.finish_reason == ("stop" if stop else "length")


def test_no_valid_second_request_fails_whole_batch() -> None:
    metadata = SimpleNamespace(
        beam_params=SimpleNamespace(ignore_stop_tokens=True),
        output_options=BeamOutputOptions(1, False, False, False),
        num_prompt_tokens_by_request=(1, 2),
        session_id="batch",
    )
    payload = torch.tensor([[[123, 1]], [[0, 0]]], dtype=torch.int32)
    result = format_terminal(payload, metadata, ("first", "second"), 1)
    assert result.output is None
    assert (result.failure.code, result.failure.item_index) == ("no_valid_beams", 1)


def test_failed_copy_event_retains_device_owner() -> None:
    from unittest.mock import Mock

    from vllm_gr.v1.worker.npu.v2.async_output import AscendAsyncBeamOutput

    owner = Mock()
    event = Mock()
    event.synchronize.side_effect = RuntimeError("copy failed")
    source, payload = object(), object()
    output = AscendAsyncBeamOutput(owner, None, None, ("item",), 1, source, payload, event)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="copy failed"):
            output.get_output()
    assert owner._failed and output._source is source and output._payload is payload
    owner._complete_terminal.assert_not_called()
    event.synchronize.assert_called_once()
