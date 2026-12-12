# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare V2 terminal wire results with the original per-request expectations."""

import struct
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.v1.beam.batch_contracts import BeamBatchResult
from vllm_gr.v1.worker.npu.v2.async_output import format_terminal
from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
from vllm_gr.v1.worker.npu.v2.beam_state import BeamState


def _metadata(
    batch: int,
    *,
    returned: int = 2,
    stop_ids: tuple[int, ...] = (),
    ignore_stops: bool = False,
    penalty: float = 1.0,
    include_stop: bool = True,
    include_score: bool = True,
    include_parents: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        session_id="terminal-batch",
        num_prompt_tokens_by_request=tuple(range(1, batch + 1)),
        beam_params=SimpleNamespace(
            stop_token_ids=stop_ids, ignore_stop_tokens=ignore_stops, length_penalty=penalty
        ),
        output_options=SimpleNamespace(
            num_return_sequences=returned,
            include_stop_token=include_stop,
            include_cumulative_logprob=include_score,
            include_parent_beam_indices=include_parents,
        ),
    )


def _terminal(state: BeamState, metadata: SimpleNamespace) -> BeamBatchResult:
    execution = object.__new__(AscendBeamExecution)
    execution.beams = state
    packed, steps = execution._pack_terminal(metadata)
    ids = tuple(f"request-{i}" for i in range(state.batch_size))
    return format_terminal(packed.cpu(), metadata, ids, steps)


def _format_paths(
    metadata: SimpleNamespace, tokens: torch.Tensor, scores: torch.Tensor, parents: torch.Tensor
) -> BeamBatchResult:
    # The runner passes score-ranked states to its terminal packer.
    valid = scores.isfinite()
    order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    index = order.unsqueeze(-1).expand_as(tokens)
    return _terminal(
        BeamState(
            tokens.gather(1, index),
            scores.gather(1, order),
            parents.gather(1, index),
            valid.gather(1, order),
        ),
        metadata,
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_test),
        pytest.param("npu", marks=pytest.mark.npu_test),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("result_width", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "case", ["nan", "posinf", "neginf", "masked", "finite", "unsorted", "all_invalid"]
)
def test_npu_single_step_filters_candidates_before_return_limit(
    device: str, batch_size: int, result_width: int, case: str
) -> None:
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            pytest.skip("Ascend NPU is unavailable")
    first_score = {
        "nan": float("nan"),
        "posinf": float("inf"),
        "neginf": -float("inf"),
        "masked": 0.0,
        "finite": -0.1,
        "unsorted": -0.9,
        "all_invalid": -0.1,
    }[case]
    token_ids = torch.tensor(
        [[11 + row * 10, 12 + row * 10] for row in range(batch_size)],
        dtype=torch.int32,
        device=device,
    )
    scores = torch.tensor([[first_score, -0.2]] * batch_size, device=device)
    valid_mask = torch.ones_like(scores, dtype=torch.bool)
    if case == "masked":
        valid_mask[:, 0] = False
    elif case == "all_invalid":
        scores[-1] = torch.tensor([float("nan"), float("inf")], device=device)
    from vllm_gr.v1.worker.npu.v2.beam_state import advance_beams

    workspace = None
    if device == "npu":
        from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace

        workspace = BeamAdvanceWorkspace(batch_size, 2, 2, 1, torch.device(device))
    state, _ = advance_beams(
        None,
        token_ids,
        scores,
        valid_mask,
        batch_size=batch_size,
        output_width=2,
        workspace=workspace,
    )
    metadata = _metadata(batch_size, returned=result_width)
    result = _terminal(state, metadata)
    if case == "all_invalid":
        assert result.output is None and result.failure.code == "no_valid_beams"
        assert result.failure.item_index == batch_size - 1
        return
    assert result.failure is None
    assert tuple(item.request_id for item in result.output.items) == tuple(
        f"request-{i}" for i in range(batch_size)
    )
    expected = [0, 1] if case == "finite" else [1, 0] if case == "unsorted" else [1]
    for row, item in enumerate(result.output.items):
        selected = expected[:result_width]
        assert [seq.token_ids for seq in item.sequences] == [
            (11 + row * 10 + index,) for index in selected
        ]
        for sequence, index in zip(item.sequences, selected):
            assert sequence.cumulative_logprob == pytest.approx(first_score if index == 0 else -0.2)
            assert sequence.parent_beam_indices == (0,)
            assert sequence.finish_reason == "length" and sequence.stop_token_id is None


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,steps,include_score,include_parents",
    [
        (1, 1, True, False),
        (1, 2, False, True),
        (1, 3, True, True),
        (4, 1, False, False),
        (4, 2, True, False),
        (4, 3, True, True),
    ],
)
def test_npu_terminal_fixed_lengths_preserve_rows_scores_and_output_flags(
    batch: int, steps: int, include_score: bool, include_parents: bool
) -> None:
    metadata = _metadata(batch, include_score=include_score, include_parents=include_parents)
    tokens = torch.tensor(
        [
            [[100 * row + 10 * beam + step for step in range(steps)] for beam in range(3)]
            for row in range(batch)
        ],
        dtype=torch.int32,
    )
    parents = torch.tensor([[[0, 1, 2][:steps]] * 3] * batch, dtype=torch.int32)
    scores = torch.tensor([[-0.25, -0.1, -0.2]] * batch, dtype=torch.float32)
    original_tokens, original_parents = tokens.clone(), parents.clone()

    result = _format_paths(metadata, tokens, scores, parents)

    assert result.batch_id == "terminal-batch" and result.failure is None
    assert result.output is not None and len(result.output.items) == batch
    for row, output in enumerate(result.output.items):
        assert (output.item_index, output.request_id) == (row, f"request-{row}")
        assert [sequence.token_ids for sequence in output.sequences] == [
            tuple(100 * row + 10 * beam + step for step in range(steps)) for beam in (1, 2)
        ]
        for sequence, score_bits in zip(output.sequences, ("bdcccccd", "be4ccccd"), strict=True):
            if include_score:
                assert struct.pack(">f", sequence.cumulative_logprob).hex() == score_bits
            else:
                assert sequence.cumulative_logprob is None
            assert sequence.parent_beam_indices == ((0, 1, 2)[:steps] if include_parents else ())
            assert sequence.finish_reason == "length" and sequence.stop_token_id is None
    assert torch.equal(tokens, original_tokens) and torch.equal(parents, original_parents)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_npu_terminal_filters_nonfinite_before_limits_independently_per_request() -> None:
    metadata = _metadata(4, include_score=False, include_parents=False)
    tokens = torch.arange(20, dtype=torch.int32).view(4, 5, 1)
    scores = torch.tensor(
        [
            [float("nan"), float("inf"), -float("inf"), -0.25, -0.125],
            [-0.1, float("nan"), float("inf"), -float("inf"), float("nan")],
            [-float("inf"), -float("inf"), -float("inf"), -0.125, -0.125],
            [-0.3, float("nan"), float("inf"), -float("inf"), -0.2],
        ],
        dtype=torch.float32,
    )

    result = _format_paths(metadata, tokens, scores, torch.zeros_like(tokens))

    assert result.failure is None and result.output is not None
    assert [[seq.token_ids for seq in item.sequences] for item in result.output.items] == [
        [(4,), (3,)],
        [(5,)],
        [(13,), (14,)],
        [(19,), (15,)],
    ]
    assert all(
        seq.cumulative_logprob is None for item in result.output.items for seq in item.sequences
    )


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "penalty,include_stop,order",
    [
        (1.0, True, [2, 0, 1]),
        (1.0, False, [2, 0, 1]),
        (0.0, False, [2, 0, 1]),
        (-1.0, True, [0, 2, 1]),
    ],
)
def test_npu_terminal_stop_lengths_rank_with_prompt_and_keep_parent_alignment(
    penalty: float, include_stop: bool, order: list[int]
) -> None:
    metadata = _metadata(
        1, returned=3, stop_ids=(99, 98), penalty=penalty, include_stop=include_stop
    )
    tokens = torch.tensor([[[99, 97, 99], [20, 21, 22], [30, 99, 98]]], dtype=torch.int32)
    parents = torch.tensor([[[0, 1, 2], [0, 2, 1], [0, 1, 0]]], dtype=torch.int32)
    result = _format_paths(
        metadata, tokens, torch.tensor([[-0.5, -1.0, -0.375]], dtype=torch.float32), parents
    )

    assert result.failure is None and result.output is not None
    expected_tokens = [
        (99,) if include_stop else (),
        (20, 21, 22),
        (30, 99) if include_stop else (30,),
    ]
    expected_parents = [(0,) if include_stop else (), (0, 2, 1), (0, 1) if include_stop else (0,)]
    expected_scores = [-0.5, -1.0, -0.375]
    for sequence, beam in zip(result.output.items[0].sequences, order, strict=True):
        assert sequence.token_ids == expected_tokens[beam]
        assert sequence.parent_beam_indices == expected_parents[beam]
        assert sequence.cumulative_logprob == expected_scores[beam]
        assert sequence.finish_reason == ("length" if beam == 1 else "stop")
        assert sequence.stop_token_id == (None if beam == 1 else 99)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_npu_terminal_ignored_stops_keep_full_history_and_same_parent_payload() -> None:
    metadata = _metadata(1, stop_ids=(99, 98), ignore_stops=True, include_stop=False)
    tokens = torch.tensor([[[99, 97, 99], [20, 21, 22], [30, 99, 98]]], dtype=torch.int32)
    parents = torch.tensor([[[0, 1, 2], [0, 2, 1], [0, 1, 0]]], dtype=torch.int32)
    scores = torch.tensor([[-0.5, -1.0, -0.375]], dtype=torch.float32)
    included = _format_paths(metadata, tokens, scores, parents)
    metadata.output_options.include_parent_beam_indices = False
    omitted = _format_paths(metadata, tokens, scores, parents)

    assert included.output is not None and omitted.output is not None
    for left, right, expected_tokens, expected_parents in zip(
        included.output.items[0].sequences,
        omitted.output.items[0].sequences,
        [(30, 99, 98), (99, 97, 99)],
        [(0, 1, 0), (0, 1, 2)],
        strict=True,
    ):
        assert left.token_ids == right.token_ids == expected_tokens
        assert left.parent_beam_indices == expected_parents and right.parent_beam_indices == ()
        assert left.cumulative_logprob == right.cumulative_logprob
        assert left.finish_reason == right.finish_reason == "length"
        assert left.stop_token_id is right.stop_token_id is None


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "raw_scores,penalty,expected_tokens,expected_bits",
    [
        ([-0.0, 0.0, -0.5], 1.0, [10, 20, 30], ["80000000", "00000000", "bf000000"]),
        (
            [-8 * 2.0**-149, -(2.0**-149), -(2.0**-149)],
            1023.0,
            [20, 30, 10],
            ["80000001", "80000001", "80000008"],
        ),
    ],
)
def test_npu_terminal_ties_keep_raw_score_then_original_beam_order(
    raw_scores: list[float], penalty: float, expected_tokens: list[int], expected_bits: list[str]
) -> None:
    metadata = _metadata(1, returned=3, penalty=penalty)
    tokens = torch.tensor([[[10], [20], [30]]], dtype=torch.int32)
    result = _format_paths(
        metadata, tokens, torch.tensor([raw_scores], dtype=torch.float32), torch.zeros_like(tokens)
    )

    assert result.output is not None and result.failure is None
    sequences = result.output.items[0].sequences
    assert [sequence.token_ids for sequence in sequences] == [(token,) for token in expected_tokens]
    assert [
        struct.pack(">f", sequence.cumulative_logprob).hex() for sequence in sequences
    ] == expected_bits


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_npu_terminal_invalid_second_request_returns_batch_failure_without_partial_output() -> None:
    metadata = _metadata(4)
    tokens = torch.arange(8, dtype=torch.int32).view(4, 2, 1)
    scores = torch.tensor(
        [[-0.1, -0.2], [float("nan"), float("inf")], [-0.3, -0.4], [-0.5, -0.6]],
        dtype=torch.float32,
    )

    result = _format_paths(metadata, tokens, scores, torch.zeros_like(tokens))

    assert result.batch_id == "terminal-batch" and result.output is None
    assert result.failure is not None
    assert (result.failure.code, result.failure.message, result.failure.item_index) == (
        "no_valid_beams",
        "No valid Beam candidates",
        1,
    )


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("batch,width,steps", [(1, 64, 1), (1, 128, 3), (4, 67, 2), (4, 128, 3)])  # type: ignore[misc]
@pytest.mark.parametrize(
    "include_score,include_parents", [(True, True), (False, False), (True, False), (False, True)]
)  # type: ignore[misc]
@pytest.mark.parametrize("penalty", [0.0, 1.0, -1.0])  # type: ignore[misc]
def test_terminal_materialized_columns_match_stop_aware_rows(
    batch: int, width: int, steps: int, include_score: bool, include_parents: bool, penalty: float
) -> None:
    from vllm_gr.v1.beam.batch_contracts import (
        BeamSequenceColumns,
        materialize_beam_result,
    )

    tokens = torch.arange(batch * width * steps, dtype=torch.int32).reshape(batch, width, steps)
    parents = torch.zeros_like(tokens)
    scores = (torch.arange(batch * width, dtype=torch.float32).reshape(batch, width) % 7) * -0.125
    scores[:, :5] = torch.tensor([torch.nan, torch.inf, -torch.inf, -0.0, 0.0])
    metadata = _metadata(
        batch,
        returned=width,
        include_score=include_score,
        include_parents=include_parents,
        penalty=penalty,
    )
    packed = _format_paths(metadata, tokens, scores, parents)
    assert packed.output is not None
    for item in packed.output.items:
        assert isinstance(item.sequences, BeamSequenceColumns) == (width - 3 >= 64)
    metadata.beam_params.stop_token_ids = (2**31 - 1,)
    rows = _format_paths(metadata, tokens, scores, parents)
    tokens.fill_(99)
    parents.fill_(99)
    scores.fill_(99)
    materialized = materialize_beam_result(packed)
    assert materialized == rows
    if include_score:
        for left, right in zip(materialized.output.items, rows.output.items, strict=True):
            assert [struct.pack("<f", seq.cumulative_logprob) for seq in left.sequences] == [
                struct.pack("<f", seq.cumulative_logprob) for seq in right.sequences
            ]


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("width", [0, 3])  # type: ignore[misc]
def test_empty_terminal_rows_skip_stop_score_normalization(width: int) -> None:
    metadata = _metadata(1, stop_ids=(99,), penalty=1e6)
    tokens = torch.zeros((1, width, 3), dtype=torch.int32)
    scores = torch.tensor([[torch.nan, torch.inf, -torch.inf]])[:, :width]
    result = _format_paths(metadata, tokens, scores, torch.zeros_like(tokens))
    assert result.output is None and result.failure is not None
    assert (result.failure.code, result.failure.item_index) == ("no_valid_beams", 0)
