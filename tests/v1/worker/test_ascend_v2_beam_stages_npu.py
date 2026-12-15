# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""Exercise V2 stage transitions through the worker's execute and sample calls."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from msgspec.structs import replace

from tests.helpers.beam_requests import make_multi_batch_request
from vllm_gr.config import GRConfig
from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest
from vllm_gr.v1.beam.dispatch import (
    GRDeviceStateRef,
    GRRetireMetadata,
    GRStageKind,
    GRStageMetadata,
)

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def _frame(request: BeamBatchRequest, stage: int, generation: int = 1) -> SimpleNamespace:
    session = request.batch_id
    ids = tuple(item.request.request_id for item in request.items)
    lengths = tuple(len(item.request.prompt_token_ids) for item in request.items)
    metadata = GRStageMetadata(
        session_id=session,
        dispatch_id=stage,
        stage_index=stage,
        kind=GRStageKind.DECODE if stage else GRStageKind.PREFILL,
        decode_step=stage - 1 if stage else None,
        is_last_stage=stage == request.beam_params.max_tokens - 1,
        input_device_state=GRDeviceStateRef(session, stage - 1) if stage else None,
        output_device_state=GRDeviceStateRef(session, stage),
        beam_params=request.beam_params,
        output_options=request.output_options,
        num_prompt_tokens=sum(lengths),
        session_init=None if stage else request,
        owner_generation=generation,
        request_ids=ids,
        num_prompt_tokens_by_request=lengths,
    )
    scheduled = dict.fromkeys(ids, 1) if stage else dict(zip(ids, lengths))
    return SimpleNamespace(
        gr_stage_metadata={session: metadata},
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
    )


@pytest.mark.parametrize("dynamic", [False, True])
def test_decode_forwards_previous_winners_and_request_local_pages(
    dynamic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    request = make_multi_batch_request()
    request.items[1].request.prompt_token_ids = np.arange(7, dtype=np.int64)
    if dynamic:
        request = replace(
            request,
            beam_params=replace(request.beam_params, dynamic_beam_widths=(4, 2, 1)),
            output_options=replace(request.output_options, num_return_sequences=1),
        )
    short, long = (item.request.request_id for item in request.items)
    logits = torch.arange(16, dtype=torch.float32)

    def prefill(frame: Any, **kwargs: Any) -> SimpleNamespace:
        kwargs["prepare_prefix_table"](
            (long, short), ((7, 8), (3,)), torch.tensor([[7, 8], [3, 0]], dtype=torch.int32)
        )
        return SimpleNamespace(logits=torch.stack((logits, logits.flip(0))))

    def decode_logits(tokens: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        width = tokens.numel() // len(request.items)
        return torch.stack((logits.flip(0), logits)).repeat_interleave(width, dim=0)

    states = {
        short: SimpleNamespace(block_ids=(3, 10)),
        long: SimpleNamespace(block_ids=(7, 8, 11)),
    }
    forward = Mock(side_effect=decode_logits)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=None,
        graph_manager=None,
        beam_workspace=None,
        candidate_workspace=None,
        kv_cache=SimpleNamespace(
            caches={"layer": torch.zeros(2, 12, 4, 1, 8)},
            block_size=4,
            apply_scheduler_updates=Mock(),
        ),
        execute_step=prefill,
        prepare_inputs=Mock(return_value=(states, None)),
        _forward=forward,
    )
    beam = AscendBeamExecution(runner, GRConfig(npu_xllm_beam_decision=False), {})
    # The packed terminal result is already on the host in this fixture.
    monkeypatch.setattr(beam, "_copy_terminal", lambda packed: (packed.clone(), Mock()))
    beam.execute(_frame(request, 0))
    beam.sample()
    assert beam.beams.latest_token_ids.tolist() == [[15, 14, 13, 12], [0, 1, 2, 3]]
    prefill_table = beam._decode_block_table

    for step, width in enumerate((4, 2 if dynamic else 4)):
        previous = beam.beams.sequences[..., -1].flatten().clone()
        if step:
            states[long].block_ids = (7, 9, 11)
        beam.execute(_frame(request, step + 1))
        forward.assert_called_once()
        tokens, positions, indices, meta = forward.call_args.args
        torch.testing.assert_close(tokens, previous)
        assert positions.tolist() == [3 + step] * width + [7 + step] * width
        assert indices == tuple(range(2 * width))
        assert meta.prefix_lens.tolist() == [3, 7]
        assert meta.decode_step == step
        assert meta.block_table.tolist() == [[3, 0], [7, 8 + step]]
        if step == 0:
            assert meta.block_table is prefill_table
            beam.sample()
            forward.reset_mock()

    output = beam.sample().get_output()
    result = output.gr_worker_results[request.batch_id].terminal_result
    assert result is not None and result.output is not None
    items = result.output.items
    assert [item.request_id for item in items] == [short, long]
    assert [len(item.sequences) for item in items] == ([1, 1] if dynamic else [4, 4])
    assert [item.sequences[0].token_ids for item in items] == [(15, 0, 0), (0, 15, 15)]
    beam.assert_drained()


def test_failed_xllm_reorder_requires_retirement(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm_ascend")
    from tests.helpers.npu import require_npu
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.ops.npu.beam_kernel import BeamAdvanceWorkspace
    from vllm_gr.ops.npu.candidate_topk import CandidateWorkspace
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.beam_state import PackedSuffixKV

    require_npu()
    pytest.importorskip("custom_ops_lib")
    device = torch.device("npu")
    batch, width, vocab = 2, 64, 128
    request = make_multi_batch_request()
    request = replace(request, beam_params=replace(request.beam_params, beam_width=width))
    states = {
        item.request.request_id: SimpleNamespace(block_ids=(i,))
        for i, item in enumerate(request.items)
    }
    cache = torch.zeros(2, batch, 128, 2, 128, device=device, dtype=torch.bfloat16)
    # Reuse the same bank across owners, as a captured Decode graph does.
    bank = PackedSuffixKV.from_cache({"layer": cache}, batch, width, 2, device)
    graph = SimpleNamespace(decode=True, steps=2, decode_bank=Mock(return_value=bank))
    logits = torch.arange(vocab, dtype=torch.float32, device=device)
    runner = SimpleNamespace(
        device=device,
        vllm_config=SimpleNamespace(_gr_npu_decode_execution="xllm"),
        graph_manager=graph,
        beam_workspace=BeamAdvanceWorkspace(batch, width, width, 3, device),
        candidate_workspace=CandidateWorkspace(batch * width, vocab, width, device),
        kv_cache=SimpleNamespace(
            caches={"layer": cache}, block_size=128, apply_scheduler_updates=Mock()
        ),
        synchronize=torch.npu.synchronize,
        execute_step=Mock(return_value=SimpleNamespace(logits=logits.repeat(batch, 1))),
        prepare_inputs=Mock(side_effect=lambda *args, **kwargs: (states.copy(), None)),
        _forward=Mock(return_value=logits.repeat(batch * width, 1)),
    )
    beam = AscendBeamExecution(runner, GRConfig(npu_xllm_beam_decision=True), {})
    beam.execute(_frame(request, 0))
    beam.sample()
    beam.execute(_frame(request, 1))
    assert beam.suffix is bank
    error = RuntimeError("partial KV reorder")

    def partial_write(parents: Any, keys: Any, *args: Any) -> None:
        keys[0][0, 0].fill_(7)
        raise error

    reorder = Mock(side_effect=partial_write)
    fallback = Mock()
    with monkeypatch.context() as fault:
        fault.setattr(beam_ops, "select_unshared_kv", reorder)
        fault.setattr(PackedSuffixKV, "reorder_to", fallback)
        with pytest.raises(RuntimeError) as caught:
            beam.sample()
        assert caught.value is error
        assert bank.storage.max().item() == 7 and bank.storage.min().item() == 0
        assert beam.pending is None and beam.owner_generation == 1
        with pytest.raises(RuntimeError, match="requires retirement"):
            beam.execute(_frame(request, 2))
        runner._forward.assert_called_once()
        reorder.assert_called_once()
        fallback.assert_not_called()

    retire = SimpleNamespace(
        gr_retire_metadata=GRRetireMetadata(request.batch_id, 1, 1),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        finished_req_ids=set(states),
    )
    assert beam.retire(retire).gr_retire_result.released
    beam.assert_drained()
    assert beam.suffix is None and not runner.requests

    beam.execute(_frame(request, 0, generation=2))
    beam.sample()
    beam.execute(_frame(request, 1, generation=2))
    assert bank.storage.count_nonzero().item() == 0
    assert beam.suffix is bank
    result = beam.sample()
    assert result.gr_worker_results[request.batch_id].owner_generation == 2


def test_advance_rejects_inconsistent_or_insufficient_candidates() -> None:
    from vllm_gr.v1.worker.npu.v2.beam_state import advance_beams

    tokens = torch.zeros((2, 3), dtype=torch.int32)
    scores = torch.zeros((2, 3))
    valid = torch.ones((2, 3), dtype=torch.bool)
    for ids, probs, mask in (
        (tokens[:1], scores[:1], valid[:1]),
        (tokens, scores[:, :2], valid),
        (tokens, scores, valid[:, :2]),
        (tokens, scores, valid.int()),
    ):
        with pytest.raises(ValueError, match="matching"):
            advance_beams(None, ids, probs, mask, batch_size=2, output_width=2)
    with pytest.raises(ValueError, match="Not enough parent candidates"):
        advance_beams(None, tokens, scores, valid, batch_size=2, output_width=4)
