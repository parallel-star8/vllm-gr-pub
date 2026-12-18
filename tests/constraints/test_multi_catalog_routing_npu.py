# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host contracts for request-local NPU Trie routing outside model graphs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("widths", [(4, 2, 1), (1, 2, 4), (4, 4, 4)])
@pytest.mark.parametrize("roots", [(0, 1), (1, 0), (1, 1)])
def test_v2_routes_each_stage_using_the_original_request_order(
    widths: tuple[int, int, int], roots: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    import msgspec

    from tests.helpers.beam_requests import make_multi_batch_request
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    request = make_multi_batch_request()
    request = msgspec.structs.replace(
        request,
        items=tuple(
            msgspec.structs.replace(item, trie_id=root)
            for item, root in zip(request.items, roots, strict=True)
        ),
        beam_params=msgspec.structs.replace(request.beam_params, dynamic_beam_widths=widths),
        output_options=msgspec.structs.replace(
            request.output_options, num_return_sequences=widths[-1]
        ),
    )
    session = request.batch_id
    request_ids = tuple(item.request.request_id for item in request.items)
    seen = []

    def select(logits: torch.Tensor, metadata: Any, row_roots: tuple[int, ...]) -> ConstraintOutput:
        seen.append(row_roots)
        tokens = torch.tensor(row_roots, dtype=torch.int32)[:, None].expand(-1, metadata.top_k)
        if metadata.current_step:
            assert metadata.prefix_token_ids[:, 0].tolist() == list(row_roots)
        return ConstraintOutput(
            tokens,
            torch.zeros_like(tokens, dtype=torch.float32),
            torch.ones_like(tokens, dtype=torch.bool),
        )

    runtime = SimpleNamespace(
        device=torch.device("cpu"),
        beam_workspace=None,
        requests={},
        execute_step=Mock(return_value=SimpleNamespace(logits=torch.zeros(2, 4))),
    )
    execution = AscendBeamExecution(
        runtime,
        GRConfig(),
        {},
        SimpleNamespace(
            select_for_rows=select,
            info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=2)),
        ),
    )
    bank = SimpleNamespace(steps=2, new_scratch=Mock(), reorder_to=Mock())
    monkeypatch.setattr(execution, "_suffix_bank", lambda *args: bank)

    def decode(frame: Any, metadata: Any, view: Any) -> torch.Tensor:
        execution.suffix = bank
        return torch.zeros(view.num_execution_rows, 4)

    monkeypatch.setattr(execution, "_decode", decode)
    monkeypatch.setattr(execution, "_copy_terminal", lambda packed: (packed.clone(), Mock()))
    for i in range(3):
        stage = GRStageMetadata(
            session_id=session,
            dispatch_id=i,
            stage_index=i,
            kind=GRStageKind.DECODE if i else GRStageKind.PREFILL,
            decode_step=i - 1 if i else None,
            is_last_stage=i == 2,
            input_device_state=GRDeviceStateRef(session, i - 1) if i else None,
            output_device_state=GRDeviceStateRef(session, i),
            beam_params=request.beam_params,
            output_options=request.output_options,
            num_prompt_tokens=5,
            session_init=None if i else request,
            request_ids=request_ids,
            num_prompt_tokens_by_request=(3, 2),
        )
        counts = dict(zip(request_ids, (1, 1) if i else (3, 2), strict=True))
        frame = SimpleNamespace(
            gr_stage_metadata={session: stage},
            num_scheduled_tokens=counts,
            total_num_scheduled_tokens=sum(counts.values()),
        )
        if i == 0:
            from dataclasses import replace

            for invalid in (-1, True, 2, 2**32 - 1):
                bad = msgspec.structs.replace(
                    request,
                    items=(
                        request.items[0],
                        msgspec.structs.replace(request.items[1], trie_id=invalid),
                    ),
                )
                frame.gr_stage_metadata = {session: replace(stage, session_init=bad)}
                with pytest.raises(ValueError, match="trie_id"):
                    execution.execute(frame)
                assert execution.session is None and not execution.trie_ids
                runtime.execute_step.assert_not_called()
            frame.gr_stage_metadata = {session: stage}
        assert execution.execute(frame) is None
        result = execution.sample()
    result.get_output()
    assert seen == [
        tuple(root for root in roots for _ in range(width)) for width in (1, *widths[:-1])
    ]
    assert not execution.trie_ids and execution.session is None


def test_catalog_free_prefill_accepts_only_trie_zero() -> None:
    from dataclasses import replace

    import msgspec

    from tests.helpers.beam_requests import make_multi_batch_request
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution

    request = make_multi_batch_request()
    session = request.batch_id
    ids = tuple(item.request.request_id for item in request.items)
    stage = GRStageMetadata(
        session_id=session,
        dispatch_id=0,
        stage_index=0,
        kind=GRStageKind.PREFILL,
        decode_step=None,
        is_last_stage=False,
        input_device_state=None,
        output_device_state=GRDeviceStateRef(session, 0),
        beam_params=request.beam_params,
        output_options=request.output_options,
        num_prompt_tokens=5,
        session_init=request,
        request_ids=ids,
        num_prompt_tokens_by_request=(3, 2),
    )
    invalid = msgspec.structs.replace(
        request, items=(request.items[0], msgspec.structs.replace(request.items[1], trie_id=1))
    )
    frame = SimpleNamespace(
        gr_stage_metadata={session: replace(stage, session_init=invalid)},
        num_scheduled_tokens=dict(zip(ids, (3, 2), strict=True)),
        total_num_scheduled_tokens=5,
    )
    runtime = SimpleNamespace(device=torch.device("cpu"), execute_step=Mock())
    beam = AscendBeamExecution(runtime, GRConfig(), {})
    with pytest.raises(ValueError, match="trie_id"):
        beam.execute(frame)
    assert beam.session is None and beam.trie_ids == ()
    runtime.execute_step.assert_not_called()

    frame.gr_stage_metadata = {session: stage}
    beam.execute(frame)
    assert beam.trie_ids == (0, 0)
    runtime.execute_step.assert_called_once()


@pytest.mark.parametrize("count", [1, 2, 5])
def test_npu_startup_publishes_the_loaded_backend_count_not_a_config_guess(count: int) -> None:
    from tests.helpers.worker_readiness import config, worker_with_attention
    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend
    from vllm_gr.v1.engine.worker_readiness import worker_backend_readiness

    worker = worker_with_attention(config(), BeamAttentionBackend)
    worker.model_runner.constraint_backend = SimpleNamespace(
        info=SimpleNamespace(table_metadata=SimpleNamespace(trie_count=count))
    )
    assert worker_backend_readiness(worker)["trie_count"] == count


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("bad_root", ["outside", -1, True])
def test_npu_core_rejects_invalid_later_member_before_queueing_and_accepts_retry(
    count: int, bad_root: Any
) -> None:
    from queue import Queue

    import msgspec

    from tests.helpers.beam_requests import make_multi_batch_request
    from tests.helpers.gr_config import publish_test_limits
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core import _handle_submit_gr_session
    from vllm_gr.v1.engine.wire import register_engine_core_request_types

    register_engine_core_request_types()
    core = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=count),
        input_queue=Queue(),
        vllm_config=SimpleNamespace(
            device_config=SimpleNamespace(device="npu"), additional_config={}
        ),
    )
    publish_test_limits(core.vllm_config, "npu")
    request = make_multi_batch_request()
    bad = msgspec.structs.replace(
        request,
        items=(
            request.items[0],
            msgspec.structs.replace(
                request.items[1], trie_id=count if bad_root == "outside" else bad_root
            ),
        ),
    )
    with pytest.raises(GRAdmissionError, match="trie_id"):
        _handle_submit_gr_session(core, bad)
    assert core.input_queue.empty()
    good = msgspec.structs.replace(
        request,
        items=(
            msgspec.structs.replace(request.items[0], trie_id=count - 1),
            request.items[1],
        ),
    )
    _handle_submit_gr_session(core, good)
    assert core.input_queue.get_nowait()[1] is good
    assert core.input_queue.empty()
