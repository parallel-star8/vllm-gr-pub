# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""An invalid control frame cannot release either native or Beam request state."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.config import GRConfig
from vllm_gr.v1.beam.dispatch import GRRetireMetadata

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


@pytest.mark.parametrize(
    "invalid", ["metadata", "total", "counts", "stage", "finished", "generation"]
)
def test_retirement_validates_before_freeing_requests(
    invalid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    runtime = SimpleNamespace(device=torch.device("cpu"), requests={"beam": 1}, synchronize=Mock())
    beam = AscendBeamExecution(runtime, GRConfig(), {})
    beam.session = SimpleNamespace(session_id="beam")
    beam.owner_generation = 4
    beam.request_ids = ("beam",)
    runner = object.__new__(AscendGRModelRunner)
    runner._gr_ready = True
    runner._gr_pending_stage_sample = False
    runner._gr_ascend_beam = SimpleNamespace(beam_execution=beam)
    native = {"ordinary", "beam"}
    monkeypatch.setattr(
        runner, "finish_requests", lambda f: native.difference_update(f.finished_req_ids)
    )
    fields = {
        "gr_retire_metadata": GRRetireMetadata("beam", 4, 1),
        "total_num_scheduled_tokens": 0,
        "num_scheduled_tokens": {},
        "finished_req_ids": set(native),
    }
    corrupt: dict[str, dict[str, Any]] = {
        "metadata": {"gr_retire_metadata": object()},
        "total": {"total_num_scheduled_tokens": 1},
        "counts": {"num_scheduled_tokens": {"ordinary": 1}},
        "stage": {"gr_stage_metadata": {"beam": object()}},
        "finished": {"finished_req_ids": {"ordinary"}},
        "generation": {"gr_retire_metadata": GRRetireMetadata("beam", 3, 1)},
    }
    with pytest.raises(ValueError):
        runner.execute_model(SimpleNamespace(**(fields | corrupt[invalid])))
    assert native == {"ordinary", "beam"}
    assert beam.owner_generation == 4 and runtime.requests == {"beam": 1}
    runtime.synchronize.assert_not_called()

    frame = SimpleNamespace(**fields)
    first = runner.execute_model(frame).gr_retire_result
    assert first.released and runner.execute_model(frame).gr_retire_result == first
    assert not native and not runtime.requests and beam.session is None
    runtime.synchronize.assert_called_once()


def test_native_retirement_retries_failure_and_preserves_reused_slot() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    native = object.__new__(RequestState)
    native.req_id_to_index = {"ordinary": 0}
    native.index_to_req_id = {0: "ordinary"}
    native.free_indices = []
    runtime = SimpleNamespace(device=torch.device("cpu"), requests={"beam": 1}, synchronize=Mock())
    beam = AscendBeamExecution(runtime, GRConfig(), {})
    beam.session = SimpleNamespace(session_id="beam")
    beam.owner_generation = 4
    beam.request_ids = ("beam",)
    runner = object.__new__(AscendGRModelRunner)
    runner._gr_ascend_beam = SimpleNamespace(beam_execution=beam)
    runner._gr_ready = True
    runner._gr_pending_stage_sample = False
    runner.pooling_runner = runner.speculator = None
    remove = Mock(side_effect=RuntimeError("native cleanup failed"))
    runner._remove_request = remove
    frame = SimpleNamespace(
        gr_retire_metadata=GRRetireMetadata("beam", 4, 1),
        total_num_scheduled_tokens=0,
        num_scheduled_tokens={},
        finished_req_ids={"beam", "ordinary"},
        preempted_req_ids=set(),
    )
    with pytest.raises(RuntimeError, match="native cleanup failed"):
        runner.execute_model(frame)
    assert not runtime.requests and native.req_id_to_index == {"ordinary": 0}

    remove.side_effect = native.remove_request
    first = runner.execute_model(frame).gr_retire_result
    assert first.released and not native.req_id_to_index and native.free_indices == [0]
    slot = native.free_indices.pop()
    native.req_id_to_index["ordinary"] = slot
    native.index_to_req_id[slot] = "ordinary"
    remove.reset_mock()
    assert runner.execute_model(frame).gr_retire_result == first
    assert native.req_id_to_index == {"ordinary": slot} and not native.free_indices
    remove.assert_not_called()
    runtime.synchronize.assert_called_once()


def test_failed_prefill_retires_and_next_owner_executes_and_samples() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.v1.worker.gpu.states import RequestState

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.beam.dispatch import GRDeviceStateRef, GRStageKind, GRStageMetadata
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.runner import AscendGRModelRunner

    def prefill(session: str, generation: int) -> SimpleNamespace:
        request = make_batch_request(max_tokens=2, request_id=session)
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
            num_prompt_tokens=3,
            session_init=request,
            owner_generation=generation,
            request_ids=(session,),
            num_prompt_tokens_by_request=(3,),
        )
        return SimpleNamespace(
            gr_stage_metadata={session: stage},
            num_scheduled_tokens={session: 3},
            total_num_scheduled_tokens=3,
            finished_req_ids=set(),
            preempted_req_ids=set(),
        )

    native = object.__new__(RequestState)
    native.req_id_to_index = {}
    native.index_to_req_id = {}
    native.free_indices = [0]
    requests: dict[str, int] = {}

    def execute_step(frame: Any, **kwargs: Any) -> SimpleNamespace:
        (rid,) = frame.gr_stage_metadata
        slot = native.free_indices.pop()
        native.req_id_to_index[rid] = requests[rid] = slot
        native.index_to_req_id[slot] = rid
        if rid == "first":
            raise RuntimeError("prefill failed after allocation")
        return SimpleNamespace(logits=torch.tensor([[0.0, 1.0, 2.0, 3.0]]))

    runtime = SimpleNamespace(
        device=torch.device("cpu"),
        requests=requests,
        synchronize=Mock(),
        execute_step=execute_step,
        beam_workspace=None,
        candidate_workspace=None,
    )
    beam = AscendBeamExecution(runtime, GRConfig(), {})
    runner = object.__new__(AscendGRModelRunner)
    runner._gr_ascend_beam = SimpleNamespace(beam_execution=beam)
    runner._gr_pending_stage_sample = False
    runner._gr_ready = True
    runner.pooling_runner = runner.speculator = None
    runner._remove_request = native.remove_request

    with pytest.raises(RuntimeError, match="prefill failed after allocation"):
        runner.execute_model(prefill("first", 1))
    assert requests == native.req_id_to_index == {"first": 0}
    assert beam.owner_generation == 1

    retire = SimpleNamespace(
        gr_retire_metadata=GRRetireMetadata("first", 1, 1),
        total_num_scheduled_tokens=0,
        num_scheduled_tokens={},
        finished_req_ids={"first"},
        preempted_req_ids=set(),
    )
    assert runner.execute_model(retire).gr_retire_result.released
    assert not requests and not native.req_id_to_index and native.free_indices == [0]
    assert beam.owner_generation is None and runner._gr_pending_stage_sample is False
    beam.assert_drained()

    remove = Mock(wraps=native.remove_request)
    runner._remove_request = remove
    runtime.synchronize.reset_mock()
    assert runner.execute_model(prefill("second", 2)) is None
    pending = beam.pending
    assert pending is not None
    retire.gr_retire_metadata = GRRetireMetadata("second", 2, 2)
    retire.finished_req_ids = {"second"}
    for frame, error in (
        (prefill("third", 3), "sampling must consume the preceding stage"),
        (retire, "Retirement requires a drained GR stage"),
    ):
        with pytest.raises(RuntimeError, match=error):
            runner.execute_model(frame)
        assert runner._gr_pending_stage_sample is True and beam.pending is pending
        assert requests == native.req_id_to_index == {"second": 0}
        assert not native.free_indices
        remove.assert_not_called()
        runtime.synchronize.assert_not_called()

    output = runner.sample_tokens(None)
    assert output.req_ids == ["second"]
    assert beam.owner_generation == 2 and requests == native.req_id_to_index == {"second": 0}
    assert beam.beams.sequences.tolist() == [[[3], [2], [1], [0]]]
    assert output.gr_worker_results["second"].owner_generation == 2
    result = runner.execute_model(retire).gr_retire_result
    assert result.released
    assert runner.execute_model(retire).gr_retire_result == result
    remove.assert_called_once_with("second")
    runtime.synchronize.assert_called_once()
    assert not requests and not native.req_id_to_index and native.free_indices == [0]
    beam.assert_drained()
