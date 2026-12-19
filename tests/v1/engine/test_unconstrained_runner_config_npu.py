# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Verify catalog-free Beam admission with the official Ascend V2 runner."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.gr_config import (
    SchedulerConfigStub,
    engine_args_from_file,
    test_platform,
)
from vllm_gr.config import (
    ConstraintBackendKind,
    ConstraintConfig,
    ConstraintMode,
    ConstraintTableSpec,
    GRAttentionBackend,
    GRConfig,
    gr_config_to_mapping,
)
from vllm_gr.v1.beam.admission import validate_gr_device_config


def _gr_config(mode: str) -> GRConfig:
    if mode == "ordinary":
        return GRConfig()
    if mode == "ordinary_unconstrained":
        return GRConfig(constraint=ConstraintConfig())
    common: dict[str, Any] = {
        "beam_max_width": 4,
        "beam_max_decode_steps": 3,
        "beam_worker_decision": True,
    }
    if mode == "catalog":
        table = ConstraintTableSpec(
            max_top_k=4,
            enabled=True,
            backend=ConstraintBackendKind.NPU,
            path=str(Path(__file__).resolve().with_name("catalog.npz")),
            artifact_digest="sha256:" + "a" * 64,
            tokenizer_digest="sha256:" + "b" * 64,
        )
        return GRConfig(
            **common,
            constraint=ConstraintConfig(ConstraintMode.TABLE, table),
        )
    assert mode in ("generic", "sid")
    return GRConfig(**common, constraint=ConstraintConfig(), beam_sid_stage_vocab=mode == "sid")


def _platform(device: str) -> Any:
    # Keep the published limits and the admission callback on the same backend.
    return AscendGRPlatform() if device == "npu" else test_platform(device)


def _host(device: str, use_v2: bool) -> SimpleNamespace:
    config = SimpleNamespace(
        additional_config={},
        device_config=SimpleNamespace(device=device),
        scheduler_config=SchedulerConfigStub(async_scheduling=True, max_num_batched_tokens=8192),
        cache_config=SimpleNamespace(block_size=16, user_specified_block_size=False),
        model_config=SimpleNamespace(is_hybrid=False),
        compilation_config=SimpleNamespace(),
        use_v2_model_runner=use_v2,
    )
    config.additional_config["vllm_gr_limits"] = asdict(_platform(device).get_beam_limits(config))
    return config


@pytest.mark.l1  # type: ignore[misc]
def test_npu_admission_rejects_v2_unconstrained_candidate_width_mismatch() -> None:
    config = _host("npu", False)
    gr_config = GRConfig(
        beam_max_width=4,
        beam_max_decode_steps=3,
        beam_worker_decision=True,
        constraint=ConstraintConfig(),
        beam_candidate_width=8,
    )
    gr_config.write_to_vllm_config(config)

    with pytest.raises(ValueError, match="candidate_width.*beam width"):
        validate_gr_device_config(config)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("mode", ["generic", "sid"])  # type: ignore[misc]
@pytest.mark.parametrize("encoding", ["file", "python"])  # type: ignore[misc]
def test_npu_v2_publishes_runner_generation_during_engine_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, encoding: str
) -> None:
    from vllm_gr.engine import arg_utils_gr

    config = _host("npu", True)
    # This case exercises the V2-only platform that requires CUSTOM attention.
    config.model_config.hf_config = SimpleNamespace(num_key_value_heads=8, head_dim=128)
    options = {
        "beam_width": [4] * 3,
        "constraint_mode": "none",
        "sid_stage_vocab": mode == "sid",
        "worker_decision": True,
        "candidate_width": [4] * 3,
    }
    from vllm_gr.config import load_gr_config

    args = (
        engine_args_from_file(tmp_path, {"gr": options})
        if encoding == "file"
        else SimpleNamespace(
            additional_config={"vllm_gr": gr_config_to_mapping(load_gr_config(overrides=options))}
        )
    )
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *a: config)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform("npu"))
    result = arg_utils_gr.create_engine_config(args)
    assert result.additional_config["vllm_gr_limits"]["runner_generation"] == "v2"
    assert GRConfig.from_vllm_config(result).attention_backend is GRAttentionBackend.CUSTOM


def _request(
    *, candidate_width: int | None = None, dynamic_beam_widths: tuple[int, ...] | None = None
) -> Any:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    from vllm_gr.v1.beam.batch_contracts import (
        BEAM_BATCH_PROTOCOL_VERSION,
        BeamBatchItem,
        BeamBatchParams,
        BeamBatchRequest,
        BeamOutputOptions,
    )

    native = EngineCoreRequest(
        request_id="npu-v2-rejected",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return BeamBatchRequest(
        protocol_version=BEAM_BATCH_PROTOCOL_VERSION,
        batch_id=native.request_id,
        items=(BeamBatchItem(0, native),),
        beam_params=BeamBatchParams(
            4,
            3,
            0.0,
            (),
            True,
            candidate_width=candidate_width,
            dynamic_beam_widths=dynamic_beam_widths,
        ),
        output_options=BeamOutputOptions(4, True, True, False),
    )


@pytest.mark.parametrize("mode", ["generic", "sid"])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_npu_v2_accepts_request_before_native_preprocessing(mode: str) -> None:
    config = _host("npu", True)
    _gr_config(mode).write_to_vllm_config(config)
    validate_gr_device_config(config, _request())


@pytest.mark.parametrize("mode", ["generic", "sid"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "candidate_width,dynamic_beam_widths", [(2, None), (4, (2, 4, 4))]
)
def test_native_npu_admission_rejects_candidate_width_before_preprocessing(
    mode: str, candidate_width: int, dynamic_beam_widths: tuple[int, ...] | None
) -> None:
    from vllm_gr.v1.beam.admission import validate_gr_request
    from vllm_gr.v1.engine.core import GREngineCore

    config = _host("npu", False)
    _gr_config(mode).write_to_vllm_config(config)
    request = _request(candidate_width=candidate_width, dynamic_beam_widths=dynamic_beam_widths)
    # These are structurally valid wire requests. The native admission path
    # must also apply the NPU-specific K/W guard before allocating requests.
    validate_gr_request(request, config=config)
    core = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1),
        vllm_config=config,
        batch_queue=object(),
        batch_queue_size=2,
        preprocess_add_request=Mock(),
        add_request=Mock(),
    )

    with pytest.raises(ValueError, match="candidate_width.*beam width"):
        engine = object.__new__(GREngineCore)
        engine.__dict__.update(vars(core))
        engine.submit_gr_session(request)

    core.preprocess_add_request.assert_not_called()
    core.add_request.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,use_v2,mode",
    [
        ("npu", False, "generic"),
        ("npu", False, "sid"),
        ("cuda", False, "generic"),
        ("cuda", True, "generic"),
        ("npu", False, "catalog"),
        ("npu", True, "ordinary"),
    ],
)
def test_device_admission_preserves_supported_and_existing_paths(
    device: str, use_v2: bool, mode: str
) -> None:
    config = _host(device, use_v2)
    _gr_config(mode).write_to_vllm_config(config)
    validate_gr_device_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "device,use_v2,mode",
    [
        ("npu", False, "generic"),
        ("npu", False, "sid"),
        ("cuda", False, "generic"),
        ("cuda", True, "generic"),
        ("npu", False, "catalog"),
        ("npu", True, "ordinary"),
        ("npu", True, "ordinary_unconstrained"),
    ],
)
def test_engine_config_preserves_supported_and_existing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, use_v2: bool, mode: str
) -> None:
    from vllm_gr.engine import arg_utils_gr

    config = _host(device, use_v2)
    gr_config = _gr_config(mode)
    args = engine_args_from_file(tmp_path, gr_config_to_mapping(gr_config))
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *a: config)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: _platform(device))

    assert arg_utils_gr.create_engine_config(args) is config
    effective = GRConfig.from_vllm_config(config)
    assert effective.constraint_config.mode is gr_config.constraint_config.mode
    assert effective.beam_sid_stage_vocab == gr_config.beam_sid_stage_vocab
    assert config.use_v2_model_runner is use_v2


pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)  # type: ignore[misc]
def select_test_npu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_gr.platforms

    monkeypatch.setattr(
        vllm_gr.platforms, "get_current_gr_platform", lambda **kw: AscendGRPlatform()
    )
