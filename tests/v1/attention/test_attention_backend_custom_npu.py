# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

"""Ascend platform routing contract for the Beam attention backend."""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
import torch

pytestmark = pytest.mark.npu_test


@pytest.mark.l2
def test_ascend_platform_routes_gr_engines_to_beam_class() -> None:
    """Ascend GR engines resolve their backend-specific Beam class.

    ``AscendGRPlatform`` inherits ``GRPlatform.get_attn_backend_cls`` and
    resolves GR engines to ``AscendBeamAttentionBackend``, mirroring the
    CUDA case, while deferring to the Ascend platform for every other
    engine.
    """
    vllm_ascend = pytest.importorskip("vllm_ascend", reason="Ascend runtime is not installed")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.ascend.platform import AscendGRPlatform

    geometry = AttentionSelectorConfig(64, torch.float16, "auto", 128)
    beam_config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(beam_config)
    # An ordinary engine that uses the native CUSTOM slot.
    native_custom = VllmConfig()
    native_custom.attention_config.backend = AttentionBackendEnum.CUSTOM

    with mock.patch.object(
        vllm_ascend.platform.NPUPlatform,
        "get_attn_backend_cls",
        return_value="vendor.answer",
    ):
        # No engine is being built.
        assert (
            AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry)
            == "vendor.answer"
        )
        with set_current_vllm_config(native_custom):
            assert (
                AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry)
                == "vendor.answer"
            )
        with set_current_vllm_config(beam_config):
            assert AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry) == (
                "vllm_gr.v1.attention.backends.ascend_v2.AscendBeamAttentionBackend"
            )
            assert AscendGRPlatform.get_attn_backend_cls(None, geometry) == "vendor.answer"


@pytest.mark.l2
def test_ascend_v2_attention_report_preserves_class_paths() -> None:
    pytest.importorskip("vllm_ascend", reason="Ascend runtime is not installed")
    from tests.helpers.worker_readiness import config, worker_with_attention
    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionBackend
    from vllm_gr.v1.engine import worker_readiness as readiness

    value = config()
    instance = worker_with_attention(value, AscendBeamAttentionBackend)
    report = readiness.worker_backend_readiness(instance)
    assert report["attention_implementations"] == [
        {
            "backend": "vllm_gr.v1.attention.backends.ascend_v2.AscendBeamAttentionBackend",
            "impl": "vllm_gr.v1.attention.backends.ascend_v2.AscendBeamAttentionImpl",
            "decode_mode": None,
        }
    ]
    readiness.validate_worker_readiness(value, [report], expected_workers=1)


@pytest.mark.l1
@pytest.mark.parametrize(
    "options,reason",
    [
        pytest.param({}, None, id="fp16"),
        pytest.param({"head_size": 128, "dtype": torch.bfloat16}, None, id="bf16"),
        pytest.param({"has_sink": True}, "attention sinks not supported", id="sinks"),
        pytest.param({"block_size": 16}, "block_size not supported", id="block-size"),
        pytest.param({"dtype": torch.float32}, "dtype not supported", id="dtype"),
        pytest.param({"use_mla": True}, "MLA not supported", id="mla"),
        pytest.param({"kv_cache_dtype": "fp8"}, "kv_cache_dtype not supported", id="fp8-kv"),
        pytest.param(
            {"use_batch_invariant": True}, "batch invariance not supported", id="batch-invariance"
        ),
    ],
)
def test_ascend_v2_selector_validates_the_selected_backend(
    options: dict[str, Any], reason: str | None
) -> None:
    pytest.importorskip("vllm_ascend", reason="Ascend runtime is not installed")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.ascend.platform import AscendGRPlatform
    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionBackend

    path = AscendGRPlatform.beam_attention_backend_cls
    assert resolve_obj_by_qualname(path) is AscendBeamAttentionBackend
    assert issubclass(AscendBeamAttentionBackend, AscendAttentionBackend)
    geometry = AttentionSelectorConfig(64, torch.float16, "auto", 128)._replace(**options)
    config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    with set_current_vllm_config(config):
        if reason is None:
            assert (
                AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry) == path
            )
        else:
            with pytest.raises(ValueError, match=reason) as exc:
                AscendGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry)
            assert path in str(exc.value)
            assert str(exc.value).count(reason) == 1


@pytest.mark.l2
@pytest.mark.parametrize("layout", [None, "NHD", "HND", "LBHNC"])
def test_backend_pins_ascend_kv_cache_shape(
    layout: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm import envs

    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionBackend

    monkeypatch.setattr(envs, "VLLM_KV_CACHE_LAYOUT", layout)
    expected = (2, 8, 2, 128, 64) if layout in ("HND", "LBHNC") else (2, 8, 128, 2, 64)
    assert AscendBeamAttentionBackend.get_kv_cache_shape(8, 128, 2, 64) == expected
