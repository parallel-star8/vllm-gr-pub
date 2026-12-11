# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm import envs

from vllm_gr.v1.attention.backends import beam_attn_gpu
from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def attention_config(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import vllm.config

    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        additional_config={
            "vllm_gr": {
                "gr": {
                    "npu_decode_execution": "cascade",
                    "enable_short_suffix_attention": False,
                    "prefill_flash_attn_version": None,
                }
            },
        },
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    return config


def _options(**features: Any) -> dict[str, Any]:
    options = dict(
        num_heads=2,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    options.update(features)
    return options


@pytest.mark.parametrize(
    "available,supported,sink_heads",
    [(False, False, 2), (True, False, 2), (True, True, 1), (True, True, 2)],
)
def test_cuda_sinks_validate_capability_and_head_count(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    available: bool,
    supported: bool,
    sink_heads: int,
) -> None:
    execution = SimpleNamespace(
        supports_sinks=lambda: supported, get_flash_attn_version=lambda **_: 3
    )
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: available)
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)
    options = _options(sinks=torch.zeros(sink_heads))
    if not available:
        with pytest.raises(RuntimeError, match="FlashAttention varlen support"):
            CudaBeamAttentionImpl(**options)
    elif not supported:
        with pytest.raises(NotImplementedError, match="does not support sinks"):
            CudaBeamAttentionImpl(**options)
    elif sink_heads != options["num_heads"]:
        with pytest.raises(ValueError, match="same number of heads"):
            CudaBeamAttentionImpl(**options)
    else:
        assert CudaBeamAttentionImpl(**options).sinks is options["sinks"]


@pytest.mark.parametrize(
    "features",
    [
        {"sliding_window": 128},
        {"alibi_slopes": [0.5, 0.25]},
        {"logits_soft_cap": 50.0},
        {"sliding_window": 128, "alibi_slopes": [0.5, 0.25], "logits_soft_cap": 50.0},
    ],
)
def test_cuda_features_are_not_rejected_by_npu_capability_guard(
    monkeypatch: pytest.MonkeyPatch,
    attention_config: SimpleNamespace,
    features: dict[str, Any],
) -> None:
    flash_version = Mock(return_value=2)
    execution = SimpleNamespace(get_flash_attn_version=flash_version)
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function)

    impl = CudaBeamAttentionImpl(**_options(**features))

    expected_window = (
        (features["sliding_window"] - 1, 0) if "sliding_window" in features else (-1, -1)
    )
    assert impl.sliding_window == expected_window
    if "alibi_slopes" in features:
        assert isinstance(impl.alibi_slopes, torch.Tensor)
        assert impl.alibi_slopes.dtype == torch.float32
        assert impl.alibi_slopes.tolist() == features["alibi_slopes"]
    else:
        assert impl.alibi_slopes is None
    assert impl.logits_soft_cap == features.get("logits_soft_cap", 0.0)
    assert impl.vllm_flash_attn_version == 2
    assert impl.prefill_flash_attn_version == 2
    flash_version.assert_called_once_with(requires_alibi="alibi_slopes" in features, head_size=128)
