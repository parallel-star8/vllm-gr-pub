# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

from typing import Any

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize(
    ("soft_cap", "use_sinks", "unsupported"),
    [
        pytest.param(None, True, "sinks", id="sinks"),
        pytest.param(1.0, False, "logits_soft_cap", id="soft-cap"),
        pytest.param(None, False, None, id="no-soft-cap"),
        pytest.param(0.0, False, None, id="zero-soft-cap"),
    ],
)
def test_ascend_v2_attention_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    soft_cap: float | None,
    use_sinks: bool,
    unsupported: str | None,
) -> None:
    pytest.importorskip("vllm_ascend")

    from unittest.mock import Mock

    from vllm.v1.attention.backend import AttentionType
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionImpl

    native_init = Mock()

    def initialize_native(impl: Any, *args: Any, **kwargs: Any) -> None:
        native_init(*args, **kwargs)
        impl.attn_type = AttentionType.DECODER
        impl.sliding_window = None
        impl.alibi_slopes = None
        impl.use_bnsd_kv_cache = False
        impl.kv_sharing_target_layer_name = None
        impl.kv_cache_dtype = torch.bfloat16

    monkeypatch.setattr(AscendAttentionBackendImpl, "__init__", initialize_native)
    params = (
        2,
        128,
        128**-0.5,
        1,
        None,
        None,
        "auto",
        soft_cap,
        AttentionType.DECODER,
        None,
    )
    sinks = torch.zeros(2) if use_sinks else None
    if unsupported is None:
        AscendBeamAttentionImpl(*params, sinks=sinks)
        native_init.assert_called_once_with(*params, sinks=None)
    else:
        with pytest.raises(ValueError, match=unsupported):
            AscendBeamAttentionImpl(*params, sinks=sinks)
        native_init.assert_not_called()


def test_decode_implementation_is_bound_per_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("vllm_ascend")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backend import AttentionType

    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.v1.attention.backends.ascend import cascade, xattention
    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionBackend

    auto = VllmConfig()
    explicit = VllmConfig(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "cascade"}}}
    )
    monkeypatch.setattr(beam_ops, "is_available", lambda: True)
    monkeypatch.setattr(xattention, "is_available", lambda: True)
    impl_cls = AscendBeamAttentionBackend.get_impl_cls()
    params = (2, 128, 128**-0.5, 1, None, None, "auto", None, AttentionType.DECODER, None)
    with set_current_vllm_config(auto):
        first = impl_cls(*params)
    assert (first.decode_mode, first._ops) == ("xllm", xattention)

    with set_current_vllm_config(explicit):
        second = impl_cls(*params)
    assert (second.decode_mode, second._ops) == ("cascade", cascade)
    assert (first.decode_mode, first._ops) == ("xllm", xattention)

    # Later layers of the first engine reuse its resolved mode.
    monkeypatch.setattr(beam_ops, "is_available", lambda: False)
    with set_current_vllm_config(auto):
        next_layer = impl_cls(*params)
    assert (next_layer.decode_mode, next_layer._ops) == ("xllm", xattention)
    assert (second.decode_mode, second._ops) == ("cascade", cascade)
