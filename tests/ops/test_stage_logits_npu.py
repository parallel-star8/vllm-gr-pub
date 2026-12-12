# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU doubles and NPU device coverage for the instance-local projection hook."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from tests.helpers.gr_config import set_deployment
from tests.helpers.npu import require_npu
from vllm_gr.v1.worker.npu.v2.candidates import ProjectedConstraintBackend
from vllm_gr.v1.worker.npu.v2.stage_projection import supported_projection_parts


def _make_logits_processor(vocab_size: int) -> LogitsProcessor:
    # vLLM 0.30 CustomOps read the current config at construction time (same
    # pattern as tests/ops/test_sliced_logits_gpu.py::_native_processor).
    with set_current_vllm_config(VllmConfig()):
        return LogitsProcessor(vocab_size)


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    # Earlier NPU integration tests register AscendLogitsProcessor as the
    # out-of-tree LogitsProcessor, and vllm-ascend 0.30 dispatches it by
    # lm_head.parallel_mode — an attribute these CPU fakes do not model.
    # Keep the wrapper-logic tests on the native processor; the Ascend
    # dispatch has its own coverage below.
    from vllm.model_executor.custom_op import op_registry_oot

    monkeypatch.delitem(op_registry_oot, "LogitsProcessor", raising=False)
    processor = _make_logits_processor(384)
    generator = torch.Generator().manual_seed(41)
    head = SimpleNamespace(
        weight=torch.randn(384, 8, generator=generator),
        bias=torch.randn(384, generator=generator),
        quant_method=UnquantizedEmbeddingMethod(),
        tp_size=1,
    )
    ids = (
        torch.tensor([17, 100, 311], dtype=torch.int64),
        torch.tensor([3, 217], dtype=torch.int64),
        torch.tensor([1, 89, 197, 321], dtype=torch.int64),
    )
    processors = [processor]
    model = SimpleNamespace(lm_head=head, modules=lambda: iter(processors))
    runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            lora_config=None,
            speculative_config=None,
        ),
        lora_config=None,
    )
    backend = SimpleNamespace(
        stage_vocab=SimpleNamespace(vocab_size=128, stage_token_ids=ids),
        info=SimpleNamespace(table_metadata=SimpleNamespace(vocab_size=384)),
    )
    ctx = SimpleNamespace(
        runner=runner,
        backend=backend,
        processor=processor,
        processors=processors,
        head=head,
        hidden=torch.arange(16, dtype=torch.float32).reshape(2, 8) / 20,
        ids=ids,
    )
    yield ctx


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "no_stage_vocab",
        "tensor_parallel",
        "pipeline_parallel",
        "lora",
        "speculative",
        "no_weight",
        "weight_rank",
        "weight_dtype",
        "quantized",
        "no_reduction",
        "bias_type",
        "bias_rank",
        "bias_size",
        "no_processor",
        "multiple_processors",
    ],
)
def test_install_rejects_unsupported_configs_without_changing_processor(
    context: Any, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = context
    original = ctx.processor._get_logits
    ctx.processor._gr_vocab_slice = (17, 12)
    if case == "disabled":
        set_deployment(ctx.runner.vllm_config, npu_stage_lm_head=False)
    elif case == "no_stage_vocab":
        ctx.backend.stage_vocab = None
    elif case == "tensor_parallel":
        ctx.runner.vllm_config.parallel_config.tensor_parallel_size = 2
    elif case == "pipeline_parallel":
        ctx.runner.vllm_config.parallel_config.pipeline_parallel_size = 2
    elif case == "lora":
        ctx.runner.lora_config = SimpleNamespace()
        ctx.runner.vllm_config.lora_config = ctx.runner.lora_config
    elif case == "speculative":
        ctx.runner.vllm_config.speculative_config = SimpleNamespace()
    elif case == "no_weight":
        ctx.head.weight = None
    elif case == "weight_rank":
        ctx.head.weight = ctx.head.weight.reshape(-1)
    elif case == "weight_dtype":
        ctx.head.weight = ctx.head.weight.to(torch.int8)
    elif case == "quantized":
        ctx.head.quant_method = SimpleNamespace()
    elif case == "no_reduction":
        ctx.backend.stage_vocab.vocab_size = 384
    elif case == "bias_type":
        ctx.head.bias = [0.0] * 384
    elif case == "bias_rank":
        ctx.head.bias = ctx.head.bias.unsqueeze(0)
    elif case == "bias_size":
        ctx.head.bias = ctx.head.bias[:8]
    elif case == "no_processor":
        ctx.processors.clear()
    elif case == "multiple_processors":
        ctx.processors.append(_make_logits_processor(384))

    if case in ("no_stage_vocab", "no_reduction"):
        wrapper = ProjectedConstraintBackend(ctx.backend, None, project=True)
        assert wrapper.stage_projection is None
    else:
        assert supported_projection_parts(ctx.runner) is None
    assert ctx.processor._get_logits == original
    assert "_get_logits" not in vars(ctx.processor)
    assert ctx.processor._gr_vocab_slice == (17, 12)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=[pytest.mark.cpu_test, pytest.mark.l1]),
        pytest.param("npu", marks=[pytest.mark.npu_test, pytest.mark.l2]),
    ],
)
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("scale,soft_cap", [(1.0, None), (0.7, None), (1.0, 13.0), (0.7, 13.0)])
def test_three_stage_projection_preserves_original_processor_semantics(
    context: Any, device: str, use_bias: bool, scale: float, soft_cap: float | None
) -> None:
    if device == "npu":
        require_npu()
    ctx = context
    head = ctx.head
    head.weight = head.weight.to(device)
    head.bias = head.bias.to(device) if use_bias else None
    ctx.processor.scale, ctx.processor.soft_cap = scale, soft_cap
    model = SimpleNamespace(lm_head=head, logits_processor=ctx.processor)
    ctx.backend.stage_vocab.stage_token_ids = tuple(t.to(device) for t in ctx.ids)
    projection = ProjectedConstraintBackend(ctx.backend, model, project=True)
    hidden = ctx.hidden.to(device)
    for update in (False, True):
        if update:
            old = projection.stage_projection
            head.weight.add_(1)
            if head.bias is not None:
                head.bias.add_(2)
            projection.refresh_stage_projection(model)
            assert old.weights == () and old.biases == ()
        expected = F.linear(hidden, head.weight, head.bias)
        if soft_cap is not None:
            expected = torch.tanh(expected / soft_cap) * soft_cap
        expected *= scale
        for stage, ids in enumerate(ctx.backend.stage_vocab.stage_token_ids):
            actual = projection.stage_projection.compute_logits(hidden, stage)
            torch.testing.assert_close(actual[:, : ids.numel()], expected.index_select(1, ids))
            assert actual[:, ids.numel() :].isneginf().all()


@pytest.mark.npu_test
@pytest.mark.l2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_stage_projection_matches_native_ascend_full_head(
    context: Any, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    require_npu()
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm_ascend.ops.vocab_parallel_embedding import (
        AscendLogitsProcessor,
        VocabParallelMode,
    )

    monkeypatch.setitem(op_registry_oot, "LogitsProcessor", AscendLogitsProcessor)
    processor = _make_logits_processor(384)
    assert isinstance(processor, AscendLogitsProcessor)
    processor.scale, processor.soft_cap = 0.7, 13.0
    head = context.head
    head.weight = head.weight.to(device="npu", dtype=dtype)
    head.bias = head.bias.to(device="npu", dtype=dtype)
    head.parallel_mode = VocabParallelMode.REPLICATED
    hidden = context.hidden.to(device="npu", dtype=dtype)
    vocab = context.backend.stage_vocab
    vocab.stage_token_ids = tuple(ids.to("npu") for ids in context.ids)
    model = SimpleNamespace(lm_head=head, logits_processor=processor)
    projection = ProjectedConstraintBackend(context.backend, model, project=True).stage_projection
    assert projection is not None

    full = processor.forward(head, hidden, head.bias)
    assert full is not None and full.shape == (2, 384) and full.dtype == dtype
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-4
    for stage, ids in enumerate(vocab.stage_token_ids):
        actual = projection.compute_logits(hidden, stage)
        assert actual.shape == (2, vocab.vocab_size) and actual.dtype == full.dtype
        torch.testing.assert_close(
            actual[:, : ids.numel()], full.index_select(1, ids), atol=tolerance, rtol=tolerance
        )
        assert actual[:, ids.numel() :].isneginf().all()
