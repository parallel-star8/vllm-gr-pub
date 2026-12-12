# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from typing import Any

import torch

from vllm_gr.config.models import deployment_for
from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head


def supported_projection_parts(runner: Any) -> tuple[Any, Any] | None:
    """Check model eligibility before allocating optional device tables."""
    settings = deployment_for(getattr(runner, "vllm_config", None))
    if not settings.npu_stage_lm_head:
        return None
    config = getattr(runner, "vllm_config", None)
    parallel = getattr(config, "parallel_config", None)
    if (
        getattr(parallel, "tensor_parallel_size", 1) != 1
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(runner, "lora_config", None)
        or getattr(config, "lora_config", None)
        or getattr(runner, "speculative_config", None) is not None
        or getattr(config, "speculative_config", None) is not None
    ):
        return None
    model = getattr(runner, "model", None)
    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not is_supported_unquantized_lm_head(lm_head)
    ):
        return None
    bias = getattr(lm_head, "bias", None)
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.ndim != 1
        or bias.shape[0] != weight.shape[0]
        or bias.dtype != weight.dtype
        or bias.device != weight.device
    ):
        return None
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    modules = getattr(model, "modules", None)
    if not callable(modules):
        return None
    processors = tuple(module for module in modules() if isinstance(module, LogitsProcessor))
    if len(processors) != 1:
        return None
    return lm_head, processors[0]
