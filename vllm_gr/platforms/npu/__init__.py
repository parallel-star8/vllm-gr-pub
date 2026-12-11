# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM platform plugin for the independent Ascend backend."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def register() -> str | None:
    """Discover an explicitly selected NPU without binding a device."""
    if "vllm_gr_ascend" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return None
    try:
        import torch_npu  # noqa: F401 - registers torch.npu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_npu":
            return None
        raise

    import torch

    if torch.npu.device_count() > 0:
        return "vllm_gr.platforms.npu.platform.AscendPlatform"
    return None


def require_v2_model_runner(config: VllmConfig) -> None:
    """The native Ascend worker only implements the model-runner V2 protocol."""
    value = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if getattr(config, "use_v2_model_runner", True) is False or (
        value is not None and value.strip().lower() in ("0", "false", "no", "off", "")
    ):
        raise ValueError("Ascend requires ModelRunner V2; unset VLLM_USE_V2_MODEL_RUNNER")
