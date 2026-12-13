# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Select GR Core ownership before constructing a native executor."""

from __future__ import annotations

from typing import Any

from vllm_gr.config import GRAttentionBackend, GRConfig


def uses_gr_core(config: Any) -> bool:
    gr = GRConfig.from_vllm_config(config)
    return gr.beam_max_width is not None or gr.attention_backend is GRAttentionBackend.CUSTOM


def validate_gr_core_runtime(config: Any) -> None:
    if not uses_gr_core(config):
        return
    from packaging.version import Version

    from vllm_gr.platforms.compat import installed_version

    version = installed_version("vllm")
    if version is None or Version(version).release[:2] != (0, 34):
        raise ValueError(
            f"GR Core scheduling requires the vLLM 0.34 runtime APIs; found {version}. "
            "Upgrade older vendor runtimes before enabling GR execution."
        )
    parallel = config.parallel_config
    if getattr(parallel, "data_parallel_size", 1) != 1:
        raise ValueError("GR Core scheduling does not support data parallel EngineCore processes")
    if (
        getattr(parallel, "use_ray", False)
        or getattr(parallel, "distributed_executor_backend", None) == "ray"
    ):
        raise ValueError("GR Core scheduling does not support Ray engine processes")
