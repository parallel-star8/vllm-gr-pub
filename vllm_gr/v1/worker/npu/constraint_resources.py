# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend-owned constraint construction and model projection lifetime."""

from typing import Any

from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec, GRConfig
from vllm_gr.v1.worker.model_runner_patch import load_default_constraint_backend


def load_constraint_backend(runner: Any, config: ConstraintTableSpec, *, max_rows: int) -> Any:
    gr = GRConfig.from_vllm_config(runner.vllm_config)
    options = {}
    if (
        config.backend in (ConstraintBackendKind.NPU, ConstraintBackendKind.AUTO)
        and gr.beam_max_width is not None
        and gr.beam_max_decode_steps <= 3
    ):
        from .stage_projection import can_install_npu_stage_projection

        # Check the loaded model before allocating compact tables.
        if can_install_npu_stage_projection(runner):
            options["enable_npu_stage_vocab"] = True
            options["stage_lm_head"] = gr.deployment.npu_stage_lm_head
    return load_default_constraint_backend(runner, config, max_rows=max_rows, **options)


def prepare_constraint_backend(runner: Any, backend: Any) -> None:
    if (
        backend.info.backend is ConstraintBackendKind.NPU
        and getattr(backend, "stage_vocab", None) is not None
    ):
        from .stage_projection import install_npu_stage_projection

        projection = install_npu_stage_projection(runner, backend)
        if projection is not None:
            runner._gr_npu_stage_projection = projection
            runner.model_memory_usage += projection.device_memory_bytes


def close_constraint_resources(runner: Any) -> None:
    projection = getattr(runner, "_gr_npu_stage_projection", None)
    runner._gr_npu_stage_projection = None
    runner._gr_npu_sid_stage_vocab = None
    if projection is not None:
        projection.close()
