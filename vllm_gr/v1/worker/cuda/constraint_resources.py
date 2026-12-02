# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA model projection resources for canonical constrained sampling."""

from typing import Any

from vllm.logger import init_logger

from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.v1.worker.model_runner_patch import (
    _runner_vocab_size,
    load_default_constraint_backend,
)

logger = init_logger(__name__)


def load_constraint_backend(runner: Any, config: ConstraintTableSpec, *, max_rows: int) -> Any:
    backend = load_default_constraint_backend(runner, config, max_rows=max_rows)
    parallel = getattr(runner.vllm_config, "parallel_config", None)
    if (
        backend is not None
        and backend.info.backend is ConstraintBackendKind.CUDA
        and getattr(parallel, "tensor_parallel_size", 1) != 1
    ):
        # Initial and replacement tables must preserve the native TP collective.
        backend.vocab_slice = None
        logger.info(
            "vllm-gr: canonical CUDA vocabulary slicing disabled for TP>1; "
            "using full-vocabulary projection"
        )
    return backend


def prepare_constraint_backend(runner: Any, backend: Any) -> None:
    if backend.info.backend is not ConstraintBackendKind.CUDA:
        return
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    window = backend.vocab_slice
    if window == (0, _runner_vocab_size(runner)):
        window = None
    processors = tuple(
        module for module in runner.model.modules() if isinstance(module, LogitsProcessor)
    )
    # Register before mutation so partial preparation remains closeable.
    runner._gr_vocab_slice_processors = processors
    for processor in processors:
        processor._gr_vocab_slice = window


def close_constraint_resources(runner: Any) -> None:
    processors = getattr(runner, "_gr_vocab_slice_processors", ())
    runner._gr_vocab_slice_processors = ()
    for processor in processors:
        processor._gr_vocab_slice = None
