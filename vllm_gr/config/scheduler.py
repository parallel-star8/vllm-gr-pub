# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Select importable GR scheduler classes without changing native classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_gr.config import GRConfig
from vllm_gr.config.execution import validate_gr_execution_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig

GR_ASYNC_SCHEDULER = "vllm_gr.v1.core.sched.gr_scheduler.GRAsyncScheduler"
_NATIVE_ASYNC_SCHEDULER = "vllm.v1.core.sched.async_scheduler.AsyncScheduler"
_ASCEND_COMPOSITIONS = {
    "vllm_ascend.core.batch_job_aware_scheduler.BatchJobAwareAsyncScheduler": "vllm_gr.v1.core.sched.ascend_scheduler.GRBatchJobAwareAsyncScheduler",
    "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstAsyncScheduler": "vllm_gr.v1.core.sched.ascend_scheduler.GRShortRequestFirstAsyncScheduler",
}


def select_gr_scheduler(config: VllmConfig) -> None:
    """Resolve the scheduler after native platform configuration has completed."""
    if GRConfig.from_vllm_config(config).beam_max_width is None:
        return
    validate_gr_execution_config(config)
    scheduler = config.scheduler_config
    selected = scheduler.scheduler_cls
    if selected is None:
        selected = _NATIVE_ASYNC_SCHEDULER
    elif not isinstance(selected, str):
        selected = f"{selected.__module__}.{selected.__qualname__}"
    if selected in (_NATIVE_ASYNC_SCHEDULER, GR_ASYNC_SCHEDULER):
        scheduler.scheduler_cls = GR_ASYNC_SCHEDULER
        return
    if selected in _ASCEND_COMPOSITIONS:
        scheduler.scheduler_cls = _ASCEND_COMPOSITIONS[selected]
        return
    if selected in _ASCEND_COMPOSITIONS.values():
        return
    if selected.startswith(
        ("vllm_ascend.core.dyntra_lb_scheduler.", "vllm_ascend.core.recompute_scheduler.")
    ):
        raise ValueError(
            f"GR cannot compose {selected!r}: DyntraLB/Recompute requires "
            "kv_role=kv_consumer (DyntraLB also requires DP > 1), while GR "
            "does not support kv_transfer_config or data parallel execution"
        )
    raise ValueError(
        f"GR scheduler {selected!r} has no registered atomic-admission composition; "
        "its KV allocation, cache and waiting-queue policies must be covered"
    )
