# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Select an engine-local asynchronous scheduler for Beam engines."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.execution import (
    validate_gr_core_backend,
    validate_gr_execution_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

GR_ASYNC_SCHEDULER = "vllm_gr.v1.core.sched.gr_scheduler.GRAsyncScheduler"


def select_gr_scheduler(config: VllmConfig) -> None:
    """Preserve native defaults outside Beam and reject unsupported Beam policies."""
    gr = GRConfig.from_vllm_config(config)
    if gr.beam_max_width is None:
        if gr.attention_backend is GRAttentionBackend.CUSTOM:
            validate_gr_core_backend(config)
        return
    validate_gr_execution_config(config)

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler

    scheduler = config.scheduler_config
    try:
        selected = scheduler.get_scheduler_cls()
    except (ImportError, AttributeError) as exc:
        raise ValueError(
            f"Cannot resolve {scheduler.scheduler_cls!r}. GR Beam requires the standard "
            "vLLM AsyncScheduler or a platform-provided GR composition. "
            "Disable the custom scheduler policy or run without Beam."
        ) from exc
    if selected is AsyncScheduler or selected is GRAsyncScheduler:
        path = GR_ASYNC_SCHEDULER
    else:
        path = _platform_scheduler_path(selected)

    if scheduler.scheduler_cls != path:
        # Other engines may share the caller's SchedulerConfig.
        beam_scheduler = copy(scheduler)
        beam_scheduler.scheduler_cls = path
        config.scheduler_config = beam_scheduler


def _platform_scheduler_path(selected: type) -> str:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin

    platform = get_current_gr_platform(required=False)
    target = platform.get_gr_scheduler_cls(selected)
    if target is None:
        raise ValueError(
            f"GR Beam requires the standard vLLM AsyncScheduler or a platform-provided GR "
            f"composition, got {selected!r}. Disable the custom scheduler policy or run without Beam."
        )

    # Require the GR entry point and preserve the vendor pass reached via super().
    if (
        not isinstance(target, type)
        or len(target.__bases__) != 2
        or target.__bases__[0] is not GRSchedulerMixin
        or selected not in (target, target.__bases__[1])
        or getattr(target, "schedule", None) is not GRSchedulerMixin.schedule
    ):
        raise ValueError(f"Invalid GR scheduler composition {target!r} for {selected!r}")

    path = f"{target.__module__}.{target.__qualname__}"
    try:
        resolved = resolve_obj_by_qualname(path)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import platform GR scheduler {path!r}") from exc
    if resolved is not target:
        raise ValueError(f"Platform GR scheduler {path!r} does not resolve to {target!r}")
    return path
