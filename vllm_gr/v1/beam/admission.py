# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Portable Beam admission limits and checks shared by frontends and EngineCore."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_gr.config import GRConfig
from vllm_gr.config.models import (
    ConstraintMode,
    configured_constraint_mode,
    runtime_constraint_table,
)
from vllm_gr.platforms.errors import GRDeviceRequestError, UnsupportedBackendError

if TYPE_CHECKING:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest


@dataclass(frozen=True, slots=True)
class BeamLimits:
    """Hardware placement and the native runner's Decode row budget."""

    device_type: str | None
    max_decode_rows: int | None
    retain_candidate_widths: bool
    constraint_backend: str | None
    runner_generation: str
    local_kv_heads: int | None
    head_size: int | None
    platform_class: str | None = None
    supports_unconstrained: bool = False
    supports_dynamic_width: bool = False
    supports_sid_stage_vocab: bool = False

    def uses_retained_widths(self, config: Any) -> bool:
        options = config.deployment
        return (
            self.retain_candidate_widths
            and options.candidate_width is not None
            and options.candidate_width == options.beam_width
        )

    def __post_init__(self) -> None:
        if self.device_type is not None and not isinstance(self.device_type, str):
            raise ValueError("Invalid Beam admission device_type")
        if type(self.retain_candidate_widths) is not bool:
            raise ValueError("Invalid Beam admission retain_candidate_widths")
        if self.constraint_backend is not None and not isinstance(self.constraint_backend, str):
            raise ValueError("Invalid Beam admission constraint_backend")
        if (
            type(self.supports_unconstrained) is not bool
            or type(self.supports_dynamic_width) is not bool
            or type(self.supports_sid_stage_vocab) is not bool
        ):
            raise ValueError("Invalid Beam admission capabilities")
        if self.runner_generation not in ("v1", "v2"):
            raise ValueError("Invalid Beam admission runner_generation")
        budget = self.max_decode_rows
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Invalid Beam admission max_decode_rows")


def beam_limits(config: Any, *, platform: Any = None) -> BeamLimits:
    additional = getattr(config, "additional_config", None) or {}
    fields = additional.get("vllm_gr_limits")
    if fields is not None:
        return BeamLimits(**fields)
    # Local pre-admission callers use the selected integration. Remote frontends
    # carry the published snapshot above and do not need a hardware plugin.
    from vllm_gr.platforms import get_current_gr_platform

    if platform is None:
        platform = get_current_gr_platform()
    return platform.get_beam_limits(config)


def validate_beam_batch(request: BeamBatchRequest, limits: BeamLimits) -> None:
    """Check the peak number of input rows across Decode stages."""
    budget = limits.max_decode_rows
    if budget is None or request.beam_params.max_tokens == 1:
        return
    params = request.beam_params
    # Prefill produces the first winners. Each remaining invocation consumes
    # the preceding stage's winners; the final output is never a model input.
    input_width = (
        params.beam_width
        if params.dynamic_beam_widths is None
        else max(params.dynamic_beam_widths[:-1])
    )
    physical_tokens = len(request.items) * input_width
    if physical_tokens > budget:
        device = limits.device_type.upper() if limits.device_type else "Native"
        raise ValueError(
            f"{device} Beam Decode requires {physical_tokens} physical tokens "
            f"(batch_size={len(request.items)} * peak_input_width={input_width}), "
            f"exceeding max_num_batched_tokens={budget}; increase the token budget "
            "or reduce the batch size or Decode input widths"
        )


def validate_gr_device_config(config: Any, request: BeamBatchRequest | None = None) -> None:
    """Check execution support without importing a device runtime."""
    limits = beam_limits(config)
    gr = GRConfig.from_vllm_config(config)
    if gr.beam_sid_stage_vocab and not limits.supports_sid_stage_vocab:
        raise ValueError("The admitted GR platform does not support beam.sid_stage_vocab")
    from vllm_gr.platforms import get_current_gr_platform

    try:
        platform = get_current_gr_platform()
    except UnsupportedBackendError:
        platform = None
    same_platform = (
        platform is not None
        and limits.platform_class == f"{type(platform).__module__}.{type(platform).__qualname__}"
    )
    if same_platform and platform is not None:
        platform.validate_gr_request(config, request)
    if configured_constraint_mode(gr) is ConstraintMode.NONE and not limits.supports_unconstrained:
        raise ValueError("The admitted GR platform does not support unconstrained beam_search")
    if (
        not limits.supports_dynamic_width
        and request is not None
        and (
            request.beam_params.dynamic_beam_widths is not None
            or request.output_options.num_return_sequences != request.beam_params.beam_width
        )
    ):
        raise GRDeviceRequestError("The admitted GR platform does not support dynamic Beam widths")


def engine_request_validator(config: Any) -> Callable[[BeamBatchRequest], None] | None:
    """Bind the installed platform's optional check once during EngineCore startup."""
    from vllm_gr.platforms import get_current_gr_platform

    return partial(get_current_gr_platform().validate_gr_request, config)


def validate_decode_token_budget(request: BeamBatchRequest, config: Any) -> None:
    validate_beam_batch(request, beam_limits(config))


def decode_batch_capacity(config: Any, beam_width: int) -> int | None:
    """Return the physical Decode batch cap used for frontend grouping."""
    budget = beam_limits(config).max_decode_rows
    return budget // beam_width if budget is not None else None


def validate_dynamic_width_support(config: Any) -> None:
    if not beam_limits(config).supports_dynamic_width:
        raise ValueError(
            "The admitted GR platform does not support dynamic_beam_widths or result_width"
        )


def validate_frontend_constraint_mode(
    config: Any, gr_config: GRConfig, catalog_strategy: str | None
) -> None:
    limits = beam_limits(config)
    if configured_constraint_mode(gr_config) is ConstraintMode.NONE:
        if not limits.supports_unconstrained:
            raise ValueError("The admitted GR platform does not support unconstrained beam_search")
        return

    table = runtime_constraint_table(gr_config)
    backend = limits.constraint_backend
    if backend is None:
        raise ValueError("The admitted GR platform does not support a canonical constraint table")
    if table is None or not table.enabled or table.backend.value != backend:
        raise ValueError(
            f"beam_search requires an enabled canonical {backend.upper()} constraint table"
        )
    if catalog_strategy is not None:
        raise ValueError("catalog_strategy is not applicable to the constraint_table backend")
