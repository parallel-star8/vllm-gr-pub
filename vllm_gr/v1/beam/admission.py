# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Portable Beam admission limits and checks shared by frontends and EngineCore."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm_gr.config import GRConfig
from vllm_gr.config.models import (
    CONSTRAINT_TABLE_MAX_DECODE_STEPS,
    SUPPORTED_BEAM_BATCH_SIZES,
    ConstraintMode,
    configured_constraint_mode,
    runtime_constraint_table,
)
from vllm_gr.platforms.errors import GRDeviceRequestError, UnsupportedBackendError

if TYPE_CHECKING:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchParams, BeamBatchRequest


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


def validate_gr_generation_budget(gr_config: GRConfig, max_tokens: int) -> None:
    """Fix constrained SID length to table depth; otherwise bound it by capacity."""
    table = runtime_constraint_table(gr_config)
    if table is not None and table.enabled and max_tokens != CONSTRAINT_TABLE_MAX_DECODE_STEPS:
        raise ValueError(
            f"effective generation length {max_tokens} must equal {table.format} depth "
            f"({CONSTRAINT_TABLE_MAX_DECODE_STEPS})"
        )
    if max_tokens > gr_config.beam_max_decode_steps:
        raise ValueError(
            f"Decode steps {max_tokens} exceed runtime limit {gr_config.beam_max_decode_steps}"
        )


def validate_gr_batch_size(gr_config: GRConfig, count: int) -> None:
    """Apply the engine's exact prompt counts on every backend, even with graphs off."""
    sizes = gr_config.deployment.beam_batch_sizes
    if count not in sizes:
        raise ValueError(
            f"Beam batch size {count} is not in gr.beam_batch_sizes={list(sizes)}. "
            "List every required prompt count explicitly at startup."
        )


def decode_budget_error(
    limits: BeamLimits,
    *,
    batch_size: int,
    steps: int,
    beam_width: int,
    dynamic_beam_widths: Sequence[int] | None,
) -> str | None:
    """Check the resolved request's peak Decode input rows for HTTP and EngineCore."""
    budget = limits.max_decode_rows
    if budget is None or steps <= 1:
        return None
    # Prefill produces the first winners. Each remaining invocation consumes
    # the preceding stage's winners; the final output is never a model input.
    input_width = beam_width if dynamic_beam_widths is None else max(dynamic_beam_widths[:-1])
    physical_tokens = batch_size * input_width
    if physical_tokens > budget:
        device = limits.device_type.upper() if limits.device_type else "Native"
        return (
            f"{device} Beam Decode requires {physical_tokens} physical tokens "
            f"(batch_size={batch_size} * peak_input_width={input_width}), "
            f"exceeding max_num_batched_tokens={budget}; increase the token budget "
            "or reduce the batch size or Decode input widths"
        )
    return None


def validate_beam_batch(request: BeamBatchRequest, limits: BeamLimits) -> None:
    params = request.beam_params
    error = decode_budget_error(
        limits,
        batch_size=len(request.items),
        steps=params.max_tokens,
        beam_width=params.beam_width,
        dynamic_beam_widths=params.dynamic_beam_widths,
    )
    if error is not None:
        raise ValueError(error)


def validate_gr_device_config(
    config: Any,
    request: BeamBatchRequest | None = None,
    *,
    platform_validator: Callable[[BeamBatchRequest], None] | None = None,
) -> None:
    """Check execution support without importing a device runtime."""
    limits = beam_limits(config)
    gr = GRConfig.from_vllm_config(config)
    if gr.beam_sid_stage_vocab and not limits.supports_sid_stage_vocab:
        raise ValueError("The admitted GR platform does not support beam.sid_stage_vocab")
    if platform_validator is not None and request is not None:
        # Worker readiness already bound the engine's active platform.
        platform_validator(request)
    else:
        from vllm_gr.platforms import get_current_gr_platform

        try:
            platform = get_current_gr_platform()
        except UnsupportedBackendError:
            platform = None
        same_platform = (
            platform is not None
            and limits.platform_class
            == f"{type(platform).__module__}.{type(platform).__qualname__}"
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


def active_sequence_limit(scheduler_config: Any, *, default: int) -> int:
    """Resolve the native Scheduler admission limit from its configuration."""
    active = getattr(scheduler_config, "max_num_active_seqs", None)
    if active is not None:
        return active
    return getattr(scheduler_config, "max_num_seqs", default)


def beam_execution_batch_limit(scheduler_config: Any) -> int:
    """Return the scheduler and protocol ceiling. Admission also requires an allowed size."""
    protocol_limit = max(SUPPORTED_BEAM_BATCH_SIZES)
    return min(protocol_limit, active_sequence_limit(scheduler_config, default=protocol_limit))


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


def _reject_candidate_width_below_dynamic_schedule(
    gr_config: Any,
    params: BeamBatchParams,
) -> None:
    """A configured K must cover every dynamic stage width.

    An explicit request-level ``per_parent_beam_widths`` schedule takes
    precedence over the configured scalar and is validated on its own.

    K is forwarded to every stage, so each stage samples K candidates per
    parent and keeps its own ``output_width``: ``K=4`` with ``(2, 2, 2)`` runs
    TopK=4 and retains 2.  The one unsupported combination is a stage that
    retains more beams than its parents supply candidates.  This reads the
    *configured* K so the rejection is a request-level error at admission
    instead of a contract failure deep in the worker.  Leaving K unset keeps
    dynamic Beam widths working exactly as before.
    """

    if params.per_parent_beam_widths is not None:
        return
    widths = params.dynamic_beam_widths
    if widths is None:
        return
    configured = gr_config.beam_candidate_width
    if configured is None:
        return
    for index, width in enumerate(widths):
        if width > configured:
            raise ValueError(
                f"vllm-gr gr.candidate_width={configured} is below "
                f"dynamic_beam_widths[{index}]={width}: each parent must supply at "
                "least as many candidates as the stage retains"
            )


def validate_gr_submission_route(request: BeamBatchRequest, config: Any) -> None:
    """Reject locally before registering a route or sending a GR-only message."""
    from vllm_gr.config.execution import require_beam_config, validate_gr_core_backend
    from vllm_gr.v1.beam.batch_contracts import (
        GRLocalAdmissionError,
        validate_gr_batch_routing,
    )

    try:
        parallel = getattr(config, "parallel_config", None)
        validate_gr_batch_routing(request, parallel_config=parallel)
        require_beam_config(config)
        validate_gr_core_backend(config)
        # Beam frames bypass native DP load balancing and its per-request abort map.
        if getattr(parallel, "data_parallel_size", 1) != 1:
            raise ValueError("GR Beam requires data_parallel_size=1")
    except ValueError as exc:
        raise GRLocalAdmissionError(str(exc)) from exc


def validate_gr_request(
    request: BeamBatchRequest, *, config: Any = None, trie_count: int | None = None
) -> None:
    """Enforce the same deployment limits at the frontend and on direct Core submissions."""
    from vllm_gr.v1.beam.batch_contracts import validate_gr_batch_routing
    from vllm_gr.v1.beam.dispatch import validate_dispatch_request

    validate_dispatch_request(request, trie_count=trie_count)
    validate_gr_batch_routing(request, parallel_config=getattr(config, "parallel_config", None))
    if config is not None:
        gr_config = GRConfig.from_vllm_config(config)
        validate_gr_batch_size(gr_config, len(request.items))
        validate_gr_generation_budget(gr_config, request.beam_params.max_tokens)
        _reject_candidate_width_below_dynamic_schedule(gr_config, request.beam_params)
        validate_decode_token_budget(request, config)
