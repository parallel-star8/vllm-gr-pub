# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install the selected GR platform at the Worker boundary.

Discovery owns selection and caching. This module owns the process-wide
platform slot, the original vendor's graph state, and attention cache fences.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.platforms.interface import Platform

logger = logging.getLogger(__name__)
_vendor_platform: Platform | None = None


def get_vendor_platform() -> Platform:
    """Return the vendor platform this process started with.

    State that vLLM caches per platform class, such as the global graph pool,
    belongs to the vendor class even after a GR platform has taken the slot.
    The vendor platform is the one recorded by
    ``install_gr_platform_on_worker``; with no GR platform installed it is
    the current platform.
    """
    if _vendor_platform is not None:
        return _vendor_platform
    import vllm.platforms as vllm_platforms

    return vllm_platforms.current_platform


def select_gr_attention_backend(vllm_config: Any) -> bool:
    """Carry the engine's Beam attention intent in the native backend field.

    ``attention_config.backend`` is part of vLLM's selector cache key, so a GR
    engine resolves attention under ``(CUSTOM, ...)`` and does not share an
    entry with engines that use automatic selection. An engine that uses the
    native ``CUSTOM`` slot has the same key; ``fence_attention_selection_cache``
    keeps the two apart. vLLM-Ascend resets the field on every ``VllmConfig``
    post-init, so the Worker writes it from the engine's own GR settings right
    before building its runner. Returns whether the engine selects Beam
    attention.

    Engine creation validates user input and raises ``ValueError``; this is
    the Worker's re-check of the configuration it receives, covering the
    global backend and ``backend_per_kind``, and raises ``RuntimeError``.
    """
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.config import GRAttentionBackend, GRConfig

    attention = getattr(vllm_config, "attention_config", None)
    if attention is None:
        return False
    if GRConfig.from_vllm_config(vllm_config).attention_backend is not GRAttentionBackend.CUSTOM:
        return False
    allowed = (None, AttentionBackendEnum.CUSTOM)
    selected = getattr(attention, "backend", None)
    conflicting = [] if selected in allowed else [repr(selected)]
    for kind, kind_backend in (getattr(attention, "backend_per_kind", None) or {}).items():
        if kind_backend not in allowed:
            conflicting.append(f"{kind}={getattr(kind_backend, 'name', kind_backend)}")
    if conflicting:
        raise RuntimeError(
            "GR settings select the CUSTOM attention backend, but the engine "
            f"configuration carries {', '.join(conflicting)}; engine creation must "
            "reject this"
        )
    attention.backend = AttentionBackendEnum.CUSTOM
    return True


def install_gr_platform_on_worker(vllm_config: Any) -> bool:
    """Serve as this worker process's platform and select its attention backend.

    ``worker_cls`` already proved this process runs a GR engine, so the
    process scope is clean. The selected GR platform must extend the vendor
    platform active in this process: every native consumer then keeps vendor
    behavior through the MRO, and the only addition reachable from vLLM is
    ``GRPlatform.get_attn_backend_cls``. Returns whether this call performed
    the replacement; a repeat call keeps the recorded vendor platform. Each
    call also fences the selector cache before this engine resolves attention.
    """
    import vllm.platforms as vllm_platforms

    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.platforms.interface import GRPlatform

    integration = get_current_gr_platform()

    global _vendor_platform
    current = vllm_platforms.current_platform
    if isinstance(current, GRPlatform):
        if _vendor_platform is None:
            # Only this function records the vendor platform before it takes
            # the slot, so a GR platform found here without that record was
            # put in place some other way and the vendor platform is unknown.
            raise RuntimeError(
                "The platform slot already holds a GR platform that was not installed "
                "by install_gr_platform_on_worker; the vendor platform it replaced is unknown"
            )
        select_gr_attention_backend(vllm_config)
        fence_attention_selection_cache()
        return False
    if not isinstance(integration, type(current)):
        raise RuntimeError(
            f"GR platform {type(integration).__module__}.{type(integration).__qualname__} "
            f"does not extend this process's platform "
            f"{type(current).__module__}.{type(current).__qualname__} "
            "and cannot take the platform slot"
        )
    # Validate engine intent before publishing process state or invalidating
    # selector entries belonging to an already running engine.
    select_gr_attention_backend(vllm_config)
    _vendor_platform = current
    vllm_platforms.current_platform = integration
    fence_attention_selection_cache()
    return True


def fence_attention_selection_cache() -> None:
    """Drop attention selections cached for other engines in this process.

    vLLM's selector cache is keyed by backend, selector configuration and
    head count, without the engine, and ``CUSTOM`` is shared between GR
    attention and separately registered native backends. An entry resolved for
    one engine must therefore not answer another: the GR Worker fences before
    its engine resolves attention, and the GR model load fences again when it
    ends. Best effort: vLLM owns the cache.
    """
    try:
        from vllm.v1.attention import selector

        selector._cached_get_attn_backend.cache_clear()
    except Exception:
        logger.debug("Could not clear the native attention cache", exc_info=True)
