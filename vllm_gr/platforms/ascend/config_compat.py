# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt native Ascend configuration validation at process startup."""

import sys
from functools import wraps
from typing import Any


def install_ascend_config_filter() -> None:
    """Filter GR keys only during native Ascend configuration validation.

    EngineCore and NPUWorker both initialize the Ascend config. Keep their
    VllmConfig identity (used by the native config cache) and restore its
    original mapping after each synchronous call, including failures. GR
    parsing and serialization then use the same config on every platform.
    """
    import vllm_ascend.ascend_config as ascend_config_mod

    from vllm_gr.config.parser import BACKEND_TRANSPORT_KEYS, GR_CONFIG_KEY

    current = ascend_config_mod.init_ascend_config
    if getattr(current, "_vllm_gr_sanitized", False) is True:
        sanitized = current
        original = current.__wrapped__
    else:
        original = current

        @wraps(original)
        def _patched_init_ascend_config(vllm_config: Any) -> Any:
            additional = getattr(vllm_config, "additional_config", None)
            if not isinstance(additional, dict):
                return original(vllm_config)
            filtered = {
                key: value
                for key, value in additional.items()
                if key != GR_CONFIG_KEY and key not in BACKEND_TRANSPORT_KEYS
            }
            if len(filtered) == len(additional):
                return original(vllm_config)
            vllm_config.additional_config = filtered
            try:
                return original(vllm_config)
            finally:
                vllm_config.additional_config = additional

        _patched_init_ascend_config._vllm_gr_sanitized = True  # type: ignore[attr-defined]
        sanitized = _patched_init_ascend_config
        ascend_config_mod.init_ascend_config = sanitized

    # Modules imported later bind the patched function via their
    # `from vllm_ascend.ascend_config import init_ascend_config`; only update
    # module-global bindings that point to the original, even if a previous
    # installation already wrapped the definition in ascend_config.
    for module_name in (
        "vllm_ascend.patch.platform.patch_engine_core",
        "vllm_ascend.worker.worker",
        "vllm_ascend.platform",
    ):
        mod = sys.modules.get(module_name)
        if mod is not None and getattr(mod, "init_ascend_config", None) is original:
            setattr(mod, "init_ascend_config", sanitized)
