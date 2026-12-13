# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Explicit native construction hooks for owned GR Core classes."""

from __future__ import annotations

from typing import Any

from vllm.v1.engine import utils as native_utils
from vllm.v1.engine.core_client import AsyncMPClient, EngineCoreClient

from vllm_gr.config.core import uses_gr_core, validate_gr_core_runtime
from vllm_gr.v1.engine.process import GRCoreEngineProcManager

_native_make_client = EngineCoreClient.make_client
_native_make_async_mp_client = EngineCoreClient.make_async_mp_client


def make_client(
    multiprocess_mode: bool,
    asyncio_mode: bool,
    vllm_config: Any,
    executor_class: Any,
    log_stats: bool,
    renderer: Any = None,
) -> EngineCoreClient:
    if uses_gr_core(vllm_config):
        validate_gr_core_runtime(vllm_config)
        if not multiprocess_mode and not asyncio_mode:
            from vllm_gr.v1.engine.core_client import GRInprocClient

            return GRInprocClient(vllm_config, executor_class, log_stats)
    return _native_make_client(
        multiprocess_mode, asyncio_mode, vllm_config, executor_class, log_stats, renderer
    )


def make_async_mp_client(
    vllm_config: Any,
    executor_class: Any,
    log_stats: bool,
    client_addresses: dict[str, Any] | None = None,
    client_count: int = 1,
    client_index: int = 0,
    renderer: Any = None,
) -> AsyncMPClient:
    # AsyncLLM calls this factory directly, bypassing make_client.
    validate_gr_core_runtime(vllm_config)
    return _native_make_async_mp_client(
        vllm_config,
        executor_class,
        log_stats,
        client_addresses,
        client_count,
        client_index,
        renderer,
    )


def install_gr_core_factories() -> None:
    # Construction and readiness isinstance checks live in this exact module.
    # Native Core and scheduler class bindings remain untouched.
    native_utils.CoreEngineProcManager = GRCoreEngineProcManager  # type: ignore[misc]
    EngineCoreClient.make_client = staticmethod(make_client)  # type: ignore[method-assign]
    EngineCoreClient.make_async_mp_client = staticmethod(make_async_mp_client)  # type: ignore[method-assign]


def validate_gr_core_factories() -> str | None:
    valid = (
        native_utils.CoreEngineProcManager is GRCoreEngineProcManager
        and EngineCoreClient.make_client is make_client
        and EngineCoreClient.make_async_mp_client is make_async_mp_client
    )
    return None if valid else "GR Core construction hooks are incomplete"
