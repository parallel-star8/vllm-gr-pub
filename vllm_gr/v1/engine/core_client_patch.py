# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install atomic GR session transport and frontend lifecycle adapters."""

from functools import wraps
from inspect import signature
from typing import Any

from vllm.v1.engine.core_client import EngineCoreClient

from vllm_gr.v1.engine.beam_session_client import (
    _FRONTEND_NATIVE,
    async_llm_add_request,
    llm_engine_add_request,
)
from vllm_gr.v1.engine.core import has_gr_config
from vllm_gr.v1.engine.core_client import GRInprocClient
from vllm_gr.v1.engine.core_client import inproc_engine_failure as inproc_engine_failure

_native_make_client = EngineCoreClient.make_client
_client_signature = signature(_native_make_client)


@wraps(_native_make_client)
def _make_client(*args: Any, **kwargs: Any) -> EngineCoreClient:
    """Intercept only synchronous, in-process GR. Preserve native MP arguments."""
    bound = _client_signature.bind(*args, **kwargs)
    bound.apply_defaults()
    params = bound.arguments
    if not params["multiprocess_mode"] and not params["asyncio_mode"]:
        config = params["vllm_config"]
        if has_gr_config(config):
            # Legacy vendor clients still call the stats flag log_stats.
            stats = params["collect_stats"] if "collect_stats" in params else params["log_stats"]
            return GRInprocClient(config, params["executor_class"], stats)
    return _native_make_client(*args, **kwargs)


def apply_engine_client_patches() -> None:
    """Route in-process GR at creation and retain native multiprocess clients."""
    factory = vars(EngineCoreClient).get("make_client")
    if not isinstance(factory, staticmethod) or factory.__func__ not in (
        _native_make_client,
        _make_client,
    ):
        raise RuntimeError("Unexpected EngineCoreClient.make_client override")
    if factory.__func__ is _native_make_client:
        EngineCoreClient.make_client = staticmethod(_make_client)


def apply_async_llm_patches() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.output_processor import install_beam_queue_accounting

    install_beam_queue_accounting()
    for owner, name, key, patched in (
        (LLMEngine, "add_request", "llm_engine_add_request", llm_engine_add_request),
        (AsyncLLM, "_add_request", "async_llm_add_request", async_llm_add_request),
    ):
        native = getattr(owner, name)
        if native is not patched:
            _FRONTEND_NATIVE[key] = native
            setattr(owner, name, patched)


def apply_gr_session_patches() -> None:
    """Install GR transport in the frontend, including in-process engines."""
    from vllm_gr.v1.engine.wire import check_gr_wire_values

    check_gr_wire_values()
    apply_engine_client_patches()
    apply_async_llm_patches()


def validate_engine_clients_patch() -> str | None:
    factory = vars(EngineCoreClient).get("make_client")
    valid = isinstance(factory, staticmethod) and factory.__func__ is _make_client
    return None if valid else "EngineCoreClient.make_client is not installed"


def validate_async_llm_patch() -> str | None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    valid = (
        getattr(LLMEngine, "add_request", None) is llm_engine_add_request
        and getattr(AsyncLLM, "_add_request", None) is async_llm_add_request
    )
    return None if valid else "GR frontend lifecycle methods are not fully installed"
