# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install atomic GR session transport and frontend lifecycle adapters."""

from functools import wraps
from inspect import signature
from typing import Any

from vllm.v1.engine.core_client import AsyncMPClient, EngineCoreClient, SyncMPClient

from vllm_gr.v1.engine.beam_session_client import (
    _FRONTEND_NATIVE,
    async_llm_add_request,
    llm_engine_add_request,
)
from vllm_gr.v1.engine.core import has_gr_config
from vllm_gr.v1.engine.core_client import (
    GRInprocClient,
)
from vllm_gr.v1.engine.core_client import inproc_engine_failure as inproc_engine_failure
from vllm_gr.v1.engine.core_client import (
    submit_gr_session_async,
    sync_mp_submit_gr_session,
)
from vllm_gr.v1.engine.output_processor import make_patched_process_outputs


def apply_request_type_patches() -> None:
    from vllm_gr.v1.engine.wire import register_engine_core_request_types

    register_engine_core_request_types()


_native_make_client = EngineCoreClient.make_client
_client_signature = signature(_native_make_client)


@wraps(_native_make_client)
def _make_client(*args: Any, **kwargs: Any) -> EngineCoreClient:
    """Intercept only synchronous, in-process GR. Preserve native MP arguments."""
    params = _client_signature.bind(*args, **kwargs).arguments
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
    AsyncMPClient.submit_gr_session_async = submit_gr_session_async
    SyncMPClient.submit_gr_session = sync_mp_submit_gr_session


def apply_async_llm_patches() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    from vllm_gr.v1.engine.beam_session_client import install_gr_frontend_methods

    OutputProcessor.process_outputs = make_patched_process_outputs(OutputProcessor.process_outputs)
    install_gr_frontend_methods(LLMEngine, AsyncLLM)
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
    apply_request_type_patches()
    apply_engine_client_patches()
    apply_async_llm_patches()


def validate_engine_clients_patch() -> str | None:
    factory = vars(EngineCoreClient).get("make_client")
    valid = (
        isinstance(factory, staticmethod)
        and factory.__func__ is _make_client
        and getattr(AsyncMPClient, "submit_gr_session_async", None) is submit_gr_session_async
        and getattr(SyncMPClient, "submit_gr_session", None) is sync_mp_submit_gr_session
    )
    return None if valid else "EngineCore client methods are not fully installed"


def validate_async_llm_patch() -> str | None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    from vllm_gr.v1.engine import beam_session_client
    from vllm_gr.v1.engine.output_processor import _PROCESS_OUTPUTS_PATCH_MARKER

    valid = (
        bool(getattr(OutputProcessor.process_outputs, _PROCESS_OUTPUTS_PATCH_MARKER, False))
        and getattr(LLMEngine, "add_request", None) is llm_engine_add_request
        and getattr(AsyncLLM, "_add_request", None) is async_llm_add_request
    )
    for cls, suffix in ((LLMEngine, "sync"), (AsyncLLM, "async")):
        for operation in ("submit", "wait", "abort", "release"):
            name = f"{operation}_gr_session"
            valid = valid and getattr(cls, name, None) is getattr(
                beam_session_client, f"{name}_{suffix}"
            )
    return None if valid else "GR frontend lifecycle methods are not fully installed"
