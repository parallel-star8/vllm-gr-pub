# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Install atomic GR session transport and frontend lifecycle adapters."""

from vllm_gr.v1.engine.beam_session_client import (
    _FRONTEND_NATIVE,
    async_llm_add_request,
    llm_engine_add_request,
)
from vllm_gr.v1.engine.core_client import (
    submit_gr_session_async,
    sync_mp_submit_gr_session,
)
from vllm_gr.v1.engine.output_processor import make_patched_process_outputs


def apply_engine_client_patches() -> None:
    """Add atomic submission to MP clients and select owned in-process clients."""
    from vllm.v1.engine.core_client import AsyncMPClient, SyncMPClient

    from vllm_gr.v1.engine.factory import install_gr_core_factories

    AsyncMPClient.submit_gr_session_async = submit_gr_session_async
    SyncMPClient.submit_gr_session = sync_mp_submit_gr_session
    install_gr_core_factories()


def apply_async_llm_patches() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    from vllm_gr.v1.engine.beam_session_client import install_gr_frontend_methods

    OutputProcessor.process_outputs = make_patched_process_outputs(OutputProcessor.process_outputs)  # type: ignore[method-assign]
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
    apply_engine_client_patches()
    apply_async_llm_patches()


def validate_engine_clients_patch() -> str | None:
    from vllm.v1.engine.core_client import AsyncMPClient, SyncMPClient

    from vllm_gr.v1.engine.factory import validate_gr_core_factories

    valid = (
        getattr(AsyncMPClient, "submit_gr_session_async", None) is submit_gr_session_async
        and getattr(SyncMPClient, "submit_gr_session", None) is sync_mp_submit_gr_session
        and validate_gr_core_factories() is None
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
