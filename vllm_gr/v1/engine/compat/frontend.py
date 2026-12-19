# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Protect native request registrations and output routing on failure."""

from collections.abc import Callable
from typing import Any

from vllm_gr.v1.engine.compat.output_processor import (
    install_beam_queue_accounting,
    make_patched_process_outputs,
)

# Native frontend submission methods wrapped by the dead-engine rollback.
_FRONTEND_NATIVE: dict[str, Callable[..., Any]] = {}


def llm_engine_add_request(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Roll back frontend registration on a failed hand-off to EngineCore.

    Native ``LLMEngine.add_request`` registers each request (and, with n > 1,
    each child and its parent) with the output processor before handing it to
    EngineCore. A dead engine rejects the hand-off with EngineDeadError, which
    would leave the registration behind on every retry. In-process admission
    rejections are synchronous and need the same cleanup.
    """
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError

    processor = self.output_processor
    states, parents = len(processor.request_states), len(processor.parent_requests)
    try:
        return _FRONTEND_NATIVE["llm_engine_add_request"](self, *args, **kwargs)
    except (EngineDeadError, GRAdmissionError):
        # Dicts keep insertion order, so this call's entries are the tail.
        added = list(processor.request_states)[states:]
        added += list(processor.parent_requests)[parents:]
        if added:
            processor.abort_requests(added, internal=True)
        raise


async def async_llm_add_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
    """AsyncLLM counterpart of ``llm_engine_add_request`` for one request.

    ``AsyncLLM.add_request`` checks ``errored`` before it registers anything,
    but EngineCore can die between that check and the hand-off.
    """
    from vllm.v1.engine.exceptions import EngineDeadError

    try:
        return await _FRONTEND_NATIVE["async_llm_add_request"](self, request, *args, **kwargs)
    except EngineDeadError:
        self.output_processor.abort_requests([request.request_id], internal=True)
        raise


def apply_async_llm_patches() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    OutputProcessor.process_outputs = make_patched_process_outputs(OutputProcessor.process_outputs)
    install_beam_queue_accounting()
    for owner, name, key, patched in (
        (LLMEngine, "add_request", "llm_engine_add_request", llm_engine_add_request),
        (AsyncLLM, "_add_request", "async_llm_add_request", async_llm_add_request),
    ):
        native = getattr(owner, name)
        if native is not patched:
            _FRONTEND_NATIVE[key] = native
            setattr(owner, name, patched)


def validate_async_llm_patch() -> str | None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    from vllm_gr.v1.engine.compat.output_processor import _PROCESS_OUTPUTS_PATCH_MARKER

    valid = (
        bool(getattr(OutputProcessor.process_outputs, _PROCESS_OUTPUTS_PATCH_MARKER, False))
        and getattr(LLMEngine, "add_request", None) is llm_engine_add_request
        and getattr(AsyncLLM, "_add_request", None) is async_llm_add_request
    )
    return None if valid else "GR frontend lifecycle methods are not fully installed"
