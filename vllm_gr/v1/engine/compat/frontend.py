# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Frontend rollback and Beam queue accounting."""

from collections.abc import Callable
from functools import wraps
from itertools import chain
from typing import Any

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


def ensure_beam_members(processor):
    """Async rollback must be able to reserve IDs even for a single request."""
    members = getattr(processor, "_gr_beam_members", None)
    if isinstance(members, dict):
        return members

    from vllm_gr.v1.beam.batch_contracts import GRLocalAdmissionError

    if members is not None:
        raise GRLocalAdmissionError("output_processor requires writable Beam ID storage")
    try:
        processor._gr_beam_members = {}
    except (AttributeError, TypeError) as exc:
        raise GRLocalAdmissionError("output_processor cannot reserve Beam IDs") from exc
    return processor._gr_beam_members


def track_beam_members(processor, request, collector=None) -> None:
    """Reserve all multi-request IDs for the lifetime of the leader route."""
    if len(request.items) < 2:
        return
    members = ensure_beam_members(processor)
    ids = tuple(item.request.request_id for item in request.items)
    reservation = (ids, collector)
    for request_id in ids:
        members[request_id] = reservation


def abort_beam_route(processor, leader_id: str, collector=None, *, reserve_ids: bool) -> bool:
    """Detach only the submitting collector's route, reserving IDs if Core may own them."""
    members = ensure_beam_members(processor)
    reservation = members.get(leader_id)
    if reservation is None:
        # Single requests use the native route until their first abort.
        state = getattr(processor, "request_states", {}).get(leader_id)
        reservation = ((leader_id,), getattr(state, "queue", collector))
    ids, owner = reservation
    # A terminal output can free the ID before close or send rollback starts.
    if collector is not None and owner is not collector:
        return False
    try:
        processor.abort_requests([leader_id], internal=True)
    finally:
        # The native abort hook untracks members. Preserve ownership across
        # retries even after the route and its queue usage have been removed.
        if reserve_ids:
            for request_id in ids:
                members[request_id] = reservation
    return True


def forget_beam_members(processor, leader_id: str) -> None:
    members = getattr(processor, "_gr_beam_members", None)
    if members and (reservation := members.get(leader_id)):
        ids, _ = reservation
        if ids[0] == leader_id:
            for request_id in ids:
                # Malformed batches can repeat an ID before Core validation.
                members.pop(request_id, None)


def add_beam_queue_usage(processor, request_id: str, members: int, tokens: int) -> None:
    """Count the members and tokens beyond the native leader request."""
    usage = getattr(processor, "_gr_beam_queue_usage", None)
    if usage is None:
        usage = processor._gr_beam_queue_usage = {}
    if request_id in usage:
        raise ValueError(f"GR queue already contains request {request_id!r}")
    usage[request_id] = (members - 1, tokens)
    processor._gr_extra_queued_requests = getattr(processor, "_gr_extra_queued_requests", 0) + (
        members - 1
    )


def remove_beam_queue_usage(processor, request_id: str) -> bool:
    usage = getattr(processor, "_gr_beam_queue_usage", None)
    entry = usage.pop(request_id, None) if usage else None
    if entry is None:
        return False
    processor._gr_extra_queued_requests -= entry[0]
    return True


def _is_beam_hook(method: Any) -> bool:
    # wraps copies the marker, but a replacement cannot inherit its identity.
    function = getattr(method, "__func__", method)
    return (
        function is not None and getattr(function, "_gr_batch_queue_accounting", None) is function
    )


def has_beam_queue_accounting(processor: Any, *, count: bool) -> bool:
    """Check the methods in use, including instance and subclass overrides."""
    methods: tuple[str, ...] = ("_finish_request", "abort_requests")
    if count:
        methods += ("get_num_unfinished_requests", "get_num_queued_tokens")
    return all(_is_beam_hook(getattr(processor, name, None)) for name in methods)


def install_beam_queue_accounting() -> None:
    from vllm.v1.engine.output_processor import OutputProcessor

    count_requests = OutputProcessor.get_num_unfinished_requests
    count_tokens = OutputProcessor.get_num_queued_tokens
    finish = OutputProcessor._finish_request
    abort = OutputProcessor.abort_requests

    @wraps(count_requests)
    def count_requests_with_beam(self):
        return count_requests(self) + getattr(self, "_gr_extra_queued_requests", 0)

    @wraps(count_tokens)
    def count_tokens_with_beam(self):
        usage = getattr(self, "_gr_beam_queue_usage", None)
        tokens = count_tokens(self)
        if usage:
            tokens += sum(
                extra_tokens
                for request_id, (_, extra_tokens) in usage.items()
                if (state := self.request_states.get(request_id)) is not None
                and state.is_prefilling
            )
        return tokens

    @wraps(finish)
    def finish_with_beam(self, req_state):
        forget_beam_members(self, req_state.request_id)
        remove_beam_queue_usage(self, req_state.request_id)
        return finish(self, req_state)

    @wraps(abort)
    def abort_with_beam(self, request_ids, internal):
        aborted = abort_with_usage(self, request_ids, internal)
        if getattr(self, "_gr_beam_members", None):
            for request_id in aborted:
                forget_beam_members(self, request_id)
        return aborted

    def abort_with_usage(self, request_ids, internal):
        usage = getattr(self, "_gr_beam_queue_usage", None)
        if not usage:
            return abort(self, request_ids, internal)

        request_ids = tuple(request_ids)
        # Native abort publishes shared totals after dropping request states.
        # Beam leaders are never children of parallel sampling parents.
        internal_ids = (
            request_ids
            if internal
            else chain.from_iterable(
                self.external_req_ids.get(request_id, ()) for request_id in request_ids
            )
        )
        removed = {
            request_id: usage[request_id] for request_id in internal_ids if request_id in usage
        }
        for request_id in removed:
            remove_beam_queue_usage(self, request_id)
        try:
            return abort(self, request_ids, internal)
        finally:
            for request_id, (extra_members, extra_tokens) in removed.items():
                if request_id in self.request_states:
                    add_beam_queue_usage(self, request_id, extra_members + 1, extra_tokens)

    for name, wrapper in (
        ("get_num_unfinished_requests", count_requests_with_beam),
        ("get_num_queued_tokens", count_tokens_with_beam),
        ("_finish_request", finish_with_beam),
        ("abort_requests", abort_with_beam),
    ):
        # An unmarked replacement may delegate to an installed GR hook.
        # Only the original method is safe to wrap again.
        current = getattr(OutputProcessor, name)
        if getattr(current, "_gr_batch_queue_accounting", None) is not None:
            continue
        if current is _FRONTEND_NATIVE.setdefault(name, current):
            setattr(wrapper, "_gr_batch_queue_accounting", wrapper)
            setattr(OutputProcessor, name, wrapper)


def apply_frontend_patches() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    install_beam_queue_accounting()
    for owner, name, key, patched in (
        (LLMEngine, "add_request", "llm_engine_add_request", llm_engine_add_request),
        (AsyncLLM, "_add_request", "async_llm_add_request", async_llm_add_request),
    ):
        native = getattr(owner, name)
        if native is not patched:
            _FRONTEND_NATIVE[key] = native
            setattr(owner, name, patched)


def validate_frontend_patches() -> str | None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.engine.output_processor import OutputProcessor

    valid = (
        has_beam_queue_accounting(OutputProcessor, count=True)
        and getattr(LLMEngine, "add_request", None) is llm_engine_add_request
        and getattr(AsyncLLM, "_add_request", None) is async_llm_add_request
    )
    return None if valid else "GR frontend lifecycle methods are not fully installed"
