# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from functools import wraps
from itertools import chain


def track_beam_members(processor, request) -> None:
    """Reserve all multi-request IDs for the lifetime of the leader route."""
    if len(request.items) < 2:
        return
    members = getattr(processor, "_gr_beam_members", None)
    if members is None:
        members = processor._gr_beam_members = {}
    ids = tuple(item.request.request_id for item in request.items)
    for request_id in ids:
        members[request_id] = ids


def _forget_beam_members(processor, leader_id: str) -> None:
    members = getattr(processor, "_gr_beam_members", None)
    if members and (ids := members.get(leader_id)) and ids[0] == leader_id:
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


def install_beam_queue_accounting() -> None:
    from vllm.v1.engine.output_processor import OutputProcessor

    count_requests = OutputProcessor.get_num_unfinished_requests
    if getattr(count_requests, "_gr_batch_queue_accounting", False):
        return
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
        _forget_beam_members(self, req_state.request_id)
        remove_beam_queue_usage(self, req_state.request_id)
        return finish(self, req_state)

    @wraps(abort)
    def abort_with_beam(self, request_ids, internal):
        aborted = abort_with_usage(self, request_ids, internal)
        if getattr(self, "_gr_beam_members", None):
            for request_id in aborted:
                _forget_beam_members(self, request_id)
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

    setattr(count_requests_with_beam, "_gr_batch_queue_accounting", True)
    OutputProcessor.get_num_unfinished_requests = count_requests_with_beam
    OutputProcessor.get_num_queued_tokens = count_tokens_with_beam
    OutputProcessor._finish_request = finish_with_beam
    OutputProcessor.abort_requests = abort_with_beam
