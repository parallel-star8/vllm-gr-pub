# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owner selection for queues whose removal mutates scheduling policy state."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # This abstract base supplies signatures only. Cooperative super() resolves
    # a concrete vendor queue in every runtime composition below this mixin.
    from vllm.v1.core.sched.request_queue import RequestQueue as _QueueBase
    from vllm.v1.request import Request
else:
    _QueueBase = object


class GRPolicyQueueMixin(_QueueBase):
    """Keep policy metadata intact while exposing only the admitted GR owner.

    Vendor queue remove/add operations update aging and cold-start state. They
    cannot suspend a request without changing policy. Static queue subclasses
    retain the native storage and use the original GR iteration/removal order
    during admission; ordinary queue calls delegate to the vendor implementation.
    The scheduler keeps the same queue object throughout its lifetime.
    """

    _gr_owner_ids: frozenset[str] | None = None

    @contextmanager
    def owner_scope(self, owner_ids: frozenset[str]) -> Iterator[None]:
        if self._gr_owner_ids is not None:
            raise RuntimeError("GR policy queue admission cannot be nested")
        self._gr_owner_ids = owner_ids
        try:
            yield
        finally:
            self._gr_owner_ids = None

    def __iter__(self) -> Iterator[Request]:
        requests = super().__iter__()  # type: ignore[safe-super]
        members = self._gr_owner_ids
        if members is None:
            return requests
        return (request for request in requests if request.request_id in members)

    def __len__(self) -> int:
        if self._gr_owner_ids is None:
            return super().__len__()  # type: ignore[safe-super]
        return sum(1 for _ in self)

    def __bool__(self) -> bool:
        if self._gr_owner_ids is None:
            return super().__bool__()  # type: ignore[safe-super]
        return any(True for _ in self)

    def peek_request(self) -> Request:
        if self._gr_owner_ids is None:
            return super().peek_request()  # type: ignore[safe-super]
        return next(iter(self))

    def pop_request(self) -> Request:
        if self._gr_owner_ids is None:
            return super().pop_request()  # type: ignore[safe-super]
        request = self.peek_request()
        super().remove_request(request)  # type: ignore[safe-super]
        return request


@contextmanager
def scoped_policy_queues(queues: tuple[Any, ...], owner_ids: Collection[str]) -> Iterator[None]:
    """Use policy-preserving scopes alongside native holding/waiting queues."""
    from vllm_gr.v1.core.sched.beam_async_scheduler import _scoped_waiting_queues

    members = frozenset(owner_ids)
    with ExitStack() as scopes:
        native = []
        for queue in queues:
            if isinstance(queue, GRPolicyQueueMixin):
                scopes.enter_context(queue.owner_scope(members))
            else:
                native.append(queue)
        with _scoped_waiting_queues(tuple(native), owner_ids):
            yield
