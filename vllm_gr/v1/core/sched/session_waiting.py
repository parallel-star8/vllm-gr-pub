# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Project an admitted Beam session onto a reusable native waiting queue."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import chain
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    TalliedRequestQueue,
    create_request_queue,
)
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm_gr.v1.core.sched.beam_session import GRSessionState


class SessionWaitingQueue(RequestQueue):
    """Native ADD precedes session publication. Index actual waiters by identity.

    The session supplies fixed membership, while pop, skip and preemption change
    which members are waiting. Only the outer queue reports to the native tally.
    New batches enter the index immediately, even inside native schedule().
    Only native moves of the selected batch can enter its working queue.
    """

    def __init__(self, policy: SchedulingPolicy) -> None:
        self._policy = policy
        self._ordinary = create_request_queue(policy)
        self._working = create_request_queue(policy)
        self._beam: dict[Request, int] = {}
        self._sequence = 0
        self._members: frozenset[Request] | None = None
        self._view: RequestQueue | None = None

    def _ordered(self, members: Iterable[Request]) -> Iterable[Request]:
        if self._policy == SchedulingPolicy.FCFS:
            return sorted(members, key=self._beam.__getitem__)
        return members  # Native heap handles priority.

    @contextmanager
    def select(self, members: frozenset[Request] | None) -> Iterator[None]:
        assert self._view is None
        self._members = members
        self._view = self._working if members is not None else self._ordinary
        try:
            if members and self._beam:
                for request in self._ordered(r for r in members if r in self._beam):
                    self._working.add_request(request)
            yield
        finally:
            self._members = self._view = None
            if self._working:
                # A deferred or interrupted pass left waiters in the index.
                self._working = create_request_queue(self._policy)

    def _enqueue(self, request: Request, *, front: bool) -> None:
        queue = self._ordinary
        if getattr(request, "gr_batch_request", None) is not None:
            self._sequence += 1
            self._beam[request] = -self._sequence if front else self._sequence
            if self._members is None or request not in self._members:
                return
            queue = self._working
        if front:
            queue.prepend_request(request)
        else:
            queue.add_request(request)

    def add_request(self, request: Request) -> None:
        self._enqueue(request, front=False)

    def prepend_request(self, request: Request) -> None:
        self._enqueue(request, front=True)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.prepend_request(request)

    def _visible(self) -> RequestQueue:
        if self._view is not None:
            return self._view
        if not self._beam:
            return self._ordinary
        # Unscoped inspection is rare. Native schedule always selects a view.
        snapshot = create_request_queue(self._policy)
        for request in self._ordered(self._beam):
            snapshot.add_request(request)
        return snapshot

    def peek_request(self) -> Request:
        return self._visible().peek_request()

    def pop_request(self) -> Request:
        request = self._visible().pop_request()
        self._beam.pop(request, None)
        return request

    def has_beam_waiter(self, request: Request) -> bool:
        """Rollback must also see members outside the active selection."""
        return request in self._beam

    def remove_request(self, request: Request) -> None:
        if request not in self._beam:
            self._ordinary.remove_request(request)
            return
        if self._members is not None and request in self._members:
            self._working.remove_request(request)
        del self._beam[request]

    def remove_requests(self, requests: Iterable[Request]) -> None:
        removals = set(requests)
        for request in removals:
            self._beam.pop(request, None)
        if self._working:
            self._working.remove_requests(removals)
        if self._ordinary:
            self._ordinary.remove_requests(removals)

    def __bool__(self) -> bool:
        return len(self) != 0

    def __len__(self) -> int:
        return len(self._view) if self._view is not None else len(self._beam) + len(self._ordinary)

    def __iter__(self) -> Iterator[Request]:
        if self._view is None and self._beam and self._ordinary:
            return chain(self._visible(), self._ordinary)
        return iter(self._visible())


class TalliedSessionWaitingQueue(TalliedRequestQueue):
    def __init__(self, queue: SessionWaitingQueue, tally: QueuedWorkloadTally) -> None:
        super().__init__(queue, tally)
        self.select = queue.select
        self.has_beam_waiter = queue.has_beam_waiter


SessionQueue = SessionWaitingQueue | TalliedSessionWaitingQueue


def create_session_queue(
    policy: SchedulingPolicy, tally: QueuedWorkloadTally | None
) -> SessionQueue:
    queue = SessionWaitingQueue(policy)
    return queue if tally is None else TalliedSessionWaitingQueue(queue, tally)


def session_members(owner: GRSessionState, requests: Mapping[str, Request]) -> frozenset[Request]:
    # Freeze native identities once per pass. A reentrant cancellation can
    # reuse both the request ID and the batch object before the pass ends.
    return frozenset(
        request
        for rid in owner.request_ids
        if (request := requests.get(rid)) is not None
        and getattr(request, "gr_batch_request", None) is owner.request
    )


@contextmanager
def select_waiting(scheduler: Any, owner: GRSessionState | None) -> Iterator[None]:
    """Scope all native waiting paths to one session, or to ordinary traffic."""
    members = None if owner is None else session_members(owner, scheduler.requests)
    with (
        scheduler.waiting.select(members),
        scheduler.kv_holding_waiting.select(members),
        scheduler.async_kv_waiting.select(members),
    ):
        yield
