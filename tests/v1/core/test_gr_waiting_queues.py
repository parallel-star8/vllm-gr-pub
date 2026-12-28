# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native queue identity and cleanup during atomic GR admission."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TypeVar
from unittest.mock import patch

import msgspec
import pytest
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import packed_request
from vllm_gr.v1.core.sched.beam_session import GRSessionState
from vllm_gr.v1.core.sched.session_waiting import (
    SessionWaitingQueue,
    create_session_queue,
    select_waiting,
    session_members,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[[str, Sequence[object]], Callable[[_Test], _Test]] = pytest.mark.parametrize


def request(name: str, priority: int = 0, arrival: float = 1.0) -> Request:
    native = msgspec.structs.replace(
        make_batch_request().items[0].request,
        request_id=name,
        priority=priority,
        arrival_time=arrival,
    )
    result = Request.from_engine_core_request(packed_request(native), block_hasher=None)
    session(result)
    return result


def session(*members: Request) -> GRSessionState:
    batch = make_batch_request(request_id=members[0].request_id)
    items = tuple(
        msgspec.structs.replace(make_batch_request(request_id=r.request_id).items[0], item_index=i)
        for i, r in enumerate(members)
    )
    batch = msgspec.structs.replace(batch, items=items)
    for member in members:
        setattr(member, "gr_batch_request", batch)
    return GRSessionState(batch.batch_id, batch, 2)


@_parametrize("policy", list(SchedulingPolicy))
@_parametrize("raises", [False, True])
def test_selection_preserves_queues_and_unselected_members(
    policy: SchedulingPolicy, raises: bool
) -> None:
    owner_a, owner_b = request("a"), request("b")
    hidden_a, hidden_b = request("x", arrival=2.0), request("y", arrival=3.0)
    selected = session(owner_a, owner_b)
    queue = SessionWaitingQueue(policy)
    for value in (owner_a, owner_b, hidden_a, hidden_b):
        queue.add_request(value)
    queues = (queue, SessionWaitingQueue(policy), SessionWaitingQueue(policy))
    requests = {r.request_id: r for r in queue}
    identities = tuple(map(id, queues))
    classes = tuple(map(type, queues))

    def run() -> None:
        with queue.select(session_members(selected, requests)):
            assert tuple(map(id, queues)) == identities
            assert tuple(map(type, queues)) == classes
            assert list(queue) == [owner_a, owner_b]
            assert queue.pop_request() is owner_a
            if raises:
                raise RuntimeError("native schedule failed")

    if raises:
        with pytest.raises(RuntimeError, match="native schedule failed"):
            run()
    else:
        run()
    assert list(queue) == [owner_b, hidden_a, hidden_b]
    assert tuple(map(id, queues)) == identities
    assert hidden_a.arrival_time == 2.0 and hidden_b.arrival_time == 3.0


def test_existing_owner_can_drain_before_new_higher_priority_waiter() -> None:
    queue = SessionWaitingQueue(SchedulingPolicy.PRIORITY)
    owner, next_request = request("owner", priority=5), request("next", priority=-10)
    selected = session(owner)
    queue.add_request(owner)
    queue.add_request(next_request)
    assert queue.peek_request() is next_request
    with queue.select(session_members(selected, {"owner": owner, "next": next_request})):
        assert queue.peek_request() is owner
        assert queue.pop_request() is owner
    assert list(queue) == [next_request]


def test_second_queue_selection_failure_releases_first(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second, third = (SessionWaitingQueue(SchedulingPolicy.FCFS) for _ in range(3))
    a, b, other = request("first"), request("second"), request("other")
    owner = session(a, b)
    first.add_request(a)
    first.add_request(other)
    second.add_request(b)
    scheduler = SimpleNamespace(
        waiting=first,
        kv_holding_waiting=second,
        async_kv_waiting=third,
        requests={r.request_id: r for r in (a, b, other)},
    )

    def fail(_requests: object) -> None:
        raise RuntimeError("second queue failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(second, "_ordered", fail)
        with (
            pytest.raises(RuntimeError, match="second queue failure"),
            select_waiting(scheduler, owner),
        ):
            pytest.fail("incomplete selection entered native scheduling")
    assert list(first) == [a, other] and list(second) == [b]
    with select_waiting(scheduler, owner):
        assert list(first) == [a] and list(second) == [b]


def _assert_drain(
    queue: RequestQueue, expected: list[Request], tally: QueuedWorkloadTally | None
) -> None:
    assert list(queue) == expected
    for index in range(len(expected) + 1):
        if tally is not None:
            summary = tally.summary()
            assert summary.num_prefill_requests == len(expected) - index
            assert summary.sum_prefill_tokens == sum(r.num_tokens for r in expected[index:])
        if index < len(expected):
            assert queue.pop_request() is expected[index]
    assert not queue


@_parametrize("raises", [False, True])
def test_priority_selection_does_not_reenqueue_waiters(raises: bool) -> None:
    tally = QueuedWorkloadTally()
    queue = create_session_queue(SchedulingPolicy.PRIORITY, tally)
    owner, hidden = request("owner"), request("hidden", priority=-1)
    selected = session(owner)
    queue.add_request(owner)
    queue.add_request(hidden)
    with patch.object(queue, "add_request", wraps=queue.add_request) as add:
        with pytest.raises(RuntimeError, match="interrupted pass") if raises else nullcontext():
            with queue.select(session_members(selected, {"owner": owner, "hidden": hidden})):
                assert tally.summary().num_prefill_requests == 2
                assert list(queue) == [owner]
                if raises:
                    raise RuntimeError("interrupted pass")
        add.assert_not_called()
    _assert_drain(queue, [hidden, owner], tally)


@_parametrize("tallied", [False, True])
@_parametrize("raises", [False, True])
def test_fcfs_selection_preserves_interleaved_waiters_and_new_arrivals(
    tallied: bool, raises: bool
) -> None:
    a, b, c, d, e, f = [request(name) for name in "abcdef"]
    tally = QueuedWorkloadTally() if tallied else None
    queue = create_session_queue(SchedulingPolicy.FCFS, tally)
    selected = session(b, d, f)
    for value in (a, b, c, d):
        queue.add_request(value)
    with pytest.raises(RuntimeError, match="interrupted pass") if raises else nullcontext():
        with queue.select(session_members(selected, {r.request_id: r for r in (a, b, c, d, f)})):
            assert queue.pop_request() is b
            queue.add_request(e)
            assert list(queue) == [d]
            if tally is not None:
                assert tally.summary().num_prefill_requests == 4
            queue.prepend_request(f)
            if raises:
                raise RuntimeError("interrupted pass")
    _assert_drain(queue, [f, a, c, d, e], tally)


@_parametrize("tallied", [False, True])
@_parametrize("raises", [False, True])
def test_native_cached_prefix_reorder_survives_selection(tallied: bool, raises: bool) -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    a, b, hidden = request("a"), request("b"), request("hidden")
    tally = QueuedWorkloadTally() if tallied else None
    queue = create_session_queue(SchedulingPolicy.FCFS, tally)
    selected = session(a, b)
    for value in (a, hidden, b):
        queue.add_request(value)
    scheduler = SimpleNamespace(
        waiting=queue,
        cache_aware_window=2,
        cache_aware_threshold=0.5,
        kv_cache_manager=SimpleNamespace(
            usage=0.9, get_num_cached_tokens=lambda r: 16 if r is b else 0
        ),
    )

    def run() -> None:
        with queue.select(session_members(selected, {r.request_id: r for r in (a, b, hidden)})):
            Scheduler._reorder_waiting_by_cached_prefix(scheduler)
            assert list(queue) == [b, a]
            if raises:
                raise RuntimeError("interrupted pass")

    if raises:
        with pytest.raises(RuntimeError, match="interrupted pass"):
            run()
    else:
        run()
    # Native prepend moves the selected window to the front. Session
    # admission decides which batch runs, independently of this order.
    with queue.select(session_members(selected, {"a": a, "b": b})):
        assert list(queue) == [b, a]
    _assert_drain(queue, [b, a, hidden], tally)


@_parametrize("policy", list(SchedulingPolicy))
@_parametrize("has_waiter", [False, True])
def test_native_queue_methods_stay_unchanged(policy: SchedulingPolicy, has_waiter: bool) -> None:
    queue = SessionWaitingQueue(policy)
    other = request("waiting", priority=1)
    if has_waiter:
        queue.add_request(other)
    owner = request("owner")
    with (
        pytest.raises(RuntimeError, match="native failure"),
        queue.select(session_members(session(owner), {"owner": owner, "waiting": other})),
    ):
        assert "add_request" not in vars(queue)
        assert not queue
        queue.add_request(owner)
        assert queue.pop_request() is owner
        raise RuntimeError("native failure")
    assert list(queue) == ([other] if has_waiter else [])


def test_decode_cancellation_and_id_reuse_survive_failure() -> None:
    waiters = [request(str(i)) for i in range(256)]
    queue = SessionWaitingQueue(SchedulingPolicy.FCFS)
    for waiter in waiters:
        queue.add_request(waiter)
    requests = {r.request_id: r for r in waiters}
    replacement = request("2")
    old_owner = session(waiters[2])
    with (
        pytest.raises(RuntimeError, match="interrupted decode"),
        queue.select(session_members(session(request("running")), requests)),
    ):
        assert not queue
        queue.remove_requests(waiters[1:4])
        del requests["1"]
        requests["2"] = replacement
        queue.add_request(replacement)
        waiters[3].status = RequestStatus.FINISHED_ABORTED
        assert not queue
        raise RuntimeError("interrupted decode")
    with queue.select(session_members(old_owner, requests)):
        assert not queue
    assert list(queue) == [waiters[0], *waiters[4:], replacement]


@_parametrize("policy", list(SchedulingPolicy))
def test_waiter_moves_between_all_native_paths(policy: SchedulingPolicy) -> None:
    tally = QueuedWorkloadTally()
    queues = [create_session_queue(policy, tally) for _ in range(3)]
    a, other = request("a"), request("other")
    owner = session(a)
    scheduler = SimpleNamespace(
        waiting=queues[0],
        kv_holding_waiting=queues[1],
        async_kv_waiting=queues[2],
        requests={"a": a, "other": other},
    )
    queues[0].add_request(a)
    queues[2].add_request(other)
    for i in range(3):
        with select_waiting(scheduler, owner):
            assert sum(map(len, queues)) == 1
            assert queues[i].pop_request() is a
            queues[(i + 1) % 3].prepend_request(a)
            assert tally.summary().num_prefill_requests == 2
            assert queues[(i + 1) % 3].peek_request() is a
    assert list(queues[0]) == [a] and list(queues[2]) == [other]


def test_reusing_the_same_batch_cannot_replace_the_active_member() -> None:
    old, replacement = request("a"), request("a")
    owner = session(old)
    setattr(replacement, "gr_batch_request", owner.request)
    queue = SessionWaitingQueue(SchedulingPolicy.FCFS)
    queue.add_request(old)
    requests = {"a": old}
    with queue.select(session_members(owner, requests)):
        queue.remove_requests([old])
        queue.add_request(replacement)
        requests["a"] = replacement
        assert not queue
    with queue.select(session_members(owner, requests)):
        assert queue.pop_request() is replacement
