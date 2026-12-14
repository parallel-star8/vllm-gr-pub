# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native queue identity and cleanup during atomic GR admission."""

from collections.abc import Callable, Sequence
from typing import TypeVar

import msgspec
import pytest
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import packed_request
from vllm_gr.v1.core.sched.beam_async_scheduler import _isolate_waiting_requests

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
    return Request.from_engine_core_request(packed_request(native), block_hasher=None)


@_parametrize("policy", list(SchedulingPolicy))
@_parametrize("raises", [False, True])
def test_suspension_preserves_native_queue_objects_and_hidden_requests(
    policy: SchedulingPolicy, raises: bool
) -> None:
    owner_a, owner_b = request("a"), request("b")
    hidden_a, hidden_b = request("x", arrival=2.0), request("y", arrival=3.0)
    queue = create_request_queue(policy)
    for value in (owner_a, owner_b, hidden_a, hidden_b):
        queue.add_request(value)
    queues = (queue, create_request_queue(policy), create_request_queue(policy))
    requests = {r.request_id: r for r in queue}
    identities = tuple(map(id, queues))
    classes = tuple(map(type, queues))

    def run() -> None:
        with _isolate_waiting_requests(queues, ("a", "b"), requests):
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
    queue = create_request_queue(SchedulingPolicy.PRIORITY)
    owner, next_request = request("owner", priority=5), request("next", priority=-10)
    queue.add_request(owner)
    queue.add_request(next_request)
    assert queue.peek_request() is next_request
    with _isolate_waiting_requests((queue,), ("owner",), {"next": next_request}):
        assert queue.peek_request() is owner
        assert queue.pop_request() is owner
    assert list(queue) == [next_request]


def test_exception_while_hiding_second_queue_restores_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = FCFSRequestQueue(), create_request_queue(SchedulingPolicy.PRIORITY)
    a, b = request("first"), request("second")
    first.add_request(a)
    second.add_request(b)

    def fail(_requests: list[Request]) -> None:
        raise RuntimeError("second queue failure")

    monkeypatch.setattr(second, "remove_requests", fail)
    with (
        pytest.raises(RuntimeError, match="second queue failure"),
        _isolate_waiting_requests((first, second), ("owner",), {"first": a, "second": b}),
    ):
        pytest.fail("incomplete suspension entered native scheduling")
    assert list(first) == [a] and list(second) == [b]


def test_fcfs_restore_preserves_interleaved_waiters_and_new_arrivals() -> None:
    a, b, c, d, e, f = [request(name) for name in "abcdef"]
    queue = FCFSRequestQueue([a, b, c, d])
    with _isolate_waiting_requests((queue,), ("b", "d", "f"), {"a": a, "c": c}):
        assert queue.pop_request() is b
        queue.add_request(e)
        assert list(queue) == [d, e]
        queue.prepend_request(f)
    assert list(queue) == [f, a, c, d, e]


@_parametrize("raises", [False, True])
def test_native_cached_prefix_reorder_survives_restoration(raises: bool) -> None:
    from types import SimpleNamespace

    from vllm.v1.core.sched.scheduler import Scheduler

    a, b, hidden = request("a"), request("b"), request("hidden")
    queue = FCFSRequestQueue([a, hidden, b])
    scheduler = SimpleNamespace(
        waiting=queue,
        cache_aware_window=2,
        cache_aware_threshold=0.5,
        kv_cache_manager=SimpleNamespace(
            usage=0.9, get_num_cached_tokens=lambda r: 16 if r is b else 0
        ),
    )

    def run() -> None:
        with _isolate_waiting_requests((queue,), ("a", "b"), {"hidden": hidden}):
            Scheduler._reorder_waiting_by_cached_prefix(scheduler)
            assert list(queue) == [b, a]
            if raises:
                raise RuntimeError("interrupted pass")

    if raises:
        with pytest.raises(RuntimeError, match="interrupted pass"):
            run()
    else:
        run()
    assert list(queue) == [b, hidden, a]


@_parametrize("policy", list(SchedulingPolicy))
@_parametrize("has_waiter", [False, True])
def test_native_queue_methods_stay_unchanged(policy: SchedulingPolicy, has_waiter: bool) -> None:
    queue = create_request_queue(policy)
    other = request("waiting", priority=1)
    if has_waiter:
        queue.add_request(other)
    owner = request("owner")
    with (
        pytest.raises(RuntimeError, match="native failure"),
        _isolate_waiting_requests((queue,), ("owner",), {"waiting": other}),
    ):
        assert "add_request" not in vars(queue)
        assert not queue
        queue.add_request(owner)
        assert queue.pop_request() is owner
        raise RuntimeError("native failure")
    assert list(queue) == ([other] if has_waiter else [])


def test_fcfs_decode_restores_only_live_waiters_after_failure() -> None:
    waiters = [request(str(i)) for i in range(256)]
    queue = FCFSRequestQueue(waiters)
    requests = {r.request_id: r for r in waiters}
    with (
        pytest.raises(RuntimeError, match="interrupted decode"),
        _isolate_waiting_requests((queue,), ("running",), requests),
    ):
        assert not queue
        del requests["1"]
        requests["2"] = request("2")
        waiters[3].status = RequestStatus.FINISHED_ABORTED
        raise RuntimeError("interrupted decode")
    assert list(queue) == [waiters[0], *waiters[4:]]
