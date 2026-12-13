# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call"
"""Native queue identity and cleanup during atomic GR admission."""

import msgspec
import pytest
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.request import Request

from tests.helpers.beam_requests import make_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import packed_request
from vllm_gr.v1.core.sched.beam_async_scheduler import _scoped_waiting_queues

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def request(name, priority=0, arrival=1.0):
    native = msgspec.structs.replace(
        make_batch_request().items[0].request,
        request_id=name,
        priority=priority,
        arrival_time=arrival,
    )
    return Request.from_engine_core_request(packed_request(native), block_hasher=None)


@pytest.mark.parametrize("policy", list(SchedulingPolicy))
@pytest.mark.parametrize("raises", [False, True])
def test_suspension_preserves_native_queue_objects_and_hidden_requests(policy, raises):
    owner_a, owner_b = request("a"), request("b")
    hidden_a, hidden_b = request("x", arrival=2.0), request("y", arrival=3.0)
    queue = create_request_queue(policy)
    for value in (owner_a, owner_b, hidden_a, hidden_b):
        queue.add_request(value)
    queues = (queue, create_request_queue(policy), create_request_queue(policy))
    identities = tuple(map(id, queues))
    classes = tuple(map(type, queues))

    def run():
        with _scoped_waiting_queues(queues, ("a", "b")):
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


def test_existing_owner_can_drain_before_new_higher_priority_waiter():
    queue = create_request_queue(SchedulingPolicy.PRIORITY)
    owner, next_request = request("owner", priority=5), request("next", priority=-10)
    queue.add_request(owner)
    queue.add_request(next_request)
    assert queue.peek_request() is next_request
    with _scoped_waiting_queues((queue,), ("owner",)):
        assert queue.peek_request() is owner
        assert queue.pop_request() is owner
    assert list(queue) == [next_request]


def test_exception_while_hiding_second_queue_restores_first(monkeypatch):
    first, second = FCFSRequestQueue(), FCFSRequestQueue()
    a, b = request("first"), request("second")
    first.add_request(a)
    second.add_request(b)

    def fail(_requests):
        raise RuntimeError("second queue failure")

    monkeypatch.setattr(second, "remove_requests", fail)
    with (
        pytest.raises(RuntimeError, match="second queue failure"),
        _scoped_waiting_queues((first, second), ("owner",)),
    ):
        pytest.fail("incomplete suspension entered native scheduling")
    assert list(first) == [a] and list(second) == [b]
