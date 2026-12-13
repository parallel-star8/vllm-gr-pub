# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call"
"""Stateful waiting policies retain metadata and native behavior outside GR."""

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.request_queue import FCFSRequestQueue

from vllm_gr.v1.core.sched.gr_policy_queue import (
    GRPolicyQueueMixin,
    scoped_policy_queues,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class StatefulQueue(FCFSRequestQueue):
    """A queue whose policy selects the newest request and tracks admissions."""

    def __init__(self):
        super().__init__()
        self.admissions = {}
        self.removals = []

    def add_request(self, request):
        super().add_request(request)
        self.admissions[request.request_id] = self.admissions.get(request.request_id, 0) + 1

    def peek_request(self):
        return self[-1]

    def pop_request(self):
        request = self.peek_request()
        self.remove_request(request)
        return request

    def remove_request(self, request):
        super().remove_request(request)
        self.removals.append(request.request_id)


class GRStatefulQueue(GRPolicyQueueMixin, StatefulQueue):
    pass


@pytest.mark.parametrize("failure", [False, True])
def test_owner_scope_keeps_hidden_policy_state_and_restores_on_failure(failure):
    queue = GRStatefulQueue()
    hidden, first, second = [SimpleNamespace(request_id=value) for value in ("hidden", "a", "b")]
    for request in (hidden, first, second):
        queue.add_request(request)
    assert queue.peek_request() is second
    original_identity = id(queue)
    try:
        with scoped_policy_queues((queue,), ("a", "b")):
            assert list(queue) == [first, second]
            assert len(queue) == 2 and queue
            # Preserve baseline GR iteration/removal instead of native peek policy.
            assert queue.pop_request() is first
            if failure:
                raise ValueError("controlled failure")
    except ValueError:
        assert failure
    assert id(queue) == original_identity
    assert list(queue) == [hidden, second]
    assert queue.admissions == {"hidden": 1, "a": 1, "b": 1}
    assert queue.removals == ["a"]
    assert queue.pop_request() is second
    assert queue._gr_owner_ids is None


def test_nested_owner_scope_is_rejected_without_losing_outer_owner():
    queue = GRStatefulQueue()
    with queue.owner_scope(frozenset({"outer"})):
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with queue.owner_scope(frozenset({"inner"})):
                pytest.fail("nested scope entered")
        assert queue._gr_owner_ids == frozenset({"outer"})
    assert queue._gr_owner_ids is None


def test_policy_scope_cleans_up_when_native_holding_queue_fails(monkeypatch):
    policy = GRStatefulQueue()
    native = FCFSRequestQueue([SimpleNamespace(request_id="hidden")])

    def fail(_requests):
        raise RuntimeError("native suspension failed")

    monkeypatch.setattr(native, "remove_requests", fail)
    with pytest.raises(RuntimeError, match="native suspension failed"):
        with scoped_policy_queues((policy, native), ("owner",)):
            pytest.fail("partial scope entered")
    assert policy._gr_owner_ids is None


def test_batch_job_constructor_preserves_nonempty_unadmittable_queue(monkeypatch):
    """A vendor queue can contain requests while its admission budget is zero."""
    import importlib.util
    import sys
    from types import ModuleType

    from tests.helpers.paths import REPO_ROOT
    from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin

    class NativeQueue:
        def __init__(self, *args):
            self.requests: list[object] = []
            self._job_decode_estimator = object()
            self._block_reserver = object()
            self._job_name_parser = object()
            self._config = object()

        def __bool__(self):
            return False

        def __len__(self):
            return len(self.requests)

    class NativeScheduler:
        pass

    for suffix, prefix in (
        ("batch_job_aware_scheduler", "BatchJobAware"),
        ("short_request_first_scheduler", "ShortRequestFirst"),
    ):
        module = ModuleType(f"vllm_ascend.core.{suffix}")
        setattr(module, f"{prefix}AsyncScheduler", NativeScheduler)
        setattr(module, f"{prefix}RequestQueue", NativeQueue)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location(
        "_gr_ascend_constructor_test",
        REPO_ROOT / "vllm_gr/v1/core/sched/ascend_scheduler.py",
    )
    assert spec is not None and spec.loader is not None
    owned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owned)
    queue = NativeQueue()
    request = object()
    queue.requests.append(request)
    assert len(queue) == 1 and not queue
    monkeypatch.setattr(GRSchedulerMixin, "__init__", lambda self: setattr(self, "waiting", queue))
    scheduler = owned.GRBatchJobAwareAsyncScheduler.__new__(owned.GRBatchJobAwareAsyncScheduler)
    with pytest.raises(ValueError, match="native waiting queue"):
        scheduler.__init__()
    assert scheduler.waiting is queue and queue.requests == [request]
