# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Static GR compositions for the supported Ascend 0.34 scheduler policies.

Both policies inherit native KV allocation, prefix lookup and cache publication
through their single ``self.kv_cache_manager``. Only waiting-queue policy and
BatchJobAware's reserve estimate/finished-job accounting differ. DyntraLB and
Recompute require KV transfer and are rejected during configuration selection.
"""

from __future__ import annotations

from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm_ascend.core.batch_job_aware_scheduler import (
    BatchJobAwareAsyncScheduler,
    BatchJobAwareRequestQueue,
)
from vllm_ascend.core.short_request_first_scheduler import (
    ShortRequestFirstAsyncScheduler,
    ShortRequestFirstRequestQueue,
)

from vllm_gr.v1.core.sched.gr_policy_queue import (
    GRPolicyQueueMixin,
    scoped_policy_queues,
)
from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin


class GRBatchJobAwareRequestQueue(GRPolicyQueueMixin, BatchJobAwareRequestQueue):
    """Preserve job order, cold-start membership and counters during admission."""

    __slots__ = ()


class GRShortRequestFirstRequestQueue(GRPolicyQueueMixin, ShortRequestFirstRequestQueue):
    """Preserve lane order, age, pins and degradation counters during admission."""

    __slots__ = ()


class GRBatchJobAwareAsyncScheduler(GRSchedulerMixin, BatchJobAwareAsyncScheduler):
    """GR lifecycle followed by the vendor reserve-aware asynchronous scheduler."""

    waiting: BatchJobAwareRequestQueue

    _gr_waiting_scope = staticmethod(scoped_policy_queues)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        queue = self.waiting
        # Vendor truthiness reports admissibility, not stored request count.
        if type(queue) is not BatchJobAwareRequestQueue or len(queue):
            raise ValueError("GR BatchJobAware requires its native waiting queue")
        self.waiting = GRBatchJobAwareRequestQueue(
            self,
            queue._job_decode_estimator,
            queue._block_reserver,
            queue._job_name_parser,
            queue._config,
        )


class GRShortRequestFirstAsyncScheduler(GRSchedulerMixin, ShortRequestFirstAsyncScheduler):
    """GR lifecycle followed by the vendor three-lane asynchronous scheduler."""

    waiting: ShortRequestFirstRequestQueue | FCFSRequestQueue

    _gr_waiting_scope = staticmethod(scoped_policy_queues)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        queue = self.waiting
        if type(queue) is ShortRequestFirstRequestQueue and not queue:
            self.waiting = GRShortRequestFirstRequestQueue(
                queue.policy,
                queue.threshold,
                queue.long_max_wait_ms,
                queue.immediate_predicate,
            )
        elif type(queue) is not FCFSRequestQueue:
            raise ValueError("GR ShortRequestFirst requires its native or disabled FCFS queue")
