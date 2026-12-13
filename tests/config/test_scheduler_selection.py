# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call"
"""Importable scheduler selection and native-class isolation contracts."""

from types import SimpleNamespace
from typing import Any

import pytest
from vllm.config import SchedulerConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_gr.config.scheduler import GR_ASYNC_SCHEDULER, select_gr_scheduler
from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler, GRSchedulerMixin

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def config(*, beam: bool = True, selected: Any = None) -> Any:
    return SimpleNamespace(
        additional_config={
            "vllm_gr": {"gr": {"beam_width": [4, 4, 4], "candidate_width": [4, 4, 4]}}
        }
        if beam
        else {},
        scheduler_config=SimpleNamespace(async_scheduling=True, scheduler_cls=selected),
        parallel_config=SimpleNamespace(),
    )


@pytest.mark.parametrize(
    "selected", [None, AsyncScheduler, "vllm.v1.core.sched.async_scheduler.AsyncScheduler"]
)
def test_selects_static_async_composition_without_mutating_native_classes(selected):
    methods = ("__init__", "schedule", "add_request", "finish_requests", "update_from_output")
    originals = {
        (cls, name): getattr(cls, name) for cls in (Scheduler, AsyncScheduler) for name in methods
    }
    runtime = config(selected=selected)
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER
    assert SchedulerConfig.get_scheduler_cls(runtime.scheduler_config) is GRAsyncScheduler
    assert GRAsyncScheduler.__mro__[:3] == (GRAsyncScheduler, GRSchedulerMixin, AsyncScheduler)
    assert GRSchedulerMixin.__bases__ == (object,)
    assert all(getattr(cls, name) is method for (cls, name), method in originals.items())
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER


@pytest.mark.parametrize("selected", [None, AsyncScheduler, "custom.scheduler.Native"])
def test_non_gr_selection_is_untouched(selected):
    runtime = config(beam=False, selected=selected)
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is selected
    if selected is None:
        assert SchedulerConfig.get_scheduler_cls(runtime.scheduler_config) is AsyncScheduler


@pytest.mark.parametrize("selected", [Scheduler, "custom.scheduler.Native"])
def test_unregistered_composition_is_rejected_with_coverage_reason(selected):
    with pytest.raises(ValueError, match="atomic-admission.*KV allocation"):
        select_gr_scheduler(config(selected=selected))


def test_invalid_execution_rejected_before_selection():
    runtime = config()
    runtime.scheduler_config.async_scheduling = False
    with pytest.raises(ValueError, match="async_scheduling=True"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is None


def test_direct_gr_constructor_checks_runtime_before_native_allocation(monkeypatch):
    runtime = config()
    runtime.kv_transfer_config = object()
    calls = []
    monkeypatch.setattr(AsyncScheduler, "__init__", lambda *_a, **_kw: calls.append("native"))
    with pytest.raises(ValueError, match="kv_transfer_config"):
        GRAsyncScheduler(runtime)
    assert not calls


@pytest.mark.parametrize(
    "module,native,owned",
    [
        (
            "batch_job_aware_scheduler",
            "BatchJobAwareAsyncScheduler",
            "GRBatchJobAwareAsyncScheduler",
        ),
        (
            "short_request_first_scheduler",
            "ShortRequestFirstAsyncScheduler",
            "GRShortRequestFirstAsyncScheduler",
        ),
    ],
)
def test_ascend_policy_selection_is_static_and_idempotent(module, native, owned):
    runtime = config(selected=f"vllm_ascend.core.{module}.{native}")
    select_gr_scheduler(runtime)
    assert (
        runtime.scheduler_config.scheduler_cls == f"vllm_gr.v1.core.sched.ascend_scheduler.{owned}"
    )
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls.endswith(owned)


@pytest.mark.parametrize(
    "selected",
    [
        "vllm_ascend.core.dyntra_lb_scheduler.AsyncDyntraLBScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler",
    ],
)
def test_ascend_kv_consumer_policies_fail_before_import_or_allocation(selected):
    with pytest.raises(ValueError, match="kv_role=kv_consumer.*kv_transfer_config"):
        select_gr_scheduler(config(selected=selected))
    ordinary = config(beam=False, selected=selected)
    select_gr_scheduler(ordinary)
    assert ordinary.scheduler_config.scheduler_cls == selected
