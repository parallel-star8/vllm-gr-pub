# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-free checks of the native MLU scheduler integration."""

import sys
from runpy import run_module
from types import ModuleType
from typing import Any

import pytest
from vllm.v1.core.sched.request_queue import SchedulingPolicy

from vllm_gr.v1.core.sched.gr_scheduler import GRSchedulerMixin

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class _VendorSchedulerWithProfiler:
    def schedule(self, throttle_prefills: bool = False) -> None:
        pass


class _VendorScheduler(_VendorSchedulerWithProfiler):
    policy = SchedulingPolicy.FCFS
    queued_workload_tally = None


@pytest.fixture  # type: ignore[misc]
def mlu_scheduler(monkeypatch: pytest.MonkeyPatch) -> tuple[type, Any]:
    vendor = ModuleType("vllm_mlu.v1.core.sched.async_scheduler")
    setattr(vendor, "AsyncScheduler", _VendorScheduler)
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)

    composed = ModuleType("vllm_gr.v1.core.sched.mlu_scheduler")
    module = run_module(composed.__name__)
    vars(composed).update(module)
    monkeypatch.setitem(sys.modules, composed.__name__, composed)

    vendor_platform = ModuleType("vllm_mlu.platforms.mlu")
    setattr(vendor_platform, "MLUPlatform", type("MLUPlatform", (), {}))
    monkeypatch.setitem(sys.modules, vendor_platform.__name__, vendor_platform)
    platform_module = run_module("vllm_gr.platforms.mlu.platform")
    return module["MLUGRAsyncScheduler"], platform_module["MLUGRPlatform"]()


def test_mlu_scheduler_composes_with_the_vendor_pass(mlu_scheduler: tuple[type, Any]) -> None:
    composed, platform = mlu_scheduler
    assert composed.__bases__ == (GRSchedulerMixin, _VendorScheduler)
    assert getattr(composed, "schedule") is GRSchedulerMixin.schedule
    assert super(GRSchedulerMixin, composed()).schedule.__func__ is _VendorScheduler.schedule
    assert platform.get_gr_scheduler_cls(_VendorScheduler) is composed
    assert platform.get_gr_scheduler_cls(composed) is composed


def test_mlu_scheduler_rejects_arbitrary_policies(mlu_scheduler: tuple[type, Any]) -> None:
    _, platform = mlu_scheduler

    class CustomScheduler(_VendorScheduler):
        pass

    assert platform.get_gr_scheduler_cls(CustomScheduler) is None
    assert platform.get_gr_scheduler_cls(object) is None
