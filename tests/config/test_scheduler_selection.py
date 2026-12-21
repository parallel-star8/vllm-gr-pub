# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Importable scheduler selection and native-class isolation contracts."""

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, TypeVar

import pytest
from vllm.config import SchedulerConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_gr import platforms
from vllm_gr.config.scheduler import GR_ASYNC_SCHEDULER, select_gr_scheduler
from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler, GRSchedulerMixin

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_Test = TypeVar("_Test", bound=Callable[..., None])
_parametrize: Callable[[str, Sequence[object]], Callable[[_Test], _Test]] = pytest.mark.parametrize


def config(*, beam: bool = True, selected: Any = None) -> Any:
    return SimpleNamespace(
        additional_config={
            "vllm_gr": {"gr": {"beam_width": [4, 4, 4], "candidate_width": [4, 4, 4]}}
        }
        if beam
        else {},
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            async_scheduling=True,
            enable_chunked_prefill=False,
            scheduler_cls=selected,
        ),
        parallel_config=SimpleNamespace(),
    )


@_parametrize(
    "selected", [None, AsyncScheduler, "vllm.v1.core.sched.async_scheduler.AsyncScheduler"]
)
def test_selects_static_async_composition_without_mutating_native_classes(
    selected: type | str | None,
) -> None:
    methods = ("__init__", "schedule", "add_request", "finish_requests", "update_from_output")
    originals = {
        (cls, name): getattr(cls, name) for cls in (Scheduler, AsyncScheduler) for name in methods
    }
    runtime = config(selected=selected)
    original = runtime.scheduler_config
    select_gr_scheduler(runtime)
    assert original.scheduler_cls is selected
    assert runtime.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER
    assert runtime.scheduler_config.get_scheduler_cls() is GRAsyncScheduler
    assert GRAsyncScheduler.__mro__[:3] == (GRAsyncScheduler, GRSchedulerMixin, AsyncScheduler)
    assert GRSchedulerMixin.__bases__ == (object,)
    assert all(getattr(cls, name) is method for (cls, name), method in originals.items())
    beam_config = runtime.scheduler_config
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config is beam_config
    assert runtime.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER


@_parametrize("selected", [None, AsyncScheduler, "custom.scheduler.Native"])
def test_non_gr_selection_is_untouched(selected: type | str | None) -> None:
    runtime = config(beam=False, selected=selected)
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is selected
    if selected is None:
        assert runtime.scheduler_config.get_scheduler_cls() is AsyncScheduler


@_parametrize("selected", [Scheduler, "custom.scheduler.Native"])
def test_unsupported_scheduler_is_rejected(selected: type | str | None) -> None:
    with pytest.raises(ValueError, match="standard .*AsyncScheduler"):
        select_gr_scheduler(config(selected=selected))


def test_invalid_execution_rejected_before_selection() -> None:
    runtime = config()
    runtime.scheduler_config.async_scheduling = False
    with pytest.raises(ValueError, match="async_scheduling=True"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is None


def test_beam_rejects_ray_data_parallel_backend_even_at_dp_one() -> None:
    runtime = config()
    runtime.parallel_config.data_parallel_size = 1
    runtime.parallel_config.data_parallel_backend = "ray"
    with pytest.raises(ValueError, match="data_parallel_backend.*ray"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is None

    plain = config(beam=False)
    plain.parallel_config = runtime.parallel_config
    select_gr_scheduler(plain)
    assert plain.scheduler_config.scheduler_cls is None

    # The worker executor is independent of how vLLM launches the Core.
    runtime.parallel_config.data_parallel_backend = "mp"
    runtime.parallel_config.distributed_executor_backend = "ray"
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER


def test_custom_attention_rejects_ray_without_beam() -> None:
    from vllm_gr.config import GRAttentionBackend, GRConfig

    runtime = config(beam=False)
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(runtime)
    runtime.parallel_config.data_parallel_size = 1
    runtime.parallel_config.data_parallel_backend = "ray"
    with pytest.raises(ValueError, match="CUSTOM.*data_parallel_backend.*ray"):
        select_gr_scheduler(runtime)
    runtime.parallel_config.data_parallel_backend = "mp"
    select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is None


def test_user_kv_does_not_skip_execution_validation() -> None:
    runtime = config()
    runtime.additional_config["vllm_gr"]["gr"]["user_kv"] = {
        "enabled": True,
        "namespace": "test",
        "max_users": 1,
        "max_blocks": 8,
    }
    runtime.scheduler_config.async_scheduling = False
    with pytest.raises(ValueError, match="async_scheduling=True"):
        select_gr_scheduler(runtime)


# ABCMeta otherwise assigns the generated fixtures to the abc module.
_VendorScheduler = type("_VendorScheduler", (AsyncScheduler,), {"__module__": __name__})
_VendorGRScheduler = type(
    "_VendorGRScheduler", (GRSchedulerMixin, _VendorScheduler), {"__module__": __name__}
)
_WrongOrder = type("_WrongOrder", (_VendorScheduler, GRSchedulerMixin), {})
_BypassGR = type(
    "_BypassGR", (GRSchedulerMixin, _VendorScheduler), {"schedule": AsyncScheduler.schedule}
)


def test_platform_selection_is_local_and_repeatable(monkeypatch: pytest.MonkeyPatch) -> None:
    def choose(selected: type) -> type:
        assert selected in (_VendorScheduler, _VendorGRScheduler)
        return _VendorGRScheduler

    platform = SimpleNamespace(get_gr_scheduler_cls=choose)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **kw: platform)
    beam = config(selected=_VendorScheduler)
    plain = config(beam=False)
    shared = plain.scheduler_config = beam.scheduler_config
    select_gr_scheduler(beam)
    private = beam.scheduler_config
    assert private is not shared
    assert private.scheduler_cls == f"{__name__}._VendorGRScheduler"
    assert private.get_scheduler_cls() is _VendorGRScheduler
    select_gr_scheduler(beam)
    select_gr_scheduler(plain)
    assert beam.scheduler_config is private
    assert plain.scheduler_config is shared
    assert shared.scheduler_cls is _VendorScheduler


@_parametrize("target", [None, _VendorScheduler, _WrongOrder, _BypassGR, GRAsyncScheduler])
def test_platform_cannot_bypass_gr_or_replace_native(
    monkeypatch: pytest.MonkeyPatch, target: type | None
) -> None:
    platform = SimpleNamespace(get_gr_scheduler_cls=lambda selected: target)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **kw: platform)
    runtime = config(selected=_VendorScheduler)
    with pytest.raises(ValueError, match="_VendorScheduler"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is _VendorScheduler


def test_platform_composition_must_be_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    local_scheduler = type("LocalScheduler", (GRSchedulerMixin, _VendorScheduler), {})

    platform = SimpleNamespace(get_gr_scheduler_cls=lambda selected: local_scheduler)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **kw: platform)
    runtime = config(selected=_VendorScheduler)
    with pytest.raises(ValueError, match="LocalScheduler"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is _VendorScheduler


def test_direct_gr_constructor_checks_runtime_before_native_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = config()
    runtime.kv_transfer_config = object()
    calls: list[str] = []
    monkeypatch.setattr(AsyncScheduler, "__init__", lambda *_a, **_kw: calls.append("native"))
    with pytest.raises(ValueError, match="kv_transfer_config"):
        GRAsyncScheduler(runtime)
    assert not calls


def test_platform_default_is_resolved_before_selecting_gr(monkeypatch: pytest.MonkeyPatch) -> None:
    custom_scheduler = type("CustomScheduler", (AsyncScheduler,), {})
    runtime = config()
    monkeypatch.setattr(SchedulerConfig, "get_scheduler_cls", lambda self: custom_scheduler)
    with pytest.raises(ValueError, match="CustomScheduler"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls is None
    assert runtime.scheduler_config.get_scheduler_cls() is custom_scheduler


@_parametrize(
    "path",
    [
        "vllm_ascend.core.batch_job_aware_scheduler.BatchJobAwareAsyncScheduler",
        "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstAsyncScheduler",
    ],
)
def test_custom_policy_requires_non_beam_engine(path: str) -> None:
    runtime = config(selected=path)
    with pytest.raises(ValueError, match="Disable the custom scheduler policy"):
        select_gr_scheduler(runtime)
    assert runtime.scheduler_config.scheduler_cls == path
    plain = config(beam=False, selected=path)
    select_gr_scheduler(plain)
    assert plain.scheduler_config.scheduler_cls == path
