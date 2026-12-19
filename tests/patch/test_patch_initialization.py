# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import wraps
from importlib import import_module
from unittest import mock

import pytest

from vllm_gr.patch import (
    BeamPatch,
    BeamPatchInitializationError,
    BeamPatchReport,
    BeamPatchResult,
    BeamPatchStatus,
)


def test_patch_plans_preserve_process_responsibilities() -> None:
    from vllm_gr.patch import _engine_core_beam_patches, _required_beam_patches

    frontend_patches = [patch.name for patch in _required_beam_patches()]
    engine_core_patches = [patch.name for patch in _engine_core_beam_patches()]

    assert frontend_patches == [
        "flat_logprobs",
        "openai_beam_search",
        "chat_sampling_conversion",
        "engine_args",
        "batch_and_fork",
    ]
    assert engine_core_patches == [
        "engine_core_requests",
    ]
    assert set(frontend_patches).isdisjoint(engine_core_patches)


@pytest.mark.l1  # type: ignore[misc]
def test_flat_logprobs_patch_preserves_offsets_and_optional_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.logprobs import FlatLogprobs

    from vllm_gr.v1.engine.compat.logprobs import (
        patch_flat_logprobs,
        validate_flat_logprobs_patch,
    )

    monkeypatch.setattr(FlatLogprobs, "append_fast", FlatLogprobs.append_fast)
    patch_flat_logprobs()
    assert validate_flat_logprobs_patch() is None

    def bounded_ranks() -> Iterator[int]:
        yield 1
        yield 1
        raise AssertionError("append_fast consumed more ranks than token IDs")

    def bounded_decoded_tokens() -> Iterator[str]:
        yield "b"
        yield "c"
        raise AssertionError("append_fast consumed more decoded tokens than token IDs")

    flat = FlatLogprobs()
    flat.append_fast([], [], iter(()), iter(()))
    flat.append_fast([2, 3], [-0.25, -0.5], bounded_ranks(), bounded_decoded_tokens())
    flat.append_fast([7], [-1.0], None, None)

    assert flat.start_indices == [0, 0, 2]
    assert flat.end_indices == [0, 2, 3]
    assert flat.token_ids == [2, 3, 7]
    assert flat.logprobs == [-0.25, -0.5, -1.0]
    assert flat.ranks == [1, 1, None]
    assert flat.decoded_tokens == ["b", "c", None]


def test_runtime_patch_order_preserves_ascend_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch
    import vllm_gr.platforms as table
    from tests.helpers.ascend_platform import AscendGRPlatform
    from vllm_gr.platforms.npu import spawn_patch

    monkeypatch.setattr(table, "get_current_gr_platform", AscendGRPlatform)
    call_order: list[str] = []

    def apply_npu_spawn() -> int:
        call_order.append("npu_spawn")
        return 1

    monkeypatch.setattr(
        AscendGRPlatform, "prepare_gr_engine_child", lambda self: call_order.append("vendor")
    )

    def apply_beam(integration: AscendGRPlatform) -> int:
        assert isinstance(integration, AscendGRPlatform)
        call_order.append("beam")
        return 1

    monkeypatch.setattr(
        spawn_patch,
        "apply_npu_spawn_patch",
        apply_npu_spawn,
    )
    monkeypatch.setattr(
        runtime_patch,
        "_apply_gr_beam_patches",
        apply_beam,
    )

    assert runtime_patch._apply_patches(force=True) == 2
    assert call_order == ["npu_spawn", "vendor", "beam"]


def test_optional_patch_count_tracks_actual_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.worker import sliced_logits_patch

    monkeypatch.setattr(
        runtime_patch,
        "initialize_required_beam_patches",
        lambda: BeamPatchReport(()),
    )
    monkeypatch.setattr(
        sliced_logits_patch,
        "apply_sliced_logits_patch",
        mock.Mock(side_effect=(True, False)),
    )

    integration = GRPlatform()
    assert runtime_patch._apply_gr_beam_patches(integration) == 1
    assert runtime_patch._apply_gr_beam_patches(integration) == 0


def test_initialization_applies_required_patch_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch

    state = {"installed": False}
    apply = mock.Mock(side_effect=lambda: state.update(installed=True))
    patch = BeamPatch(
        "beam",
        apply,
        lambda: None if state["installed"] else "not installed",
    )
    monkeypatch.setattr(runtime_patch, "_required_beam_patches", lambda: (patch,))

    first = runtime_patch.initialize_required_beam_patches()
    second = runtime_patch.initialize_required_beam_patches()

    apply.assert_called_once_with()
    assert state["installed"] is True
    assert first.applied_count == 1
    assert first.results[0].status is BeamPatchStatus.APPLIED
    assert second.results[0].status is BeamPatchStatus.ALREADY_APPLIED


def test_required_failures_are_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch

    later_apply = mock.Mock()

    def fail() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        runtime_patch,
        "_required_beam_patches",
        lambda: (
            BeamPatch("broken", fail, lambda: "not installed"),
            BeamPatch("later", later_apply, lambda: "not installed"),
        ),
    )

    with pytest.raises(BeamPatchInitializationError, match="broken.*boom") as exc_info:
        runtime_patch.initialize_required_beam_patches()

    later_apply.assert_not_called()
    assert exc_info.value.report.results[-1].status is BeamPatchStatus.FAILED
    assert runtime_patch.get_last_beam_patch_report() is exc_info.value.report

    monkeypatch.setattr(
        runtime_patch,
        "_required_beam_patches",
        lambda: (BeamPatch("broken", lambda: None, lambda: "still missing"),),
    )

    with pytest.raises(
        BeamPatchInitializationError,
        match="broken.*still missing",
    ):
        runtime_patch.initialize_required_beam_patches()


def test_engine_core_child_uses_minimal_authoritative_initialization_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    import vllm_gr.patch as runtime_patch
    from vllm_gr import platforms
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.engine.compat import creation as engine_core_patch

    calls: list[str] = []

    def initialize() -> BeamPatchReport:
        calls.append("initialize")
        return BeamPatchReport(())

    def original_run(*args: object, **kwargs: object) -> None:
        calls.append("run")

    platform = mock.Mock(wraps=GRPlatform())
    monkeypatch.setattr(platforms, "get_current_gr_platform", mock.Mock(return_value=platform))
    monkeypatch.setattr(runtime_patch, "initialize_engine_core_beam_patches", initialize)
    monkeypatch.setattr(engine_core_patch, "_run_engine_core_active", False)
    monkeypatch.setattr(
        EngineCoreProc, "run_engine_core", staticmethod(engine_core_patch.run_engine_core)
    )
    monkeypatch.setattr(
        engine_core_patch.run_engine_core,
        "_original_run_engine_core",
        original_run,
        raising=False,
    )

    engine_core_patch.run_engine_core()

    assert calls == ["run"]
    platform.prepare_gr_engine_child.assert_called_once_with()
    platform.prepare_gr_engine.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("wrapper_installed", [False, True])  # type: ignore[misc]
def test_engine_core_child_prepares_vendor_delegate_before_capture(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_installed: bool,
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    import vllm_gr.patch as runtime_patch
    from vllm_gr import platforms
    from vllm_gr.v1.engine.compat import creation as engine_core_patch

    calls: list[str] = []

    def native_entry(**kwargs: object) -> None:
        assert kwargs == {"dp_rank": 1, "local_dp_rank": 0}
        calls.append("native")

    def prepare() -> None:
        calls.append("prepare")
        captured = EngineCoreProc.run_engine_core

        def vendor_entry(**kwargs: object) -> None:
            calls.append("vendor")
            captured(**kwargs)

        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(vendor_entry))

    platform = mock.Mock(prepare_gr_engine_child=prepare)
    monkeypatch.setattr(platforms, "get_current_gr_platform", mock.Mock(return_value=platform))
    monkeypatch.setattr(
        runtime_patch, "initialize_engine_core_beam_patches", lambda: calls.append("initialize")
    )
    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
    monkeypatch.setattr(engine_core_patch, "_run_engine_core_active", False)
    monkeypatch.setattr(
        engine_core_patch.run_engine_core, "_original_run_engine_core", None, raising=False
    )
    if wrapper_installed:
        engine_core_patch.patch_engine_core_process_entrypoint()
        engine_core_patch.patch_engine_core_process_entrypoint()

    engine_core_patch.run_engine_core(dp_rank=1)

    assert calls == ["prepare", "vendor", "native"]
    if wrapper_installed:
        assert EngineCoreProc.run_engine_core is engine_core_patch.run_engine_core
        assert engine_core_patch.run_engine_core._original_run_engine_core is not native_entry


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("reapply", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("prepare_vendor_wrapper", [False, True])  # type: ignore[misc]
def test_engine_core_child_preserves_outer_plugin_wrapper(
    monkeypatch: pytest.MonkeyPatch, reapply: bool, prepare_vendor_wrapper: bool
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    import vllm_gr.patch as runtime_patch
    from vllm_gr import platforms
    from vllm_gr.v1.engine.compat import creation as engine_core_patch

    calls: list[str] = []

    def native_entry(**kwargs: object) -> None:
        assert kwargs == {"dp_rank": 1, "local_dp_rank": 0}
        calls.append("native")

    def prepare() -> None:
        calls.append("prepare")
        if not prepare_vendor_wrapper:
            return
        captured = EngineCoreProc.run_engine_core

        @wraps(captured)
        def vendor_entry(**kwargs: object) -> None:
            calls.append("vendor")
            captured(**kwargs)

        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(vendor_entry))

    platform = mock.Mock(prepare_gr_engine_child=prepare)
    monkeypatch.setattr(platforms, "get_current_gr_platform", mock.Mock(return_value=platform))
    monkeypatch.setattr(
        runtime_patch, "initialize_engine_core_beam_patches", lambda: calls.append("initialize")
    )
    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
    monkeypatch.setattr(engine_core_patch, "_run_engine_core_active", False)
    monkeypatch.setattr(
        engine_core_patch.run_engine_core, "_original_run_engine_core", None, raising=False
    )
    engine_core_patch.patch_engine_core_process_entrypoint()
    captured = EngineCoreProc.run_engine_core

    @wraps(captured)
    def outer_entry(**kwargs: object) -> None:
        calls.append("outer")
        captured(**kwargs)

    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(outer_entry))
    if reapply:
        engine_core_patch.patch_engine_core_process_entrypoint()

    EngineCoreProc.run_engine_core(dp_rank=1)

    expected = ["outer", "prepare"]
    if prepare_vendor_wrapper:
        expected.append("vendor")
    assert calls == [*expected, "native"]
    assert EngineCoreProc.run_engine_core is outer_entry
    assert engine_core_patch.validate_engine_core_entrypoint_patch() is None


def test_plugin_exposes_simple_per_patch_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    startup = import_module("vllm_gr.engine.startup")
    table = import_module("vllm_gr.platforms")
    plugin = import_module("vllm_gr.plugin")
    runtime_patch = import_module("vllm_gr.patch")

    report = BeamPatchReport((BeamPatchResult("flat_logprobs", BeamPatchStatus.APPLIED),))
    integration = mock.Mock()
    monkeypatch.setattr(startup, "configure_model_runner_default", mock.Mock())
    monkeypatch.setattr(table, "get_current_gr_platform", mock.Mock(return_value=integration))
    reapply = mock.Mock(return_value=1)
    monkeypatch.setattr(runtime_patch, "re_apply_patches", reapply)
    monkeypatch.setattr(
        runtime_patch,
        "get_last_beam_patch_report",
        mock.Mock(return_value=report),
    )

    state = plugin.initialize_runtime()

    integration.check_environment.assert_called_once_with()
    reapply.assert_called_once_with(integration=integration)
    assert state == {
        "patch_count": 1,
        "patches": {"flat_logprobs": "applied"},
    }


@pytest.mark.l1  # type: ignore[misc]
def test_engine_patch_plan_keeps_native_scheduler_classes_unchanged() -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_gr import patch

    # Ascend can supply its own Scheduler. Compare the active methods by identity.
    methods = (
        "__init__",
        "has_requests",
        "schedule",
        "_enqueue_waiting_request",
        "add_request",
        "finish_requests",
        "reset_prefix_cache",
        "update_from_output",
    )
    original = {
        (cls, name): getattr(cls, name) for cls in (Scheduler, AsyncScheduler) for name in methods
    }
    plan = patch._engine_core_beam_patches()
    assert "scheduler" not in {entry.name for entry in plan}
    patch._initialize_beam_patch_plan(plan)
    for (cls, name), method in original.items():
        assert getattr(cls, name) is method, f"{cls.__name__}.{name}"


@pytest.mark.l1  # type: ignore[misc]
def test_session_hooks_leave_upstream_session_api_untouched() -> None:
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient, SyncMPClient
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.patch import install_engine_session_hooks

    members = dict(EngineCoreRequestType.__members__)
    for _ in range(2):
        install_engine_session_hooks()
        for cls in (LLMEngine, AsyncLLM):
            for operation in ("submit", "wait", "abort", "release"):
                assert not hasattr(cls, f"{operation}_gr_session")
        assert not hasattr(SyncMPClient, "submit_gr_session")
        assert not hasattr(AsyncMPClient, "submit_gr_session_async")
        assert EngineCoreRequestType.__members__ == members
        assert "SUBMIT_GR_SESSION" not in members


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("value", [b"\x06", b"\x0a"])  # type: ignore[misc]
def test_gr_wire_collision_stops_core_startup(
    monkeypatch: pytest.MonkeyPatch, value: bytes
) -> None:
    from enum import Enum

    from vllm_gr.v1.engine import protocol
    from vllm_gr.v1.engine.compat.creation import check_engine_core_requests

    monkeypatch.setattr(protocol, "EngineCoreRequestType", Enum("Future", {"NEW": value}))
    with pytest.raises(RuntimeError, match="conflicts with reserved GR byte"):
        check_engine_core_requests()


def test_npu_spawn_patch_wraps_upstream_force_spawn_and_both_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.utils import system_utils
    from vllm.v1.executor import multiproc_executor

    from vllm_gr.platforms.npu import runtime, spawn_patch
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    upstream_calls: list[str] = []

    def upstream() -> None:
        upstream_calls.append("upstream")

    monkeypatch.setattr(system_utils, "_maybe_force_spawn", upstream)
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", upstream)

    monkeypatch.setattr(runtime, "install_npu_allocator_compat", lambda: False)
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "15")
    platform = AscendGRPlatform()
    assert platform.prepare_gr_engine() == 1
    wrapped = system_utils._maybe_force_spawn
    assert multiproc_executor._maybe_force_spawn is wrapped
    assert hasattr(wrapped, "_vllm_gr_npu_spawn_original")

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: False)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    wrapped()
    assert upstream_calls == ["upstream"]
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: True)
    multiproc_executor._maybe_force_spawn()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    # Re-applying over the wrapped target must not stack another layer.
    assert platform.prepare_gr_engine() == 0
    assert system_utils._maybe_force_spawn is wrapped

    # A later native import can restore the directly imported executor alias.
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", upstream)
    assert spawn_patch.apply_npu_spawn_patch() is True
    assert system_utils._maybe_force_spawn is wrapped
    assert multiproc_executor._maybe_force_spawn is wrapped
    assert spawn_patch.apply_npu_spawn_patch() is False


def test_npu_spawn_patch_forces_spawn_only_when_npu_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu import spawn_patch

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: True)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    spawn_patch._force_spawn_if_npu_initialized()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    # An explicit spawn choice or an uninitialized NPU leaves the env alone.
    spawn_patch._force_spawn_if_npu_initialized()
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: False)
    spawn_patch._force_spawn_if_npu_initialized()
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ


@pytest.mark.parametrize(
    ("class_name", "method_name"),
    [
        ("EngineCoreClient", "make_client"),
    ],
)  # type: ignore[misc]
def test_client_validator_rejects_missing_client_patch(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine import core_client

    from vllm_gr.v1.engine.compat.creation import (
        apply_engine_client_patches,
        validate_engine_clients_patch,
    )

    apply_engine_client_patches()
    assert validate_engine_clients_patch() is None
    monkeypatch.delattr(getattr(core_client, class_name), method_name)
    assert validate_engine_clients_patch() == "GR client factory is not installed"


@pytest.mark.parametrize(
    ("class_name", "method_name"),
    [
        ("AsyncLLM", "_add_request"),
        ("LLMEngine", "add_request"),
    ],
)  # type: ignore[misc]
def test_async_llm_validator_rejects_missing_merged_submission(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.compat.frontend import (
        apply_async_llm_patches,
        validate_async_llm_patch,
    )

    apply_async_llm_patches()
    assert validate_async_llm_patch() is None
    owner = {"AsyncLLM": AsyncLLM, "LLMEngine": LLMEngine}[class_name]
    monkeypatch.delattr(owner, method_name)
    assert validate_async_llm_patch() == "GR frontend lifecycle methods are not fully installed"


pytestmark = pytest.mark.cpu_test
