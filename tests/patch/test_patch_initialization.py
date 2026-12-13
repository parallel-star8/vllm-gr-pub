# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import os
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
    from vllm_gr.patch import _required_beam_patches

    frontend_patches = [patch.name for patch in _required_beam_patches()]

    assert frontend_patches == [
        "flat_logprobs",
        "openai_beam_search",
        "chat_sampling_conversion",
        "engine_args",
        "batch_and_fork",
    ]


@pytest.mark.l1  # type: ignore[misc]
def test_flat_logprobs_patch_preserves_offsets_and_optional_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from itertools import repeat

    from vllm.logprobs import FlatLogprobs

    from vllm_gr.v1.engine.logprobs_patch import (
        patch_flat_logprobs,
        validate_flat_logprobs_patch,
    )

    monkeypatch.setattr(FlatLogprobs, "append_fast", FlatLogprobs.append_fast)
    patch_flat_logprobs()
    assert validate_flat_logprobs_patch() is None

    flat = FlatLogprobs()
    flat.append_fast([], [], iter(()), iter(()))
    flat.append_fast([2, 3], [-0.25, -0.5], repeat(1), iter(["b", "c"]))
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
    from vllm_gr.platforms.ascend import config_compat, spawn_patch

    monkeypatch.setattr(table, "get_current_gr_platform", AscendGRPlatform)
    call_order: list[str] = []

    def apply_npu_spawn() -> int:
        call_order.append("npu_spawn")
        return 1

    def sanitize(cls: object) -> int:
        call_order.append("sanitize")
        return 1

    def apply_beam() -> int:
        call_order.append("beam")
        return 1

    monkeypatch.setattr(
        spawn_patch,
        "apply_npu_spawn_patch",
        apply_npu_spawn,
    )
    monkeypatch.setattr(
        config_compat,
        "apply_engine_core_config_sanitizer",
        sanitize,
    )
    monkeypatch.setattr(
        runtime_patch,
        "_apply_gr_beam_patches",
        apply_beam,
    )

    assert runtime_patch._apply_patches(force=True) == 2
    assert call_order == ["npu_spawn", "sanitize", "beam"]


def test_optional_patch_count_tracks_actual_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_gr.patch as runtime_patch

    monkeypatch.setattr(
        runtime_patch,
        "initialize_required_beam_patches",
        lambda: BeamPatchReport(()),
    )
    monkeypatch.setattr(
        runtime_patch.sliced_logits_patch,
        "apply_sliced_logits_patch",
        mock.Mock(side_effect=(True, False)),
    )

    assert runtime_patch._apply_gr_beam_patches() == 1
    assert runtime_patch._apply_gr_beam_patches() == 0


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


def test_core_factories_do_not_replace_native_core_classes() -> None:
    from vllm.v1.engine import core as native_core
    from vllm.v1.engine.core_client import InprocClient

    from vllm_gr.v1.engine.factory import (
        install_gr_core_factories,
        validate_gr_core_factories,
    )
    from vllm_gr.v1.engine.gr_engine_core import GREngineCore, GREngineCoreProc

    classes = (native_core.EngineCore, native_core.EngineCoreProc, InprocClient)
    methods = tuple(cls.__init__ for cls in classes)
    install_gr_core_factories()
    install_gr_core_factories()
    assert validate_gr_core_factories() is None
    assert (native_core.EngineCore, native_core.EngineCoreProc, InprocClient) == classes
    assert tuple(cls.__init__ for cls in classes) == methods
    assert GREngineCoreProc.__mro__[:4] == (
        GREngineCoreProc,
        native_core.EngineCoreProc,
        GREngineCore,
        native_core.EngineCore,
    )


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

    methods = ("__init__", "schedule", "update_from_output", "add_request", "finish_requests")
    original = {
        (cls, name): getattr(cls, name) for cls in (Scheduler, AsyncScheduler) for name in methods
    }
    patch.install_engine_session_hooks()
    assert all(getattr(cls, name) is method for (cls, name), method in original.items())


def test_npu_spawn_patch_wraps_upstream_force_spawn_and_both_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.utils import system_utils
    from vllm.v1.executor import multiproc_executor

    from vllm_gr.platforms.ascend import spawn_patch

    upstream_calls: list[str] = []

    def upstream() -> None:
        upstream_calls.append("upstream")

    monkeypatch.setattr(system_utils, "_maybe_force_spawn", upstream)
    monkeypatch.setattr(multiproc_executor, "_maybe_force_spawn", upstream)

    assert spawn_patch.apply_npu_spawn_patch() is True
    wrapped = system_utils._maybe_force_spawn
    assert multiproc_executor._maybe_force_spawn is wrapped
    assert hasattr(wrapped, "_vllm_gr_npu_spawn_original")

    monkeypatch.setattr(spawn_patch, "_npu_is_initialized", lambda: False)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    wrapped()
    assert upstream_calls == ["upstream"]
    assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ

    # Re-applying over the wrapped target must not stack another layer.
    assert spawn_patch.apply_npu_spawn_patch() is False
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
    from vllm_gr.platforms.ascend import spawn_patch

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
        ("AsyncMPClient", "submit_gr_session_async"),
        ("SyncMPClient", "submit_gr_session"),
    ],
)  # type: ignore[misc]
def test_client_validator_rejects_missing_client_patch(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine import core_client

    from vllm_gr.v1.engine.core_client_patch import (
        apply_engine_client_patches,
        validate_engine_clients_patch,
    )

    apply_engine_client_patches()
    assert validate_engine_clients_patch() is None
    monkeypatch.delattr(getattr(core_client, class_name), method_name)
    assert validate_engine_clients_patch() == "EngineCore client methods are not fully installed"


@pytest.mark.parametrize(
    ("class_name", "method_name"),
    [
        ("AsyncLLM", "submit_gr_session"),
        ("AsyncLLM", "_add_request"),
        ("LLMEngine", "add_request"),
    ],
)  # type: ignore[misc]
def test_async_llm_validator_rejects_missing_merged_submission(
    monkeypatch: pytest.MonkeyPatch, class_name: str, method_name: str
) -> None:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.llm_engine import LLMEngine

    from vllm_gr.v1.engine.core_client_patch import (
        apply_async_llm_patches,
        validate_async_llm_patch,
    )

    apply_async_llm_patches()
    assert validate_async_llm_patch() is None
    owner = {"AsyncLLM": AsyncLLM, "LLMEngine": LLMEngine}[class_name]
    monkeypatch.delattr(owner, method_name)
    assert validate_async_llm_patch() == "GR frontend lifecycle methods are not fully installed"


pytestmark = pytest.mark.cpu_test
