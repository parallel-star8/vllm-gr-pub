# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host coverage for MLU Beam startup validation and diagnostics."""

import sys
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, sentinel

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def platform_and_scheduler(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Mock]:
    class VendorPlatform:
        device_type = "mlu"
        empty_cache = Mock()

    vendor = ModuleType("vllm_mlu.platforms.mlu")
    setattr(vendor, "MLUPlatform", VendorPlatform)
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    module = run_path(
        str(REPO_ROOT / "vllm_gr/platforms/mlu/platform.py"),
        run_name="vllm_gr.platforms.mlu.platform",
    )
    platform = module["MLUGRPlatform"]()
    resolve_scheduler = Mock(return_value=sentinel.gr_scheduler_cls)
    monkeypatch.setattr(platform, "get_gr_scheduler_cls", resolve_scheduler)
    return platform, resolve_scheduler


def _config(**overrides: object) -> SimpleNamespace:
    gr: dict[str, object] = {
        "beam_width": [4, 4, 4],
        "candidate_width": [4, 4, 4],
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "worker_decision": True,
        "beam_graph_enabled": False,
        "prefill_graph_enabled": False,
        "head_slice": 0,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "platform",
            "format": "constraint_table_v1",
            "path": "/models/catalog.safetensors",
            "max_top_k": 4,
            "digests": {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64},
        },
    }
    gr.update(overrides)
    return SimpleNamespace(
        additional_config={"vllm_gr": {"gr": gr, "attention-config": {"backend": "CUSTOM"}}},
        model_config=SimpleNamespace(enforce_eager=True, dtype="torch.bfloat16"),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8,
            get_scheduler_cls=Mock(return_value=sentinel.native_scheduler_cls),
        ),
    )


def test_mlu_child_prepares_native_hooks_before_gr_launch(
    platform_and_scheduler: tuple[Any, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr import platforms
    from vllm_gr.platforms.mlu import config_patch
    from vllm_gr.v1.engine import engine_core_patch as entry

    platform, _ = platform_and_scheduler
    config = _config()
    config.parallel_config = SimpleNamespace(data_parallel_size=1)
    ordinary = SimpleNamespace(additional_config={})
    native_entry, vendor_entry = Mock(), Mock()
    vendor_entry.__globals__ = {"__name__": "vllm_mlu.mlu_hijack"}
    events: list[str] = []

    def hijack(module: str) -> None:
        assert module == "vllm_mlu.mlu_hijack"
        if EngineCoreProc.run_engine_core is vendor_entry:
            return  # Already imported in the parent or an earlier initialization.
        assert EngineCoreProc.run_engine_core is native_entry
        events.append("vendor")
        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(vendor_entry))

    monkeypatch.setattr(platforms, "get_current_gr_platform", Mock(return_value=platform))
    monkeypatch.setitem(platform.prepare_gr_engine.__globals__, "import_module", hijack)
    monkeypatch.setattr(config_patch, "apply_mlu_config_patch", lambda: events.append("config"))
    launch = Mock(side_effect=lambda *args, **kwargs: events.append("launch"))
    monkeypatch.setattr(entry, "_run_gr_core", launch)
    for order in ("vendor_first", "gr_first", "spawn"):
        events.clear()
        launch.reset_mock()
        vendor_entry.reset_mock()
        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
        monkeypatch.setattr(entry.run_engine_core, "_original_run_engine_core", None, raising=False)
        if order == "vendor_first":
            hijack("vllm_mlu.mlu_hijack")
        if order != "spawn":
            entry.patch_engine_core_process_entrypoint()
        entry.run_engine_core(vllm_config=config)
        assert events == ["vendor", "config", "launch"]
        launch.assert_called_once_with(platform, dp_rank=0, local_dp_rank=0, vllm_config=config)
        vendor_entry.assert_not_called()
        entry.run_engine_core(vllm_config=ordinary)
        vendor_entry.assert_called_once_with(dp_rank=0, local_dp_rank=0, vllm_config=ordinary)
        launch.assert_called_once()
        native_entry.assert_not_called()
        if order != "spawn":
            assert EngineCoreProc.run_engine_core is entry.run_engine_core
            assert entry.validate_engine_core_entrypoint_patch() is None


def test_accepts_mlu_profile_with_unset_npu_mode(platform_and_scheduler: tuple[Any, Mock]) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config()
    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


def test_mlu_beam_limits_identify_vendor_runner_v2(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, _ = platform_and_scheduler
    config = _config()
    config.model_config.get_num_kv_heads = Mock(return_value=2)
    config.model_config.get_head_size = Mock(return_value=128)
    config.parallel_config = sentinel.parallel_config
    config.use_v2_model_runner = False

    limits = platform.get_beam_limits(config)

    assert limits.runner_generation == "v2"
    assert limits.max_decode_rows == 4
    assert (limits.local_kv_heads, limits.head_size) == (2, 128)


def test_rejects_unqualified_scheduler_for_mlu_beam(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    resolve_scheduler.return_value = None
    config = _config()
    with pytest.raises(ValueError, match="vendor AsyncScheduler"):
        platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


@pytest.mark.parametrize("mode", ["cascade", "xllm"])  # type: ignore[misc]
def test_rejects_explicit_npu_mode_before_scheduler_setup(
    platform_and_scheduler: tuple[Any, Mock], mode: str
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    with pytest.raises(ValueError, match=rf"gr\.npu_decode_execution.*{mode}"):
        platform.check_and_update_gr_config(_config(npu_decode_execution=mode))
    resolve_scheduler.assert_not_called()


@pytest.mark.parametrize("in_process", [False, True])  # type: ignore[misc]
def test_frontend_cache_release_requires_in_process_engine(
    platform_and_scheduler: tuple[Any, Mock], in_process: bool
) -> None:
    platform, _ = platform_and_scheduler
    platform.release_frontend_accelerator_memory(in_process=in_process)
    if in_process:
        platform.empty_cache.assert_called_once_with()
    else:
        platform.empty_cache.assert_not_called()


def test_non_beam_keeps_native_validation(platform_and_scheduler: tuple[Any, Mock]) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"npu_decode_execution": "xllm"}}}
    )
    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("name", "actual", "required"),
    [
        ("worker_decision", False, True),
        ("prefill_graph_enabled", True, False),
        ("head_slice", "auto", 0),
    ],
)
def test_identifies_single_incompatible_beam_option(
    platform_and_scheduler: tuple[Any, Mock], name: str, actual: object, required: object
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    expected = f"gr.{name}={actual!r} (requires {required!r})"
    with pytest.raises(ValueError) as error:
        platform.check_and_update_gr_config(_config(**{name: actual}))
    assert expected in str(error.value)
    resolve_scheduler.assert_not_called()
