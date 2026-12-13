# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from tests.helpers.paths import REPO_ROOT
from vllm_gr.platforms.ascend import config_compat


def test_import_does_not_load_npu_worker() -> None:
    project_root = REPO_ROOT
    code = """
import sys
import vllm_gr.platforms.ascend.config_compat
import vllm_gr.v1.worker.npu.startup_patch

for module_name in ("torch_npu", "vllm_ascend", "vllm_ascend.worker.worker"):
    assert module_name not in sys.modules, module_name
"""

    subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )


def _install_fake_ascend_config(
    monkeypatch: pytest.MonkeyPatch, initialize: Any, *, install: bool = True
) -> tuple[Any, Any]:
    package = ModuleType("vllm_ascend")
    package.__path__ = []
    config_module = ModuleType("vllm_ascend.ascend_config")
    setattr(config_module, "init_ascend_config", initialize)
    setattr(package, "ascend_config", config_module)
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", config_module)
    entry = ModuleType("vllm_ascend.patch.platform.patch_engine_core")
    setattr(entry, "init_ascend_config", initialize)
    worker = ModuleType("vllm_ascend.worker.worker")
    setattr(worker, "init_ascend_config", initialize)
    monkeypatch.setitem(sys.modules, entry.__name__, entry)
    monkeypatch.setitem(sys.modules, worker.__name__, worker)
    if not install:
        return initialize, entry
    config_compat.install_ascend_config_filter()
    assert entry.init_ascend_config is config_module.init_ascend_config
    assert worker.init_ascend_config is config_module.init_ascend_config
    config_compat.install_ascend_config_filter()
    assert entry.init_ascend_config is config_module.init_ascend_config
    return config_module.init_ascend_config, entry


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("caller", ["worker", "engine_core"])  # type: ignore[misc]
def test_config_binding_recheck_preserves_unrelated_overrides(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> None:
    sanitizer, entry = _install_fake_ascend_config(monkeypatch, lambda config: None)
    worker_module = sys.modules["vllm_ascend.worker.worker"]
    overridden_module = worker_module if caller == "worker" else entry
    override = mock.Mock()
    monkeypatch.setattr(overridden_module, "init_ascend_config", override)

    config_compat.install_ascend_config_filter()

    assert overridden_module.init_ascend_config is override
    assert sys.modules["vllm_ascend.ascend_config"].init_ascend_config is sanitizer


def test_ascend_config_filter_preserves_engine_identity_and_gr_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    from vllm_gr.config.parser import parse_gr_config

    seen: list[Any] = []

    def initialize(config: Any) -> str:
        assert config.additional_config == {"refresh": True}
        seen.append(config)
        return "native-config"

    initialize_filtered, _ = _install_fake_ascend_config(monkeypatch, initialize)
    configs = []
    for width in (4, 8):
        additional = {
            "refresh": True,
            "vllm_gr": {"gr": {"beam_width": [width] * 3, "candidate_width": [width] * 3}},
            "vllm_gr_limits": {"max_decode_rows": width},
        }
        config = SimpleNamespace(additional_config=additional)
        before = deepcopy(additional)
        expected = parse_gr_config(config)
        assert initialize_filtered(config) == "native-config"
        assert seen[-1] is config
        assert config.additional_config is additional
        assert additional == before
        assert parse_gr_config(config) == expected
        assert parse_gr_config(deepcopy(config)) == expected
        configs.append(config)

    # Initializing another engine cannot change a previous engine or a
    # completely ordinary config in the same process.
    assert [parse_gr_config(config).beam_max_width for config in configs] == [4, 8]
    assert parse_gr_config(SimpleNamespace(additional_config={})).beam_max_width is None


def test_ascend_config_filter_restores_mapping_on_native_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    additional = {
        "vllm_gr": {"gr": {"beam_width": [4], "candidate_width": [4]}},
        "unknown_vendor_key": True,
    }
    config = SimpleNamespace(additional_config=additional)

    def initialize(received: Any) -> None:
        assert received is config
        # Unknown vendor options still reach native validation.
        assert received.additional_config == {"unknown_vendor_key": True}
        raise ValueError("native validation failed")

    initialize_filtered, _ = _install_fake_ascend_config(monkeypatch, initialize)
    with pytest.raises(ValueError, match="native validation failed"):
        initialize_filtered(config)
    assert config.additional_config is additional
    assert additional["vllm_gr"] == {"gr": {"beam_width": [4], "candidate_width": [4]}}


@pytest.mark.parametrize("additional", [None, {}, {"refresh": True}])  # type: ignore[misc]
def test_ascend_config_filter_leaves_ordinary_config_untouched(
    monkeypatch: pytest.MonkeyPatch, additional: Any
) -> None:
    config = SimpleNamespace(additional_config=additional)

    def initialize(received: Any) -> object:
        assert received is config
        assert received.additional_config is additional
        return config

    initialize_filtered, _ = _install_fake_ascend_config(monkeypatch, initialize)
    assert initialize_filtered(config) is config


def test_ascend_entry_installs_filter_before_delegating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {"beam_width": [4], "candidate_width": [4]}}}
    )

    def initialize(received: Any) -> None:
        assert received is config
        assert received.additional_config == {}

    _, entry = _install_fake_ascend_config(monkeypatch, initialize)

    def native_entry(*args: Any, **kwargs: Any) -> str:
        assert args == ("socket-address",)
        assert kwargs == {"vllm_config": config, "dp_rank": 2, "local_dp_rank": 1}
        entry.init_ascend_config(config)
        assert config.additional_config == {
            "vllm_gr": {"gr": {"beam_width": [4], "candidate_width": [4]}}
        }
        return "ready"

    entry._run_engine_core_patch_func = native_entry

    class EngineCoreProc:
        run_engine_core = staticmethod(native_entry)

    monkeypatch.setattr(config_compat, "is_npu_platform", lambda: False)
    assert config_compat.apply_engine_core_config_sanitizer(EngineCoreProc) == 0
    assert EngineCoreProc.run_engine_core is native_entry

    monkeypatch.setattr(config_compat, "is_npu_platform", lambda: True)
    assert config_compat.apply_engine_core_config_sanitizer(EngineCoreProc) == 1
    assert EngineCoreProc.run_engine_core is config_compat._sanitize_engine_core_entry
    assert config_compat.apply_engine_core_config_sanitizer(EngineCoreProc) == 0

    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
    assert config_compat.apply_engine_core_config_sanitizer(EngineCoreProc) == 1
    assert (
        EngineCoreProc.run_engine_core(
            "socket-address", vllm_config=config, dp_rank=2, local_dp_rank=1
        )
        == "ready"
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("trie_count", [1, 3])  # type: ignore[misc]
@pytest.mark.parametrize("beam", [False, True])  # type: ignore[misc]
def test_owned_ascend_core_publishes_capacity_after_readiness(
    monkeypatch: pytest.MonkeyPatch, trie_count: int, beam: bool
) -> None:
    from vllm.v1.engine.core import EngineCore as NativeCore

    from tests.helpers.gr_config import config_host
    from vllm_gr.v1.engine.core import loaded_constraint_trie_count
    from vllm_gr.v1.engine.gr_engine_core import GREngineCore

    config = config_host(
        {"vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}} if beam else {}
    )
    config.device_config = SimpleNamespace(device="npu")
    events = []

    def initialize(owner: Any, received: Any) -> None:
        assert received is config
        events.append("native")
        owner.vllm_config = received
        owner.scheduler = SimpleNamespace()

        def rpc(method: Any) -> list[int]:
            assert events == ["native", "readiness"]
            assert method is loaded_constraint_trie_count
            events.append("trie")
            return [trie_count]

        owner.model_executor = SimpleNamespace(collective_rpc=mock.Mock(side_effect=rpc))

    monkeypatch.setattr(NativeCore, "__init__", initialize)
    monkeypatch.setattr(
        "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness",
        lambda core: events.append("readiness"),
    )
    core = GREngineCore(config)
    assert events == ["native", "readiness"] + (["trie"] if beam else [])
    if beam:
        assert core._gr_trie_count == core.scheduler._gr_trie_count == trie_count
    else:
        assert not hasattr(core, "_gr_trie_count")
        core.model_executor.collective_rpc.assert_not_called()


pytestmark = pytest.mark.cpu_test
