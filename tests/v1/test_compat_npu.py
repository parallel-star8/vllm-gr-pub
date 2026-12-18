# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from tests.helpers.gr_config import config_host, publish_test_limits
from tests.helpers.paths import REPO_ROOT
from vllm_gr.platforms.ascend import config_compat


def test_import_does_not_load_npu_worker() -> None:
    project_root = REPO_ROOT
    code = """
import sys
import vllm_gr.platforms.ascend.config_compat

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
    from tests.helpers.ascend_platform import AscendGRPlatform

    additional = {"vllm_gr": {"gr": {}}, "refresh": True}
    config = SimpleNamespace(additional_config=additional)
    calls = []

    def initialize(received: Any) -> None:
        assert received is config
        calls.append(received.additional_config)

    _, entry = _install_fake_ascend_config(monkeypatch, initialize, install=False)
    platform = AscendGRPlatform()
    platform.prepare_gr_engine_child()
    platform.prepare_gr_core_config(config)
    assert calls == [{"refresh": True}]
    assert config.additional_config is additional
    assert entry.init_ascend_config is not initialize


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("trie_count", [1, 3])  # type: ignore[misc]
@pytest.mark.parametrize("beam", [False, True])  # type: ignore[misc]
def test_ascend_child_activates_live_trie_capacity_before_first_core_initialization(
    monkeypatch: pytest.MonkeyPatch, trie_count: int, beam: bool
) -> None:
    """Exercise child initialization without changing the native constructor."""
    from queue import Queue

    import msgspec
    import vllm.v1.engine.core as native_core

    import vllm_gr.patch as runtime_patch
    from tests.helpers.ascend_platform import AscendGRPlatform
    from tests.helpers.beam_requests import make_multi_batch_request
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core import GREngineCore, _validate_gr_submission

    config = config_host(
        {"vllm_gr": {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}}
        if beam
        else {"vllm_gr": {"gr": {}}},
        device="npu",
    )
    config.device_config = SimpleNamespace(device="npu")
    if beam:
        publish_test_limits(config, "npu")

    class Scheduler:
        def bind_gr_trie_count(self, count: int) -> None:
            self.gr_trie_count = count

    def native_init(self: Any, vllm_config: Any, *args: Any) -> None:
        self.vllm_config = vllm_config
        self.scheduler = Scheduler()
        self.model_executor = SimpleNamespace(collective_rpc=mock.Mock())
        self.input_queue = Queue()

    monkeypatch.setattr(native_core.EngineCore, "__init__", native_init)
    monkeypatch.setattr(runtime_patch, "_LAST_BEAM_PATCH_REPORT", None)
    # Keep the real requests applicator and verifier. Other child capabilities
    # do not own startup capacity and would require a device/model fixture.
    requests_plan = runtime_patch._engine_core_beam_patches()[:1]
    monkeypatch.setattr(runtime_patch, "_engine_core_beam_patches", lambda: requests_plan)
    # This test isolates child capacity activation. Full worker readiness has
    # independent cross-rank coverage in test_worker_readiness.py.
    monkeypatch.setattr(
        "vllm_gr.v1.engine.worker_readiness.verify_engine_backend_readiness",
        mock.Mock(return_value=trie_count),
    )

    def initialize_ascend(received: Any) -> None:
        assert received is config and received.additional_config == {}

    _install_fake_ascend_config(monkeypatch, initialize_ascend, install=False)
    platform = AscendGRPlatform()
    for _ in range(2):
        platform.prepare_gr_engine_child()
        runtime_patch.initialize_engine_core_beam_patches()
        platform.prepare_gr_core_config(config)
        core = GREngineCore(config, mock.Mock(), False)
        assert native_core.EngineCore.__init__ is native_init
        if not beam:
            assert not hasattr(core.scheduler, "gr_trie_count")
            core.model_executor.collective_rpc.assert_not_called()
            continue
        assert core.scheduler.gr_trie_count == trie_count
        core.model_executor.collective_rpc.assert_not_called()
        request = make_multi_batch_request()
        bad = msgspec.structs.replace(
            request,
            items=(request.items[0], msgspec.structs.replace(request.items[1], trie_id=trie_count)),
        )
        with pytest.raises(GRAdmissionError, match="trie_id"):
            _validate_gr_submission(core, bad)
        assert core.input_queue.empty()
        good = msgspec.structs.replace(
            request,
            items=(
                msgspec.structs.replace(request.items[0], trie_id=trie_count - 1),
                request.items[1],
            ),
        )
        _validate_gr_submission(core, good)
        core._handle_submit_gr_session(good)
        assert core.input_queue.get_nowait()[1] is good and core.input_queue.empty()


@pytest.mark.l1  # type: ignore[misc]
def test_ascend_child_does_not_start_native_core_when_required_patching_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    import vllm_gr.patch as runtime_patch
    from tests.helpers.ascend_platform import AscendGRPlatform
    from vllm_gr import platforms
    from vllm_gr.v1.engine import engine_core_patch

    _install_fake_ascend_config(monkeypatch, mock.Mock(), install=False)
    native_entry = mock.Mock()
    monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
    monkeypatch.setattr(
        platforms, "get_current_gr_platform", mock.Mock(return_value=AscendGRPlatform())
    )
    config = SimpleNamespace(
        additional_config={"vllm_gr": {"gr": {}}},
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    monkeypatch.setattr(
        runtime_patch,
        "initialize_engine_core_beam_patches",
        mock.Mock(side_effect=RuntimeError("required child patch failed")),
    )
    with pytest.raises(RuntimeError, match="required child patch failed"):
        engine_core_patch.run_engine_core(vllm_config=config)
    native_entry.assert_not_called()


pytestmark = pytest.mark.cpu_test
