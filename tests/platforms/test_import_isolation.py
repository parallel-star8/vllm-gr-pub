# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Subprocess checks for backend infrastructure import isolation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.paths import REPO_ROOT


@pytest.mark.l1  # type: ignore[misc]
def test_package_import_defers_runtime_checks_and_runs_opencv_before_grllm() -> None:
    code = """
import importlib.metadata
import sys
from types import ModuleType
from unittest.mock import patch


def unexpected_version(distribution):
    raise AssertionError(f"unexpected distribution lookup for {distribution}")


with patch.object(importlib.metadata, "version", unexpected_version):
    import vllm_gr

assert "vllm" not in sys.modules
assert "torch" not in sys.modules
assert "GRLLM" in dir(vllm_gr)
assert "GRLLM" not in vars(vllm_gr)

from vllm_gr import _env_check

with patch.object(_env_check, "check_opencv_env", side_effect=RuntimeError("bad ABI")):
    try:
        vllm_gr.GRLLM
    except RuntimeError as exc:
        assert str(exc) == "bad ABI"
    else:
        raise AssertionError("preflight failure should stop the lazy import")
assert "vllm_gr.entrypoints.llm" not in sys.modules
assert "GRLLM" not in vars(vllm_gr)

frontend = ModuleType("vllm_gr.entrypoints.llm")
frontend.GRLLM = object()
sys.modules[frontend.__name__] = frontend
with patch.object(_env_check, "check_opencv_env") as preflight:
    assert vllm_gr.GRLLM is frontend.GRLLM
    assert vllm_gr.GRLLM is frontend.GRLLM
    preflight.assert_called_once_with()
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "platform_name", ["MtmlMUSAPlatform", "NonMtmlMUSAPlatform"]
)
def test_platform_package_and_builtins_do_not_load_hardware_modules(platform_name: str) -> None:
    project_root = REPO_ROOT
    code = """
import sys

import vllm_gr.platforms

assert "vllm_gr.config.parser" not in sys.modules
assert "vllm_gr.config.models" not in sys.modules

for module_name in (
    "torch_npu",
    "torch_mlu",
    "vllm_ascend",
    "vllm_mlu",
    "vllm_musa",
    "vllm_gr.platforms.mlu.platform",
    "vllm_gr.platforms.musa.platform",
    "vllm_gr.v1.worker.mlu.worker",
    "vllm_gr.v1.attention.backends.beam_attn_gpu",
    "vllm_gr.platforms.npu.runtime",
    "vllm_gr.platforms.npu.kv_cache",
    "vllm_gr.platforms.npu.model_runner",
):
    assert module_name not in sys.modules, module_name

from vllm_gr.platforms import BUILTIN_PROBES
assert set(BUILTIN_PROBES) == {"cuda", "rocm", "ascend", "musa", "mlu"}
assert "torch_npu" not in sys.modules

from tests.helpers.native_platform import native_platform
import vllm.platforms
vllm.platforms.current_platform = native_platform("CUDA", "cuda")
from vllm_gr.platforms import get_current_gr_platform
assert get_current_gr_platform().backend_id == "cuda"
assert "vllm_gr.platforms.npu.gr_platform" not in sys.modules
assert not any(name.startswith("vllm_gr.platforms.mlu") for name in sys.modules)
assert not any(name.startswith("vllm_gr.v1.worker.mlu") for name in sys.modules)
assert "vllm_musa" not in sys.modules
assert "vllm_gr.platforms.musa.platform" not in sys.modules

from types import ModuleType

from vllm_gr.platforms import UnsupportedBackendError

vllm.platforms.current_platform = native_platform("OOT", "musa")
try:
    get_current_gr_platform()
except UnsupportedBackendError:
    pass
else:
    raise AssertionError("A device name alone must not match the native MUSA platform")
assert "vllm_musa" not in sys.modules

package = ModuleType("vllm_musa")
native_module = ModuleType("vllm_musa.platform")
native_module.MUSAPlatformBase = type(
    "MUSAPlatformBase",
    (type(vllm.platforms.current_platform),),
    {"device_type": "musa", "__module__": native_module.__name__},
)
native_module.MUSAPlatform = type(
    sys.argv[1], (native_module.MUSAPlatformBase,), {"__module__": native_module.__name__}
)
sys.modules[package.__name__] = package
sys.modules[native_module.__name__] = native_module

vllm.platforms.current_platform = native_module.MUSAPlatform()
platform = get_current_gr_platform()
assert platform.backend_id == "musa"
assert isinstance(platform, native_module.MUSAPlatform)
assert platform.get_gr_worker_cls() == "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"
assert "vllm_gr.v1.worker.musa" not in sys.modules

from vllm_gr.v1.worker.prefill_graph_runner import get_active_v1_prefill_graph_runner_cls

try:
    get_active_v1_prefill_graph_runner_cls()
except NotImplementedError as exc:
    assert "not migrated" in str(exc)
else:
    raise AssertionError("MUSA prefill graph runner must fail with a migration message")
"""

    subprocess.run(
        [sys.executable, "-c", code, platform_name],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_obsolete_installed_entry_point_cannot_replace_native_cuda(tmp_path: Path) -> None:
    # Reproduce an environment that still contains a distribution from the
    # retired plugin system. Its broken import must be irrelevant to selection.
    dist = tmp_path / "stale_gr_plugin-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: stale-gr-plugin\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[vllm_gr.platform_backends]\ncuda = missing_plugin:replacement\n"
    )
    code = """
import os
import sys
from importlib import metadata
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
assert any(entry.value == "missing_plugin:replacement" for entry in
           metadata.entry_points(group="vllm_gr.platform_backends"))
from tests.helpers.native_platform import native_platform
import vllm.platforms as native
native.current_platform = native_platform("CUDA","cuda")
os.environ["VLLM_GR_BACKEND"] = "old-replacement"
os.environ["VLLM_GR_DISABLE_BUILTIN_BACKENDS"] = "cuda"

installed_entry_points = metadata.entry_points
def current_group_only(*, group):
    assert group == "vllm_gr.platform_plugins", group
    return installed_entry_points(group=group)
with patch.object(metadata, "entry_points", side_effect=current_group_only):
    from vllm_gr.platforms import get_current_gr_platform

    assert type(get_current_gr_platform()).__module__ == "vllm_gr.platforms.cuda.platform"
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_plugin_initialization_does_not_import_ascend() -> None:
    project_root = REPO_ROOT
    code = """
import sys
from unittest.mock import patch

# On Ascend images, importing torch autoloads the torch_npu device backend
# (torch >= 2.10 entry-point auto-loading) and importing vllm activates the
# vendor ascend platform plugin during platform detection. Those vendor
# imports are properties of the machine image, not of vllm-gr's backend
# selection, so they cannot be forbidden here. The enforceable isolation
# contract is that vllm-gr's own Ascend integration stays unloaded while the
# CUDA integration initializes.
blocked = (
    "vllm_gr.platforms.npu.runtime",
    "vllm_gr.platforms.npu.spawn_patch",
    "vllm_gr.platforms.npu.kv_cache",
    "vllm_gr.platforms.npu.model_runner",
    "vllm_gr.platforms.mlu.platform",
    "vllm_gr.platforms.mlu.config_patch",
    "vllm_gr.v1.worker.mlu.worker",
)

def reject_ascend(event, args):
    # Metadata probes (find_spec) are allowed; importing the GR Ascend
    # integration is not.
    if event == "import" and args[0] in blocked:
        raise AssertionError(f"unselected backend imported: {args[0]}")

sys.addaudithook(reject_ascend)
import vllm.platforms
from tests.helpers.cuda_platform import CudaGRPlatform
from vllm.platforms.cuda import CudaPlatform

# The real CUDA class provides concrete methods needed during vLLM startup.
platform = CudaPlatform()
assert isinstance(platform, CudaGRPlatform.native_platform_type)
if not __import__("torch").cuda.is_available():
    # No device is visible on host-only builds. Stub the capability on the
    # class: initialize_runtime installs the GR platform instance as
    # current_platform, and that instance inherits the stub through the MRO.
    CudaPlatform.get_device_capability = classmethod(
        lambda *args, **kwargs: None
    )

# vllm's fused-MoE import chain resolves CUTLASS support at module import
# through current_platform. Import it while the native platform is still
# selected: CUDA hosts provide the compiled op for the probe, and every
# other host short-circuits on is_cuda() == False. After the CUDA platform
# switch below, the cached modules need no re-execution, so a host whose
# vllm build lacks CUDA ops (an Ascend image) cannot crash in the probe.
import vllm.v1.core.sched.scheduler  # noqa: F401

vllm.platforms.current_platform = platform

from vllm_gr.platforms import compat
from vllm_gr.plugin import initialize_runtime

# The subprocess simulates CUDA on hosts with different vendor wheel metadata.
# Keep the real initialization and version checks, but supply CUDA's vLLM pin.
installed_version = compat.installed_version

def cuda_version(distribution):
    if distribution == "vllm":
        return compat.SUPPORTED_VLLM_VERSION
    return installed_version(distribution)

with patch.object(compat, "installed_version", side_effect=cuda_version):
    first = initialize_runtime()
    assert first["patch_count"] > 0, first
    assert set(first["patches"].values()) == {"applied"}, first
    second = initialize_runtime()
    assert second["patch_count"] == 0, second
    assert set(second["patches"].values()) == {"already_applied"}, second
assert not any(name in sys.modules for name in blocked)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.l1  # type: ignore[misc]
def test_full_logits_plugin_initialization_skips_sliced_logits_imports() -> None:
    code = """
import importlib.abc
import sys
from unittest.mock import patch

blocked = (
    "vllm_gr.v1.worker.sliced_logits_patch",
    "vllm_gr.ops.sliced_logits",
)

class RejectSlicedLogits(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked:
            raise AssertionError(f"full-logits plugin attempted to import {fullname}")

sys.meta_path.insert(0, RejectSlicedLogits())

from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.plugin import initialize_runtime

class FullLogitsPlatform(GRPlatform):
    enable_sliced_logits_patch = False

    def check_environment(self):
        return {}

with patch("vllm_gr.platforms.get_current_gr_platform", return_value=FullLogitsPlatform()):
    state = initialize_runtime()

assert state["patches"]["batch_and_fork"] in ("applied", "already_applied")
assert not any(name in sys.modules for name in blocked)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "module_name",
    [
        "vllm_gr.v1.worker.cuda.gpu_postprocess_workspace",
        "vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch",
        "vllm_gr.v1.worker.model_runner_patch",
    ],
)
def test_shared_workspace_and_v2_do_not_import_v1_integration(module_name: str) -> None:
    project_root = REPO_ROOT
    code = """
import importlib
import importlib.abc
import os
import sys
from unittest.mock import Mock

blocked_packages = ("vllm_gr.platforms.npu.worker", "vllm_gr.platforms.npu.model_runner")

def forbidden(name):
    return name == "vllm_gr.v1.worker.model_runner_common" or any(
        name == package or name.startswith(package + ".") for package in blocked_packages
    )

class RejectInactiveIntegration(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if forbidden(fullname):
            raise AssertionError(f"unexpected integration dependency: {fullname}")

sys.meta_path.insert(0, RejectInactiveIntegration())
module_name = sys.argv[1]
importlib.import_module(module_name)
assert not any(forbidden(name) for name in sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", code, module_name],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
def test_runner_contracts_import_stays_hardware_free() -> None:
    code = """
import sys
from vllm_gr.v1.worker import cuda, model_runner_contracts, runner
from vllm_gr.v1.worker.cuda import v2

for package in (cuda, v2):
    assert not any(
        name.startswith(package.__name__ + ".")
        and (package is not cuda or name != v2.__name__)
        for name in sys.modules
    )
assert not any(
    name.startswith("vllm_gr.v1.worker.cuda.v1") for name in sys.modules
)
assert callable(model_runner_contracts.is_worker_runner_patched)
assert callable(runner.require_gr_runner)
for name in ("torch", "vllm", "torch_npu", "vllm_ascend",
             "vllm_gr.v1.worker.model_runner_common",
             "vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch"):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_shared_execution_imports_no_platform_implementation() -> None:
    code = """
import importlib
import os
import sys

# Exercise GR imports independently of third-party plugin autoload on the host.
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["VLLM_PLUGINS"] = ""

# Upstream Transformers, Accelerate and Triton can probe vendor backends
# just because they are installed. Disable those optional probes in this
# subprocess to test the shared GR modules' own imports on vendor hosts.
import importlib.util

_orig_find_spec = importlib.util.find_spec

def _hide_accelerator_probes(name, *args, **kwargs):
    if name in ("torch_npu", "torch_mlu", "triton", "pytorch-triton-xpu"):
        return None
    return _orig_find_spec(name, *args, **kwargs)

importlib.util.find_spec = _hide_accelerator_probes

for suffix in (
    "worker.gr_execution",
    "worker.model_runner_common",
    "worker.model_runner_patch",
    "worker.gr_startup",
    "worker.runner",
    "worker.readiness",
    "engine.startup",
):
    importlib.import_module("vllm_gr.v1." + suffix)

unexpected = [
    name for name in sys.modules
    if name.startswith((
        "vllm_gr.v1.worker.cuda.", "vllm_gr.platforms.npu.",
        "vllm_gr.v1.worker.mlu.", "vllm_gr.platforms.mlu",
    ))
    or name.partition(".")[0] in ("torch_npu", "torch_mlu", "vllm_mlu")
]
assert not unexpected, unexpected
"""
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True, timeout=120)
