# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Verify the official NPU Worker retains ownership of device initialization."""

import subprocess
import sys

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_ascend_subclass_preserves_initialization_order_and_native_class() -> None:
    code = """
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

events = []
class NativeWorker:
    def __init__(self):
        events.append("native_init")
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_active_seqs=1),
            additional_config={},
        )
        self.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
    def init_device(self):
        events.append("native_device")
        events.append("native_workspace")
        self.model_runner = self._make_model_runner()
    def _make_model_runner(self):
        events.append("native_runner")
        return SimpleNamespace(vllm_config=self.vllm_config, model_memory_usage=256)
    def determine_available_memory(self):
        events.append("native_memory")
        if self.cache_config.kv_cache_memory_bytes is not None:
            return self.cache_config.kv_cache_memory_bytes
        return (1024 - self.model_runner.model_memory_usage) // 2
    def compile_or_warm_up_model(self):
        events.append("native_warmup")
        return self.model_runner.model_memory_usage

native = ModuleType("vllm_ascend.worker.worker")
native.NPUWorker = NativeWorker
sys.modules[native.__name__] = native
vllm = ModuleType("vllm")
vllm.envs = SimpleNamespace(VLLM_ENABLE_STARTUP_PLAN=True)
sys.modules["vllm"] = vllm
logger = ModuleType("vllm.logger")
logger.init_logger = lambda _: SimpleNamespace(info=lambda *_: None)
sys.modules[logger.__name__] = logger
hot_update = ModuleType("vllm_gr.v1.worker.hot_update")
hot_update.reload_trie = None
sys.modules[hot_update.__name__] = hot_update
readiness = ModuleType("vllm_gr.v1.engine.worker_readiness")
readiness.worker_backend_readiness = lambda worker: worker.model_runner
sys.modules[readiness.__name__] = readiness
fake_runner = ModuleType("vllm_gr.v1.worker.npu.v2.runner")
def profile_graphs():
    events.append("graph_profile")
    return 176
def bind_runner(runner, config):
    events.append("gr_bind")
    assert config is beam
    runner._gr_ascend_beam = SimpleNamespace(
        reserved_memory_bytes=lambda: 96,
        profile_graph_memory=profile_graphs,
        warmup_beam_advance=lambda: events.append("gr_beam_warmup"),
    )
    return runner
fake_runner.bind_beam_runner = bind_runner
sys.modules[fake_runner.__name__] = fake_runner
worker_module = importlib.import_module("vllm_gr.v1.worker.npu.worker")
plan_key = worker_module.ASCEND_KV_PLAN_KEY
beam = SimpleNamespace(beam_max_width=32, attention_backend=None)
ordinary = SimpleNamespace(beam_max_width=None, attention_backend=None)
with patch("vllm_gr.platforms.ascend.config_compat.install_ascend_config_filter",
           side_effect=lambda: events.append("filter")), \\
     patch("vllm_gr.platforms.install_gr_platform_on_worker",
           side_effect=lambda cfg: events.append("install_platform")), \\
     patch.object(worker_module.GRConfig, "from_vllm_config", return_value=beam) as config:
    worker = worker_module.AscendGRWorker()
    worker.vllm_config.use_v2_model_runner = False
    try:
        worker._make_model_runner()
    except ValueError as error:
        assert "ModelRunner V2" in str(error)
    else:
        raise AssertionError("Obsolete runner reached the vendor factory")
    worker.vllm_config.use_v2_model_runner = True
    worker.init_device()
    assert worker.get_gr_worker_readiness() is worker.model_runner
    assert type(worker).init_device is NativeWorker.init_device
    assert worker.model_runner.vllm_config is worker.vllm_config
    assert worker.vllm_config.additional_config[plan_key] == (7, 1)
    assert worker.determine_available_memory() == 160
    assert worker.available_kv_cache_memory_bytes == 160
    assert worker.compile_or_warm_up_model() == 352
    assert worker.model_runner.model_memory_usage == 256
    worker.cache_config.kv_cache_memory_bytes = 1024
    assert worker.determine_available_memory() == 1024
    assert worker.compile_or_warm_up_model() == 256
    assert events == ["filter", "native_init", "install_platform", "native_device", "native_workspace",
                      "native_runner", "gr_bind", "native_memory", "graph_profile", "native_warmup",
                      "gr_beam_warmup", "native_memory", "native_warmup", "gr_beam_warmup"], events
    events.clear()
    larger = worker_module.AscendGRWorker()
    larger.vllm_config.scheduler_config.max_num_active_seqs = 8
    larger.init_device()
    assert larger.vllm_config.additional_config[plan_key] == (7, 8)
    events.clear()
    config.return_value = ordinary
    standard = worker_module.AscendGRWorker()
    standard.init_device()
    assert not hasattr(standard.model_runner, "_gr_ascend_beam")
    assert plan_key not in standard.vllm_config.additional_config
    assert events == ["filter", "native_init", "install_platform", "native_device",
                      "native_workspace", "native_runner"], events
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ascend_v2_kv_policy_requests_contiguous_pages_for_beam_only() -> None:
    code = """
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

class FullAttentionSpec:
    page_size_bytes = real_page_size_bytes = 128

class AscendBeamAttentionImpl:
    pass

vendor_calls = []
def native(layer, config, spec):
    vendor_calls.append((layer, config, spec))
    return layer.native_result

modules = {
    "torch": {},
    "vllm.v1.kv_cache_interface": {"FullAttentionSpec": FullAttentionSpec},
    "vllm_gr.v1.attention.backends.ascend_v2": {
        "AscendBeamAttentionImpl": AscendBeamAttentionImpl,
    },
    "vllm_ascend.worker.v2": {
        "attn_utils": SimpleNamespace(requires_contiguous_pa_kv_cache=native),
    },
}
for name, fields in modules.items():
    module = ModuleType(name)
    vars(module).update(fields)
    sys.modules[name] = module

from vllm_ascend.worker.v2 import attn_utils
from vllm_gr.config import GRConfig
from vllm_gr.v1.worker.npu.v2.kv_cache import install_beam_kv_allocation_policy

layer = SimpleNamespace(impl=AscendBeamAttentionImpl(), native_result=False)
config = SimpleNamespace(beam_max_width=32)
spec = FullAttentionSpec()
with patch.object(GRConfig, "from_vllm_config", side_effect=lambda cfg: cfg):
    install_beam_kv_allocation_policy()
    patched = attn_utils.requires_contiguous_pa_kv_cache
    install_beam_kv_allocation_policy()
    assert attn_utils.requires_contiguous_pa_kv_cache is patched
    assert patched(layer, config, spec) is True
    assert vendor_calls == []
    spec.page_size_bytes *= 2
    assert patched(layer, config, spec) is False
    spec.page_size_bytes = spec.real_page_size_bytes
    config.beam_max_width = None
    assert patched(layer, config, spec) is False
    layer = SimpleNamespace(impl=object(), native_result=True)
    config.beam_max_width = 32
    assert patched(layer, config, spec) is True
    assert len(vendor_calls) == 3
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
