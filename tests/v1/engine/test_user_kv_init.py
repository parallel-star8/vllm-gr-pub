# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"
"""User KV validation before Worker startup and binding after readiness."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.gr_config import config_host
from vllm_gr import platforms
from vllm_gr.config.models import GRConfig, UserKVConfig
from vllm_gr.engine import arg_utils
from vllm_gr.platforms.interface import GRPlatform, UnspecifiedGRPlatform
from vllm_gr.v1.engine import worker_readiness
from vllm_gr.v1.engine.engine_core_patch import make_patched_engine_init
from vllm_gr.v1.engine.user_kv_init import init_user_kv_cache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_GRAPH_RPC = "get_gr_beam_graph_runtime_stats"
_CAPTURES = {
    "gr_prefill_captures": [[16, 1], [64, 2]],
    "gr_prefill_kv_bounds": {"16:1": 32, "64:2": 128},
    "captured_shapes": [(1, 8), (2, 16)],
}
_INVALID_CONFIGS = [
    pytest.param("unsupported", r"^gr\.user_kv is not supported on this platform$", id="platform"),
    pytest.param("eager", "requires graph mode", id="eager"),
    pytest.param("world_size", r"requires a single Ascend rank \(world_size=1\)", id="multi-rank"),
]


def _runtime(*, enabled: bool = True) -> SimpleNamespace:
    runtime: SimpleNamespace = config_host()
    runtime.device_config = SimpleNamespace(device_type="npu")
    runtime.model_config.enforce_eager = False
    runtime.model_config.disable_cascade_attn = False
    runtime.parallel_config = SimpleNamespace(world_size=1)
    user_kv = UserKVConfig(True, "test", 1, 2) if enabled else UserKVConfig()
    GRConfig(beam_max_width=8, user_kv=user_kv).write_to_vllm_config(runtime)
    return runtime


def _invalid_runtime(reason: str) -> tuple[SimpleNamespace, GRPlatform]:
    runtime = _runtime()
    if reason == "unsupported":
        return runtime, UnspecifiedGRPlatform()
    if reason == "eager":
        runtime.model_config.enforce_eager = True
    elif reason == "world_size":
        runtime.parallel_config.world_size = 2
    return runtime, AscendGRPlatform()


@pytest.fixture
def engine() -> SimpleNamespace:
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16)
    scheduler = SimpleNamespace(
        bind_gr_trie_count=Mock(),
        cache_config=SimpleNamespace(block_size=16),
        kv_cache_manager=SimpleNamespace(
            enable_caching=True,
            block_pool=SimpleNamespace(num_gpu_blocks=8),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)]),
        ),
    )
    return SimpleNamespace(
        shutdown=Mock(),
        vllm_config=_runtime(),
        scheduler=scheduler,
        model_executor=SimpleNamespace(collective_rpc=Mock(), shutdown=Mock()),
    )


def _native_init(engine: SimpleNamespace, vllm_config: SimpleNamespace) -> None:
    engine.vllm_config = vllm_config


@pytest.mark.parametrize(("reason", "message"), _INVALID_CONFIGS)
def test_user_kv_driver_rejects_static_config(
    monkeypatch: pytest.MonkeyPatch, reason: str, message: str
) -> None:
    runtime, platform = _invalid_runtime(reason)
    args = SimpleNamespace(additional_config=runtime.additional_config, worker_cls="test.Worker")
    monkeypatch.setattr(arg_utils, "get_current_gr_platform", lambda: platform)
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", Mock(return_value=runtime))
    normalize = Mock()
    monkeypatch.setattr(platform, "check_and_update_gr_config", normalize)

    with pytest.raises(ValueError, match=message):
        arg_utils.create_engine_config(args)
    normalize.assert_not_called()


@pytest.mark.parametrize(("reason", "message"), _INVALID_CONFIGS)
def test_user_kv_engine_rejects_static_config_before_native_init(
    monkeypatch: pytest.MonkeyPatch, reason: str, message: str
) -> None:
    runtime, platform = _invalid_runtime(reason)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **_: platform)

    def native_init(_owner: SimpleNamespace, vllm_config: SimpleNamespace) -> None:
        pytest.fail("invalid User KV settings reached native Worker startup")

    with pytest.raises(ValueError, match=message):
        make_patched_engine_init(native_init)(SimpleNamespace(), vllm_config=runtime)


def test_user_kv_init_accepts_ascend_normalized_config(
    monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace
) -> None:
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **_: AscendGRPlatform())
    ready = Mock(return_value=1)
    monkeypatch.setattr(worker_readiness, "verify_engine_backend_readiness", ready)

    def rpc(method: object) -> list[object]:
        ready.assert_called_once_with(engine)
        return [_CAPTURES]

    engine.model_executor.collective_rpc.side_effect = rpc
    make_patched_engine_init(_native_init)(engine, engine.vllm_config)

    engine.model_executor.collective_rpc.assert_called_once_with(_GRAPH_RPC)
    engine.scheduler.bind_gr_trie_count.assert_called_once_with(1)
    policy = engine.scheduler._gr_user_kv_cache.graph_policy
    policy.validate_prefill(16, 32)
    policy.validate_decode_width(8)
    with pytest.raises(ValueError, match="exact TND Prefill"):
        policy.validate_prefill(16, 33)
    with pytest.raises(ValueError, match="xllm Beam FULL"):
        policy.validate_decode_width(16)
    engine.model_executor.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "no-groups",
        "multiple-groups",
        "sliding-window",
        "chunked-attention",
        "non-causal",
        "block-size-mismatch",
        "prefix-caching-disabled",
        "no-free-block-budget",
    ],
)
def test_user_kv_native_kv_validation_precedes_graph_probe(
    monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace, reason: str
) -> None:
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **_: AscendGRPlatform())
    manager = engine.scheduler.kv_cache_manager
    groups = manager.kv_cache_config.kv_cache_groups
    group = groups[0]
    message = "dense KV group"
    if reason == "no-groups":
        groups.clear()
    elif reason == "multiple-groups":
        groups.append(KVCacheGroupSpec(["other"], group.kv_cache_spec))
    elif reason == "sliding-window":
        group.kv_cache_spec = replace(group.kv_cache_spec, sliding_window=32)
    elif reason == "chunked-attention":
        group.kv_cache_spec = replace(group.kv_cache_spec, attention_chunk_size=32)
    elif reason == "non-causal":
        group.kv_cache_spec = replace(group.kv_cache_spec, non_causal=True)
    elif reason == "block-size-mismatch":
        engine.scheduler.cache_config.block_size = 32
    elif reason == "prefix-caching-disabled":
        manager.enable_caching = False
    elif reason == "no-free-block-budget":
        manager.block_pool.num_gpu_blocks = 3
        message = "must leave native KV capacity"

    with pytest.raises(ValueError, match=message):
        init_user_kv_cache(engine, GRConfig.from_vllm_config(engine.vllm_config))
    engine.model_executor.collective_rpc.assert_not_called()
    assert not hasattr(engine.scheduler, "_gr_user_kv_cache")


@pytest.mark.parametrize(
    ("reports", "message"),
    [
        pytest.param([], "exactly one Ascend Worker graph report", id="no-report"),
        pytest.param(
            [_CAPTURES, _CAPTURES], "exactly one Ascend Worker graph report", id="two-reports"
        ),
        pytest.param([None], "invalid Ascend Worker graph report", id="malformed-report"),
        pytest.param(
            [{**_CAPTURES, "gr_prefill_kv_bounds": {}}],
            "TND Prefill and xllm Beam FULL captures",
            id="missing-prefill",
        ),
        pytest.param(
            [{**_CAPTURES, "captured_shapes": [(2, 16)]}],
            "TND Prefill and xllm Beam FULL captures",
            id="missing-decode",
        ),
    ],
)
def test_user_kv_engine_shutdown_after_graph_probe_failure(
    monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace, reports: list[object], message: str
) -> None:
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **_: AscendGRPlatform())
    ready = Mock(return_value=1)
    monkeypatch.setattr(worker_readiness, "verify_engine_backend_readiness", ready)
    engine.model_executor.collective_rpc.return_value = reports

    with pytest.raises(ValueError, match=message):
        make_patched_engine_init(_native_init)(engine, engine.vllm_config)

    ready.assert_called_once_with(engine)
    engine.model_executor.collective_rpc.assert_called_once_with(_GRAPH_RPC)
    engine.shutdown.assert_called_once_with()
    engine.model_executor.shutdown.assert_not_called()
    engine.scheduler.bind_gr_trie_count.assert_not_called()
    assert not hasattr(engine.scheduler, "_gr_user_kv_cache")


def test_disabled_user_kv_keeps_standard_engine_startup(
    monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace
) -> None:
    engine.vllm_config = _runtime(enabled=False)
    discover = Mock()
    monkeypatch.setattr(platforms, "get_current_gr_platform", discover)
    ready = Mock(return_value=1)
    monkeypatch.setattr(worker_readiness, "verify_engine_backend_readiness", ready)

    make_patched_engine_init(_native_init)(engine, engine.vllm_config)

    discover.assert_not_called()
    ready.assert_called_once_with(engine)
    engine.model_executor.collective_rpc.assert_not_called()
    engine.scheduler.bind_gr_trie_count.assert_called_once_with(1)
    assert not hasattr(engine.scheduler, "_gr_user_kv_cache")
