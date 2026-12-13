# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""GR policy scopes preserve native KV ownership and allocation arguments."""

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager

from vllm_gr.v1.core.gr_kv_cache_manager import GRKVCacheManager

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "coordinator_type", [UnitaryKVCacheCoordinator, KVCacheCoordinatorNoPrefixCache]
)
def test_wrap_preserves_native_instances_and_pool(coordinator_type: type[Any]) -> None:
    manager: Any = object.__new__(KVCacheManager)
    coordinator = object.__new__(coordinator_type)
    pool = object()
    manager.coordinator = coordinator
    manager.block_pool = coordinator.block_pool = pool
    assert GRKVCacheManager.wrap(manager) is manager
    assert GRKVCacheManager.wrap(manager) is manager
    assert manager.coordinator is coordinator
    assert manager.block_pool is coordinator.block_pool is pool
    assert isinstance(manager, GRKVCacheManager)
    assert isinstance(coordinator, coordinator_type)


def test_wrap_rejects_unknown_manager_without_mutation() -> None:
    class OtherManager(KVCacheManager):
        pass

    manager: Any = object.__new__(OtherManager)
    with pytest.raises(ValueError, match="native vLLM KVCacheManager"):
        GRKVCacheManager.wrap(manager)
    assert type(manager) is OtherManager


def test_wrap_rejects_unknown_coordinator_without_mutation() -> None:
    manager: Any = object.__new__(KVCacheManager)
    manager.coordinator = SimpleNamespace()
    with pytest.raises(ValueError, match="uniform native KV cache coordinator"):
        GRKVCacheManager.wrap(manager)
    assert type(manager) is KVCacheManager


@pytest.mark.parametrize(
    "coordinator_type", [UnitaryKVCacheCoordinator, KVCacheCoordinatorNoPrefixCache]
)
def test_prompt_guards_have_distinct_scopes_and_restore_after_failure(
    monkeypatch: pytest.MonkeyPatch, coordinator_type: type[Any]
) -> None:
    manager: Any = object.__new__(KVCacheManager)
    manager.coordinator = object.__new__(coordinator_type)
    manager = GRKVCacheManager.wrap(manager)
    writes: list[int] = []
    monkeypatch.setattr(
        coordinator_type, "cache_blocks", lambda self, req, count: writes.append(count)
    )
    monkeypatch.setattr(
        KVCacheManager, "cache_blocks", lambda self, req, count: writes.append(count)
    )
    request = SimpleNamespace(num_prompt_tokens=32, gr_batch_request=object())
    ordinary = SimpleNamespace(num_prompt_tokens=32)
    manager.cache_blocks(request, 48)
    manager.coordinator.cache_blocks(request, 48)
    with pytest.raises(RuntimeError, match="native failure"), manager.prompt_cache_scope():
        manager.coordinator.cache_blocks(request, 48)
        manager.coordinator.cache_blocks(ordinary, 48)
        with manager.prompt_cache_scope():
            manager.coordinator.cache_blocks(request, 16)
        assert manager.coordinator.gr_schedule_active
        raise RuntimeError("native failure")
    assert not manager.coordinator.gr_schedule_active
    manager.coordinator.cache_blocks(request, 48)
    assert writes == [32, 48, 32, 48, 16, 48]


def test_allocation_scope_restores_and_cannot_overlap() -> None:
    manager: Any = object.__new__(GRKVCacheManager)
    with pytest.raises(RuntimeError, match="native failure"), manager.allocation_scope(None, None):
        with (
            pytest.raises(RuntimeError, match="cannot overlap"),
            manager.allocation_scope(None, None),
        ):
            pytest.fail("overlapping scope entered")
        raise RuntimeError("native failure")
    assert manager._gr_allocation is None


def test_allocate_forwards_native_parameters_and_reserves_owner_extent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager: Any = object.__new__(GRKVCacheManager)
    calls: list[Any] = []
    result = object()

    def allocate(self: Any, *args: Any, **kwargs: Any) -> object:
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(KVCacheManager, "allocate_slots", allocate)
    owner = SimpleNamespace(
        user_kv=None, request_ids=("owner",), max_decode_steps=3, issued_stages=[]
    )
    request = SimpleNamespace(request_id="owner", num_prompt_tokens=32, num_computed_tokens=16)
    blocks = object()
    with manager.allocation_scope(owner, None):
        assert (
            manager.allocate_slots(
                request,
                8,
                num_new_computed_tokens=4,
                new_computed_blocks=blocks,
                num_lookahead_tokens=99,
                num_external_computed_tokens=2,
                delay_cache_blocks=True,
                num_encoder_tokens=6,
                full_sequence_must_fit=True,
                reserved_blocks=7,
                has_scheduled_reqs=False,
                skip_zeroing_group_ids=(1,),
            )
            is result
        )
        with pytest.raises(RuntimeError, match="escaped the execution owner"):
            manager.allocate_slots(SimpleNamespace(request_id="other"), 1)
    assert calls == [
        (
            (request, 8),
            {
                "num_new_computed_tokens": 4,
                "new_computed_blocks": blocks,
                "num_lookahead_tokens": 7,
                "num_external_computed_tokens": 2,
                "delay_cache_blocks": True,
                "num_encoder_tokens": 6,
                "full_sequence_must_fit": True,
                "reserved_blocks": 7,
                "has_scheduled_reqs": False,
                "skip_zeroing_group_ids": (1,),
            },
        )
    ]


@pytest.mark.parametrize("method", ["allocate_slots", "get_computed_blocks", "cache_blocks"])
def test_native_method_signature(method: str) -> None:
    native = inspect.signature(getattr(KVCacheManager, method))
    gr = inspect.signature(getattr(GRKVCacheManager, method))
    assert [(p.name, p.kind, p.default) for p in gr.parameters.values()] == [
        (p.name, p.kind, p.default) for p in native.parameters.values()
    ]
