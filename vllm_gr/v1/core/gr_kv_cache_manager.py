# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native KV allocation with explicit GR ownership and prompt-cache scopes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.request import Request

if TYPE_CHECKING:
    from types import TracebackType

    from vllm_gr.v1.core.sched.beam_session import GRSessionState
    from vllm_gr.v1.core.user_kv_cache import UserKVCache


class _PromptCacheScope(KVCacheCoordinator):
    """Protect direct coordinator writes during a native scheduling pass."""

    gr_schedule_active = False

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        if self.gr_schedule_active and getattr(request, "gr_batch_request", None) is not None:
            num_computed_tokens = min(num_computed_tokens, request.num_prompt_tokens)
        super().cache_blocks(request, num_computed_tokens)


class GRUnitaryKVCacheCoordinator(_PromptCacheScope, UnitaryKVCacheCoordinator):
    pass


class GRKVCacheCoordinatorNoPrefixCache(_PromptCacheScope, KVCacheCoordinatorNoPrefixCache):
    pass


@dataclass(slots=True)
class _AllocationScope:
    manager: GRKVCacheManager
    owner: GRSessionState | None
    cache: UserKVCache | None
    planned_prefill: bool
    owner_ids: frozenset[str]
    managed_request_id: str | None
    failed_prefill: bool = False

    def __enter__(self) -> Self:
        if self.manager._gr_allocation is not None:
            raise RuntimeError("GR KV allocation scopes cannot overlap")
        self.manager._gr_allocation = self
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.manager._gr_allocation = None


@dataclass(slots=True)
class _PromptCacheGuard:
    coordinator: GRUnitaryKVCacheCoordinator | GRKVCacheCoordinatorNoPrefixCache
    previous: bool = False

    def __enter__(self) -> None:
        self.previous = self.coordinator.gr_schedule_active
        self.coordinator.gr_schedule_active = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.coordinator.gr_schedule_active = self.previous


class GRKVCacheManager(KVCacheManager):
    """Preserve native storage while owning GR allocation policy in methods.

    The manager guard is permanent. The coordinator guard is active only
    during schedule(), including its direct writes from allocate_slots().
    These are distinct scopes, just as before the subclass migration.
    """

    _gr_allocation: _AllocationScope | None = None
    coordinator: GRUnitaryKVCacheCoordinator | GRKVCacheCoordinatorNoPrefixCache

    @classmethod
    def wrap(cls, manager: KVCacheManager) -> GRKVCacheManager:
        """Adopt a freshly constructed native manager without rebuilding its pool."""
        if isinstance(manager, cls):
            return manager
        if type(manager) is not KVCacheManager:
            raise ValueError("GR scheduling requires the native vLLM KVCacheManager")
        coordinator_classes: dict[type[KVCacheCoordinator], type[KVCacheCoordinator]] = {
            UnitaryKVCacheCoordinator: GRUnitaryKVCacheCoordinator,
            KVCacheCoordinatorNoPrefixCache: GRKVCacheCoordinatorNoPrefixCache,
        }
        coordinator_cls = coordinator_classes.get(type(manager.coordinator))
        if coordinator_cls is None:
            raise ValueError("GR scheduling requires a uniform native KV cache coordinator")
        manager.coordinator.__class__ = coordinator_cls
        manager.__class__ = cls
        return cast("GRKVCacheManager", manager)

    def prompt_cache_scope(self) -> _PromptCacheGuard:
        return _PromptCacheGuard(self.coordinator)

    def allocation_scope(
        self,
        owner: GRSessionState | None,
        cache: UserKVCache | None,
        *,
        planned_prefill: bool = False,
    ) -> _AllocationScope:
        user_kv = owner.user_kv if owner is not None else None
        if cache is None:
            assert user_kv is None
        owner_ids = owner.request_ids if owner is not None else ()
        return _AllocationScope(
            self,
            owner,
            cache,
            planned_prefill,
            frozenset(owner_ids),
            owner_ids[0] if user_kv is not None else None,
        )

    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        scope = self._gr_allocation
        if (
            scope is not None
            and scope.planned_prefill
            and request.request_id == scope.managed_request_id
        ):
            assert scope.cache is not None and scope.owner is not None
            assert scope.owner.user_kv is not None
            return scope.cache.computed_blocks(scope.owner.user_kv)
        return super().get_computed_blocks(request, max_cache_hit_length)

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> KVCacheBlocks | None:
        scope = self._gr_allocation
        owner = scope.owner if scope is not None else None
        cache = scope.cache if scope is not None else None
        managed = scope is not None and request.request_id == scope.managed_request_id
        if owner is not None:
            assert scope is not None
            if request.request_id not in scope.owner_ids:
                raise RuntimeError("Asynchronous scheduling allocation escaped the execution owner")
            computed = request.num_computed_tokens + num_new_computed_tokens
            extent = request.num_prompt_tokens + owner.max_decode_steps
            num_lookahead_tokens = max(0, extent - computed - num_new_tokens)
        if managed:
            # A pre-replay rejection must not publish newly allocated APC blocks.
            delay_cache_blocks = True
        source = owner.user_kv.source if owner is not None and owner.user_kv is not None else None
        while True:
            result = super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=num_lookahead_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                delay_cache_blocks=delay_cache_blocks,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )
            if result is not None or cache is None or not cache.evict_idle(source):
                break
        if managed:
            assert scope is not None
            if scope.planned_prefill:
                scope.failed_prefill = result is None
        if result is None and owner is not None and owner.issued_stages:
            raise RuntimeError(
                "Asynchronous scheduling lost reserved KV capacity after Beam generation"
            )
        return result

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        if getattr(request, "gr_batch_request", None) is not None:
            num_computed_tokens = min(num_computed_tokens, request.num_prompt_tokens)
        super().cache_blocks(request, num_computed_tokens)
