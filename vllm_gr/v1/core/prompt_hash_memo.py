# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded, EngineCore-local reuse of native hashes for plain Beam prompts."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import numpy.typing as npt

_MAX_ENTRIES = 1024
_MAX_BYTES = 16 * 1024 * 1024
_SHA256_BYTES = 32
_Domain = tuple[int, bytes]  # Native hash block size and first-block parent hash.
_HashChain = tuple[bytes, ...]


def _entry_charge(key_bytes: int, num_blocks: int) -> int:
    """Estimate retained storage, including per-hash and entry overhead."""
    return key_bytes + num_blocks * (_SHA256_BYTES + 64) + 256


class _PromptHashMemo:
    """LRU memo owned by one EngineCore and used only on the core thread.

    Hash identities do not own or pin native KV blocks. A native KV-cache
    reset does not invalidate the hashes; the bounded memo lives with the core.
    """

    def __init__(
        self,
        domain: _Domain,
        *,
        max_entries: int = _MAX_ENTRIES,
        max_bytes: int = _MAX_BYTES,
    ) -> None:
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("Prompt hash memo limits must be positive")
        self.domain = domain
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[bytes, _HashChain] = OrderedDict()
        self._retained_bytes = 0

    def get(self, key: bytes) -> _HashChain | None:
        hashes = self._entries.get(key)
        if hashes is not None:
            self._entries.move_to_end(key)
        return hashes

    def put(self, key: bytes, hashes: _HashChain) -> None:
        charge = _entry_charge(len(key), len(hashes))
        if charge > self.max_bytes or key in self._entries:
            return
        while self._entries and (
            len(self._entries) >= self.max_entries or self._retained_bytes + charge > self.max_bytes
        ):
            old_key, old_hashes = self._entries.popitem(last=False)
            self._retained_bytes -= _entry_charge(len(old_key), len(old_hashes))
        self._entries[key] = hashes
        self._retained_bytes += charge


def _native_domain(core: Any) -> _Domain | None:
    cache = getattr(getattr(core, "vllm_config", None), "cache_config", None)
    prefix = getattr(core, "prefix_hash_config", None)
    if (
        not getattr(cache, "enable_prefix_caching", False)
        or getattr(prefix, "hash_algo", None) != "sha256"
        or getattr(prefix, "num_lookahead_tokens", None) != 0
        or not callable(getattr(core, "request_block_hasher", None))
    ):
        return None
    block_size = getattr(prefix, "hash_block_size", None)
    seed = getattr(prefix, "none_hash", None)
    if (
        type(block_size) is not int
        or block_size <= 0
        or type(seed) is not bytes
        or len(seed) != _SHA256_BYTES
    ):
        return None

    from vllm.v1.core import kv_cache_utils

    # Native hashing reads this process-global value for the first block.
    # Do not reuse a chain if the core's published hash domain disagrees.
    if seed != getattr(kv_cache_utils, "NONE_HASH", None):
        return None
    return block_size, seed


def _plain_prompt(request: Any) -> npt.NDArray[np.int32] | None:
    if (
        getattr(request, "block_hashes", None) is not None
        or getattr(request, "resumable", False)
        or getattr(request, "mm_features", None)
        or getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None) is not None
        or getattr(request, "prompt_embeds", None) is not None
        or getattr(request, "prompt_is_token_ids", None) is not None
        or getattr(request, "kv_hints", None) is not None
    ):
        return None
    tokens = request.prompt_token_ids
    if (
        isinstance(tokens, np.ndarray)
        and tokens.dtype == np.int32
        and tokens.ndim == 1
        and tokens.flags.c_contiguous
    ):
        return tokens
    return None


def preprocess_gr_prompt(core: Any, request: Any) -> tuple[Any, int]:
    """Preprocess an owned GR request, optionally reusing its full hash chain.

    The native frontend-hash field accepts a full chain. Only replay chains
    produced by native preprocessing in the same hash domain, never rewrite
    the native hash algorithm or memoize externally supplied hashes.
    """
    tokens = _plain_prompt(request)
    domain = _native_domain(core) if tokens is not None else None
    if tokens is None or domain is None:
        return core.preprocess_add_request(request)

    block_size, _ = domain
    num_blocks = len(tokens) // block_size
    if not num_blocks:
        return core.preprocess_add_request(request)
    full_tokens = num_blocks * block_size
    charge = _entry_charge(full_tokens * tokens.itemsize, num_blocks)
    memo = getattr(core, "_gr_prompt_hash_memo", None)
    if memo is None or memo.domain != domain:
        memo = core._gr_prompt_hash_memo = _PromptHashMemo(domain)
    if charge > memo.max_bytes:
        return core.preprocess_add_request(request)

    # Copy only the complete-block byte prefix into the immutable memo key:
    # no Python token list, per-block key, or retained mutable array view.
    with memoryview(tokens) as view:
        key = view[:full_tokens].tobytes()
    hashes = memo.get(key)
    if hashes is not None:
        # Native Request owns and appends to this list independently.
        request.block_hashes = list(hashes)
        return core.preprocess_add_request(request)

    preprocessed = core.preprocess_add_request(request)
    native_request = preprocessed[0]
    native_hashes = getattr(native_request, "block_hashes", None)
    if (
        getattr(native_request, "num_prompt_tokens", None) == len(tokens)
        and isinstance(native_hashes, list)
        and len(native_hashes) == num_blocks
        and all(type(value) is bytes and len(value) == _SHA256_BYTES for value in native_hashes)
    ):
        memo.put(key, tuple(native_hashes))
    return preprocessed
