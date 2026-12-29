# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR prompt hash reuse preserves the native vLLM hashing contract."""

from collections import deque
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1 import engine as native_engine
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine.core import EngineCore

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.prompt_hash_memo import (
    _entry_charge,
    _PromptHashMemo,
    preprocess_gr_prompt,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_BLOCK = 4
_SEED = b"a" * 32


class _Core:
    """Preprocessing and hashing remain native."""

    _prepare_gr_batch = GREngineCore._prepare_gr_batch
    _admit_gr_batch = GREngineCore._admit_gr_batch
    scheduler = SimpleNamespace(gr_trie_count=1, gr_batch_admission=lambda *_: nullcontext())

    def __init__(self) -> None:
        if not hasattr(native_engine, "PrefixHashConfig"):
            pytest.skip("native frontend prompt hashing is unavailable")
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            lora_config=None,
            watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        )
        self.prefix_hash_config = native_engine.PrefixHashConfig("sha256", _BLOCK, _SEED)
        self.mm_receiver_cache = None
        self.hashed_blocks = 0
        self.preprocessed = 0
        original_hasher = kv_cache_utils.get_request_block_hasher(_BLOCK, sha256)

        def hash_request(request: Any) -> list[Any]:
            hashes = cast(list[Any], original_hasher(request))
            self.hashed_blocks += len(hashes)
            return hashes

        self.request_block_hasher = hash_request
        self.batch_queue: deque[Any] = deque(maxlen=2)
        self.batch_queue_size = 2
        self.added: list[Any] = []
        self._gr_prompt_hash_memo: _PromptHashMemo | None = None

    def preprocess_add_request(self, request: Any) -> tuple[Any, int]:
        self.preprocessed += 1
        return cast(tuple[Any, int], EngineCore.preprocess_add_request(cast(Any, self), request))

    def add_request(self, request: Any, wave: int) -> None:
        self.added.append((request, wave))


def _core(monkeypatch: pytest.MonkeyPatch) -> _Core:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    return _Core()


def _owned(tokens: list[int]) -> Any:
    request = copy(make_batch_request(prompt_token_ids=tokens).items[0].request)
    request.prompt_token_ids = request.prompt_token_ids.astype(np.int32)
    return request


def test_memo_reuses_exact_native_hashes_without_sharing_mutable_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    reference, _ = core.preprocess_add_request(_owned(tokens))
    core.hashed_blocks = 0

    miss, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == 2
    hit, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == 2
    assert hit.block_hashes == miss.block_hashes == reference.block_hashes
    assert hit.block_hashes is not miss.block_hashes

    hit.block_hashes.clear()
    again, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert again.block_hashes == reference.block_hashes
    assert core.hashed_blocks == 2


def test_partial_tail_and_incremental_native_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    first, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5]))
    hit_tokens = [1, 2, 3, 4, 6, 7, 8]
    hit, _ = preprocess_gr_prompt(core, _owned(hit_tokens))
    assert core.hashed_blocks == 1
    assert hit.block_hashes == first.block_hashes

    reference, _ = core.preprocess_add_request(_owned(hit_tokens))
    hit.append_output_token_ids(9)
    reference.append_output_token_ids(9)
    assert len(hit.block_hashes) == 2
    assert hit.block_hashes == reference.block_hashes
    assert len(first.block_hashes) == 1

    different, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 5]))
    assert different.block_hashes[0] != first.block_hashes[0]


def test_memo_is_core_local_and_seed_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    other = _Core()
    tokens = [1, 2, 3, 4]
    first, _ = preprocess_gr_prompt(core, _owned(tokens))
    second, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert second.block_hashes == first.block_hashes
    assert other.hashed_blocks == 1
    assert core._gr_prompt_hash_memo is not other._gr_prompt_hash_memo

    # A new native hash domain cannot replay the previous domain's chain.
    seed = b"b" * 32
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", seed)
    core.prefix_hash_config.none_hash = seed
    third, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == 2
    assert third.block_hashes != first.block_hashes

    # The process-global native seed can differ from a core's published seed.
    # In that case the optimization must defer to native hashing.
    inconsistent, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert other.hashed_blocks == 2
    assert inconsistent.block_hashes == third.block_hashes


def test_supplied_hashes_are_never_memoized(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    tokens = [1, 2, 3, 4]
    supplied = _owned(tokens)
    supplied.block_hashes = [b"s" * 32]
    external, _ = preprocess_gr_prompt(core, supplied)
    assert external.block_hashes == supplied.block_hashes
    assert core._gr_prompt_hash_memo is None
    native, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == 1
    assert native.block_hashes != external.block_hashes


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("cache_salt", "salt"),
        ("mm_features", [object()]),
        ("lora_request", object()),
        ("prompt_embeds", object()),
        ("prompt_is_token_ids", [True] * 4),
        ("resumable", True),
        ("kv_hints", object()),
    ],
)
def test_special_requests_delegate(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    core = _core(monkeypatch)
    request = _owned([1, 2, 3, 4])
    setattr(request, field, value)
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert request.block_hashes is None
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize(  # type: ignore[misc]
    "unsupported", ["disabled", "lookahead", "hash_algorithm", "missing_config"]
)
def test_unsupported_native_hash_contract_delegates(
    monkeypatch: pytest.MonkeyPatch, unsupported: str
) -> None:
    core = _core(monkeypatch)
    if unsupported == "disabled":
        core.vllm_config.cache_config.enable_prefix_caching = False
    elif unsupported == "lookahead":
        core.prefix_hash_config.num_lookahead_tokens = 1
    elif unsupported == "hash_algorithm":
        core.prefix_hash_config.hash_algo = "sha256_cbor"
    else:
        del core.prefix_hash_config
    request = _owned([1, 2, 3, 4])
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize("limit_by", ["entries", "bytes"])  # type: ignore[misc]
def test_memo_enforces_each_bound(monkeypatch: pytest.MonkeyPatch, limit_by: str) -> None:
    core = _core(monkeypatch)
    one_block_charge = _entry_charge(4 * _BLOCK, 1)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED),
        max_entries=1 if limit_by == "entries" else 8,
        max_bytes=one_block_charge if limit_by == "bytes" else one_block_charge * 8,
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3]))
    assert core.hashed_blocks == 0
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert core.hashed_blocks == 3


def test_memo_evicts_least_recently_used_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo((_BLOCK, _SEED), max_entries=2)

    first = [1, 2, 3, 4]
    second = [5, 6, 7, 8]
    third = [9, 10, 11, 12]
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(second))
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(third))
    # The intervening hit protects the first prompt, despite its older insertion.
    preprocess_gr_prompt(core, _owned(first))
    assert core.hashed_blocks == 3

    preprocess_gr_prompt(core, _owned(second))
    assert core.hashed_blocks == 4


def test_oversized_prompt_does_not_evict_existing_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED), max_bytes=_entry_charge(4 * _BLOCK, 1)
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    assert core.hashed_blocks == 5
    # Oversized requests do not evict an existing eligible entry.
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert core.hashed_blocks == 5


def test_failed_preprocessing_does_not_publish_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(core, "preprocess_add_request", Mock(side_effect=RuntimeError("failed")))
        with pytest.raises(RuntimeError, match="failed"):
            preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert core.hashed_blocks == 1


def test_gr_admission_keeps_native_preprocessing_and_wire_request_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config import execution
    from vllm_gr.v1.engine import beam_admission

    core = _core(monkeypatch)
    monkeypatch.setattr(execution, "require_beam_config", Mock())
    monkeypatch.setattr(execution, "validate_gr_execution_runtime", Mock())
    validate_device = Mock()
    monkeypatch.setattr("vllm_gr.v1.beam.admission.validate_gr_device_config", validate_device)
    monkeypatch.setattr(beam_admission, "validate_gr_request", Mock())
    batch = make_batch_request(prompt_token_ids=[1, 2, 3, 4])
    wire_request = batch.items[0].request
    assert wire_request.prompt_token_ids.dtype == np.int64

    GREngineCore.submit_gr_session(core, batch)
    GREngineCore.submit_gr_session(core, batch)
    assert validate_device.call_count == 2
    assert core.preprocessed == 2
    assert core.hashed_blocks == 1
    assert len(core.added) == 2
    assert core.added[0][0].block_hashes == core.added[1][0].block_hashes
    assert wire_request.block_hashes is None
    assert wire_request.prompt_token_ids.dtype == np.int64
