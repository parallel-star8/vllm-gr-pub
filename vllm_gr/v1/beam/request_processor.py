# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare an entire Beam batch before its first native ADD."""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np
from vllm.v1.request import Request

from vllm_gr.config import execution
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.v1.beam import admission
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchRequest,
    GRAdmissionError,
)
from vllm_gr.v1.core.prompt_hash_memo import preprocess_gr_prompt

PreparedRequest = tuple[Request, int]
PreparedBatch = tuple[PreparedRequest, ...]


def validate_beam_request(config: Any, batch: BeamBatchRequest, trie_count: int) -> None:
    """Check caller arguments even when an in-process engine is paused."""
    try:
        admission.validate_gr_request(batch, config=config, trie_count=trie_count)
    except ValueError as error:
        raise GRAdmissionError(str(error)) from error


def prepare_beam_batch(core: Any, batch: BeamBatchRequest, trie_count: int) -> PreparedBatch:
    """Prepare the whole batch before registering any native request."""
    config = core.vllm_config
    validate_beam_request(config, batch, trie_count)
    # Deployment faults must follow native preprocessing error handling.
    execution.validate_gr_execution_runtime(config)
    try:
        admission.validate_gr_device_config(
            config, batch, platform_validator=getattr(core, "_gr_validate_platform_request", None)
        )
    except GRDeviceRequestError as error:
        raise GRAdmissionError(str(error)) from error
    return tuple(_prepare_member(core, batch, index) for index in range(len(batch.items)))


def _prepare_member(core: Any, batch: BeamBatchRequest, index: int) -> PreparedRequest:
    source = batch.items[index].request
    tokens = source.prompt_token_ids
    if tokens.max() > np.iinfo(np.int32).max:
        raise GRAdmissionError("GR prompt token IDs must fit in signed int32")
    owned = copy(source)
    owned.prompt_token_ids = tokens.astype(np.int32)
    if source.block_hashes is not None:
        owned.block_hashes = source.block_hashes.copy()
    owned.sampling_params = copy(source.sampling_params)
    request, wave = preprocess_gr_prompt(core, owned)
    # Native tokens are placeholders. Only the device can finish a beam.
    request.sampling_params.ignore_eos = True
    request.sampling_params.stop_token_ids = []
    request.gr_batch_request = batch
    request.gr_batch_member_index = index
    return request, wave
