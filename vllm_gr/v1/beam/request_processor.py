# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare an entire Beam batch before its first native ADD."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any

import numpy as np
from vllm.v1.request import Request

from vllm_gr.config import execution
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.v1.beam import admission
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchItem,
    BeamBatchRequest,
    GRAdmissionError,
)

PreparedRequest = tuple[Request, int]
PreparedBatch = tuple[PreparedRequest, ...]


class BeamRequestProcessor:
    """Convert wire members to owned native requests without registering them."""

    def __init__(
        self,
        config: Any,
        preprocess_request: Callable[[Any], PreparedRequest],
        platform_validator: Callable[[BeamBatchRequest], None] | None = None,
    ) -> None:
        self.config = config
        self.preprocess_request = preprocess_request
        self.platform_validator = platform_validator

    def validate_request(self, batch: BeamBatchRequest, trie_count: int) -> None:
        """Check caller arguments even when an in-process engine is paused."""
        try:
            admission.validate_gr_request(batch, config=self.config, trie_count=trie_count)
        except ValueError as error:
            raise GRAdmissionError(str(error)) from error

    def prepare(self, batch: BeamBatchRequest, trie_count: int) -> PreparedBatch:
        self.validate_request(batch, trie_count)
        # Deployment faults must follow native preprocessing error handling.
        execution.validate_gr_execution_runtime(self.config)
        try:
            admission.validate_gr_device_config(
                self.config, batch, platform_validator=self.platform_validator
            )
        except GRDeviceRequestError as error:
            raise GRAdmissionError(str(error)) from error
        entries = tuple(self._prepare_member(item) for item in batch.items)
        for index, (request, _) in enumerate(entries):
            # Native tokens are placeholders. Only the device can finish a beam.
            request.sampling_params.ignore_eos = True
            request.sampling_params.stop_token_ids = []
            request.gr_batch_request = batch
            request.gr_batch_member_index = index
        return entries

    def _prepare_member(self, item: BeamBatchItem) -> PreparedRequest:
        source = item.request
        tokens = source.prompt_token_ids
        if tokens.max() > np.iinfo(np.int32).max:
            raise GRAdmissionError("GR prompt token IDs must fit in signed int32")
        owned = copy(source)
        owned.prompt_token_ids = tokens.astype(np.int32)
        if source.block_hashes is not None:
            owned.block_hashes = source.block_hashes.copy()
        owned.sampling_params = copy(source.sampling_params)
        return self.preprocess_request(owned)
