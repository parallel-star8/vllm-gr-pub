# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Payload decoders for the vLLM-GR EngineCore wire protocol."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.serial_utils import MsgpackDecoder

from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest


class GRRequestType(Enum):
    SUBMIT_GR_SESSION = b"\x0a"


def decode_request_type(value: bytes) -> EngineCoreRequestType | GRRequestType:
    if value == GRRequestType.SUBMIT_GR_SESSION.value:
        return GRRequestType.SUBMIT_GR_SESSION
    return EngineCoreRequestType(value)


def validate_gr_wire_values() -> str | None:
    # Native FT_PAUSE owns 0x06. Keep the remaining retired GR bytes reserved.
    reserved = {b"\x07", b"\x08", b"\x09", GRRequestType.SUBMIT_GR_SESSION.value}
    for kind in EngineCoreRequestType:
        if kind.value in reserved:
            return f"Upstream {kind.name} conflicts with reserved GR byte {kind.value!r}"
    return None


def check_gr_wire_values() -> None:
    """Refuse to start a GR child with conflicting upstream message types."""
    if error := validate_gr_wire_values():
        raise RuntimeError(error)


@dataclass(frozen=True)
class EngineCoreDecoders:
    add_request: MsgpackDecoder
    submit_gr_session: MsgpackDecoder
    generic: MsgpackDecoder


def build_engine_core_decoders(
    oob_tensor_provider: Any, *, enable_prompt_embeds: bool = False, uni_executor: bool = False
) -> EngineCoreDecoders:
    """Build one decoder set for an EngineCore input socket thread."""
    decoder_kwargs = {"oob_tensor_provider": oob_tensor_provider}
    return EngineCoreDecoders(
        # Let the native decoder pin or copy embeddings for the in-process worker.
        add_request=MsgpackDecoder(
            EngineCoreRequest,
            share_mem=not (enable_prompt_embeds and uni_executor),
            **decoder_kwargs,
        ),
        submit_gr_session=MsgpackDecoder(BeamBatchRequest, **decoder_kwargs),
        generic=MsgpackDecoder(**decoder_kwargs),
    )


def decode_engine_core_payload(
    decoders: EngineCoreDecoders,
    request_type: EngineCoreRequestType | GRRequestType,
    data_frames: Any,
) -> Any:
    """Decode payload frames using the schema selected by request type."""
    if request_type == EngineCoreRequestType.ADD:
        decoder = decoders.add_request
    elif request_type == GRRequestType.SUBMIT_GR_SESSION:
        decoder = decoders.submit_gr_session
    else:
        decoder = decoders.generic
    return decoder.decode(data_frames)
