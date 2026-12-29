# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Wire-level EngineCore request types owned by vLLM-GR."""

from __future__ import annotations

from enum import Enum

from vllm.v1.engine import EngineCoreRequestType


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
