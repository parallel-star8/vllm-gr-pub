# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent GR submission kind; native request Enum members stay unchanged."""

from enum import Enum

from vllm.v1.engine import EngineCoreRequestType


class GRRequestType(Enum):
    # Independent messages stay deferred by the inherited native output wait.
    # ADD can reject GR when the last ordinary output has not yet been consumed.
    SUBMIT_GR_SESSION = b"\x0a"


def decode_request_type(value: bytes) -> EngineCoreRequestType | GRRequestType:
    try:
        return EngineCoreRequestType(value)
    except ValueError:
        return GRRequestType(value)


def validate_gr_request_type() -> None:
    if GRRequestType.SUBMIT_GR_SESSION.value in {member.value for member in EngineCoreRequestType}:
        raise ValueError("GR submission wire value collides with the installed native request Enum")
