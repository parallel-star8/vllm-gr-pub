# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native platform objects for host-only GR integration tests."""

import pytest
from vllm.platforms.interface import Platform, PlatformEnum


class VendorNative(Platform):  # type: ignore[misc]
    _enum = PlatformEnum.OOT
    device_type = "vendor"


def native_platform(enum: str, device: str) -> Platform:
    if enum == "CUDA" and device == "cuda":
        from tests.helpers.cuda_platform import CudaGRPlatform

        return CudaGRPlatform.native_platform_type()
    if enum == "ROCM" and device == "cuda":
        from tests.helpers.rocm_platform import RocmGRPlatform

        return RocmGRPlatform.native_platform_type()
    if enum == "OOT" and device == "npu":
        from tests.helpers.ascend_platform import AscendGRPlatform

        return AscendGRPlatform.native_platform_type()
    native = VendorNative()
    native._enum = PlatformEnum[enum]
    native.device_type = device
    return native


def use_cuda_gr_platform(monkeypatch: "pytest.MonkeyPatch") -> None:
    """Make the GR platform CUDA, for tests that exercise CUDA policy on any host (ROCm included).

    The Beam attention modules are imported first: importing them under a
    synthetic CUDA platform would query hardware that is not there. On a host
    that is already CUDA nothing is replaced.
    """
    import vllm.platforms

    from vllm_gr.v1.attention.backends import beam_attn_gpu  # noqa: F401
    from vllm_gr.v1.attention.backends.cuda import beam_attn  # noqa: F401

    if vllm.platforms.current_platform.is_cuda():
        return  # A real CUDA host already is one, and the synthetic object cannot query a device.
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
