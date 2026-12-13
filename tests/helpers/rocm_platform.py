# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Load ROCm platform classes for host policy tests on non-AMD hosts.

Importing ``vllm.platforms.rocm`` evaluates ``_GCN_ARCH`` at import time. Without
AMDSMI that probe asks ``torch.cuda`` for ``gcnArchName``, which raises on a CPU
host and does not exist on NVIDIA devices. Host tests only need the Python class
hierarchy, so the probe is answered for the duration of the first import.
"""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import torch


def _load() -> Any:
    if "vllm.platforms.rocm" in sys.modules:
        return import_module("vllm_gr.platforms.rocm.platform").RocmGRPlatform
    # Shared config imports can initialize Torch Dynamo device properties.
    # Finish them before replacing the AMD architecture probe with a stub.
    import_module("vllm_gr.platforms.cuda_family")
    original = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda *args, **kwargs: SimpleNamespace(gcnArchName="gfx942")
    try:
        return import_module("vllm_gr.platforms.rocm.platform").RocmGRPlatform
    finally:
        torch.cuda.get_device_properties = original


RocmGRPlatform: Any = _load()
