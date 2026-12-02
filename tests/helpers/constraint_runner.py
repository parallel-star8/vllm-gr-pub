# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host runner doubles with the concrete runners' constraint resource methods."""

from types import SimpleNamespace

from vllm_gr.v1.worker.cuda import constraint_resources as cuda
from vllm_gr.v1.worker.npu import constraint_resources as npu


class CUDAConstraintRunner(SimpleNamespace):
    load_gr_constraint_backend = cuda.load_constraint_backend
    prepare_gr_constraint_backend = cuda.prepare_constraint_backend
    close_gr_constraint_resources = cuda.close_constraint_resources


class NPUConstraintRunner(SimpleNamespace):
    load_gr_constraint_backend = npu.load_constraint_backend
    prepare_gr_constraint_backend = npu.prepare_constraint_backend
    close_gr_constraint_resources = npu.close_constraint_resources
