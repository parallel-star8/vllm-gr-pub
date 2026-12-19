# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA GR Worker using the native device and workspace lifecycle."""

from vllm.v1.worker.gpu_worker import Worker

from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie
from vllm_gr.v1.worker.readiness import worker_backend_readiness


class CudaGRWorker(Worker):
    get_gr_worker_readiness = worker_backend_readiness
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker

        super().__init__(*args, **kwargs)
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            return super()._make_model_runner()
        if getattr(self.vllm_config, "use_v2_model_runner", True) is False:
            raise ValueError("CUDA GR requires ModelRunner V2; unset VLLM_USE_V2_MODEL_RUNNER")

        from .v2.model_runner import CudaGRModelRunnerV2

        return CudaGRModelRunnerV2(self.vllm_config, self.device)
