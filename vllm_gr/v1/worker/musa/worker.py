# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from vllm_musa.worker import MTGPUWorker

from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie
from vllm_gr.v1.worker.readiness import worker_backend_readiness


class MUSAGRWorker(MTGPUWorker):
    """MUSA GR worker: not migrated to ModelRunner V2 yet.

    The CUDA ModelRunner V1 integration it inherited was removed. Worker
    construction fails with an explicit migration message instead of running
    the unmigrated vendor V2 runner or recommending a runner selection MUSA
    cannot resolve.
    """

    get_gr_worker_readiness = worker_backend_readiness
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker

        super().__init__(*args, **kwargs)
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self):
        raise NotImplementedError(
            "MUSA GR inference is not migrated to ModelRunner V2 yet; the CUDA "
            "ModelRunner V1 runner it reused was removed. MUSA GR is unsupported "
            "until its V2 migration lands."
        )
