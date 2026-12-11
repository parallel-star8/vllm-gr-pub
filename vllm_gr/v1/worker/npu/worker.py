# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend GR Beam integration for the official vLLM-Ascend Worker."""

from contextlib import contextmanager

from vllm import envs
from vllm.logger import init_logger
from vllm_ascend.worker.worker import NPUWorker

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.parser import ASCEND_KV_PLAN_KEY
from vllm_gr.v1.beam.admission import beam_execution_batch_limit
from vllm_gr.v1.engine.worker_readiness import worker_backend_readiness
from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie

logger = init_logger(__name__)
# Invalidate startup plans that measured graph memory for the smaller Prefill grid.
_KV_BUDGET_VERSION = 7


class AscendGRWorker(NPUWorker):
    get_gr_worker_readiness = worker_backend_readiness
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker
        from vllm_gr.platforms.ascend.config_compat import install_ascend_config_filter

        install_ascend_config_filter()
        super().__init__(*args, **kwargs)
        # worker_cls proved this process runs a GR engine: take the platform
        # slot so vLLM's native attention seam consults the GR platform, and
        # carry this engine's Beam intent in the native backend field before
        # any runner is built (vllm-ascend resets the field at config creation).
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self):
        from vllm_gr.platforms.npu import require_v2_model_runner

        require_v2_model_runner(self.vllm_config)
        gr = GRConfig.from_vllm_config(self.vllm_config)
        if (
            gr.beam_max_width is not None
            and envs.VLLM_ENABLE_STARTUP_PLAN
            and self.cache_config.kv_cache_memory_bytes is None
        ):
            # vLLM fingerprints additional_config but omits the active sequence limit.
            self.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (
                _KV_BUDGET_VERSION,
                beam_execution_batch_limit(self.vllm_config.scheduler_config),
            )
        runner = super()._make_model_runner()
        if gr.beam_max_width is None and gr.attention_backend is not GRAttentionBackend.CUSTOM:
            return runner

        from .v2.runner import bind_beam_runner

        return bind_beam_runner(runner, gr)

    def get_gr_beam_graph_runtime_stats(self):
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is None:
            return get_beam_graph_runtime_stats(self)
        return beam.graph_statistics()

    @contextmanager
    def _include_gr_memory_in_native_budget(self):
        runner = self.model_runner
        beam = getattr(runner, "_gr_ascend_beam", None)
        if beam is None or self.cache_config.kv_cache_memory_bytes is not None:
            yield 0
            return
        reserved = beam.reserved_memory_bytes()
        model_bytes = runner.model_memory_usage
        runner.model_memory_usage = model_bytes + reserved
        try:
            yield reserved
        finally:
            runner.model_memory_usage = model_bytes

    def determine_available_memory(self) -> int:
        # Vendor measures activation growth from a snapshot after GR setup.
        # Include GR memory before vendor converts physical bytes to KV budget.
        with self._include_gr_memory_in_native_budget() as reserved:
            available = super().determine_available_memory()
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is None or self.cache_config.kv_cache_memory_bytes is not None:
            return available
        graph_bytes = beam.profile_graph_memory()
        if graph_bytes:
            available -= graph_bytes
            self.available_kv_cache_memory_bytes = available
            logger.info(
                "Ascend GR ACL Graph profile reserved %d bytes; "
                "adjusted KV cache budget to %d bytes",
                graph_bytes,
                available,
            )
        reserved += graph_bytes
        if reserved and available <= 0:
            raise RuntimeError("Insufficient NPU memory for KV cache and GR Beam resources")
        if reserved:
            logger.info("Ascend GR reserved %d bytes before KV cache allocation", reserved)
        return available

    def compile_or_warm_up_model(self):
        # Vendor's saved startup plan includes measured graph capture memory.
        # Keep the other GR reservations in that budget without charging the
        # captured Decode banks again.
        with self._include_gr_memory_in_native_budget():
            compilation = super().compile_or_warm_up_model()
        beam = getattr(self.model_runner, "_gr_ascend_beam", None)
        if beam is not None:
            beam.warmup_beam_advance()
        return compilation

    def _start_weight_update(self, is_draft: bool = False) -> None:
        runner = self.model_runner
        if (
            not is_draft
            and hasattr(runner, "prepare_gr_weight_update")
            and not self._weight_update_active
        ):
            # These vendor checks do not mutate weights. Complete them before
            # closing graphs, but tear down before the transfer engine can
            # move parameters used by a captured graph.
            self._check_nz_disabled()
            self._check_weight_transfer_engine()
            runner.prepare_gr_weight_update()
        super()._start_weight_update(is_draft=is_draft)

    def finish_weight_update(self) -> None:
        super().finish_weight_update()
        if hasattr(self.model_runner, "finish_gr_weight_update"):
            self.model_runner.finish_gr_weight_update()
