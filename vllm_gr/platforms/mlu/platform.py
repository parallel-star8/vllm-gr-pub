# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GR platform integration for the pinned Cambricon ModelRunner V2 stack."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING

from vllm_mlu.platforms.mlu import MLUPlatform

from vllm_gr.config import (
    CONSTRAINT_TABLE_FORMAT,
    ConstraintBackendKind,
    GRAttentionBackend,
)
from vllm_gr.config.models import GRConfig, runtime_constraint_table
from vllm_gr.logger import init_logger
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform, _building_gr_attention_engine
from vllm_gr.platforms.mlu.profile import MLU_BEAM_STEPS, MLU_BEAM_WIDTH

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

logger = init_logger(__name__)


class MLUGRPlatform(GRPlatform, MLUPlatform):
    """Keep the native platform ABI and select the GR MLU Worker."""

    backend_id = "mlu"
    native_platform_type = MLUPlatform
    vendor_distribution = "vllm-mlu"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend"
    )
    default_worker_decision = True
    enable_sliced_logits_patch = False

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.mlu.worker.MLUGRWorker"

    def get_gr_scheduler_cls(self, native_scheduler_cls: type) -> type | None:
        from vllm_gr.v1.core.sched.mlu_scheduler import (
            MLUGRAsyncScheduler,
            VendorAsyncScheduler,
        )

        if native_scheduler_cls in (VendorAsyncScheduler, MLUGRAsyncScheduler):
            return MLUGRAsyncScheduler
        return None

    def check_environment(self) -> dict[str, str]:
        from vllm_gr.platforms.mlu.environment import check_mlu_runtime

        return check_mlu_runtime()

    def prepare_gr_engine(self) -> int:
        # The vendor hooks replace the native EngineCore entry point. Let
        # them register before the GR wrapper captures its delegate, even if
        # the GR general plugin or GRLLM initializes first in this process.
        import_module("vllm_mlu.mlu_hijack")
        from .config_patch import apply_mlu_config_patch

        return apply_mlu_config_patch()

    def prepare_gr_engine_child(self) -> Callable[..., object] | None:
        from vllm.v1.engine.core import EngineCoreProc

        self.prepare_gr_engine()
        entry = EngineCoreProc.run_engine_core
        # The vendor registers its entry by side effect in mlu_hijack.
        # Use the defining module even when functools.wraps copied vLLM's name.
        module = getattr(entry, "__globals__", {}).get("__name__", "")
        if module.startswith("vllm_mlu."):
            return entry
        return None

    def release_frontend_accelerator_memory(self, *, in_process: bool) -> None:
        if not in_process:
            return
        # Native teardown frees the Runner, but may empty the allocator before
        # the frontend drops the last references to engine-owned buffers.
        try:
            self.empty_cache()
        except Exception:
            logger.debug("MLU frontend empty_cache failed during cleanup", exc_info=True)

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        gr = GRConfig.from_vllm_config(config)
        table = runtime_constraint_table(gr)
        if (
            gr.beam_max_width is None
            and gr.attention_backend is not GRAttentionBackend.CUSTOM
            and table is None
        ):
            return
        if gr.npu_decode_execution is not None:
            raise ValueError(
                "MLU GR does not support gr.npu_decode_execution; "
                f"leave it unset (got {gr.npu_decode_execution.value!r})"
            )
        if (
            table is None
            or not table.enabled
            or table.backend is not ConstraintBackendKind.PLATFORM
            or table.format != CONSTRAINT_TABLE_FORMAT
            or table.max_top_k != MLU_BEAM_WIDTH
        ):
            raise ValueError(
                "MLU GR requires an enabled single-Trie platform table "
                f"with max_top_k={MLU_BEAM_WIDTH}"
            )
        deployment = gr.deployment
        if deployment.result_width is not None:
            raise ValueError("MLU GR requires gr.result_width to be unset for fixed-width Beam")
        widths = (MLU_BEAM_WIDTH,) * MLU_BEAM_STEPS
        options = (
            ("gr.beam_batch_sizes", deployment.beam_batch_sizes, (1,)),
            ("gr.beam_width", deployment.beam_width, widths),
            ("gr.candidate_width", deployment.candidate_width, widths),
            ("gr.max_decode_steps", gr.beam_max_decode_steps, MLU_BEAM_STEPS),
            ("gr.worker_decision", gr.beam_worker_decision, True),
            ("gr.attention_backend", gr.attention_backend, GRAttentionBackend.CUSTOM.value),
            ("enforce_eager", config.model_config.enforce_eager, True),
            ("dtype", str(config.model_config.dtype), "torch.bfloat16"),
            ("gr.beam_graph_enabled", gr.beam_graph_enabled, False),
            ("gr.prefill_graph_enabled", deployment.prefill_graph_enabled, False),
            ("gr.sid_stage_vocab", gr.beam_sid_stage_vocab, False),
            ("gr.head_slice", deployment.head_slice, 0),
        )
        mismatches = [
            f"{name}={actual!r} (requires {expected!r})"
            for name, actual, expected in options
            if actual != expected
        ]
        cache_dtype = config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16"):
            mismatches.append(f"kv_cache_dtype={cache_dtype!r} (requires 'auto' or 'bfloat16')")
        if mismatches:
            raise ValueError("MLU GR incompatible Beam startup options: " + "; ".join(mismatches))
        if config.scheduler_config.max_num_batched_tokens < MLU_BEAM_WIDTH:
            raise ValueError(
                f"MLU GR requires a token budget for {MLU_BEAM_WIDTH} physical Decode rows"
            )
        native_scheduler = config.scheduler_config.get_scheduler_cls()
        if self.get_gr_scheduler_cls(native_scheduler) is None:
            raise ValueError("MLU GR Beam requires the vendor AsyncScheduler")

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        limits = super().get_beam_limits(config)
        if GRConfig.from_vllm_config(config).beam_max_width is None:
            return limits
        model = config.model_config
        kv_heads = model.get_num_kv_heads(config.parallel_config)
        head_size = model.get_head_size()
        if type(kv_heads) is not int or kv_heads < 1 or type(head_size) is not int or head_size < 1:
            raise ValueError("MLU Beam requires positive integer KV-head geometry")
        return replace(
            limits,
            runner_generation="v2",
            max_decode_rows=MLU_BEAM_WIDTH,
            retain_candidate_widths=True,
            local_kv_heads=kv_heads,
            head_size=head_size,
        )

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        if request is None:
            return
        params = request.beam_params
        if (
            GRConfig.from_vllm_config(config).beam_max_width != MLU_BEAM_WIDTH
            or len(request.items) != 1
            or request.items[0].trie_id != 0
            or params.beam_width != MLU_BEAM_WIDTH
            or params.candidate_width not in (None, MLU_BEAM_WIDTH)
            or params.dynamic_beam_widths is not None
            or params.per_parent_beam_widths is not None
            or params.max_tokens != MLU_BEAM_STEPS
            or request.output_options.num_return_sequences != MLU_BEAM_WIDTH
        ):
            raise GRDeviceRequestError(
                "MLU GR requires one prompt, Trie 0 and "
                f"{MLU_BEAM_STEPS} stages with W=K={MLU_BEAM_WIDTH}"
            )
        sampling_params = request.items[0].request.sampling_params
        grammar = sampling_params.structured_outputs if sampling_params is not None else None
        if grammar is not None and not grammar.all_constraints_none():
            raise GRDeviceRequestError("MLU GR Beam does not support native structured outputs")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from vllm_gr.constraints.mlu_backend import MLUConstraintBackend

        if str(dtype) != "torch.bfloat16":
            raise ValueError("MLU GR constraint selection requires BF16 model logits")
        return MLUConstraintBackend(
            table, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum | None,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if selected_backend is AttentionBackendEnum.CUSTOM and _building_gr_attention_engine():
            if getattr(attn_selector_config, "use_batch_invariant", False):
                raise ValueError("MLU GR Beam attention requires standard TMO attention mode")
        return super().get_attn_backend_cls(
            selected_backend, attn_selector_config=attn_selector_config, num_heads=num_heads
        )
