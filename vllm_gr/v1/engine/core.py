# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""GR EngineCore lifecycle and session admission."""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.engine.core import EngineCore
from vllm.version import __version_tuple__

from vllm_gr.config import GRConfig, execution
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest, GRAdmissionError
from vllm_gr.v1.beam.request_processor import (
    PreparedBatch,
    prepare_beam_batch,
    validate_beam_request,
)
from vllm_gr.v1.engine import hot_update
from vllm_gr.v1.engine.startup import _release_partial_core, has_gr_config

logger = init_logger(__name__)


def check_gr_pause(scheduler: Any, mode: str, clear_cache: bool) -> None:
    from vllm_gr.v1.core.sched.beam_async_scheduler import has_active_gr_sessions

    if mode == "keep" and clear_cache and has_active_gr_sessions(scheduler):
        raise ValueError(
            "Cannot clear the KV cache while keeping active GR Beam sessions. "
            "Use clear_cache=False to keep them, or mode='wait' where supported to drain them."
        )


def paused_error() -> RequestError:
    return RequestError(
        code="engine_paused",
        message="Generation is paused. Please retry after it resumes.",
        retryable=True,
    )


class GREngineCore(EngineCore):
    """GR lifecycle for an explicitly constructed Core with a resolved GR config."""

    service_status = hot_update.service_status
    pause = hot_update.pause
    resume = hot_update.resume
    reload_trie = hot_update.reload_trie

    def __init__(
        self,
        vllm_config,
        executor_class,
        collect_stats,
        executor_fail_callback=None,
        include_finished_set=False,
    ):
        if not has_gr_config(vllm_config):
            raise ValueError("GREngineCore requires a resolved GR configuration")
        self._gr_shutdown_started = False
        if GRConfig.from_vllm_config(vllm_config).user_kv.enabled:
            from vllm_gr.config.execution import validate_user_kv_startup
            from vllm_gr.platforms import get_current_gr_platform

            validate_user_kv_startup(vllm_config, get_current_gr_platform(required=False))
        select_gr_scheduler(vllm_config)
        self._gr_owns_startup_cleanup = True

        def create_executor(config):
            # Native callback registration precedes vLLM's cleanup block.
            # Keep the executor reachable if registration itself fails.
            self.model_executor = executor_class(config)
            if executor_fail_callback is not None:
                self.model_executor.register_failure_callback(executor_fail_callback)
            # EngineCore.__init__ in 0.36 closes the executor from profiling
            # through _initialize_kv_caches. The 0.34 vendor baseline does not.
            # Keep this handoff in sync with the native constructor on upgrades.
            self._gr_owns_startup_cleanup = __version_tuple__[:2] == (0, 34)
            return self.model_executor

        try:
            super().__init__(
                vllm_config,
                create_executor,
                collect_stats,
                None,
                include_finished_set,
            )
            self._bind_gr_runtime()
        except BaseException:
            # Readiness runs before socket threads start. Release each acquired
            # resource independently even when a previous teardown step fails.
            self._gr_shutdown_started = True
            _release_partial_core(self)
            raise
        self._gr_core_ready = True

    def _initialize_kv_caches(self, vllm_config):
        kv_cache_config = super()._initialize_kv_caches(vllm_config)
        # Native cleanup ends here, before StructuredOutputManager is constructed.
        self._gr_owns_startup_cleanup = True
        return kv_cache_config

    def _bind_gr_runtime(self) -> None:
        from vllm_gr.v1.engine.startup import verify_engine_backend_readiness

        config = GRConfig.from_vllm_config(self.vllm_config)
        trie_count = verify_engine_backend_readiness(self)
        if config.user_kv.enabled:
            from vllm_gr.v1.core.user_kv_cache import init_user_kv_cache

            init_user_kv_cache(self, config)
        if config.beam_max_width is not None:
            self.scheduler.bind_gr_trie_count(trie_count)

    def is_gr_session_retired(self, session_id: str) -> bool:
        """Query on the Core thread without blocking the next BatchQueue drain."""
        # Cancellation can race with rejection on a non-Beam Core. Its
        # native scheduler never admitted a session that needs draining.
        if GRConfig.from_vllm_config(self.vllm_config).beam_max_width is None:
            return True
        return self.scheduler.is_gr_session_retired(session_id)

    def _prepare_gr_batch(self, batch: BeamBatchRequest) -> PreparedBatch | None:
        # Non-Beam engines keep a native scheduler without gr_trie_count.
        try:
            execution.require_beam_config(self.vllm_config)
        except ValueError as error:
            raise GRAdmissionError(str(error)) from error
        count = self.scheduler.gr_trie_count
        if getattr(self, "reject_new_requests", False):
            validate_beam_request(self.vllm_config, batch, count)
            raise paused_error().to_exception()
        return prepare_beam_batch(self, batch, count)

    def submit_gr_session(self, batch_request: BeamBatchRequest) -> None:
        """Queue one complete session for activation on a later scheduling pass."""
        if not batch_request.items:
            logger.error("Rejecting an empty beam_search batch")
            return
        entries = self._prepare_gr_batch(batch_request)
        if entries is None:
            return  # The process already replied to the caller.
        members = tuple(request for request, _ in entries)
        with self.scheduler.gr_batch_admission(batch_request, members):
            for request, wave in entries:
                self.add_request(request, wave)
                if request.abort_immediately:
                    raise GRAdmissionError("GR batch member aborted during admission")

    def pause_scheduler(self, mode="abort", clear_cache=True, *args, **kwargs):
        check_gr_pause(self.scheduler, mode, clear_cache)
        return super().pause_scheduler(mode, clear_cache, *args, **kwargs)

    def shutdown(self) -> None:
        if not self._gr_shutdown_started:
            self._gr_shutdown_started = True
            super().shutdown()
