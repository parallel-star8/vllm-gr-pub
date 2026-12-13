# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm
"""Choose a GR process target while retaining native readiness and cleanup."""

from __future__ import annotations

import threading
import weakref

from vllm.v1.engine import utils as native_utils

from vllm_gr.config.core import uses_gr_core, validate_gr_core_runtime


class GRCoreEngineProcManager(native_utils.CoreEngineProcManager):
    def __init__(
        self,
        local_engine_count,
        start_index,
        local_start_index,
        vllm_config,
        local_client,
        handshake_address,
        executor_class,
        log_stats,
        client_handshake_address=None,
        tensor_queue=None,
    ):
        if not uses_gr_core(vllm_config):
            super().__init__(
                local_engine_count,
                start_index,
                local_start_index,
                vllm_config,
                local_client,
                handshake_address,
                executor_class,
                log_stats,
                client_handshake_address,
                tensor_queue,
            )
            return
        validate_gr_core_runtime(vllm_config)
        if (local_engine_count, start_index, local_start_index) != (1, 0, 0):
            raise ValueError("GR Core scheduling requires one local EngineCore rank")
        from vllm_gr.v1.engine.gr_engine_core import GREngineCoreProc

        self._request_shutdown_timeout = vllm_config.shutdown_timeout
        context = native_utils.get_mp_context()
        kwargs = {
            "vllm_config": vllm_config,
            "local_client": local_client,
            "handshake_address": handshake_address,
            "executor_class": executor_class,
            "log_stats": log_stats,
            "tensor_queue": tensor_queue,
            "dp_rank": 0,
            "local_dp_rank": 0,
        }
        if client_handshake_address:
            kwargs["client_handshake_address"] = client_handshake_address
        self.processes = [
            context.Process(
                target=GREngineCoreProc.run_engine_core,
                name="EngineCore",
                kwargs=kwargs,
            )
        ]
        # The native inherited shutdown and liveness methods own this state.
        # Install the finalizer before start, including partial startup failure.
        self._finalizer = weakref.finalize(self, native_utils.shutdown, self.processes)
        self.manager_stopped = threading.Event()
        self.failed_proc_name = None
        self._coord_store = None
        try:
            with (
                native_utils._configure_uniproc_startup_threads(executor_class, 1),
                native_utils.numa_utils.configure_subprocess(
                    vllm_config, local_rank=0, dp_local_rank=0, process_kind="EngineCore"
                ),
            ):
                self.processes[0].start()
        finally:
            if self.finished_procs():
                self.shutdown()
