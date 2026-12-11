# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker fixtures for attention readiness reports."""

from types import SimpleNamespace
from typing import Any

from vllm_gr.config import GRAttentionBackend, GRConfig


def config() -> Any:
    value = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=4096),
        parallel_config=SimpleNamespace(
            world_size=1, worker_cls="types.SimpleNamespace", distributed_executor_backend="mp"
        ),
        attention_config=SimpleNamespace(backend_per_kind={}),
    )
    GRConfig(
        beam_max_width=16, beam_graph_enabled=False, attention_backend=GRAttentionBackend.CUSTOM
    ).write_to_vllm_config(value)
    return value


def worker_with_attention(value: Any, backend: type[Any]) -> Any:
    """Build a worker with the backend's implementation class and no model weights."""
    impl = object.__new__(backend.get_impl_cls())
    return SimpleNamespace(
        model_runner=SimpleNamespace(
            vllm_config=value,
            _gr_ready=True,
            _gr_loaded_config=GRConfig.from_vllm_config(value),
            _gr_attention_layers=(SimpleNamespace(attn_backend=backend, impl=impl),),
            gr_graph_status=lambda: {"captured": [], "fallback": {}},
        )
    )
