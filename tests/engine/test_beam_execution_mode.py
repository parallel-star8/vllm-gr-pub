# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.helpers.gr_config import SchedulerConfigStub, test_platform
from vllm_gr.config import (
    ConstraintConfig,
    GRConfig,
)
from vllm_gr.config.execution import validate_gr_execution_config


def test_native_async_does_not_select_v1() -> None:
    config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True))
    assert GRConfig.from_vllm_config(config).beam_max_width is None
    assert not GRConfig.from_vllm_config(config).enabled
    with pytest.raises(ValueError, match="gr.beam_width"):
        validate_gr_execution_config(config)


def test_v1_requires_native_async() -> None:
    config = SimpleNamespace(
        additional_config={},
        scheduler_config=SimpleNamespace(async_scheduling=False),
    )
    GRConfig(
        beam_max_width=4, beam_worker_decision=True, constraint=ConstraintConfig()
    ).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="async_scheduling=True"):
        validate_gr_execution_config(config)
    config.scheduler_config.async_scheduling = True
    validate_gr_execution_config(config)
    config.device_config = SimpleNamespace(device="npu")
    validate_gr_execution_config(config)


def test_wrong_mode_rejected_before_core_preprocessing() -> None:
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    preprocess = Mock()
    error = Mock()
    core = SimpleNamespace(
        scheduler=SimpleNamespace(gr_trie_count=1),
        vllm_config=SimpleNamespace(
            additional_config={}, scheduler_config=SimpleNamespace(async_scheduling=False)
        ),
        preprocess_add_request=preprocess,
        _handle_request_preproc_error=error,
    )
    GRConfig(beam_max_width=4).write_to_vllm_config(core.vllm_config)
    request = make_batch_request(3)
    engine = object.__new__(GREngineCoreProc)
    engine.reject_new_requests = False
    engine.__dict__.update(vars(core))
    engine.submit_gr_session(request)
    preprocess.assert_not_called()
    error.assert_called_once_with(request.items[0].request)


@pytest.mark.parametrize("backend", ["inductor", "eager"])  # type: ignore[misc]
@pytest.mark.parametrize("with_beam", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("override", [None, True, False])  # type: ignore[misc]
def test_cuda_compilation_settings_preserve_native_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
    with_beam: bool,
    backend: str,
    override: bool | None,
) -> None:
    from vllm.config import CompilationConfig, SchedulerConfig, VllmConfig
    from vllm.config.utils import hash_config

    from vllm_gr.engine import arg_utils_gr

    settings = {"combo_kernels": True}
    if override is not None:
        settings["dynamic_scale_rblock"] = override

    def resolve(compilation: CompilationConfig) -> CompilationConfig:
        # Both cache keys must use the same complete-Prefill scheduler policy.
        return VllmConfig(
            scheduler_config=SchedulerConfig.default_factory(
                max_num_batched_tokens=8192, enable_chunked_prefill=False
            ),
            compilation_config=compilation,
        ).compilation_config

    compilation = resolve(CompilationConfig(backend=backend, inductor_compile_config=settings))
    previous = dict(compilation.inductor_compile_config)
    original_hash = hash_config(compilation)
    config = SimpleNamespace(
        additional_config={},
        scheduler_config=SchedulerConfigStub(async_scheduling=True, max_num_batched_tokens=8192),
        cache_config=SimpleNamespace(block_size=16, user_specified_block_size=False),
        model_config=SimpleNamespace(is_hybrid=False),
        compilation_config=compilation,
    )
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *a: config)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform("cuda"))
    args = SimpleNamespace(
        additional_config={
            "vllm_gr": {
                "gr": {
                    "beam_width": [4] * 3 if with_beam else None,
                    "candidate_width": [4] * 3 if with_beam else None,
                }
            }
        }
    )
    assert arg_utils_gr.create_engine_config(args) is config
    assert compilation.inductor_compile_config == previous
    assert hash_config(compilation) == original_hash
    # Public JSON compilation settings and repeated setup retain the cache key.
    restored = CompilationConfig(
        backend=backend,
        inductor_compile_config=json.loads(json.dumps(compilation.inductor_compile_config)),
    )
    restored = resolve(restored)
    assert hash_config(restored) == original_hash
    config.additional_config = {}  # upstream returns a fresh transport on each setup
    arg_utils_gr.create_engine_config(args)
    assert hash_config(compilation) == original_hash


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
