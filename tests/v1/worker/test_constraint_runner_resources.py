# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Concrete runners own preparation; shared lifecycle owns publication/rollback."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.helpers.constraint_runner import CUDAConstraintRunner
from tests.v1.worker.test_constraint_lifecycle import _Backend, _runner
from vllm_gr.config import ConstraintBackendKind
from vllm_gr.v1.worker.model_runner_patch import (
    make_load_model_with_constraint_backend,
    make_shutdown_with_constraint_backend,
)
from vllm_gr.v1.worker.runner import load_gr_model

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _backend() -> _Backend:
    backend = _Backend()
    backend.info.max_rows = 4
    backend.info.backend = ConstraintBackendKind.PLATFORM
    backend.info.table_metadata = SimpleNamespace(trie_count=1, artifact_digest="same")
    return backend


def test_vendor_runner_owns_initial_and_replacement_construction(tmp_path: Path) -> None:
    runner = _runner()
    initial, replacement = _backend(), _backend()
    runner.load_gr_constraint_backend = Mock(side_effect=[initial, replacement])
    runner.prepare_gr_constraint_backend = Mock()
    runner.close_gr_constraint_resources = Mock()
    warmup = Mock()
    make_load_model_with_constraint_backend(lambda self: None, prepare_backend=warmup)(runner)
    assert runner.constraint_backend.get() is initial
    runner.prepare_gr_constraint_backend.assert_called_once_with(initial)
    warmup.assert_called_once_with(runner, initial)
    runner.load_gr_constraint_backend.assert_called_once()
    assert runner.load_gr_constraint_backend.call_args.kwargs == {"max_rows": 4}
    assert runner.model_memory_usage == initial.info.device_memory_bytes

    path = tmp_path / "replacement.safetensors"
    path.write_bytes(b"replacement")
    runner.constraint_backend.reload(str(path), "replacement")
    assert runner.constraint_backend.get() is replacement
    assert runner.load_gr_constraint_backend.call_count == 2
    config = runner.load_gr_constraint_backend.call_args.args[0]
    assert config.path == str(path) and config.artifact_digest.startswith("sha256:")
    assert runner.load_gr_constraint_backend.call_args.kwargs == {"max_rows": 4}
    # Candidate warmup may inspect the new table but must not rebind the model.
    assert runner.prepare_gr_constraint_backend.call_count == 1
    assert warmup.call_args.args == (runner, replacement)
    shutdown = make_shutdown_with_constraint_backend()
    shutdown(runner)
    shutdown(runner)
    assert initial.close_calls == replacement.close_calls == 1


@pytest.mark.parametrize("failure", ["prepare", "warmup", "attention"])
def test_failed_load_releases_vendor_resources_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    runner = _runner()
    candidate = _backend()
    error = ValueError("initialization failed")
    resources: list[Any] = []
    closed: list[Any] = []
    runner.load_gr_constraint_backend = Mock(return_value=candidate)

    def prepare(backend: Any) -> None:
        assert runner.constraint_backend is None
        assert backend is candidate
        resources.append(object())
        runner.model_memory_usage += 17
        if failure == "prepare":
            raise error

    def close_resources() -> None:
        if resources:
            closed.extend(resources)
            resources.clear()
            raise RuntimeError("secondary resource close failure")

    def warmup(self: Any, backend: Any) -> None:
        assert self.constraint_backend is None
        if failure == "warmup":
            raise error

    def attention(self: Any) -> None:
        assert self.constraint_backend.get() is candidate
        raise error

    runner.prepare_gr_constraint_backend = prepare
    runner.close_gr_constraint_resources = close_resources
    if failure == "attention":
        monkeypatch.setattr("vllm_gr.v1.worker.runner.initialize_gr_attention", attention)
    load = load_gr_model(
        make_load_model_with_constraint_backend(lambda self: None, prepare_backend=warmup)
    )
    with pytest.raises(ValueError) as caught:
        load(runner)
    assert caught.value is error
    assert not resources and len(closed) == 1
    assert runner.constraint_backend is None and candidate.close_calls == 1
    if failure != "attention":
        assert runner.model_memory_usage == 0
    make_shutdown_with_constraint_backend()(runner)
    assert candidate.close_calls == 1


def test_unpublished_backend_close_failure_does_not_hide_prepare_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    candidate = _backend()
    error = ValueError("resource preparation failed")
    close = Mock(side_effect=RuntimeError("backend close failed"))
    monkeypatch.setattr(candidate, "close", close)
    runner.load_gr_constraint_backend = Mock(return_value=candidate)
    runner.prepare_gr_constraint_backend = Mock(side_effect=error)
    with pytest.raises(ValueError) as caught:
        make_load_model_with_constraint_backend(lambda self: None)(runner)
    assert caught.value is error
    close.assert_called_once_with()
    assert runner.constraint_backend is None and runner.model_memory_usage == 0


def test_shutdown_attempts_every_owner_after_close_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _runner()
    backend = runner.constraint_backend = _backend()
    events: list[str] = []
    error = RuntimeError("resource close failed")

    def runtime(self: Any) -> None:
        events.append("runtime")

    def resources() -> None:
        events.append("resources")
        assert runner.constraint_backend is None
        raise error

    def native(self: Any) -> str:
        events.append("native")
        assert self.constraint_backend is None and backend.close_calls == 1
        return "closed"

    runner.close_gr_constraint_resources = resources
    monkeypatch.setattr(
        "vllm_gr.v1.worker.model_runner_patch._remove_model_bytecode_hooks",
        lambda self: events.append("bytecode"),
    )
    with pytest.raises(RuntimeError) as caught:
        make_shutdown_with_constraint_backend(native, close_runtime=runtime)(runner)
    assert caught.value is error
    assert events == ["runtime", "bytecode", "resources", "native"]


def test_cuda_tp_policy_applies_before_replacement_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = _runner(CUDAConstraintRunner)
    runner.vllm_config.parallel_config = SimpleNamespace(tensor_parallel_size=2)
    backends = [_backend(), _backend()]
    for backend in backends:
        backend.info.backend = ConstraintBackendKind.CUDA
        backend.vocab_slice = (3, 5)
    monkeypatch.setattr(
        "vllm_gr.constraints.loader.load_constraint_backend", Mock(side_effect=backends)
    )
    make_load_model_with_constraint_backend(lambda self: None)(runner)
    path = tmp_path / "candidate"
    path.write_bytes(b"candidate")
    runner.constraint_backend.reload(str(path), "v2")
    assert runner.constraint_backend.get() is backends[1]
    assert all(backend.vocab_slice is None for backend in backends)
    make_shutdown_with_constraint_backend()(runner)
    assert all(backend.close_calls == 1 for backend in backends)
