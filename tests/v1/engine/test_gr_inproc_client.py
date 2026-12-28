# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The native factory selects GR only for synchronous in-process GR engines."""

import gc
import weakref
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from vllm.v1.engine import core_client as native
from vllm.v1.engine.core_client import EngineCoreClient, InprocClient

from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.v1.engine import core_client
from vllm_gr.v1.engine.compat.creation import (
    apply_engine_client_patches,
    validate_engine_clients_patch,
)
from vllm_gr.v1.engine.core_client import GRInprocClient

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def test_mixed_clients_create_only_the_selected_core() -> None:
    apply_engine_client_patches()
    plain = SimpleNamespace(additional_config={"gr": {"another_plugin": True}})
    custom = SimpleNamespace(additional_config={})
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(custom)
    executor = Mock()
    for configs in ((plain, custom), (custom, plain)):
        with (
            patch.object(native, "EngineCore") as base,
            patch.object(core_client, "GREngineCore") as gr,
        ):
            for config in configs:
                client = EngineCoreClient.make_client(False, False, config, executor, True)
                assert type(client) is (GRInprocClient if config is custom else InprocClient)
                assert isinstance(client, InprocClient)
                client.shutdown()
            base.assert_called_once_with(plain, executor, True, executor_fail_callback=None)
            gr.assert_called_once_with(custom, executor, True, executor_fail_callback=None)
            base.return_value.shutdown.assert_called_once_with()
            gr.return_value.shutdown.assert_called_once_with()


def test_gr_factory_forwards_keywords_and_ignores_inproc_renderer() -> None:
    apply_engine_client_patches()
    config = SimpleNamespace(additional_config={"vllm_gr": {"gr": {}}})
    executor = Mock()
    with patch.object(core_client, "GREngineCore") as gr:
        client = EngineCoreClient.make_client(
            multiprocess_mode=False,
            asyncio_mode=False,
            vllm_config=config,
            executor_class=executor,
            collect_stats=False,
            renderer=Mock(),
        )
        assert type(client) is GRInprocClient
        gr.assert_called_once_with(config, executor, False, executor_fail_callback=None)
        client.shutdown(timeout=1)
        client.shutdown()
        assert not client._finalizer.alive
        gr.return_value.shutdown.assert_called_once_with()


def test_gr_factory_applies_native_stats_default() -> None:
    from vllm_gr.v1.engine.compat import creation as core_client_patch

    factory = signature(
        lambda multiprocess_mode,
        asyncio_mode,
        vllm_config,
        executor_class,
        collect_stats=False: None
    )
    config = SimpleNamespace(additional_config={"vllm_gr": {"gr": {}}})
    executor = Mock()
    with (
        patch.object(core_client_patch, "_client_signature", factory),
        patch.object(core_client, "GREngineCore") as gr,
    ):
        client = core_client_patch._make_client(False, False, config, executor)
        gr.assert_called_once_with(config, executor, False, executor_fail_callback=None)
        client.shutdown()


def test_multiprocess_clients_and_invalid_modes_stay_native() -> None:
    apply_engine_client_patches()
    config = SimpleNamespace(additional_config={"vllm_gr": {"gr": {}}})
    executor, renderer = Mock(), Mock()
    with (
        patch.object(native, "SyncMPClient") as sync,
        patch.object(EngineCoreClient, "make_async_mp_client") as asynchronous,
        patch.object(core_client, "GREngineCore") as gr,
    ):
        for is_async, factory in ((False, sync), (True, asynchronous)):
            result = EngineCoreClient.make_client(True, is_async, config, executor, False, renderer)
            assert result is factory.return_value
            factory.assert_called_once_with(config, executor, False, renderer=renderer)
        with pytest.raises(NotImplementedError):
            EngineCoreClient.make_client(False, True, config, executor, False)
        gr.assert_not_called()


def test_invalid_explicit_config_never_falls_back_to_native() -> None:
    apply_engine_client_patches()
    config = SimpleNamespace(additional_config={"vllm_gr": {}})
    executor = Mock()
    with patch.object(native, "EngineCore") as base, pytest.raises(ValueError, match="gr mapping"):
        EngineCoreClient.make_client(False, False, config, executor, False)
    base.assert_not_called()
    executor.assert_not_called()


def test_client_collection_releases_core_and_forwards_failure_callback() -> None:
    config, executor, callback = Mock(), Mock(), Mock()
    with patch.object(core_client, "GREngineCore") as gr:
        client = GRInprocClient(config, executor, False, executor_fail_callback=callback)
        gr.assert_called_once_with(config, executor, False, executor_fail_callback=callback)
        ref = weakref.ref(client)
        del client
        gc.collect()
        assert ref() is None
        gr.return_value.shutdown.assert_called_once_with()


def test_registration_failure_closes_core_and_preserves_original_error() -> None:
    with (
        patch.object(core_client, "GREngineCore") as gr,
        patch.object(core_client, "weakref") as weak,
    ):
        weak.finalize.side_effect = RuntimeError("registration failed")
        gr.return_value.shutdown.side_effect = ValueError("shutdown failed")
        with pytest.raises(RuntimeError, match="registration failed"):
            GRInprocClient(Mock(), Mock(), False)
        gr.return_value.shutdown.assert_called_once_with()


def test_factory_requires_static_descriptor_and_detects_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_engine_client_patches()
    factory = EngineCoreClient.make_client
    assert isinstance(vars(EngineCoreClient)["make_client"], staticmethod)
    assert tuple(signature(factory).parameters)[:5] == (
        "multiprocess_mode",
        "asyncio_mode",
        "vllm_config",
        "executor_class",
        "collect_stats",
    )
    for replacement in (factory, staticmethod(Mock())):
        monkeypatch.setattr(EngineCoreClient, "make_client", replacement)
        assert validate_engine_clients_patch() is not None
        with pytest.raises(RuntimeError, match="make_client"):
            apply_engine_client_patches()
        assert vars(EngineCoreClient)["make_client"] is replacement
