# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: ignore-errors
"""Production V1 transport inventory; retired message bytes stay reserved."""

import importlib
from contextlib import contextmanager
from queue import Queue
from threading import Event, Thread
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
import torch
import zmq
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_gr.v1.engine.wire import (
    GRRequestType,
    decode_request_type,
    validate_gr_wire_values,
)

UPSTREAM_REQUEST_WIRE_VALUES = {
    "ADD": b"\x00",
    "ABORT": b"\x01",
    "START_DP_WAVE": b"\x02",
    "UTILITY": b"\x03",
    "EXECUTOR_FAILED": b"\x04",
    "WAKEUP": b"\x05",
    "FT_PAUSE": b"\x06",
}


ENGINE_CORE_REQUEST_FIELDS = (
    "request_id",
    "prompt_token_ids",
    "mm_features",
    "sampling_params",
    "pooling_params",
    "arrival_time",
    "lora_request",
    "cache_salt",
    "data_parallel_rank",
    "prompt_embeds",
    "prompt_is_token_ids",
    "client_index",
    "current_wave",
    "priority",
    "trace_headers",
    "resumable",
    "external_req_id",
    "reasoning_ended",
    "reasoning_parser_kwargs",
    "abort_immediately",
    "session_id",
    "kv_hints",
    "block_hashes",
)


def _sampling_params() -> SamplingParams:
    return SamplingParams(max_tokens=4, temperature=1.0)


def _native_request() -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="request-0",
        prompt_token_ids=np.array([1, 2], dtype=np.int32),
        mm_features=None,
        sampling_params=_sampling_params(),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        session_id="native-session",
        block_hashes=[b"test-hash"],
    )


def test_native_request_payload_schema() -> None:
    # Guard against upstream vLLM EngineCoreRequest field schema changes.
    assert EngineCoreRequest.__struct_fields__ == ENGINE_CORE_REQUEST_FIELDS

    request = _native_request()
    encoded = MsgpackEncoder().encode([request])

    raw_payload = msgspec.msgpack.decode(encoded[0])
    assert isinstance(raw_payload, list)
    assert len(raw_payload) == 1
    assert isinstance(raw_payload[0], list)
    assert raw_payload[0][0] == "request-0"

    decoded = MsgpackDecoder(list[EngineCoreRequest]).decode(encoded)
    assert len(decoded) == 1
    assert isinstance(decoded[0], EngineCoreRequest)
    assert decoded[0].request_id == "request-0"
    assert decoded[0].session_id == "native-session"
    assert decoded[0].block_hashes == [b"test-hash"]
    np.testing.assert_array_equal(decoded[0].prompt_token_ids, request.prompt_token_ids)


def _transport_engine(optional_features: bool):
    from vllm.config.kv_events import KVEventsConfig
    from vllm.v1.engine import KVCacheGroupMetadata, PrefixHashConfig
    from vllm.v1.engine.core import EngineCoreProc

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=1024,
            dtype=torch.bfloat16,
            enable_sleep_mode=optional_features,
            enable_prompt_embeds=optional_features,
            multimodal_config=SimpleNamespace(allow_missing_mm_embeddings=True)
            if optional_features
            else None,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=11,
            kv_sharing_fast_prefill=optional_features,
            block_size=32,
            effective_attention_block_size=32,
            mamba_block_size=64 if optional_features else None,
            kv_cache_size_tokens=352,
            kv_cache_max_concurrency=0.34375,
            metrics_info=lambda: {},
        ),
        parallel_config=SimpleNamespace(
            world_size=8,
            distributed_executor_backend="uni" if optional_features else "mp",
            data_parallel_size=2,
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            decode_context_parallel_size=1,
            _coord_store_port=0,
            enable_expert_parallel=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=17, max_num_batched_tokens=512),
        instance_id="transport-test",
        device_config=SimpleNamespace(device_type="cuda"),
        observability_config=SimpleNamespace(kv_cache_metrics=optional_features),
        aux_output_config=SimpleNamespace(enabled=optional_features, object_key_prefix="test/"),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, connector_names=lambda: ["test"])
        if optional_features
        else None,
        lora_config=SimpleNamespace(max_loras=3) if optional_features else None,
        weight_transfer_config=SimpleNamespace(backend="test-backend")
        if optional_features
        else None,
    )
    engine = SimpleNamespace(
        vllm_config=config,
        engine_index=1,
        _kv_cache_group_metadata=lambda: [
            KVCacheGroupMetadata(group_idx=0, kind="full_attention", block_size=32)
        ]
        if optional_features
        else [],
        frontend_stats_publish_address="tcp://127.0.0.1:9999",
        tensor_ipc_receiver=None,
        addresses=SimpleNamespace(coordinator_input=None, coordinator_output=None),
        prefix_hash_config=PrefixHashConfig("sha256", 32, b"test-none-hash"),
        _config_hash=lambda: "test-config-hash",
        input_queue=Queue(),
        aborts_queue=Queue(),
        output_queue=Queue(),
        scheduler=SimpleNamespace(
            max_mm_embeds_per_request=64 if optional_features else None,
            get_kv_event_publisher_config=lambda: KVEventsConfig() if optional_features else None,
        ),
        model_executor=SimpleNamespace(supports_draft_weight_updates=lambda: optional_features),
        preprocess_add_request=Mock(side_effect=lambda req: (req, req.current_wave)),
        _handle_request_preproc_error=Mock(),
        ft_commands=Queue(),
    )
    engine.ft_sentinel = SimpleNamespace(
        handle_command=lambda *args: engine.ft_commands.put_nowait(args)
    )
    engine._make_ready_response = Mock(
        wraps=MethodType(EngineCoreProc._make_ready_response, engine)
    )
    engine._handle_mm_cache_miss = MethodType(EngineCoreProc._handle_mm_cache_miss, engine)
    engine._handle_request_validation_error = MethodType(
        EngineCoreProc._handle_request_validation_error, engine
    )
    engine._send_finish_outputs_to_client = MethodType(
        EngineCoreProc._send_finish_outputs_to_client, engine
    )
    return engine


@contextmanager
def _socket_loop(
    monkeypatch,
    implementation="gr",
    *,
    coordinator=False,
    optional_features=False,
    coordinator_reply=b"READY",
):
    """Real ZMQ transport; only poll termination is supplied by the test."""
    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    loop = (
        EngineCoreProc if implementation == "native" else GREngineCoreProc
    ).process_input_sockets
    stop = Event()
    ready = Event()
    errors = []
    poller_class = zmq.Poller

    class StopLoop(BaseException):
        pass

    class StoppablePoller:
        def __init__(self):
            self.poller = poller_class()

        def register(self, *args):
            assert not ready.is_set()
            return self.poller.register(*args)

        def poll(self, timeout=None):
            assert ready.is_set()
            while not stop.is_set():
                events = self.poller.poll(20)
                if events:
                    return events
            raise StopLoop

    monkeypatch.setattr(zmq, "Poller", StoppablePoller)
    engine = _transport_engine(optional_features)
    engine._gr_stop_input = stop
    identity = b"engine-1"
    sockets = []
    with zmq.Context() as context:

        def socket(kind):
            result = context.socket(kind)
            result.setsockopt(zmq.LINGER, 0)
            result.setsockopt(zmq.RCVTIMEO, 5000)
            result.setsockopt(zmq.SNDTIMEO, 5000)
            port = result.bind_to_random_port("tcp://127.0.0.1")
            sockets.append(result)
            return result, f"tcp://127.0.0.1:{port}"

        frontends = [socket(zmq.ROUTER) for _ in range(2)]
        coord, coord_address = socket(zmq.XPUB) if coordinator else (None, None)

        def worker():
            try:
                loop(engine, [address for _, address in frontends], coord_address, identity, ready)
            except StopLoop:
                pass
            except BaseException as error:
                errors.append(error)

        thread = Thread(target=worker, daemon=True)
        thread.start()
        try:
            if coord is not None:
                assert coord.recv() == b"\x01"
                # The coordinator gates both frontend handshakes, not just the event.
                assert not any(router.poll(50, zmq.POLLIN) for router, _ in frontends)
                engine._make_ready_response.assert_not_called()
                assert not ready.is_set()
                coord.send(coordinator_reply)
                if coordinator_reply != b"READY":
                    thread.join(5)
                    assert not thread.is_alive()
                    assert not ready.is_set()
                    engine._make_ready_response.assert_not_called()
                    assert len(errors) == 1
                    raise errors.pop()
            payloads = []
            for router, _ in frontends:
                sender, payload = router.recv_multipart()
                assert sender == identity
                payloads.append(payload)
            assert ready.wait(5)

            def send(kind, payload, *, frontend=0, via_coordinator=False):
                frames = [kind.value, *MsgpackEncoder(size_threshold=0).encode(payload)]
                if via_coordinator:
                    coord.send_multipart(frames)
                else:
                    frontends[frontend][0].send_multipart([identity, *frames])

            yield SimpleNamespace(
                engine=engine, ready_payloads=payloads, send=send, coordinator=coord
            )
        finally:
            stop.set()
            if coord is not None and thread.is_alive():
                coord.send(b"READY")  # release a coordinator handshake on a failing test
            thread.join(5)
            for item in sockets:
                item.close()
            assert not thread.is_alive(), "input thread did not stop"
            assert not errors, errors


@pytest.mark.l1
def test_invalid_coordinator_reply_stops_before_frontend_ready(monkeypatch):
    with pytest.raises(RuntimeError, match="Expected READY"):
        with _socket_loop(monkeypatch, coordinator=True, coordinator_reply=b"INVALID"):
            pytest.fail("invalid coordinator reply must not start the input loop")


@pytest.mark.parametrize("implementation", ["native", "gr"])
@pytest.mark.parametrize("optional_features", [False, True])
def test_process_input_sockets_adapter_preserves_upstream_handshake(
    monkeypatch, implementation, optional_features
):
    from vllm.v1.engine import EngineCoreReadyResponse
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.engine.core_client import MPClient

    with _socket_loop(
        monkeypatch, implementation, optional_features=optional_features
    ) as transport:
        expected = EngineCoreProc._make_ready_response(transport.engine)
        transport.engine._make_ready_response.assert_called_once_with()
        for payload in transport.ready_payloads:
            response = msgspec.msgpack.decode(payload, type=EngineCoreReadyResponse)
            assert response == expected  # all native fields, including optional capabilities
            client = SimpleNamespace(
                vllm_config=SimpleNamespace(
                    model_config=SimpleNamespace(max_model_len=4096),
                    cache_config=SimpleNamespace(
                        num_gpu_blocks=5,
                        block_size=16,
                        mamba_block_size=None,
                        kv_cache_size_tokens=None,
                        kv_cache_max_concurrency=None,
                    ),
                ),
                stats_update_address=None,
                _effective_attention_block_sizes=set(),
                _kv_event_sources={},
                _kv_cache_groups=[],
            )
            client.vllm_config.parallel_config = SimpleNamespace(_coord_store_port=0)
            MPClient._apply_ready_response(client, payload)
            assert client.vllm_config.model_config.max_model_len == 1024
            cache = client.vllm_config.cache_config
            assert cache.num_gpu_blocks == 16
            assert cache.block_size == 32
            assert cache.effective_attention_block_size == 32
            assert response.prefix_hash_config == transport.engine.prefix_hash_config
            assert cache.mamba_block_size == expected.mamba_block_size
            assert cache.kv_cache_size_tokens == 352
            assert cache.kv_cache_max_concurrency == 0.34375
            assert client.stats_update_address == expected.dp_stats_address
            assert client._kv_cache_groups == response.kv_cache_groups
            assert bool(response.kv_cache_groups) is optional_features
            assert response.supports_prompt_logprobs is not optional_features
            assert response.allow_missing_mm_embeddings is optional_features
            assert response.writes_aux_objects is optional_features
            assert response.is_kv_consumer is optional_features
            assert response.kv_connectors == (["test"] if optional_features else [])
            assert response.kv_cache_metrics is optional_features
            assert response.max_mm_embeds_per_request == (64 if optional_features else None)
            assert response.device_type == "cuda"


@pytest.mark.parametrize("implementation", ["native", "gr"])
@pytest.mark.parametrize("coordinator", [False, True])
def test_input_socket_control_and_error_routes(monkeypatch, implementation, coordinator):
    from vllm.exceptions import VLLMValidationError
    from vllm.multimodal.cache import MultiModalCacheMissError
    from vllm.v1.engine import FinishReason
    from vllm.v1.fault_tolerance.engine_core_sentinel import FT_UTILITY_METHOD

    with _socket_loop(monkeypatch, implementation, coordinator=coordinator) as transport:
        engine = transport.engine
        request = _native_request()
        request.current_wave = 7
        request.client_index = 1
        transport.send(EngineCoreRequestType.ADD, request, frontend=1)
        kind, (decoded, wave) = engine.input_queue.get(timeout=5)
        assert kind == EngineCoreRequestType.ADD
        assert decoded.request_id == request.request_id and wave == 7
        assert decoded.block_hashes == request.block_hashes
        np.testing.assert_array_equal(decoded.prompt_token_ids, request.prompt_token_ids)

        misses = ["image-a", "image-b"]
        engine.preprocess_add_request.side_effect = MultiModalCacheMissError(misses)
        transport.send(EngineCoreRequestType.ADD, request)
        client_idx, output = engine.output_queue.get(timeout=5)
        assert client_idx == 1
        assert output.engine_index == 1
        assert output.outputs[0].mm_cache_miss_hashes == misses
        assert output.outputs[0].finish_reason == FinishReason.ERROR
        assert output.finished_requests == {request.request_id}
        engine._handle_request_preproc_error.assert_not_called()

        engine.preprocess_add_request.side_effect = VLLMValidationError("invalid grammar")
        transport.send(EngineCoreRequestType.ADD, request)
        client_idx, output = engine.output_queue.get(timeout=5)
        assert client_idx == 1
        assert output.outputs[0].error.code == "validation_error"
        assert output.outputs[0].error.message == "invalid grammar"
        engine._handle_request_preproc_error.assert_not_called()

        engine.preprocess_add_request.side_effect = ValueError("invalid input")
        transport.send(EngineCoreRequestType.ADD, request)
        command = {"command": "test"}
        transport.send(EngineCoreRequestType.UTILITY, (1, 31, FT_UTILITY_METHOD, [command]))
        assert engine.ft_commands.get(timeout=5) == (1, 31, command)
        engine._handle_request_preproc_error.assert_called_once()
        rejected = engine._handle_request_preproc_error.call_args.args[0]
        assert rejected.request_id == request.request_id
        np.testing.assert_array_equal(rejected.prompt_token_ids, request.prompt_token_ids)
        assert engine.input_queue.empty()  # failed ADD and sentinel command never enter busy loop

        utility = (1, 32, "ordinary_utility", ["argument"])
        transport.send(EngineCoreRequestType.UTILITY, utility)
        kind, decoded = engine.input_queue.get(timeout=5)
        assert kind == EngineCoreRequestType.UTILITY
        assert tuple(decoded) == utility

        transport.send(EngineCoreRequestType.FT_PAUSE, None)
        assert engine.input_queue.get(timeout=5) == (EngineCoreRequestType.FT_PAUSE, None)

        ids = ["request-0", "request-1"]
        transport.send(EngineCoreRequestType.ABORT, ids)
        assert engine.aborts_queue.get(timeout=5) == ids
        assert engine.input_queue.get(timeout=5) == (EngineCoreRequestType.ABORT, ids)
        assert engine.aborts_queue.empty()
        if coordinator:
            transport.coordinator.send(b"READY")  # repeated DP notification is ignored
            transport.send(EngineCoreRequestType.START_DP_WAVE, 9, via_coordinator=True)
            assert engine.input_queue.get(timeout=5) == (EngineCoreRequestType.START_DP_WAVE, 9)
        assert engine.input_queue.empty()


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_gr_socket_queues_whole_batch_with_tensor_frames(monkeypatch, batch_size):
    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.beam.batch_contracts import BeamBatchItem, BeamBatchRequest

    source = make_batch_request()
    embeds = torch.arange(256, dtype=torch.float32).reshape(2, 128)
    items = tuple(
        BeamBatchItem(
            i,
            msgspec.structs.replace(
                source.items[0].request,
                request_id=f"member-{i}",
                session_id=f"native-session-{i}",
                prompt_embeds=embeds + i,
            ),
        )
        for i in range(batch_size)
    )
    source = msgspec.structs.replace(source, items=items)
    with _socket_loop(monkeypatch) as transport:
        transport.send(GRRequestType.SUBMIT_GR_SESSION, source)
        kind, decoded = transport.engine.input_queue.get(timeout=5)
        assert kind == GRRequestType.SUBMIT_GR_SESSION
        assert isinstance(decoded, BeamBatchRequest)
        assert decoded.batch_id == source.batch_id
        assert decoded.beam_params == source.beam_params
        assert decoded.output_options == source.output_options
        assert len(decoded.items) == batch_size
        for i, item in enumerate(decoded.items):
            assert item.item_index == i
            assert isinstance(item.request, EngineCoreRequest)
            assert item.request.request_id == f"member-{i}"
            assert item.request.session_id == f"native-session-{i}"
            torch.testing.assert_close(item.request.prompt_embeds, embeds + i)
        transport.engine.preprocess_add_request.assert_not_called()
        assert transport.engine.input_queue.empty()


@pytest.mark.l1
@pytest.mark.parametrize("value", [b"\x07", b"\x08", b"\x09", b"\x0a"])
def test_gr_wire_collision_fails_during_startup(monkeypatch, value):
    from enum import Enum

    from vllm_gr.v1.engine import wire

    monkeypatch.setattr(wire, "EngineCoreRequestType", Enum("Native", {"FUTURE": value}))
    with pytest.raises(RuntimeError, match="FUTURE conflicts"):
        wire.check_gr_wire_values()


def test_gr_wire_type_preserves_native_enum() -> None:
    actual = {name: member.value for name, member in EngineCoreRequestType.__members__.items()}
    assert actual == UPSTREAM_REQUEST_WIRE_VALUES
    assert validate_gr_wire_values() is None
    assert decode_request_type(b"\x0a") is GRRequestType.SUBMIT_GR_SESSION
    with pytest.raises(ValueError):
        EngineCoreRequestType(b"\x0a")
    for name, value in actual.items():
        assert decode_request_type(value) is getattr(EngineCoreRequestType, name)


@pytest.mark.parametrize("value", [b"\x07", b"\x08", b"\x09"])
def test_retired_wire_bytes_rejected(value: bytes) -> None:
    with pytest.raises(ValueError):
        decode_request_type(value)


@pytest.mark.l1
def test_gr_handler_preserves_native_ft_pause():
    from vllm.v1.engine.core import FaultTolerancePause

    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    sentinel = SimpleNamespace(pause_requested=False, engine_recovery_timeout_sec=17)
    engine = object.__new__(GREngineCoreProc)
    engine.ft_sentinel = sentinel
    engine.model_executor = Mock()
    kind = EngineCoreRequestType(b"\x06")
    engine._handle_client_request(kind, None)
    engine.model_executor.collective_rpc.assert_not_called()
    sentinel.pause_requested = True
    with pytest.raises(FaultTolerancePause):
        engine._handle_client_request(kind, None)
    rpc = engine.model_executor.collective_rpc
    rpc.assert_called_once()
    assert rpc.call_args.args == ("handle_ft_command",)
    assert rpc.call_args.kwargs["args"][0].instruction == "pause"
    assert rpc.call_args.kwargs["timeout"] == 17


def test_gr_dispatch_only_admits_v1(monkeypatch) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr.v1.engine.core_proc import GREngineCoreProc

    engine = object.__new__(GREngineCoreProc)
    engine.submit_gr_session = Mock()
    engine._reject_add_in_shutdown = Mock(return_value=False)
    batch = SimpleNamespace(items=[SimpleNamespace(request=_native_request())])
    native = Mock()
    monkeypatch.setattr(EngineCoreProc, "_handle_client_request", native)
    for name in UPSTREAM_REQUEST_WIRE_VALUES:
        kind = getattr(EngineCoreRequestType, name)
        engine._handle_client_request(kind, batch)
        native.assert_called_with(kind, batch)
    engine.submit_gr_session.assert_not_called()
    engine._handle_client_request(GRRequestType.SUBMIT_GR_SESSION, batch)
    engine.submit_gr_session.assert_called_once_with(batch)
    assert native.call_count == len(UPSTREAM_REQUEST_WIRE_VALUES)


@pytest.mark.l1
@pytest.mark.parametrize(
    ("old", "owner"),
    [
        ("engine.arg_utils_gr", "engine.arg_utils"),
        ("v1.engine.async_llm", "v1.engine.output_processor"),
    ],
)
def test_legacy_engine_import_uses_same_module(old, owner):
    assert importlib.import_module(f"vllm_gr.{old}") is importlib.import_module(f"vllm_gr.{owner}")


@pytest.mark.l1
def test_legacy_engine_symbols_resolve_to_runtime_owners():
    from vllm_gr.v1.engine import core_client, core_client_patch, core_proc, core_socket
    from vllm_gr.v1.engine.engine_core_patch import run_engine_core

    assert core_proc.GREngineCoreProc.process_input_sockets is core_socket.process_input_sockets
    assert core_client_patch.inproc_engine_failure is core_client.inproc_engine_failure
    assert run_engine_core.__module__ == "vllm_gr.v1.engine.engine_core_patch"


@pytest.mark.l1
@pytest.mark.parametrize(
    ("legacy_name", "owner", "installer"),
    [
        ("patch_batch_and_fork", "vllm_gr.patch", "install_engine_session_hooks"),
        (
            "patch_engine_core_process_entrypoint",
            "vllm_gr.v1.engine.engine_core_patch",
            "patch_engine_core_process_entrypoint",
        ),
    ],
)
def test_legacy_openai_installers_forward_to_runtime_owners(
    monkeypatch, legacy_name, owner, installer
):
    from vllm_gr.entrypoints.openai import beam_search_patch

    install = Mock()
    monkeypatch.setattr(importlib.import_module(owner), installer, install)
    getattr(beam_search_patch, legacy_name)()
    install.assert_called_once_with()


pytestmark = pytest.mark.cpu_test
