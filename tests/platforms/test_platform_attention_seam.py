# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR attention is selected per engine through vLLM's native platform seam."""

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import vllm.platforms
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention import selector
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_gr import platforms
from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.platforms.interface import GRPlatform

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_BEAM_BACKEND_PATH = "vllm_gr.v1.attention.backends.ascend.beam_attn.AscendBeamAttentionBackend"


class _VendorAnswer:
    """Stands where a vendor platform answers its own attention backend."""

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> None:
        return None

    @classmethod
    def get_attn_backend_cls(
        cls, selected_backend: Any, attn_selector_config: Any, num_heads: int | None = None
    ) -> str:
        return "builtins.dict"


def _make_stand_ins() -> tuple[Any, Any]:
    """Build the stand-ins the way a real process is built.

    The vendor stand-in extends whatever platform this host started with and
    answers ``dict`` where a vendor answers its own backend, so no vendor
    runtime state is needed. The GR stand-in then sits on top of it exactly
    like the in-tree integrations: the real GRPlatform gate answers CUSTOM for
    the engine being built, everything else falls through to the vendor.
    """
    vendor = type("VendorStandIn", (_VendorAnswer, type(vllm.platforms.current_platform)), {})

    class _SeamHostPlatform(GRPlatform, vendor):  # type: ignore[misc,valid-type]
        beam_attention_backend_cls = _BEAM_BACKEND_PATH

    return vendor, _SeamHostPlatform


_VendorStandIn, _SeamHostPlatform = _make_stand_ins()


class _CountingProbe:
    def __init__(self, path: str) -> None:
        self._path = path
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        return self._path


def _plain_config() -> VllmConfig:
    return VllmConfig()


def _beam_config() -> VllmConfig:
    config = VllmConfig()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    return config


def _native_custom_config() -> VllmConfig:
    """The configuration of an ordinary engine that uses the native CUSTOM slot."""
    config = _plain_config()
    config.attention_config.backend = AttentionBackendEnum.CUSTOM
    return config


def _resolve(
    config: VllmConfig,
    *,
    head_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    **options: Any,
) -> Any:
    """Select attention the way a model layer does: vLLM's public entry,
    which builds the cache key from the engine's own configuration."""
    with set_current_vllm_config(config):
        return selector.get_attn_backend(head_size, dtype, None, **options)


@pytest.fixture()  # type: ignore[misc]
def seam_host(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Give the process a vendor stand-in and offer a GR stand-in; the test
    decides when a Worker installs it."""
    host = _SeamHostPlatform()
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **kw: host)
    monkeypatch.setattr(platforms, "_vendor_platform", None)
    saved_platform = vllm.platforms.current_platform
    vllm.platforms.current_platform = _VendorStandIn()
    try:
        yield host
    finally:
        vllm.platforms.current_platform = saved_platform
        selector._cached_get_attn_backend.cache_clear()


def test_gr_attention_resolves_under_its_own_cache_key(seam_host: Any) -> None:
    """Three engines share one process and one selector cache. The plain
    engines run no GR code at all; the GR engine differs only in the native
    backend field its Worker wrote."""
    from vllm_gr.v1.attention.backends.ascend.beam_attn import (
        AscendBeamAttentionBackend,
    )

    plain, beam = _plain_config(), _beam_config()
    assert _resolve(plain) is dict  # plain engine first

    assert platforms.install_gr_platform_on_worker(beam) is True  # GR Worker starts
    assert beam.attention_config.backend is AttentionBackendEnum.CUSTOM
    assert _resolve(beam) is AscendBeamAttentionBackend
    assert _resolve(plain) is dict  # plain engine after the GR engine

    # A GR engine that does not select Beam attention leaves the field alone.
    assert platforms.install_gr_platform_on_worker(plain) is False
    assert plain.attention_config.backend is None
    assert _resolve(plain) is dict


def test_seam_answers_beam_only_for_the_engine_being_built() -> None:
    """CUSTOM is answered with Beam only while vLLM builds an engine whose GR
    settings select it; the same request from any other engine is left to the
    vendor platform."""
    geometry = selector.AttentionSelectorConfig(64, torch.bfloat16, None, None)
    assert GRPlatform.get_attn_backend_cls(None, geometry) == ""
    assert GRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry) == ""

    # An ordinary engine that uses the native CUSTOM slot.
    with set_current_vllm_config(_native_custom_config()):
        assert GRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry) == ""

    class DeclaredPlatform(GRPlatform):  # type: ignore[misc]
        beam_attention_backend_cls = _BEAM_BACKEND_PATH

    with set_current_vllm_config(_beam_config()):
        assert DeclaredPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry) == (
            _BEAM_BACKEND_PATH
        )
        assert (
            DeclaredPlatform.get_attn_backend_cls(AttentionBackendEnum.FLASH_ATTN, geometry) == ""
        )


def _gr_model_load(beam: VllmConfig) -> Any:
    """A model load that resolves attention as a real one does and leaves one
    Beam-capable layer on the runner."""

    def load(self: Any) -> None:
        # Construct the implementation class returned by the native selector.
        backend = _resolve(beam)
        impl = object.__new__(backend.get_impl_cls())
        self.model = SimpleNamespace(
            modules=lambda: [SimpleNamespace(attn_backend=backend, impl=impl)]
        )

    return load


def test_native_custom_and_gr_custom_never_share_cached_selections(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUSTOM is also vLLM's slot for separately registered native backends.

    An ordinary engine using that slot and a GR engine share one selector
    cache key when their attention geometry is the same, so neither may be
    answered from an entry resolved for the other, in either order."""
    from vllm_gr.v1.worker import runner as lifecycle

    beam, native_custom = _beam_config(), _native_custom_config()

    def start_gr_engine() -> None:
        platforms.install_gr_platform_on_worker(beam)  # GR Worker
        lifecycle.load_gr_model(_gr_model_load(beam))(SimpleNamespace(vllm_config=beam))

    def start_ordinary_custom_engine() -> None:
        with set_current_vllm_config(native_custom):
            assert _resolve(native_custom) is dict

    start_ordinary_custom_engine()
    start_gr_engine()  # must not be answered from the ordinary engine's entry
    start_ordinary_custom_engine()  # must not be answered from the GR engine's
    start_gr_engine()


def test_failed_gr_model_load_still_fences_the_selector_cache(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GR model load that fails after it constructed attention layers must
    not leave its selections behind for the next engine in the process."""
    from vllm_gr.v1.worker import runner as lifecycle

    beam, native_custom = _beam_config(), _native_custom_config()
    constructing = _gr_model_load(beam)

    def failing_load(self: Any) -> None:
        constructing(self)
        raise RuntimeError("weights could not be loaded")

    platforms.install_gr_platform_on_worker(beam)  # GR Worker
    with pytest.raises(RuntimeError, match="weights could not be loaded"):
        lifecycle.load_gr_model(failing_load)(SimpleNamespace(vllm_config=beam))

    with set_current_vllm_config(native_custom):
        assert _resolve(native_custom) is dict


def test_worker_install_selects_beam_attention_in_the_native_field(seam_host: Any) -> None:
    beam, plain = _beam_config(), _plain_config()
    assert plain.attention_config.backend is None
    assert platforms.install_gr_platform_on_worker(plain) is True
    assert plain.attention_config.backend is None
    assert platforms.install_gr_platform_on_worker(beam) is False
    assert beam.attention_config.backend is AttentionBackendEnum.CUSTOM

    conflicting = _beam_config()
    conflicting.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
    with pytest.raises(RuntimeError, match="CUSTOM attention backend"):
        platforms.install_gr_platform_on_worker(conflicting)

    # The Worker re-checks per-kind overrides too: one kind on a native
    # backend would route part of the model away from Beam attention.
    per_kind = _beam_config()
    per_kind.attention_config.backend_per_kind = {"full_attention": AttentionBackendEnum.FLASH_ATTN}
    with pytest.raises(RuntimeError, match="CUSTOM attention backend.*full_attention=FLASH_ATTN"):
        platforms.install_gr_platform_on_worker(per_kind)
    assert per_kind.attention_config.backend is None


def test_attention_seam_signature_contract() -> None:
    """Pin the native seam the GR override relies on.

    The override names the upstream parameters explicitly so that a changed
    vLLM signature fails here instead of leaving Beam silently unselected.
    """
    import inspect

    from vllm.platforms.interface import Platform

    # Both methods are classmethods, so ``cls`` is already bound when they are
    # accessed through the class and is not part of the inspected signature.
    expected = ["selected_backend", "attn_selector_config", "num_heads"]
    assert list(inspect.signature(Platform.get_attn_backend_cls).parameters) == expected
    assert list(inspect.signature(GRPlatform.get_attn_backend_cls).parameters) == expected


def test_class_keyed_state_stays_with_the_vendor_platform(seam_host: Any) -> None:
    """vLLM caches the global graph pool per platform class. After the GR
    platform takes the slot, GR code must still reach the vendor's pool."""
    vendor = platforms.get_vendor_platform()
    assert vendor is vllm.platforms.current_platform
    assert vendor is not seam_host

    platforms.install_gr_platform_on_worker(_plain_config())

    assert vllm.platforms.current_platform is seam_host
    assert platforms.get_vendor_platform() is vendor


def test_worker_install_requires_the_vendor_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GR platform that does not extend this process's vendor platform
    would strip vendor behavior from every native consumer, so it cannot
    take the slot."""

    class IsolatedPlatform(GRPlatform):  # type: ignore[misc]
        pass

    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda **kw: IsolatedPlatform())
    saved_platform = vllm.platforms.current_platform
    try:
        with pytest.raises(RuntimeError, match="does not extend"):
            platforms.install_gr_platform_on_worker(_plain_config())
        assert vllm.platforms.current_platform is saved_platform
        assert platforms.get_vendor_platform() is saved_platform
    finally:
        vllm.platforms.current_platform = saved_platform


def test_worker_install_refuses_a_slot_taken_by_other_means(seam_host: Any) -> None:
    """A GR platform found in the slot without a recorded vendor platform
    was put there by something other than the Worker installation. The
    vendor platform is then unknown, so the installation refuses instead of
    later handing out GR-class state as if it were the vendor's."""
    vendor = vllm.platforms.current_platform
    assert vendor is not seam_host
    vllm.platforms.current_platform = seam_host
    with pytest.raises(RuntimeError, match="not installed"):
        platforms.install_gr_platform_on_worker(_plain_config())
    assert vllm.platforms.current_platform is seam_host


def test_discovery_adopts_installed_platform_without_re_probing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a Worker installation, discovery adopts the installed platform
    instead of resolving against it: the builtin probes would re-match
    through the MRO and instantiate a second platform object."""
    monkeypatch.setattr(platforms, "_current_gr_platform", None)
    monkeypatch.setattr(platforms, "_native_platform", None)
    probes = _CountingProbe(f"{__name__}._SeamHostPlatform")
    # Model a fresh worker even if another test discovered the host platform.
    monkeypatch.setattr(platforms, "_current_gr_platform", None)
    monkeypatch.setattr(platforms, "_native_platform", None)
    monkeypatch.setattr(platforms, "BUILTIN_PROBES", {"cuda": probes})
    monkeypatch.setattr(platforms, "_vendor_platform", None)
    saved_platform = vllm.platforms.current_platform
    try:
        assert platforms.install_gr_platform_on_worker(_plain_config()) is True
        assert probes.calls == 1
        assert platforms.get_current_gr_platform() is vllm.platforms.current_platform
        assert platforms.install_gr_platform_on_worker(_plain_config()) is False
        assert probes.calls == 1
    finally:
        vllm.platforms.current_platform = saved_platform
        selector._cached_get_attn_backend.cache_clear()


def test_platform_requires_an_explicit_beam_backend() -> None:
    with (
        set_current_vllm_config(_beam_config()),
        pytest.raises(NotImplementedError, match="Beam attention backend"),
    ):
        GRPlatform.get_attn_backend_cls(
            AttentionBackendEnum.CUSTOM,
            selector.AttentionSelectorConfig(64, torch.bfloat16, None, None),
        )


@pytest.fixture(params=["cuda", "ascend-shared"])  # type: ignore[misc]
def attention_family(
    request: pytest.FixtureRequest, seam_host: Any, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Validate the shared Beam families without requiring either vendor runtime.

    The active Ascend V2 backend extends the vendor class and is covered in
    test_attention_backend_custom_npu.py with the Ascend runtime installed.
    """
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    family = request.param.split("-")[0]
    name = "Cuda" if family == "cuda" else "Ascend"
    path = f"vllm_gr.v1.attention.backends.{family}.beam_attn.{name}BeamAttentionBackend"
    capability = DeviceCapability(8, 9) if family == "cuda" else None
    monkeypatch.setattr(type(seam_host), "beam_attention_backend_cls", path)
    monkeypatch.setattr(
        type(seam_host), "get_device_capability", classmethod(lambda cls, device_id=0: capability)
    )
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    return seam_host


def test_selector_accepts_supported_beam_configuration(attention_family: Any) -> None:
    config = _beam_config()
    platforms.install_gr_platform_on_worker(config)
    backend = _resolve(config)
    assert f"{backend.__module__}.{backend.__name__}" == attention_family.beam_attention_backend_cls


@pytest.mark.parametrize(  # type: ignore[misc]
    "options,block_size,reason",
    [
        ({"head_size": 63}, None, "head_size not supported"),
        ({"dtype": torch.float32}, None, "dtype not supported"),
        ({}, 12, "block_size not supported"),
        ({"use_mla": True}, None, "MLA not supported"),
    ],
)
def test_selector_rejects_unsupported_beam_configuration(
    attention_family: Any, options: dict[str, Any], block_size: int | None, reason: str
) -> None:
    config = _beam_config()
    if block_size is not None:
        config.cache_config.block_size = block_size
        config.cache_config.user_specified_block_size = True
    platforms.install_gr_platform_on_worker(config)
    with pytest.raises(ValueError, match=reason) as exc:
        _resolve(config, **options)
    assert attention_family.beam_attention_backend_cls in str(exc.value)
    assert str(exc.value).count(reason) == 1


@pytest.mark.parametrize(  # type: ignore[misc]
    "capability,available,reason",
    [
        (None, True, "compute capability not supported"),
        (DeviceCapability(7, 5), True, "compute capability not supported"),
        (DeviceCapability(8, 9), False, "No FlashAttention varlen support"),
    ],
)
def test_selector_rejects_unsupported_cuda_runtime(
    seam_host: Any,
    monkeypatch: pytest.MonkeyPatch,
    capability: DeviceCapability | None,
    available: bool,
    reason: str,
) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    monkeypatch.setattr(
        type(seam_host),
        "beam_attention_backend_cls",
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend",
    )
    monkeypatch.setattr(
        type(seam_host), "get_device_capability", classmethod(lambda cls, device_id=0: capability)
    )
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: available)
    config = _beam_config()
    platforms.install_gr_platform_on_worker(config)
    with pytest.raises(ValueError, match=reason):
        _resolve(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "dtype,block_size,reason",
    [
        (torch.float32, 16, None),
        (torch.float64, 16, "dtype not supported"),
        (torch.float32, 32, "vendor combination rejected"),
        (torch.float32, 24, "block_size not supported"),
    ],
)
def test_selector_honors_external_backend_overrides(
    seam_host: Any,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    block_size: int,
    reason: str | None,
) -> None:
    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend

    class PluginBackend(BeamAttentionBackend):  # type: ignore[misc]
        @classmethod
        def supports_dtype(cls, dtype: torch.dtype) -> bool:
            return bool(dtype == torch.float32)

        @staticmethod
        def get_supported_kernel_block_sizes(
            kv_cache_spec: KVCacheSpec | None = None,
        ) -> list[int | MultipleOf]:
            return [16, 32]

        @classmethod
        def supports_compute_capability(cls, capability: DeviceCapability | None) -> bool:
            # The selector must preserve a non-CUDA platform's absent capability.
            return capability is None

        @classmethod
        def supports_combination(
            cls,
            head_size: int,
            dtype: torch.dtype,
            kv_cache_dtype: str | None,
            block_size: int | None,
            use_mla: bool,
            has_sink: bool,
            use_sparse: bool,
            use_mm_prefix: bool,
            device_capability: DeviceCapability | None,
        ) -> str | None:
            return "vendor combination rejected" if block_size == 32 else None

    monkeypatch.setattr(sys.modules[__name__], "_PluginBackend", PluginBackend, raising=False)
    monkeypatch.setattr(type(seam_host), "beam_attention_backend_cls", f"{__name__}._PluginBackend")
    config = _beam_config()
    config.cache_config.block_size = block_size
    config.cache_config.user_specified_block_size = True
    platforms.install_gr_platform_on_worker(config)
    if reason is None:
        assert _resolve(config, dtype=dtype) is PluginBackend
    else:
        with pytest.raises(ValueError, match=reason):
            _resolve(config, dtype=dtype)


def test_ordinary_engines_do_not_validate_gr_backend(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An unavailable GR backend must not be imported for ordinary native engines.
    monkeypatch.setattr(type(seam_host), "beam_attention_backend_cls", "missing_gr_plugin.Backend")
    platforms.install_gr_platform_on_worker(_plain_config())
    assert _resolve(_plain_config()) is dict
    assert _resolve(_native_custom_config()) is dict


def test_selector_reports_an_unavailable_external_backend(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "missing_gr_plugin.Backend"
    monkeypatch.setattr(type(seam_host), "beam_attention_backend_cls", path)
    capability_query = mock.Mock(side_effect=AssertionError("Device must not be queried"))
    monkeypatch.setattr(type(seam_host), "get_device_capability", capability_query)
    config = _beam_config()
    platforms.install_gr_platform_on_worker(config)
    with pytest.raises(ValueError, match="ModuleNotFoundError") as exc:
        _resolve(config)
    assert path in str(exc.value)
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
    capability_query.assert_not_called()


@pytest.mark.parametrize("error_type", [ImportError, OSError])  # type: ignore[misc]
def test_selector_preserves_device_query_errors(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    failure = error_type("vendor device query failed")
    monkeypatch.setattr(type(seam_host), "get_device_capability", mock.Mock(side_effect=failure))
    config = _beam_config()
    platforms.install_gr_platform_on_worker(config)
    with pytest.raises(error_type) as exc:
        _resolve(config)
    assert exc.value is failure


@pytest.mark.parametrize("error_type", [ImportError, OSError])  # type: ignore[misc]
def test_selector_reports_backend_validation_dependency_errors(
    seam_host: Any, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    backend = resolve_obj_by_qualname(seam_host.beam_attention_backend_cls)
    failure = error_type("backend dependency unavailable")
    monkeypatch.setattr(backend, "validate_configuration", mock.Mock(side_effect=failure))
    config = _beam_config()
    platforms.install_gr_platform_on_worker(config)
    with pytest.raises(ValueError, match="backend dependency unavailable") as exc:
        _resolve(config)
    assert seam_host.beam_attention_backend_cls in str(exc.value)
    assert exc.value.__cause__ is failure
