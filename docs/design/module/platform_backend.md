# GR platform integration

vLLM owns the native hardware platform. GR discovers a separate
`current_gr_platform`, following vLLM-Omni's combination of platform inheritance
and independent discovery. GR Worker processes run with the selected platform
as `vllm.platforms.current_platform`; the main and EngineCore processes keep the
vendor platform. The selected platform supplies configuration and implementation
choices; concrete Worker and ModelRunner subclasses own the engine's runtime
resources.

## Discovery

Discovery and the built-in probe table live in
[platforms/__init__.py](../../../vllm_gr/platforms/__init__.py). Installed
`vllm_gr.platform_plugins` entry points and built-ins expose zero-argument probes
returning a qualified platform class name or `None`. A probe can inspect the
native vLLM platform without importing its GR kernels or Worker.

| External matches | Built-in matches | Result |
| --- | --- | --- |
| One | Any | Select the external implementation, including on CUDA and Ascend. |
| More than one | Any | Fail with the matching plugin origins. |
| None | One | Select the built-in implementation. |
| None | More than one | Fail with an ambiguity. |
| None | None | Use `UnspecifiedGRPlatform` for imports; explicit GR initialization fails. |

Failures loading or executing a probe are logged. A malformed result,
incompatible selected class or constructor failure is an error, not a fallback.
The winning instance is cached under a lock. Spawned processes discover their
own platform; forked children clear the inherited cache and lock. Discovery is
outside token execution.

## Platform classes

[GRPlatform](../../../vllm_gr/platforms/interface.py) extends vLLM's `Platform`.
[CudaGRPlatform](../../../vllm_gr/platforms/cuda/platform.py) also inherits the
concrete native `CudaPlatform`; [AscendGRPlatform](../../../vllm_gr/platforms/ascend/platform.py)
also inherits `vllm_ascend.platform.NPUPlatform`. This reuses native hardware
methods while keeping GR-specific methods on the independent GR object.

| Platform method | Responsibility |
| --- | --- |
| `get_gr_worker_cls()` | Return the Worker class path used for a GR engine. Explicit user Worker classes remain authoritative. |
| `check_environment()` | Validate the supported runtime before engine creation. |
| `prepare_gr_engine()` | Install necessary process compatibility hooks, such as Ascend spawn protection. |
| `check_and_update_gr_config(config)` | Validate and finalize GR device settings after native configuration. |
| `get_attn_backend_cls(...)` | Native platform seam: answer the Beam backend path for this engine's GR CUSTOM attention, defer to the vendor platform otherwise. |
| `get_attention_execution()` | Supply Beam primitives for the current engine, including Ascend cascade/xllm selection. |
| `get_beam_limits(config)` / `validate_gr_request(config, request)` | Advertise portable admission limits and enforce the platform's authoritative request policy. |
| `create_constraint_backend(...)` | Construct a worker-owned canonical operator when `constraint_table.backend=platform`. |
| `get_prefill_graph_runner_class()` | Supply the graph runner when the implementation supports GR Prefill capture. |

CUDA and Ascend reuse the canonical constraint loader and select its existing
`cuda` or `npu` implementation. A vendor may reuse these algorithms or implement
the `platform` operator. Algorithm selection follows platform selection.

## Configuration and ownership

```mermaid
flowchart TD
    N[vLLM native current_platform] --> P[Installed probes and built-in probes]
    P --> G[Cached current_gr_platform]
    G --> C[GR configuration hooks]
    C --> V[VllmConfig: GR settings, worker_cls, Beam limits]
    V --> E[Shared EngineCore and Beam scheduler]
    E --> W[Selected Worker subclass]
    W --> R[Concrete GR ModelRunner subclass]
    R --> A[Attention primitives and canonical constraints]
    R --> S[Shared Beam stage and graph algorithms]
    R --> Q[Actual readiness report]
    Q --> E
```

`GRConfig` remains the single GR settings representation in
`VllmConfig.additional_config`. The native `parallel_config.worker_cls` selects
the Worker. The compact `vllm_gr_limits` record lets a remote frontend enforce
portable budgets and capabilities without loading the device plugin. SID stage
vocabulary support is an explicit capability; a device name does not grant it.
EngineCore validates the
selected platform's device-specific request rules before allocating work.
Admission reads the published `vllm_gr_limits` snapshot on remote frontends.
Before publication, local callers ask the selected platform for its limits.
Missing snapshots never grant capabilities from a device name or default to
CUDA; a local caller without a supported integration fails discovery. Vendor
request hooks match the snapshot's platform class, not just its device type.
There is no backend plan, plan fingerprint, service requirement document,
runner adapter registry or generic stage-binding object.

CUDA's Worker selects `CudaGRModelRunnerV1` or `CudaGRModelRunnerV2` using the
resolved native `use_v2_model_runner` value. Both inherit their native Runner
and reuse existing Beam execution helpers. Ascend selects
`AscendGRModelRunner`, preserving native NPU initialization before Runner
construction. Ascend GR requires V1. Shared scheduling, protocol, EngineCore,
constraint formats and CUDA Beam algorithms remain shared.

vLLM 0.30's CUDA `Worker.init_device()` hard-codes its Runner constructors, so
`CudaGRWorker.init_device()` adapts that pinned method with native distributed,
allocation and workspace helpers. This version-specific override must be
reviewed on vLLM upgrades. Ascend exposes `_init_device()`, which the GR Worker
reuses directly. Neither path mutates a native Worker or ModelRunner class to
install GR execution methods.

Loading a model initializes its canonical constraints and binds the selected
attention primitives to that model's layers. Failed loads unwind acquired
resources. Reload waits for the previous execute/sample dispatch to finish and
releases old resources before replacement. Separate runners own separate
state; the cached platform does not own an engine's models, tables or graphs.

### Constraint resources on the concrete runner

The shared model lifecycle validates configuration, loads native weights, asks
the runner to construct and prepare constraints, and publishes the ready table.
It does not select projection behavior by hardware or constraint backend name.
Concrete runners can implement these methods:

| Method | Responsibility |
| --- | --- |
| `load_gr_constraint_backend(config, *, max_rows)` | Return a ready backend for initial loading or a replacement Trie. Without this method, the shared artifact loader is used. |
| `prepare_gr_constraint_backend(backend)` | Attach model resources before initial publication. Register partially prepared resources for cleanup. This method does not run for online Trie replacement. |
| `close_gr_constraint_resources()` | Detach and close model resources idempotently, including partial preparation. The shared lifecycle separately closes the table. |

`CudaGRModelRunnerV1` and `CudaGRModelRunnerV2` use
`cuda/constraint_resources.py` to enforce the TP projection policy for both
initial and replacement tables and bind each model's vocabulary window.
`AscendGRModelRunner` uses `npu/constraint_resources.py` to check stage projection
eligibility before allocating compact tables, install projection hooks, and
release projection/SID state. Native weight-update wrappers stay on Ascend's
concrete Worker and Runner.

The existing `prepare_backend` callback remains the per-table readiness/warmup
step, including CUDA V2 kernel warmup before either initial or replacement
publication. It must not rebind the live model while a replacement is pending.
A plugin can reuse `load_default_constraint_backend` for artifact validation
and its platform factory while implementing its own model-resource methods.

Failed initial preparation closes the unpublished backend and model resources and
restores the pre-constraint memory count. Cleanup errors do not mask the load
error. Runtime cleanup must first confirm all borrowers have drained; a refusal
leaves model resources intact. After that precondition succeeds, shutdown
attempts compiler, model-resource, table and native cleanup even if one owner
reports an error.

Before serving, EngineCore gathers actual Worker reports. It checks the selected
platform, configured Worker class, runtime/plugin versions, GR settings,
constraint artifact, requested attention/decode selection, graph outcomes and
agreement across ranks. Positive native `max_model_len` reductions within the
configured limit remain valid. Failed readiness shuts down the executor.

## Attention selection

A GR engine carries its Beam intent in the native `attention_config.backend`
field, which is part of vLLM's selector cache key. The GR Worker writes `CUSTOM`
there from the engine's GR settings and installs the selected platform as its
worker process's `current_platform`, so vLLM's native selector consults the
platform's `get_attn_backend_cls` (the public Platform contract). `CUSTOM` is
also vLLM's public slot for separately registered native backends, so the
backend argument alone cannot tell a GR engine from an ordinary one. The GR
override answers the Beam backend for `CUSTOM` only while vLLM is building an
engine whose GR settings select it. It reads that from the current
configuration, which vLLM sets for model construction, and defers to the vendor
platform through `super()` for everything else.
vLLM-Ascend resets the native field on every `VllmConfig` post-init, which is
why the Worker, not engine creation, writes it.

The selector cache does not key on the engine and vLLM offers no public way to
extend its key. An ordinary engine that uses the native `CUSTOM` slot would
therefore share one entry with a GR engine of the same attention geometry. Two
fences keep those entries apart: the GR Worker clears the cache before its
engine resolves attention, and the GR model load clears it again when it ends,
whether or not the load succeeded, so a later ordinary `CUSTOM` engine is not
answered with the Beam class. This relies on engines being constructed one at
a time in a process, which is also what vLLM's global current configuration
assumes.

The installed platform must extend the vendor platform of its process, and
the installation records that vendor platform: state vLLM caches per platform
class, such as the global graph pool, is read through the recorded vendor. A
GR platform found in the slot without that record is refused, because the
vendor platform it replaced is then unknown. The override names the upstream
parameters explicitly, and a contract test pins them, so a changed vLLM
signature fails loudly instead of leaving Beam silently unselected.

Engine creation validates the request and raises `ValueError` when an
explicit native attention backend, global or per attention kind, is combined
with GR CUSTOM attention. `auto` requests automatic selection and is not an
explicit native backend. The Worker re-checks the configuration it receives
and raises `RuntimeError`. The shared CUSTOM registry slot is never claimed,
and non-worker processes keep the vendor platform untouched.

This preserves Ascend's behavior when its configuration resets native attention
to auto. The resolved class is not an `AscendAttentionBackend` subclass, which
keeps vLLM-Ascend's graph manager on the plain replay path. Plain vLLM engines
keep native selection.

## External platforms

A vendor package registers a probe:

```toml
[project.entry-points."vllm_gr.platform_plugins"]
my_accelerator = "my_gr_backend:probe"
```

```python
def probe():
    from vllm.platforms import current_platform
    if current_platform.device_type == "my_accelerator":
        return "my_gr_backend.platform.MyGRPlatform"
    return None
```

The class extends `GRPlatform` and may also inherit its vendor's native
`Platform`, as the built-ins do. Declare `native_platform_type` to validate
compatibility. A vendor reusing CUDA can subclass `CudaGRPlatform` and override
only the relevant methods. Plugins target a specific vllm-gr release;
compatibility is enforced structurally at discovery (a `GRPlatform` subclass,
a zero-argument probe, and the declared `native_platform_type`), not by a
version number. Plugins implementing the retired plan/binding API must
migrate to the direct-method interface.

Install the vendor's native vLLM platform and GR platform package in each engine
and worker environment. GR's packaging continues to support its existing CUDA
and NPU targets; this design does not add an `external` packaging target.
See the [runtime patch inventory](../runtime_patch_inventory.md#activation-and-maintenance)
for the remaining compatibility hooks.

## Attention implementation families

For a GR engine, native `CUSTOM` selection calls `GRPlatform.get_attn_backend_cls`.
Each platform supplies `beam_attention_backend_cls`: CUDA selects
`CudaBeamAttentionBackend`; Ascend selects `AscendBeamAttentionBackend`.
A plugin supplies its own qualified backend class path. A platform without
this declaration rejects GR CUSTOM instead of inheriting a built-in layout.

Each concrete backend implements vLLM's `get_impl_cls()` and `get_builder_cls()`.
The shared `BeamAttentionImpl` owns session validation, pool lookup, and Beam
versus ordinary attention routing. Its hooks delegate cache views, cache
writes, row selection, and attention calls to the concrete implementation.
The runner still binds the execution object to each layer, including Ascend's
cascade/xllm choice.

- CUDA owns native strided KV views, FlashAttention capabilities and versions,
  FP8 cache views and scales, dense prefill, and graph-safe suffix KV writes.
- Ascend owns tuple/stacked KV views, unsupported-feature validation, BSND
  prefill, FIA graph capture/update, and the optional xllm row-view selection.
- The shared metadata builder owns request segmentation, geometry caching,
  identity-row proofs, and tensor construction. Concrete builders select
  buffer/upload policies. CUDA owns FlashAttention scheduling and asynchronous
  Decode metadata; Ascend owns the causal mask and identity block-row views.

`BeamAttentionMetadata` contains shared batch geometry and Beam session state.
Concrete builders construct their own metadata types on ordinary builds, graph
capture, and block-table updates. `CudaBeamAttentionMetadata` owns FlashAttention
scheduling, split counts, and prefix-plan settings; `AscendBeamAttentionMetadata`
owns the FIA mask, TND/BSND layout, and graph resources. CUDA asynchronous Decode
and Ascend Prefill graph capture construct these same concrete types directly.
The shared tensor helpers build geometry only; CUDA's builder attaches and
caches its scheduler results after those tensors are ready.

Neither shared initialization nor shared routing reads a hardware name or
requires a FlashAttention version. `BeamAttentionExecution` covers availability,
sink capability, and cache writes; it does not promise a common attention kernel
signature. Each concrete Impl owns its attention calls and declares the executor
methods it requires before runner binding. CUDA's implementation resolves and
validates its FlashAttention version and supplies CUDA-specific call arguments. Ascend and
external implementations need no placeholder FlashAttention API. A vendor can
extend the shared metadata and choose it with its builder's `metadata_cls`,
while reusing request segmentation and tensor construction.

Combination validation uses the native `supports_block_size()` capability, so
a plugin's kernel block-size declaration also controls GR selection. Unsupported
Ascend options, including attention sinks, fail before executor resolution and
layer initialization, including under optimized Python execution.

The shared `BeamAttentionContext` owns pool geometry, the session registry,
decision state, and common scratch buffers. `_create_beam_context` derives the
dimensions from the model and accepts an explicit context class and options.
It does not infer execution capabilities from the allocation device.

- CUDA runner paths select `CudaBeamAttentionContext`. It validates short-suffix
  attention and allocates stable all-layer pointer tables before graph capture.
- Ascend runner paths select `AscendBeamAttentionContext` through the existing
  decode factory. The factory supplies the engine's resolved cascade/xllm mode;
  the context owns the fixed-address 1-based step and block-table inputs.
- A plugin can supply its own context subclass and options while reusing shared
  pool/session allocation. Selecting an allocation device alone enables no
  backend-specific resources.

Shared graph diagnostics collect common counters and delegate additional fields
to the concrete runner's `gr_graph_runtime_stats` method. Ascend owns its graph
shape and fallback reporting.
