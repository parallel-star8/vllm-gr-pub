# Beam batch execution

A Beam batch request asks for ranked continuations of a fixed, ordered set of
prompts. The frontend submits all prompts together. Each prompt keeps its own
native request ID, scores and beam history, and the caller receives one
terminal result for the batch.

## How a batch runs

The frontend prepares every prompt before submission. The socket thread
queues the batch as one message. Both local execution paths call
`GREngineCore.submit_gr_session` on the Core thread. It validates the whole
batch once and preprocesses all members before the first native ADD.

During `GRSchedulerMixin.gr_batch_admission`, each member passes through
`EngineCore.add_request`. GR checks the member order and reserves the IDs
only after the entire batch is accepted. Waiting sessions retain the prepared
requests outside the native scheduler queues. Direct scheduler calls still
require full validation. Submit multi-prompt batches through EngineCore.

Before the first Prefill, GR checks the current prefix hits, token budget,
slots and KV capacity. Temporary shortages leave the batch queued. Only the
selected batch enters the native scheduler, one member at a time, before a
single scheduling pass. A registration failure rolls back the whole batch.
An expected late rejection reaches the caller through the leader's terminal
output. A failed rollback stops the engine.

The diagram follows an admitted
batch through one stage cycle and the terminal handoff. Solid arrows mark calls,
dashed arrows mark replies and shaded notes mark stage boundaries.

```mermaid
sequenceDiagram
    autonumber
    box rgb(227,241,217) Frontend
        participant F as Frontend
    end
    box rgb(249,220,224) Engine
        participant E as EngineCore
        participant S as GR scheduler
    end
    box rgb(215,241,241) Worker
        participant W as Device worker
    end
    F->>E: Submit fixed batch
    E->>S: Queue complete session and reserve IDs
    S->>S: Select batch, check capacity and register all members
    loop Prefill and each scheduled Decode
        E->>S: Schedule stage
        S-->>E: Token counts and GR stage metadata
        E->>W: Dispatch through executor
        W-->>E: Stage receipt when ready
        E->>S: Apply stage receipt
    end
    Note over E: Finalize after terminal result, drain and release
    E-->>F: Ordered batch result
```

EngineCore reports an admission error to the caller if the batch fails
validation. After admission, a receipt can arrive while the next stage is
being issued; see the [dispatch timeline](async_scheduling.md#cuda-dispatch-timeline).

### Scheduling and resource ownership

Consider two prompts, three generated tokens and four retained beams per
prompt.

| Stage | Native scheduler | Device worker |
| --- | --- | --- |
| Prefill | Schedules the uncached prompt tokens. | Selects the first token for each retained beam, up to four per prompt. |
| First Decode | Advances one position per prompt. | Evaluates four input rows per prompt and selects the next beams within that prompt. |
| Final Decode | Advances one more position per prompt. | Selects the third token and builds ranked sequences for each prompt. |

The scheduler reserves paged KV for the prompt and every reserved Decode
position in the first allocation, and its limits apply to that whole extent.
The worker uses parent indices to carry each survivor's history into the next
step.

### Validation boundaries

| Boundary | Checks |
| --- | --- |
| Request identity and encoding | Item indices start at zero and are contiguous. Native IDs are unique within the batch. The first ID equals the batch ID. Each prompt travels as a nonempty, contiguous, one-dimensional CPU array of nonnegative `int64` token IDs. EngineCore verifies every token fits signed `int32` before constructing native requests. |
| Request form | Rejects `prompt_embeds`, `mm_features`, empty prompts and LoRA. Requires `ignore_eos=true`, `sampling_params.max_tokens` equal to `beam_params.max_tokens`, and `n=1`. EngineCore also clears native stop tokens. |
| Batch admission | The wire protocol represents 1 to 8 prompts. Each request must match an exact count in `gr.beam_batch_sizes` (default `[1, 2, 4]`) on every backend, including eager execution. |
| Engine capacity | Listed batches must fit native active request, uncached Prefill token, context and KV limits. Temporary shortages delay the entire batch. The request beam width must equal the engine's fixed startup beam width. |
| Dynamic widths | Each supplied schedule is a tuple of length `max_tokens` (1 to 3). Entries in `dynamic_beam_widths` range from 1 to `beam_width`. Entries in `per_parent_beam_widths` range from 1 to `MAX_CANDIDATE_WIDTH`, subject to backend capacity. The first widths must match. Later stages require `input_width * per_parent >= output_width`. |
| Device and catalog | Ascend budgets Decode rows at the largest input width across Decode stages. Table-constrained requests must match the table depth and fit its candidate capacity. MLU Beam uses the Catalog for candidate selection and rejects active native structured-output constraints before scheduling. |
| Output options | Candidate width counts expansions per parent. Retained width counts survivors per prompt. The final retained width bounds `num_return_sequences`. |

Platforms can impose narrower limits than the shared bounds above. The
[MLU Beam profile](../module/platform_backend.md#mlu-beam-profile) accepts one
prompt, Trie 0 and three generated tokens. Beam width, candidate width and
`num_return_sequences` must all be four. MLU rejects `dynamic_beam_widths`
and `per_parent_beam_widths` in this profile.

Requests and results use wire protocol version 2. Multiprocess clients send
`SUBMIT_GR_SESSION`; in-process clients invoke the core handler directly. Both
ends must use the same positional schema. A batch uses the `default` constraint
resource. Platforms that support multiple Tries can select one per item. See
[catalog routing](../module/constraint_tables.md#request-routing).

### What the caller receives

EngineCore returns the terminal payload in
`EngineCoreOutput.kv_transfer_params["gr_batch_result"]`. The offline
`LLMEngine` and online `AsyncLLM` adapters share one result check: protocol
version, batch ID, exactly one of output or failure, failure code and message,
item-index range, item count, per-item `item_index` and `request_id`, sequence
count, token length, cumulative scores and parent indices. The check requires
finish reason `length` with no stop token; it does not validate
`include_stop_token`.

- **Success.** Each item has one to `num_return_sequences` ranked continuations
  of the requested length, with cumulative scores and parent indices when
  requested. Equal-length sequences can travel as
  [binary columns](../../serving/grpc.md#binary-beam-results).
- **Failure.** The caller receives one batch error with a code, a message and
  an optional item index. For example, `no_valid_beams` means final selection
  produced no valid candidates.
- **Cancellation.** Queued work can be cancelled immediately. Active work
  drains before release, and the engine suppresses any late success.

## Configuration

The [configuration reference](../../configuration/README.md#batch-sizes-and-token-budgets)
owns batch eligibility and capacity settings. Frontends and EngineCore check
each Beam batch against `gr.beam_batch_sizes` before dispatch. CUDA Prefill follows
the [FULL and PIECEWISE selection rules](cuda_prefill_graph.md#capture-shape-selection).

## Performance

The caller submits once for all generation steps. Decode work scales with the
number of live beams within each prompt. For example, two prompts at a fixed
width of four occupy two native request slots and eight Decode rows. Separate
HTTP calls keep their own batch membership.

## Validation

The [contract tests](../../../tests/contract/test_beam_batch_contracts.py)
cover request identity, widths, wire round trips and terminal results; the
[CPU reference](../../../tests/v1/beam/test_beam_cpu_reference.py) covers score
accumulation, tie-breaking and ordering. [Operator parity tests](../../../tests/v1/beam/test_beam_cpu_reference_parity.py)
compare the torch operators with the NumPy reference on CPU tensors, not device
selection.

## Source map

| File | Responsibility |
| --- | --- |
| [Batch schema](../../../vllm_gr/v1/beam/batch_contracts.py) | Request and result shapes, width rules and protocol version. |
| [Wire codec](../../../vllm_gr/v1/engine/protocol.py) | Decodes GR submissions and delegates native discriminators to vLLM. |
| [Dispatch validation](../../../vllm_gr/v1/beam/dispatch.py) | Rejects unsupported request forms and checks the fixed beam width. |
| [Request preparation](../../../vllm_gr/v1/beam/request_processor.py) | Validates the batch and preprocesses owned members before the first native ADD. |
| [Terminal results](../../../vllm_gr/v1/beam/result.py) | Attaches and validates the shared terminal payload for both transports. |
| [Runtime admission](../../../vllm_gr/v1/beam/admission.py) | Checks a prepared batch against engine capacity. |
| [Session client](../../../vllm_gr/entrypoints/beam_search/client.py) | Submits the request and validates its terminal result. |
