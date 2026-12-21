# MLEAgent integration with Staged Training Validation

This guide integrates the current contract-based checker with an MLE agent's generation,
review, queue and execution lifecycle. The checker repository is
[Staged-Training-Validation](https://github.com/JustinLinKK/Staged-Training-Validation), installed
as the `model_preflight` Python package. The shared checkout is `nn-model-preflight-checker/`.

The GitHub `hardware-awared` branch contains agents under `Agent/`; the development checkout
may still have `agents/`, `engine/` and `config/` at its root. Installing the checker or updating
a submodule pointer does not automatically add generation and lifecycle hooks to another agent.
The portable API below works for MLEvolve, ML-Master and other MLEAgent implementations.

## Default policy

Enable reduced CPU workload, speculative static admission and **four concurrent preflight
checks**. Keep one **300-second total deadline per candidate revision**, including resource/slot
waiting. Queue GPU work after validated launch prerequisites while the same CPU check continues.
Do not rerun static analysis as a second independent check merely to obtain the active result.

| Final checker state | Host action | Count as validated? |
| --- | --- | --- |
| `PASS` | Admit | Yes, within bounded CPU scope |
| `PASS_WITH_RISK` | Admit; retain explicit GPU risks | Yes, within bounded CPU scope |
| `PASS_INCONCLUSIVE` | Admit provisionally | No |
| `BLOCK_INCONCLUSIVE` | Hold; repair missing prerequisites or checker evidence | No |
| `FAIL` | Reject and route established candidate diagnostics | No; successful detection only if candidate blame is justified |

Stage `INCONCLUSIVE` and source `UNKNOWN` remain evidence states. An inconclusive admission is
never a startup certificate. Preserve `checker_status`, `admission_allowed` and `execution_status`
as separate fields. Do not use `fail_open_on_internal_error` to bypass missing contracts or hashes.

A malformed contract, unavailable required helper, missing execution asset or unverified target
prerequisite blocks. An established syntax/shape/software bug or target incompatibility fails.
An unsupported CPU operation or timeout after valid prerequisites may pass provisionally.
Reconstruction errors belong to the integration, not to the dataset or original candidate.

## Pin and install the checker

From the framework repository root:

```bash
git submodule update --init nn-model-preflight-checker localml_scheduler
python -m pip install -e './nn-model-preflight-checker[triton]'
python -c 'import model_preflight; print(model_preflight.__version__)'
```

The gitlink pins an exact commit; `branch = main` alone does not update it. The canonical URL is
`https://github.com/JustinLinKK/Staged-Training-Validation.git`. Keep an existing legacy
`Preflight_checker` checkout on the same commit while migrating consumers to the canonical path.

The MLEvolve coordinator loads the pinned 0.4.x checkout. Omit the `[triton]` extra on workers
that only check ordinary PyTorch or CPU jobs. On Linux or WSL2 the checker defaults to a
separate CPU worker using `process_sandbox`. Set `MODEL_PREFLIGHT_ISOLATION=bubblewrap` to
require namespace isolation on workers with `bwrap` and working user namespaces. Stage assets
locally and keep candidate imports inside the worker.

## Prepare explicit Triton operators

Use `kind: pytorch` for mixed training and `kind: triton` for standalone kernels.
The [operator contract](https://github.com/JustinLinKK/Staged-Training-Validation/blob/main/docs/triton.md)
describes the input hook, reference, gradients and supported operations. Declare the intended GPU
and toolchain independently of the CPU checking environment.

| Before submission | Who supplies the evidence |
| --- | --- |
| Required Torch, Triton and NumPy versions | MLEvolve fills missing entries from installed package metadata. Explicit mismatches and unavailable packages remain visible. |
| One real configuration per autotuned kernel | The agent selects the intended launch parameters in `triton.configurations`. The CPU worker never benchmarks alternatives. |
| Kernel and helper coverage | The agent lists the functions required by the operator and provides inputs that reach them. Review unused declarations against the source. A required path without execution evidence stays inconclusive. |

The coordinator resolves references to the staged source before hashing. A direct checker
call still requires a complete manifest. Keep the original result when retrying a corrected
contract and record its new hash. Use the same 300-second request budget.

## Generate a shared contract

Add the contract requirement to draft, debug, evolution and repair prompts. Every candidate
revision supplies a literal top-level `PREFLIGHT_SUBMISSION`; parse it with AST/literal handling,
without importing candidate code. Require:

- Actual training entrypoint and shared pipeline callables.
- Every source/helper file, dependency/version and required dataset/metadata/cache/checkpoint path.
- Feature shapes/dtypes, target conventions, seed, batch sizes, precision and intended device.
- Explicit CPU-reference contracts for custom CUDA operators.
- Intended GPU/software identity and selected backend/precision requirements for CUDA execution.

The framework stages declared relative helpers, computes code hashes, fills trusted worker identity
and creates private working/output/scratch directories. Do not infer required assets from old
archive paths or substitute synthetic data. Resolve and validate the contract on the worker that
will execute the hooks. See the checker's [submission reference](https://github.com/JustinLinKK/Staged-Training-Validation/blob/main/docs/manifest.md)
and [complete integration guide](https://github.com/JustinLinKK/Staged-Training-Validation/blob/main/docs/agent-integration.md).

Neural hooks are `dataset`, `transform`, `collate`, `model`, `optimizer`, `forward` and `loss`.
The real entrypoint `train(state, context)` consumes the same prepared objects. Batches have
`features` and `target`. CPU algorithms declare `kind: cpu` and use `fit`/`predict` instead of
optimizer/forward/loss. A non-ML algorithm must not manufacture a dummy neural adapter.

Held-out validation declares dataset/predict/metric hooks together. Otherwise tiny validation
uses the startup batch and reports that limitation. Keep imports free of training, downloads
and GPU initialization. CUDA availability checks resolve to false during CPU simulation.

## Connect the lifecycle

Use one shared service per framework process, not a service for each node:

```python
from model_preflight import PreflightService

preflight = PreflightService(max_workers=4)
handles = {}  # key by immutable (node_id, revision), not just a reusable node ID

# After materializing and resolving this revision's contract:
handle = preflight.submit(manifest_path)
handles[(node_id, revision)] = handle
initial = handle.initial
journal(initial.to_dict())
if initial.admission_allowed:
    queue_candidate(node_id, revision, initial.request_id)
else:
    route_check_result(node_id, revision, initial)

# In the existing completion/scheduler event loop:
current = handle.poll()
if current.terminal:
    journal(current.to_dict())
    if not current.admission_allowed:
        revoke_pending_admission(node_id, revision)

# Every execution terminal path, including success, error and discarded work:
handle.cancel("execution_finished")
# Framework shutdown:
preflight.close()
```

The functions `journal`, `queue_candidate`, `route_check_result` and `revoke_pending_admission`
are framework callbacks to implement. Keep `request_id`, revision/source hash, resolved contract
hash and scheduler job ID correlated. `poll()` is nonblocking. Calling `completion.result()`
on the critical path would hide the benefit of speculative admission.

An initial event can already be terminal if checking finishes quickly or prerequisites block.
Both pending and terminal unresolved results may say `PASS_INCONCLUSIVE`; inspect `terminal`.
Event schema 2 replaces the old `STATIC_PASS`/`FULL_PASS` convention.

The equivalent container/CLI interface is:

```bash
model-preflight check preflight.yaml --format events
```

Persist both JSON events and the final report. Exit 0 includes provisional admission and is not
a validation certificate. Requested report/JUnit output without an available final report is
reported as CLI error 40, rather than silently succeeding. Exit 10 denotes `FAIL`; 20 blocked/legacy inconclusive; 30 invalid outer
manifest; 40 an unreported CLI/controller error. `--only` remains diagnostic and cannot authorize
whole-job admission.

## Dispatch, late failure and cancellation

Before review/queue admission, record the checker decision. Before actual dispatch, revalidate
the executable contract, code/helper/resource identities and intended versus actual target
hardware/software. A code edit invalidates the old admission and cancels its active check.

If active checking later returns `FAIL` or `BLOCK_INCONCLUSIVE`, block an undispatched node or
request cancellation of its queued job. Record the scheduler's response: asynchronous cancellation
can race with dispatch. If the GPU job has started, preserve its actual outcome rather than
claiming execution was prevented. A confirmed defect should not be hidden by an earlier static pass.

When GPU execution terminates, cancel any unfinished CPU check immediately, including on success,
software failure, exception, discarded node or host shutdown. The public handle cancels only its
owned checker process group. Never kill unrelated checks or training jobs. Source changes require
a new request and identity; stale completion callbacks must not update a new revision.

## Reduction, concurrency and deadlines

Reduction is enabled by default through the checker's `execution.reduced_workload`. Optional
reductions can be disabled, but bounded startup still does not execute full training. Keep one
forward/loss/backward/update or small fit/predict plus tiny validation. Preserve original/tested
settings and the real sampled inputs in the report.

Sample requirements must match the original algorithm: class coverage, fractional holdouts,
vectorizer vocabulary, quantile bins and nested subsampling can require different minimum sizes.
Do not waive these constraints to turn an inconclusive result into a pass. Preserve the training
scheduler's logical horizon separately from the small number of executed startup steps.

Four slots apply to concurrent checks, including static setup and active startup. Each check has
an API supervisor and isolated worker; per-worker child-process limits are separate. The service
reserves the manifest CPU-memory limit plus 1 GiB supervisor overhead per check under a 60 GiB
aggregate ceiling, subject to available host memory. The flat MLEvolve coordinator retains its
own 60 GiB guard. Fewer than four may fit.
Worker-slot limits belong to each service; memory reservations are shared within one Python
process. Use one shared service, or an external queue across processes, for deployment-wide limits. This does not configure GPU scheduler job limits.

The deadline includes queue wait and never resets at a stage transition. On expiry, preserve
completed evidence and the corresponding provisional/blocked inconclusive decision. Do not
retry automatically just because a timeout was inconclusive.

In the flat MLEvolve reference integration, the host configuration is:

```yaml
preflight:
  enabled: true
  reduced_workload: true
  speculative_admission: true
  maximum_concurrent_workers: 4
  cpu_timeout_seconds: 300
  cache: false
```

These are host options, not outer checker-manifest keys. `maximum_processes` is the per-worker
child/DataLoader budget, not concurrent checks. Synchronous audit mode remains available through
`check()` or the host's disabled speculative option. Hardware knowledge, preflight and GPU
scheduling remain independent component switches.

## Framework files and migration

In the flat reference checkout, generation instructions live in `agents/draft_agent.py` and
`agents/prompts/impl_guideline.py`; staging/admission in `engine/preflight.py`; background ownership
in `engine/preflight_background.py`; dispatch/cancellation in `engine/executor.py`; and state in
`engine/search_node.py`. In the published multi-agent layout, implement equivalent hooks under
`Agent/MLEvolve/` or `Agent/ML-Master/` without replacing the agent's unrelated workflow.

The old ML-Master static-only plugin is not a substitute for a shared execution contract. It can
retain component diagnostics during migration, but cannot issue a CPU startup certificate. Prefer
the portable service interface above for new full integrations. Updating the checker gitlink and
this guide does not claim that another agent's full integration has already been deployed.

For a safe migration:

1. Pin/install the checker and update all status consumers before enabling provisional admission.
2. Generate and resolve shared contracts; exercise the real preparation and training hooks.
3. Wire early admission, completion, revision invalidation and every terminal cancellation path.
4. Share the four-worker coordinator and keep memory admission and the single deadline.
5. Retain raw stage findings, certified versus provisional outcomes, and actual execution outcomes.
6. Test known-valid/buggy controls, missing assets, source changes, late rejection, timeout and
   cancellation. Confirm slot release after success, failure and exceptions.

Do not use legacy `fail_open` as an unconditional pass. Keep certificate verification for PASS and
PASS_WITH_RISK; verify prerequisite evidence for PASS_INCONCLUSIVE. Unknown or malformed states
must block. Never classify all exceptions as candidate failures or all UNKNOWN results as checker bugs.

## Evaluation and reports

The checker's [consolidated recorded evaluation](https://github.com/JustinLinKK/Staged-Training-Validation/blob/main/docs/recorded-node-results.md)
provides one table and a per-node CSV for 750 unique nodes. Each node appears once with its
latest recorded result; the report identifies the measured versions and is not a current-release rerun.

Record checker commit/version, selected and attempted node counts, exclusions with evidence,
per-node diagnostic categories, static/active duration, peak resource reservation and unresolved
coverage. Count PASS_INCONCLUSIVE and BLOCK_INCONCLUSIVE as unresolved validation, even though
they have different scheduling decisions.

Separate demonstrated checker defects, candidate bugs, dataset defects and reconstruction/test
harness failures. Missing reconstruction paths are not dataset defects. For an existing corpus,
freeze one baseline, save all problematic node IDs, group root causes, repair generally, then rerun
the entire eligible problematic subset once with focused regression controls. Preserve old reports
and label their checker version; a new status taxonomy is not a newly executed corpus evaluation.
