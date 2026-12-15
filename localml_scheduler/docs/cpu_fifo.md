# CPU-only submissions

Jobs with `ResourceRequirements(requires_gpu=False)` enter a separate, single-worker
CPU FIFO in `SchedulerService`. The MLE adapter also honors an explicit boolean
`metadata={"requires_gpu": False}`, overriding a shared GPU submission default
without mutating that default. An unknown declaration keeps the resource setting.

```python
job = build_mlevolve_job(
    workflow_id="traditional-method",
    baseline_model_id="",
    baseline_model_path="",
    runner_target="localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job",
    runner_kwargs={
        "script_path": "/workspace/candidate.py",
        "working_dir": "/workspace",
        "result_path": "/workspace/execution-result.json",
    },
    metadata={"requires_gpu": False},
)
client.submit(job)
```

The CPU lane orders runnable jobs by their durable acceptance sequence, ignoring
priority. It keeps its slot until the previous worker physically exits, including
the interval between a terminal status update and exit. Pause, deferred resume,
cancel, and shutdown use the CPU supervisor. A failed launch leaves the same FIFO
head eligible for retry and does not create a false start timestamp.

CPU workers have `CUDA_VISIBLE_DEVICES=""`, skip GPU memory/probe preflight, and
are excluded from GPU placement groups, telemetry evidence, and alpha occupancy.
GPU dispatch backoff does not prevent CPU dispatch. This limits concurrent CPU
jobs to one; it does not limit a program's internal CPU thread count.

The experimental 5.1 and 5.1.1 alpha controllers also ignore CPU jobs and their
profiles when called with a mixed list. The GPU-only benchmark episode harnesses
remain GPU experiments; the service owns the new CPU execution lane.

See `tests/test_alpha_recovery.py` and `tests/test_cpu_fifo.py` for regression coverage.
