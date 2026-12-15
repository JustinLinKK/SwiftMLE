from pathlib import Path
import json
from types import SimpleNamespace
import time
from unittest.mock import Mock

import pytest

from localml_scheduler.adapters.mlevolve import build_mlevolve_job
from localml_scheduler.client import SchedulerClient
from localml_scheduler.config import SchedulerSettings
from localml_scheduler.domain import JobStatus, ResourceRequirements, TrainingJob
from localml_scheduler.execution.backends import CpuBackend
from localml_scheduler.execution.executor import WorkerProcessHandle
from localml_scheduler.scheduler.service import SchedulerService
from localml_scheduler.scheduler.supervisor import WorkerSupervisor
from localml_scheduler.storage.sqlite_store import SQLiteStateStore


def cpu_job(name, priority=0):
    return TrainingJob.create('localml_scheduler.tests.fixtures.cpu_fifo_runner:run', '', '',
        job_id=name, priority=priority, resource_requirements=ResourceRequirements(requires_gpu=False))


class Backend:
    def __init__(self, root):
        self.root, self.jobs, self.processes = root, [], {}

    def available(self):
        return True

    def launch(self, jobs):
        result = []
        for job in jobs:
            self.jobs.append(job.job_id)
            state = SimpleNamespace(code=None)
            process = SimpleNamespace(poll=lambda state=state: state.code, pid=999999)
            self.processes[job.job_id] = state
            result.append(WorkerProcessHandle(job.job_id, process, self.root/'out', self.root/'err'))
        return result


def service_fixture(tmp_path, *, real_cpu=False):
    settings = SchedulerSettings(runtime_root=tmp_path, graph_db={'enabled': False},
        hardware_feature_db={'enabled': False}, baseline_cache={'warm_queue_top_k': 0})
    store = SQLiteStateStore(settings)
    gpu, cpu = Backend(tmp_path), Backend(tmp_path)
    gpu_supervisor = WorkerSupervisor(settings, store=store, backends={'exclusive': gpu})
    cpu_supervisor = None if real_cpu else WorkerSupervisor(settings, store=store, backends={'cpu': cpu})
    service = SchedulerService(settings, store=store, supervisor=gpu_supervisor,
        cpu_supervisor=cpu_supervisor, telemetry_sampler=Mock())
    service._preload_job_baseline = Mock()
    return service, gpu, cpu


def test_cpu_fifo_is_independent_of_gpu_backoff_priority_and_completion(tmp_path):
    service, gpu, cpu = service_fixture(tmp_path)
    for job in (TrainingJob.create('unused', '', '', job_id='gpu'), cpu_job('cpu-first'), cpu_job('cpu-second', 100)):
        service.store.submit_job(job)
    service._admission_gate.is_open = False
    service._next_gpu_dispatch_attempt_at = float('inf')
    service._dispatch_pending_work()
    assert cpu.jobs == ['cpu-first'] and gpu.jobs == []
    service._next_gpu_dispatch_attempt_at = 0
    service._dispatch_pending_work()
    assert gpu.jobs == ['gpu'] and cpu.jobs == ['cpu-first']
    assert service._supervisor_active_job_ids() == ['gpu']
    assert all(run.backend_name != 'cpu' for run in service._active_runs.values())
    service.store.set_job_status('cpu-first', JobStatus.COMPLETED, reason='done', hold=False)
    service._dispatch_pending_work()
    assert cpu.jobs == ['cpu-first']  # Terminal status alone does not release the slot.
    cpu.processes['cpu-first'].code = 0
    service._poll_active_workers()
    service._dispatch_pending_work()
    assert cpu.jobs == ['cpu-first', 'cpu-second']
    assert service.store.get_job('gpu').status == JobStatus.RUNNING


def test_cpu_pause_resume_cancel_use_cpu_supervisor(tmp_path):
    service, _, cpu = service_fixture(tmp_path)
    service.store.submit_job(cpu_job('first'))
    service.store.submit_job(cpu_job('second'))
    service._dispatch_pending_work()
    service._handle_pause('first')
    assert service.store.get_job('first').status == JobStatus.PAUSING
    service._handle_resume('first')
    assert service.store.get_job('first').metadata['resume_after_worker_exit']
    service.store.set_job_status('first', JobStatus.PAUSED, reason='safe point', hold=True)
    cpu.processes['first'].code = 0
    service._poll_active_workers()
    service._release_deferred_resumes()
    service._dispatch_pending_work()
    assert cpu.jobs == ['first', 'first']  # Original CPU FIFO position survives resume.
    service._handle_cancel('first')
    assert service.store.get_job('first').status == JobStatus.RUNNING
    assert service.store.get_job('first').hold
    service.store.set_job_status('first', JobStatus.CANCELLED, reason='cancelled', hold=True)
    cpu.processes['first'].code = 0
    service._poll_active_workers()
    service._dispatch_pending_work()
    assert cpu.jobs[-1] == 'second'


def test_cpu_backend_masks_cuda_and_rejects_gpu_jobs(tmp_path):
    executor = Mock()
    backend = CpuBackend(SchedulerSettings(runtime_root=tmp_path), executor)
    backend.launch([cpu_job('cpu')])
    assert executor.start.call_args.kwargs['extra_env']['CUDA_VISIBLE_DEVICES'] == ''
    with pytest.raises(ValueError, match='CPU-only'):
        backend.launch([TrainingJob.create('unused', '', '')])


@pytest.mark.parametrize('raises', [False, True])
def test_deferred_cpu_head_retains_fifo_position_and_has_no_start_time(tmp_path, raises):
    service, _, cpu = service_fixture(tmp_path)
    service.store.submit_job(cpu_job('first'))
    service.store.submit_job(cpu_job('second'))
    dispatch = service._cpu_supervisor.dispatch
    service._cpu_supervisor.dispatch = Mock(side_effect=RuntimeError('temporarily unavailable')) if raises else Mock(
        return_value=SimpleNamespace(can_run=False, reason='temporarily unavailable'))
    service._dispatch_cpu_pending_work()
    assert service.store.get_job('first').status == JobStatus.PENDING
    assert service.store.get_job('first').started_at is None
    assert not service._cpu_active_runs
    service._cpu_supervisor.dispatch = dispatch
    service._dispatch_cpu_pending_work()
    assert cpu.jobs == ['first']


@pytest.mark.parametrize('declaration,expected', [(False, False), (True, True), (None, True)])
def test_mle_cpu_declaration_overrides_global_gpu_default(tmp_path, declaration, expected):
    resources = ResourceRequirements(requires_gpu=True)
    job = build_mlevolve_job(workflow_id='w', baseline_model_id='', baseline_model_path='',
        runner_target='unused', metadata={'requires_gpu': declaration}, resource_requirements=resources)
    assert job.resource_requirements.requires_gpu is expected
    assert resources.requires_gpu  # Do not mutate shared submission defaults.
    client = SchedulerClient(SchedulerSettings(runtime_root=tmp_path, graph_db={'enabled': False},
                                               hardware_feature_db={'enabled': False}))
    submitted = client.submit(job)
    assert submitted.metadata['effective_backend'] == (client.settings.gpu_scheduler.packing_backend if expected else 'cpu')


def test_real_non_ml_workers_drain_cpu_fifo_while_gpu_dispatch_is_blocked(tmp_path):
    service, gpu, _ = service_fixture(tmp_path, real_cpu=True)
    service._persist_runtime_settings()
    service._next_gpu_dispatch_attempt_at = float('inf')
    service.store.submit_job(TrainingJob.create('unused', '', '', job_id='waiting-gpu'))
    for index in range(3):
        service.store.submit_job(cpu_job(f'cpu-{index}', priority=index * 100))
    deadline = time.monotonic() + 30
    try:
        while time.monotonic() < deadline:
            service._poll_active_workers()
            service._dispatch_pending_work()
            if all(service.store.get_job(f'cpu-{i}').status == JobStatus.COMPLETED for i in range(3)):
                break
            time.sleep(.02)
        assert all(service.store.get_job(f'cpu-{i}').status == JobStatus.COMPLETED for i in range(3))
        events = service.store.list_events(event_type='job_dispatched')
        assert [event['job_id'] for event in events] == ['cpu-0', 'cpu-1', 'cpu-2']
        assert gpu.jobs == []
        for event in service.store.list_events(event_type='job_completed'):
            assert event['payload']['device'] == 'cpu'
            assert event['payload']['cuda_visible_devices'] == ''
        assert service.store.get_job('waiting-gpu').status == JobStatus.PENDING
    finally:
        if service._cpu_supervisor is not None:
            service._cpu_supervisor.shutdown()


def test_real_mle_traditional_script_uses_cpu_lane(tmp_path):
    service, gpu, _ = service_fixture(tmp_path / 'runtime', real_cpu=True)
    service._persist_runtime_settings()
    service._next_gpu_dispatch_attempt_at = float('inf')
    script = tmp_path / 'traditional.py'
    script.write_text("import json, os\nfrom pathlib import Path\n"
                      "Path('cpu-result.json').write_text(json.dumps({'values': sorted([4, 1, 3]), "
                      "'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n")
    job = build_mlevolve_job(workflow_id='traditional', baseline_model_id='', baseline_model_path='',
        runner_target='localml_scheduler.adapters.mlevolve_runner:run_mlevolve_script_job',
        runner_kwargs={'script_path': str(script), 'working_dir': str(tmp_path),
                       'result_path': str(tmp_path / 'execution-result.json'), 'timeout': 20},
        resource_requirements=ResourceRequirements(requires_gpu=True), metadata={'requires_gpu': False})
    service.store.submit_job(job)
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            service._poll_active_workers()
            service._dispatch_pending_work()
            if service.store.get_job(job.job_id).status.is_terminal:
                break
            time.sleep(.02)
        completed = service.store.get_job(job.job_id)
        assert completed.status == JobStatus.COMPLETED, completed.status_reason
        assert completed.metadata['placement_backend'] == 'cpu'
        assert json.loads((tmp_path / 'cpu-result.json').read_text()) == {'values': [1, 3, 4], 'cuda': ''}
        assert not gpu.jobs
    finally:
        service._get_cpu_supervisor().shutdown()
