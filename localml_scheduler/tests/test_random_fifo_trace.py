"""Independent per-job draws: no quotas, workload phases, sorting or seed search."""
from datetime import datetime, timezone
import math
import random
import sys
import time
from types import SimpleNamespace
import pytest

from localml_scheduler.domain import JobStatus
from localml_scheduler.scheduler.adaptive_fifo import AdaptiveFIFOController
from localml_scheduler.scheduler.adaptive_fifo_v511 import AdaptiveFIFO511Controller
from localml_scheduler.tests.test_adaptive_fifo import job, profile
from localml_scheduler.tests.test_v511_runtime import fingerprint


def random_workload(seed, count=20):
    rng = random.Random(seed)
    arrival = 0.
    specs = []
    for index in range(count):
        arrival += rng.expovariate(1 / 8.)
        specs.append(dict(id=f'job-{index:03d}', arrival=arrival,
            requires_gpu=rng.random() < .75, updates=rng.randint(150, 900),
            solo_rate=math.exp(rng.uniform(math.log(8), math.log(80))),
            memory_mb=rng.uniform(400, 6500), pressure=rng.uniform(.05, 1.),
            startup=rng.uniform(.1, 2), finish=rng.uniform(.1, 2), delivery=rng.uniform(.05, 1),
            operation=rng.choice(['mm', 'convolution', 'attention']), graph_size=rng.randint(60, 250)))
    return specs


def simulate(seed, monkeypatch, *, version='5.1.1', workload=None, controller_factory=None):
    from localml_scheduler.scheduler import adaptive_fifo, adaptive_fifo_v511
    specs = random_workload(seed) if workload is None else workload
    rng = random.Random(seed + 1000)
    clock = {'now': 0.}
    wall_origin = 1795564800.
    timing = SimpleNamespace(time=lambda: wall_origin + clock['now'], monotonic=lambda: clock['now'],
                             perf_counter=time.perf_counter)
    monkeypatch.setattr(adaptive_fifo, 'time', timing)
    monkeypatch.setattr(adaptive_fifo_v511, 'time', timing)
    controller = (controller_factory(wall_origin) if controller_factory is not None else
                  AdaptiveFIFO511Controller(wall_offset=wall_origin) if version == '5.1.1' else AdaptiveFIFOController())
    # Also support a separately loaded, pre-fix controller with the same clocks.
    for cls in type(controller).__mro__:
        module = sys.modules.get(cls.__module__)
        if module is not None and hasattr(module, 'time'):
            monkeypatch.setattr(module, 'time', timing)
    jobs, profiles, starts, releases, completed, progress, phase_end = {}, {}, {}, {}, {}, {}, {}
    spec_by_id = {spec['id']: spec for spec in specs}
    rows, launches, previous = [], [], 0.
    for _ in range(16000):
        now = clock['now']
        for ordinal, spec in enumerate(specs, 1):
            name = spec['id']
            if spec['arrival'] > now or name in jobs:
                continue
            current = job(name, ordinal=ordinal, accepted=spec['arrival'], budget=spec['updates'])
            current.status = JobStatus.READY
            current.resource_requirements.requires_gpu = spec['requires_gpu']
            current.metadata.update(runtime_global_step=0, trial_runner_ready=False, v51_phase='starting')
            current.metadata['feedback_phase_model'].update(
                observed_at=datetime.fromtimestamp(wall_origin + spec['arrival'], timezone.utc).isoformat(),
                startup_seconds=spec['startup'], finish_seconds=spec['finish'], delivery_seconds=spec['delivery'])
            jobs[name] = current
            profiles[name] = {**profile(current), 'step_cost': 1000 / spec['solo_rate'],
                'peak_vram_mib': spec['memory_mb'],
                'v511_fingerprint': fingerprint(size=spec['graph_size'], op=spec['operation'])}
        residents = [name for name in starts if name not in releases]
        training_gpu = [name for name in residents if spec_by_id[name]['requires_gpu']
                        and jobs[name].metadata['v51_phase'] == 'training']
        for name in residents:
            current, spec = jobs[name], spec_by_id[name]
            phase = current.metadata['v51_phase']
            if phase == 'starting' and now >= phase_end[name]:
                current.metadata.update(v51_phase='training', trial_runner_ready=True, v51_phase_started_at=now)
                phase = 'training'
            if phase == 'training':
                peers = sum(spec_by_id[other]['pressure'] for other in training_gpu if other != name)
                slowdown = 1 + 3 * peers * spec['pressure'] if spec['requires_gpu'] else 1
                progress[name] += (now - previous) * spec['solo_rate'] / slowdown
                current.metadata['runtime_global_step'] = min(spec['updates'], int(progress[name]))
                if progress[name] >= spec['updates']:
                    current.metadata.update(v51_phase='finishing', v51_phase_started_at=now)
                    phase_end[name] = now + spec['finish']
            if current.metadata['v51_phase'] == 'finishing' and now >= phase_end[name]:
                releases[name] = now
                current.metadata.update(v51_phase='delivering', v51_resource_released_at=now)
        for name, release in releases.items():
            if name not in completed and now >= release + spec_by_id[name]['delivery']:
                completed[name] = now
                jobs[name].status = JobStatus.COMPLETED
        queued = [current for name, current in jobs.items() if name not in starts]
        running = [jobs[name] for name in starts if name not in releases]
        gpu_queued = [j for j in queued if j.resource_requirements.requires_gpu]
        gpu_running = [j for j in running if j.resource_requirements.requires_gpu]
        gpu_profiles = {name: p for name, p in profiles.items() if spec_by_id[name]['requires_gpu']}
        gpu_completed = {name: at for name, at in completed.items() if spec_by_id[name]['requires_gpu']}
        sample = {'used_mib': sum(spec_by_id[j.job_id]['memory_mb'] for j in gpu_running),
                  'total_mib': 31 * 1024, 'memory_budget_mib': 31 * 1024 * .9}
        observe_started = time.perf_counter()
        controller.observe(now=now, queued_jobs=gpu_queued, running_jobs=gpu_running,
            profiles=gpu_profiles, gpu_sample=sample, completed_job_ids=gpu_completed)
        observe_seconds = time.perf_counter() - observe_started
        cpu_queued = [j for j in queued if not j.resource_requirements.requires_gpu]
        admitted = cpu_queued[:1] if not any(not j.resource_requirements.requires_gpu for j in running) else []
        for current in gpu_queued:
            if controller.admission_limit is not None and len(gpu_running) >= controller.admission_limit:
                break
            reservation = profiles[current.job_id]['peak_vram_mib']
            if sample['used_mib'] + reservation > sample['memory_budget_mib']:
                break
            controller.on_launch(current.job_id, now)
            gpu_running.append(current)
            sample['used_mib'] += reservation
            admitted.append(current)
        for current in admitted:
            name = current.job_id
            starts[name] = now
            progress[name] = 0.
            phase_end[name] = now + spec_by_id[name]['startup']
            current.metadata['v51_phase_started_at'] = now
            current.status = JobStatus.RUNNING
            launches.append(name)
        rows.append({'time': now, 'alpha': controller.admission_limit,
            'gpu_running': [j.job_id for j in gpu_running],
            'cpu_running': [name for name in starts if name not in releases and not spec_by_id[name]['requires_gpu']],
            'gpu_memory_mb': sample['used_mib'], 'completed': len(completed),
            'observer_wall_seconds': observe_seconds})
        if len(completed) == len(specs):
            break
        previous = now
        clock['now'] += rng.uniform(.45, 1.15)
    return {'seed': seed, 'version': version, 'workload': specs, 'rows': rows,
            'launches': launches, 'starts': starts, 'releases': releases, 'completed': completed,
            'events': controller.events, 'final_state': controller.export_state()}


def assert_trace(result):
    specs = result['workload']
    by_id = {s['id']: s for s in specs}
    assert set(result['completed']) == set(by_id)
    assert len(result['launches']) == len(set(result['launches'])) == len(specs)
    for gpu in (False, True):
        expected = [s['id'] for s in specs if s['requires_gpu'] == gpu]
        actual = [j for j in result['launches'] if by_id[j]['requires_gpu'] == gpu]
        assert actual == expected
    for name, start in result['starts'].items():
        assert by_id[name]['arrival'] <= start <= result['releases'][name] <= result['completed'][name]
    for row in result['rows']:
        assert len(row['cpu_running']) <= 1
        assert row['gpu_memory_mb'] <= 31 * 1024 * .9
        assert all(by_id[j]['requires_gpu'] for j in row['gpu_running'])
        assert all(not by_id[j]['requires_gpu'] for j in row['cpu_running'])
    assert set(result['final_state']['accepted']) == {s['id'] for s in specs if s['requires_gpu']}


@pytest.mark.parametrize('seed', [17, 43, 89])
@pytest.mark.parametrize('version', ['5.1', '5.1.1'])
def test_independent_random_jobs_drain_in_each_fifo(monkeypatch, seed, version):
    assert_trace(simulate(seed, monkeypatch, version=version))
