"""Recovery of exploration state after the workload that created it leaves."""
from copy import deepcopy
import json

import pytest

from localml_scheduler.scheduler.adaptive_fifo import AdaptiveFIFOController
from localml_scheduler.scheduler.adaptive_fifo_v511 import AdaptiveFIFO511Controller
from localml_scheduler.scheduler.fifo_experience import ExperienceStore
from localml_scheduler.tests.test_adaptive_fifo import SAMPLE, setup, launch, job, profile
from localml_scheduler.tests.test_v511_runtime import setup_controller, observe, add, context, fingerprint


@pytest.mark.parametrize('legacy_checkpoint', [False, True])
def test_lowered_alpha_can_retry_after_old_incumbent_completes_and_restart(monkeypatch, legacy_checkpoint):
    from localml_scheduler.scheduler import adaptive_fifo
    from types import SimpleNamespace
    import time
    monkeypatch.setattr(adaptive_fifo, 'time', SimpleNamespace(monotonic=lambda: 0., time=time.time, perf_counter=lambda: 0.))
    controller, jobs, profiles = setup(5)
    launch(controller, jobs)
    for now in (10., 11., 12.):
        for member in jobs[:3]:
            member.metadata['runtime_global_step'] += 10
        controller.observe(now=now, queued_jobs=jobs[3:], running_jobs=jobs[:3], profiles=profiles,
                           gpu_sample=SAMPLE, completed_job_ids={})
    assert controller.admission_limit == 4
    controller.on_launch('d', 12.1)
    # Reproduce a durable reduced-alpha state after a previously attempted 4.
    # Its old workload has since left; a count-only permanent veto is invalid.
    state = json.loads(json.dumps(controller.export_state()))
    state['admission_limit'] = 3
    if legacy_checkpoint:
        state.pop('exploration_members')
    controller = AdaptiveFIFOController.restore_state(state)
    for now in (100., 101., 102.):
        for member in jobs[1:4]:
            member.metadata['runtime_global_step'] += 10
        controller.observe(now=now, queued_jobs=jobs[4:], running_jobs=jobs[1:4], profiles=profiles,
                           gpu_sample=SAMPLE, completed_job_ids={'a': 99.})
    assert controller.admission_limit == 4
    assert controller.events[-1]['reason'] == 'productive_head_exploration_no_latency_guarantee'


def pending_trial(monkeypatch):
    controller, jobs, profiles = setup_controller(monkeypatch)
    add(controller.store, 'prior-four', peers=context([fingerprint()] * 3, resident_count=4), at=5., rate=100.)
    launch(controller, jobs)
    for now in (10., 11., 12.):
        for member in jobs[:3]:
            member.metadata['runtime_global_step'] += 20
        observe(controller, jobs, profiles, now)
    assert controller.admission_limit == 4 and controller._trace_pending
    return controller, jobs, profiles


def test_v511_confirmed_completion_retires_unobservable_pending_trial(monkeypatch, tmp_path):
    controller, jobs, profiles = pending_trial(monkeypatch)
    tried = set(controller._tried)
    controller.observe(now=14., queued_jobs=jobs[3:], running_jobs=jobs[1:3], profiles=profiles,
                       gpu_sample=SAMPLE, completed_job_ids={'a': 13.})
    assert controller._trace_pending is None
    assert controller._pending_exploration is None
    assert controller._tried == tried  # Preserve adverse history and trace exploration budget.
    assert controller.store.control['pending'] is None
    restored = AdaptiveFIFO511Controller.restore_state(controller.export_state(), store=controller.store)
    assert restored._trace_pending is None


def test_v511_absence_or_unrelated_completion_does_not_cancel_trial(monkeypatch):
    controller, jobs, profiles = pending_trial(monkeypatch)
    pending = deepcopy(controller._trace_pending)
    controller.observe(now=14., queued_jobs=jobs[3:], running_jobs=jobs[1:3], profiles=profiles,
                       gpu_sample=SAMPLE, completed_job_ids={'unrelated-cpu': 13.})
    assert controller._trace_pending == pending


def test_v511_old_checkpoint_uses_birth_and_completion_to_retire_trial(monkeypatch):
    controller, jobs, profiles = pending_trial(monkeypatch)
    controller._trace_pending.pop('member_job_ids')
    controller._save_control()
    restored = AdaptiveFIFO511Controller.restore_state(controller.export_state(), store=controller.store)
    restored.observe(now=14., queued_jobs=jobs[3:], running_jobs=jobs[1:3], profiles=profiles,
                     gpu_sample=SAMPLE, completed_job_ids={'a': 13.})
    assert restored._trace_pending is None
    assert restored._tried == controller._tried


def test_v511_reduced_target_can_grow_again_with_fresh_windows(monkeypatch):
    from localml_scheduler.scheduler import adaptive_fifo, adaptive_fifo_v511, contextual_rates, fifo_experience
    from types import SimpleNamespace
    import time
    clock = SimpleNamespace(monotonic=lambda: 0., time=time.time, perf_counter=lambda: 0.)
    for module in (adaptive_fifo, adaptive_fifo_v511, contextual_rates, fifo_experience):
        monkeypatch.setattr(module, 'time', clock)
    store = ExperienceStore('reduced-target')
    store.append({'kind': 'control', 'state': {'pending': {'target': 4, 'episode': 'previous'},
                                              'tried': ['old-four-member-context']}})
    controller = AdaptiveFIFO511Controller(hardware_prior=2, store=store, wall_offset=0.)
    jobs = [job(name, ordinal=i + 1, budget=10000) for i, name in enumerate('abc')]
    profiles = {j.job_id: {**profile(j), 'v511_fingerprint': fingerprint()} for j in jobs}
    controller.observe(now=0., queued_jobs=jobs, running_jobs=[], profiles=profiles,
                       gpu_sample=SAMPLE, completed_job_ids={})
    launch(controller, jobs, n=2)
    for now in (10., 11., 12.):
        for current in jobs[:2]: current.metadata['runtime_global_step'] += 20
        controller.observe(now=now, queued_jobs=jobs[2:], running_jobs=jobs[:2], profiles=profiles,
                           gpu_sample=SAMPLE, completed_job_ids={})
    assert controller.admission_limit == 3
    assert controller._trace_pending['target'] == 3
    assert 'old-four-member-context' in controller._tried
    assert any(e['kind'] == 'exploration_retired' and e['reason'] == 'target reduced' for e in controller.events)


def test_v511_still_reduces_alpha_when_heavier_contention_favors_two(monkeypatch):
    from localml_scheduler.scheduler import adaptive_fifo, adaptive_fifo_v511, contextual_rates, fifo_experience
    from types import SimpleNamespace
    import time
    controller, jobs, profiles = setup_controller(monkeypatch, n=6)
    clock = SimpleNamespace(monotonic=lambda: 0., time=time.time, perf_counter=lambda: 0.)
    for module in (adaptive_fifo, adaptive_fifo_v511, contextual_rates, fifo_experience):
        monkeypatch.setattr(module, 'time', clock)
    fp = fingerprint()
    for total in range(1, 5):
        for starting in range(total):
            for finishing in range(total - starting):
                training = total - starting - finishing
                peers = context([fp] * (training - 1), resident_count=total,
                    starting=starting, finishing=finishing,
                    phase_peers={'starting': [fp] * starting, 'finishing': [fp] * finishing}
                    if starting or finishing else None)
                add(controller.store, f'prior-{total}-{starting}-{finishing}', peers=peers, at=5.,
                    rate=100. if total <= 2 else 10., generation='student')
    launch(controller, jobs)
    for now in (10., 11., 12.):
        for current in jobs[:3]: current.metadata['runtime_global_step'] += 10
        observe(controller, jobs, profiles, now)
    assert controller.admission_limit == 2, controller.events[-1]['reason']
    assert len(controller._launched) == 3  # Decreasing alpha does not preempt residents.


@pytest.mark.parametrize('version', ['5.1', '5.1.1'])
def test_cpu_jobs_do_not_enter_gpu_alpha_fifo(version):
    controller = AdaptiveFIFOController() if version == '5.1' else AdaptiveFIFO511Controller(wall_offset=0.)
    cpu, gpu = job('cpu', ordinal=1), job('gpu', ordinal=2)
    cpu.resource_requirements.requires_gpu = False
    profiles = {'cpu': {}, 'gpu': {**profile(gpu), 'v511_fingerprint': fingerprint()}}
    controller.observe(now=0., queued_jobs=[cpu, gpu], running_jobs=[], profiles=profiles,
                       gpu_sample=SAMPLE, completed_job_ids={})
    assert controller._queue_order == ['gpu']
    controller.on_launch('gpu', 0.)
    assert controller.admission_limit == 3
    for now in (10., 11., 12.):
        gpu.metadata['runtime_global_step'] += 10
        controller.observe(now=now, queued_jobs=[cpu], running_jobs=[gpu], profiles=profiles,
                           gpu_sample=SAMPLE, completed_job_ids={})
    assert any(e['kind'] == 'valid_windows' for e in controller.events)
