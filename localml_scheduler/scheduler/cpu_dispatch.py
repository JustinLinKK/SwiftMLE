"""Independent, single-worker FIFO for jobs explicitly requiring no GPU."""

from ..domain import JobStatus, parse_timestamp, utc_now
from ..execution.backends import CpuBackend
from ..execution.executor import SubprocessExecutor
from .service_state import ActiveRun
from .supervisor import WorkerSupervisor


class CpuDispatchMixin:
    def _get_cpu_supervisor(self):
        supervisor = getattr(self, '_cpu_supervisor', None)
        if supervisor is None:
            executor = SubprocessExecutor(self.settings)
            supervisor = WorkerSupervisor(self.settings, store=self.store,
                backends={'cpu': CpuBackend(self.settings, executor)})
            self._cpu_supervisor = supervisor
        return supervisor

    def _supervisor_for_job(self, job):
        return self.supervisor if job.resource_requirements.requires_gpu else self._get_cpu_supervisor()

    def _dispatch_cpu_pending_work(self):
        jobs = [job for job in self._runnable_jobs() if not job.resource_requirements.requires_gpu]
        if not jobs:
            return
        supervisor = self._get_cpu_supervisor()
        # Keep the slot until actual process exit, even after a terminal store update.
        if supervisor.active_groups():
            return
        job = min(jobs, key=lambda j: (
            j.queue_sequence if j.queue_sequence > 0 else float('inf'),
            parse_timestamp(j.submitted_at), j.job_id))
        metadata = {'placement_mode': 'cpu_fifo', 'placement_backend': 'cpu',
                    'effective_backend': 'cpu', 'skip_active_scheduler_probes': True}
        self.store.update_job(job.job_id, status=JobStatus.RUNNING, hold=False,
                              reason='dispatching CPU FIFO head', metadata_updates=metadata)
        try:
            decision = supervisor.dispatch([self.store.get_job(job.job_id)], mode='cpu_fifo', backend_name='cpu')
            if not decision.can_run:
                self.store.save_job(job)
                self.event_logger.emit('cpu_dispatch_deferred', job_id=job.job_id,
                                       payload={'reason': decision.reason})
                return
        except Exception as exc:
            self.store.save_job(job)
            self.event_logger.emit('cpu_dispatch_deferred', job_id=job.job_id, payload={'reason': str(exc)})
            return
        group_id = decision.group_id
        self.store.update_job(job.job_id, metadata_updates={'placement_group_id': group_id})
        run = ActiveRun(group_id, 'cpu_fifo', 'cpu', (job.job_id,))
        self._cpu_active_runs[group_id] = run
        self._log_run_group_open(run, [job], reason='CPU FIFO head')
        self.event_logger.emit('job_dispatched', job_id=job.job_id,
            payload={'placement_mode': 'cpu_fifo', 'placement_backend': 'cpu',
                     'group_id': group_id, 'job_ids': [job.job_id], 'reason': 'CPU FIFO head'})

    def _poll_cpu_workers(self):
        supervisor = getattr(self, '_cpu_supervisor', None)
        if supervisor is None:
            return
        snapshots = supervisor.poll()
        for snapshot in snapshots:
            self._handle_worker_exit(snapshot, run_context=None)
        groups = supervisor.active_groups()
        for group_id in list(self._cpu_active_runs):
            if group_id not in groups:
                self.log_store.close_run_group(group_id=group_id, closed_at=utc_now(),
                    overlapped=False, fallback_triggered=False, fallback_reason=None,
                    exit_reason='cpu_group_complete')
                del self._cpu_active_runs[group_id]
        if snapshots:
            with self._completion_condition:
                self._completion_condition.notify_all()
