"""
Python interpreter for executing code snippets and capturing their output.
Supports:
- captures stdout and stderr
- captures exceptions and stack traces
- limits execution time
"""

import ctypes
import logging
import json
import os
import queue
import signal
import stat
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import Process, Queue, Lock
from pathlib import Path

import humanize
from dataclasses_json import DataClassJsonMixin

from types import SimpleNamespace

def trim_long_string(string, threshold=5100, k=2500):
    # Check if the length of the string is longer than the threshold
    if len(string) > threshold:
        # Output the first k and last k characters
        first_k_chars = string[:k]
        last_k_chars = string[-k:]

        truncated_len = len(string) - 2 * k

        return f"{first_k_chars}\n ... [{truncated_len} characters truncated] ... \n{last_k_chars}"
    else:
        return string

logger = logging.getLogger("ml-master")

@dataclass
class ExecutionResult(DataClassJsonMixin):
    """
    Result of executing a code snippet in the interpreter.
    Contains the output, execution time, and exception information.
    """

    term_out: list[str]
    exec_time: float
    exc_type: str | None
    exc_info: dict | None = None
    exc_stack: list[tuple] | None = None



def exception_summary(e, working_dir, exec_file_name, format_tb_ipython):
    """Generates a string that summarizes an exception and its stack trace (either in standard python repl or in IPython format)."""
    if format_tb_ipython:
        import IPython.core.ultratb

        # tb_offset = 1 to skip parts of the stack trace in weflow code
        tb = IPython.core.ultratb.VerboseTB(tb_offset=1, color_scheme="NoColor")
        tb_str = str(tb.text(*sys.exc_info()))
    else:
        tb_lines = traceback.format_exception(e)
        # skip parts of stack trace in weflow code
        tb_str = "".join(
            [l for l in tb_lines if "ml-master/" not in l and "importlib" not in l]
        )
        # tb_str = "".join([l for l in tb_lines])

    # replace whole path to file with just filename (to remove agent workspace dir)
    tb_str = tb_str.replace(str(working_dir / exec_file_name), exec_file_name)

    exc_info = {}
    if hasattr(e, "args"):
        exc_info["args"] = [str(i) for i in e.args]
    for att in ["name", "msg", "obj"]:
        if hasattr(e, att):
            exc_info[att] = str(getattr(e, att))

    tb = traceback.extract_tb(e.__traceback__)
    exc_stack = [(t.filename, t.lineno, t.name, t.line) for t in tb]

    return tb_str, e.__class__.__name__, exc_info, exc_stack


class RedirectQueue:
    def __init__(self, queue):
        self.queue = queue

    def write(self, msg:str):
        self.queue.put(msg)

    def flush(self):
        pass


class Interpreter:
    def __init__(
        self,
        working_dir: Path | str,
        timeout: int = 3600,
        format_tb_ipython: bool = False,
        agent_file_name: str = "runfile.py",
        max_parallel_run: int = 3,
        cfg = None
    ):
        """
        Simulates a standalone Python REPL with an execution time limit.

        Args:
            working_dir (Path | str): working directory of the agent
            timeout (int, optional): Timeout for each code execution step. Defaults to 3600.
            format_tb_ipython (bool, optional): Whether to use IPython or default python REPL formatting for exceptions. Defaults to False.
            agent_file_name (str, optional): The name for the agent's code file. Defaults to "runfile.py".
        """
        # this really needs to be a path, otherwise causes issues that don't raise exc
        self.working_dir = Path(working_dir).resolve()
        assert (
            self.working_dir.exists()
        ), f"Working directory {self.working_dir} does not exist"
        self.timeout = timeout
        self.format_tb_ipython = format_tb_ipython
        
        # self.process: Process = None  # type: ignore
        if type(max_parallel_run) is not int or max_parallel_run < 1:
            raise ValueError("max_parallel_run must be a positive integer")
        self.max_parallel_run = max_parallel_run
        self.cfg = cfg
        self.agent_file_name = [f"runfile_{i}.py" for i in range(self.max_parallel_run)]
        self.process: list[Process] = [None] * self.max_parallel_run
        self.current_parallel_run = 0 #
        self.status_map = [0] * self.max_parallel_run
        self.code_inq = [None] * self.max_parallel_run
        self.result_outq = [None] * self.max_parallel_run
        self.event_outq = [None] * self.max_parallel_run
        self.start_cpu_id = int(cfg.start_cpu_id)
        self.cpu_number = int(cfg.cpu_number)
        if self.cpu_number < self.max_parallel_run:
            raise ValueError("The maximum level of parallelism exceeds the number of allocated CPU cores; ensure that each process has at least one CPU core.")
        self.lock = Lock()
        # ABA GPU 1 is configured for a single CUDA process.  Keep the three
        # search branches but serialize their candidate executions when this
        # launch-only switch is enabled; the supplied YAML stays unchanged.
        self._serialize_gpu_execution = os.environ.get("MLMASTER_SERIAL_GPU_EXECUTION") == "1"
        self._gpu_execution_lock = threading.Lock()
        events_file = os.environ.get("MLMASTER_BASELINE_EVENTS_FILE")
        self._baseline_events_file = Path(events_file) if events_file else None
        self._trace_lock = threading.Lock()
        self._host_candidate_isolation = os.environ.get("LIGHTNING_HOST_CANDIDATE_ISOLATION") == "1"
        if self._host_candidate_isolation:
            if sys.platform != "linux":
                raise RuntimeError("host candidate isolation requires Linux")
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE=0
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))

    def check_current_status(self):
        '''
        check current parallel run number
        '''
        if self.current_parallel_run < self.max_parallel_run:
            # logger.info(f"current_parallel_run:{self.current_parallel_run},max parallel run:{self.max_parallel_run}")
            # logger.info(f"check_current_status return True")

            return True
        else:
            # logger.info(f"current_parallel_run:{self.current_parallel_run},max parallel run:{self.max_parallel_run}")
            # logger.info(f"check_current_status return false")

            return False

    # def child_proc_setup(self, result_outq: Queue) -> None:
    #     # disable all warnings (before importing anything)
    #     import shutup

    #     shutup.mute_warnings()
    #     os.chdir(str(self.working_dir))

    #     # this seems to only  benecessary because we're exec'ing code from a string,
    #     # a .py file should be able to import modules from the cwd anyway
    #     sys.path.append(str(self.working_dir))

    #     # capture stdout and stderr
    #     # trunk-ignore(mypy/assignment)
    #     sys.stdout = sys.stderr = RedirectQueue(result_outq)

    def child_proc_setup(self, result_outq: Queue) -> None:
        try:
            print("[child_proc_setup] import shutup...")
            import shutup

            print("[child_proc_setup] mute_warnings...")
            shutup.mute_warnings()

            print(f"[child_proc_setup] chdir to {self.working_dir}...")
            os.chdir(str(self.working_dir))

            print("[child_proc_setup] append to sys.path...")
            sys.path.append(str(self.working_dir))

            print("[child_proc_setup] redirect stdout/stderr...")
            sys.stdout = sys.stderr = RedirectQueue(result_outq)

        except Exception as e:
            import traceback
            result_outq.put("[child_proc_setup error] " + traceback.format_exc())
            raise


    @staticmethod
    def replace_submission_name(code, _id):
        submission_file_name = f"submission_{_id}.csv"
        modified_code = code
        if "submission/submission.csv" in code:
            modified_code = code.replace("submission/submission.csv", f"submission/{submission_file_name}")
        if "/submission.csv" in modified_code:
            modified_code = modified_code.replace("/submission.csv", f"/{submission_file_name}")

        if "to_csv('submission.csv" in modified_code:
            modified_code = modified_code.replace("to_csv('submission.csv", f"to_csv('submission/{submission_file_name}")
        if 'to_csv("submission.csv' in modified_code:
            modified_code = modified_code.replace('to_csv("submission.csv', f'to_csv("submission/{submission_file_name}')

        if '"submission.csv"' in modified_code:
            modified_code = modified_code.replace('"submission.csv"', f'"{submission_file_name}"')
        if "'submission.csv'" in modified_code:
            modified_code = modified_code.replace("'submission.csv'", f"'{submission_file_name}'")
        
        return modified_code
    
    def _run_session(
        self, code_inq: Queue, result_outq: Queue, event_outq: Queue, process_id: int
    ) -> None:
        
        self.child_proc_setup(result_outq)
        
        global_scope: dict = {}
        global_scope["__name__"] = "__main__"
        while True:
            
            code, id = code_inq.get()
            os.chdir(str(self.working_dir))
            allowed_cpu_ids = sorted(os.sched_getaffinity(0))
            if not allowed_cpu_ids:
                raise RuntimeError("No CPUs are available to the candidate process")
            configured_cpu_ids = list(
                range(self.start_cpu_id, self.start_cpu_id + self.cpu_number)
            )
            selected_cpu_ids = (
                configured_cpu_ids
                if set(configured_cpu_ids) <= set(allowed_cpu_ids)
                else allowed_cpu_ids[: self.cpu_number]
            )
            if len(selected_cpu_ids) < self.max_parallel_run:
                cpu_set = set(selected_cpu_ids)
            else:
                cpu_number_per_session = max(
                    1, len(selected_cpu_ids) // self.max_parallel_run
                )
                start_cpu_id_session = process_id * cpu_number_per_session
                cpu_set = set(
                    selected_cpu_ids[
                        start_cpu_id_session : start_cpu_id_session + cpu_number_per_session
                    ]
                )
            logger.info(f"has set process_id:{process_id} to use cpu: {cpu_set}")
            pre_code = "import os\nos.sched_setaffinity(0, {cpu_set})\n".format(cpu_set=cpu_set)
            
            code  = self.replace_submission_name(code=code, _id=id)
            code = pre_code + code
            with open(self.agent_file_name[process_id], "w") as f:
                f.write(code)
            event_outq.put(("state:ready",))
            try:               
                exec(compile(code, self.agent_file_name[process_id], "exec"), global_scope)
            except BaseException as e:
                tb_str, e_cls_name, exc_info, exc_stack = exception_summary(
                    e,
                    self.working_dir,
                    self.agent_file_name[process_id],
                    self.format_tb_ipython,
                )
                result_outq.put(tb_str)
                
                if e_cls_name == "KeyboardInterrupt":
                    e_cls_name = "TimeoutError"

                event_outq.put(("state:finished", e_cls_name, exc_info, exc_stack))
            else:
                event_outq.put(("state:finished", None, None, None))

            # remove the file after execution (otherwise it might be included in the data preview)
            os.remove(self.agent_file_name[process_id])

            # put EOF marker to indicate that we're done
            result_outq.put("<|EOF|>")

    def create_process(self,process_id) -> None:
        # we use three queues to communicate with the child process:
        # - code_inq: send code to child to execute
        # - result_outq: receive stdout/stderr from child
        # - event_outq: receive events from child (e.g. state:ready, state:finished)
        # trunk-ignore(mypy/var-annotated)
        print(f"create process for {process_id}")
        self.code_inq[process_id], self.result_outq[process_id], self.event_outq[process_id] = Queue(), Queue(), Queue()
        self.process[process_id] = Process(
            target=self._run_session,
            args=(self.code_inq[process_id], self.result_outq[process_id], self.event_outq[process_id],process_id),
        )
        self.process[process_id].start()

    def _cleanup_one(self, pid: int) -> None:
        proc = self.process[pid]
        if proc is None:
            return
        self.process[pid] = None  # type: ignore
        try:
            proc.terminate()
            proc.join(timeout=2)
            if proc.exitcode is None:
                logger.warning("Child process failed to terminate gracefully, killing it..")
                proc.kill()
                proc.join()
            proc.close()
        except (AttributeError, ValueError, ProcessLookupError, OSError):
            pass

    def cleanup_session(self, process_id):
        if process_id == -1:  # clean all process
            for pid in range(self.max_parallel_run):
                if self.process[pid] is None:
                    return
                self._cleanup_one(pid)
        else:  # clean given process
            self._cleanup_one(process_id)

    def run(self, code: str, id, reset_session=True, *, cancel_requested=None, on_started=None):
        extra = {"on_started": on_started} if on_started is not None else {}
        if self._serialize_gpu_execution:
            with self._gpu_execution_lock:
                return self._run_traced(code, id, reset_session, cancel_requested=cancel_requested, **extra)
        return self._run_traced(code, id, reset_session, cancel_requested=cancel_requested, **extra)

    def _write_baseline_event(self, event_type: str, node_id: str, exc_type=None) -> None:
        record = {
            "event_type": event_type,
            "node_id": str(node_id),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if exc_type is not None:
            record["exc_type"] = exc_type
        with self._trace_lock, self._baseline_events_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _run_traced(self, code: str, id, reset_session=True, *, cancel_requested=None, on_started=None):
        extra = {"on_started": on_started} if on_started is not None else {}
        if self._baseline_events_file is None:
            return self._run_unlocked(code, id, reset_session, **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}), **extra)
        self._write_baseline_event("candidate_started", id)
        try:
            result = self._run_unlocked(code, id, reset_session, **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}), **extra)
        except BaseException as error:
            self._write_baseline_event("candidate_failed", id, type(error).__name__)
            raise
        self._write_baseline_event("candidate_finished", id, result.exc_type)
        return result

    def _candidate_queue_wait_seconds(self) -> float:
        """Cover every outstanding search branch when GPU admission is serial."""
        search_cfg = getattr(getattr(self.cfg, "agent", None), "search", None)
        max_pending = max(
            self.max_parallel_run,
            int(getattr(search_cfg, "parallel_search_num", 0) or 0),
            int(getattr(search_cfg, "num_drafts", 0) or 0),
        )
        return max_pending * self.timeout

    def _run_isolated_candidate(self, code: str, id, *, cancel_requested=None, on_started=None) -> ExecutionResult:
        """Send generated code to the trusted runner without forking it here."""
        from localml_scheduler.execution.candidate_runner_service import (
            archive_candidate_source, prepare_candidate_workspace, submit_candidate,
        )

        run_root = Path(os.environ["LIGHTNING_CANDIDATE_RUN_ROOT"]).resolve(strict=True)
        self.working_dir.relative_to(run_root)
        prepare_candidate_workspace(self.working_dir)
        with self.lock:
            try:
                process_id = self.status_map.index(0)
            except ValueError as error:
                raise ValueError("reach max process parallel number") from error
            self.status_map[process_id] = 1
            self.current_parallel_run += 1
        try:
            runfile_path = self.working_dir / self.agent_file_name[process_id]
            cpu_number_per_session = max(1, int(self.cpu_number / self.max_parallel_run))
            allowed_cpu_ids = sorted(os.sched_getaffinity(0))
            if len(allowed_cpu_ids) < self.cpu_number:
                raise RuntimeError("fewer allowed CPU cores than the configured candidate allocation")
            configured_cpu_ids = list(range(self.start_cpu_id, self.start_cpu_id + self.cpu_number))
            selected_cpu_ids = (configured_cpu_ids if set(configured_cpu_ids) <= set(allowed_cpu_ids)
                                else allowed_cpu_ids[:self.cpu_number])
            cpu_start = process_id * cpu_number_per_session
            cpu_set = set(selected_cpu_ids[cpu_start:cpu_start + cpu_number_per_session])
            source = (
                "import os\nos.sched_setaffinity(0, {cpu_set})\n".format(cpu_set=cpu_set)
                + self.replace_submission_name(code, _id=id)
            )
            descriptor = os.open(
                runfile_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660
            )
            try:
                with os.fdopen(descriptor, "w") as stream:
                    stream.write(source)
                archive_candidate_source(self.working_dir, str(id), source)
                isolated = submit_candidate(
                    Path(os.environ["LIGHTNING_CANDIDATE_RUNNER_SOCKET"]),
                    str(id),
                    str(runfile_path.relative_to(run_root)),
                    timeout_seconds=self.timeout,
                    queue_wait_seconds=self._candidate_queue_wait_seconds(),
                    **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}),
                    **({"on_started": on_started} if on_started is not None else {}),
                )
            finally:
                runfile_path.unlink()
        finally:
            with self.lock:
                self.current_parallel_run -= 1
                self.status_map[process_id] = 0

        output = (isolated.stdout + isolated.stderr).splitlines(keepends=True)
        if not output:
            output = [""]
        if isolated.exit_code != 0 and not isolated.timed_out:
            cause = " (SIGKILL; possible out-of-memory)" if isolated.exit_code == 137 else ""
            output.append(f"Candidate container exit code {isolated.exit_code}{cause}.\n")
        if isolated.timed_out:
            output.append(
                f"TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
            )
        else:
            output.append(
                f"Execution time: {humanize.naturaldelta(isolated.elapsed_seconds)} seconds "
                f"(time limit is {humanize.naturaldelta(self.timeout)})."
            )
        exc_type = (
            "CandidateCancelled" if isolated.cancelled else
            "TimeoutError" if isolated.timed_out else
            "RuntimeError" if isolated.exit_code != 0 else None
        )
        return ExecutionResult(output, isolated.elapsed_seconds, exc_type, {}, [])

    def _run_unlocked(self, code: str, id, reset_session=True, *, cancel_requested=None, on_started=None):
        """
        Execute the provided Python command in a separate process and return its output.

        Parameters:
            code (str): Python code to execute.
            reset_session (bool, optional): Whether to reset the interpreter session before executing the code. Defaults to True.

        Returns:
            ExecutionResult: Object containing the output and metadata of the code execution.

        """
        logger.info(f"REPL is executing code (reset_session={reset_session})")
        logger.info(f"Current running process: {self.current_parallel_run}")
        if self._host_candidate_isolation:
            if cancel_requested is not None or on_started is not None:
                raise ValueError("cancellation callback requires the socket runner")
            if not reset_session:
                raise ValueError("isolated host candidates require a fresh session")
            return self._run_host_subprocess_candidate(code, id)
        if os.environ.get("LIGHTNING_CANDIDATE_RUNNER_SOCKET"):
            return self._run_isolated_candidate(code, id, **({"cancel_requested": cancel_requested} if cancel_requested is not None else {}), **({"on_started": on_started} if on_started is not None else {}))
        if cancel_requested is not None or on_started is not None:
            raise ValueError("cancellation callback requires the socket runner")
        process_id = None 
        # assign process_id
        with self.lock:
            for idx in range(self.max_parallel_run):
                if self.status_map[idx] == 0:
                    self.status_map[idx] = 1 # signals occupied
                    self.current_parallel_run += 1
                    process_id = idx
                    logger.info(f"has assigned process_id，process_id is {process_id}")
                    break
                elif idx == self.max_parallel_run-1: # if not assigned
                    logger.info("reach max process parallel number")
                    raise ValueError("reach max process parallel number")
        
        if reset_session:
            if self.process[process_id] is not None:
                # terminate and clean up previous process
                try:
                    self.cleanup_session(process_id=process_id)
                except Exception as e:
                    logger.warning('reset_session cause a  bug in self.cleanup_session, the full traceback is:')
                    error_message = traceback.format_exc()
                    logger.warning(error_message) # Most likely, this process has already been killed, and killing the same process repeatedly has caused it to run normally

            self.create_process(process_id=process_id)
        else:
            # reset_session needs to be True on first exec
            assert self.process[process_id] is not None

        assert self.process[process_id].is_alive()

        self.code_inq[process_id].put((code, id))
        # wait for child to actually start execution (we don't want interrupt child setup)
        try:
            state = self.event_outq[process_id].get(timeout=10)
        except queue.Empty:
            msg = "REPL child process failed to start execution"
            logger.critical(msg)
            queue_dump = ""
            while not self.result_outq[process_id].empty():
                queue_dump = self.result_outq[process_id].get()
                logger.error(f"REPL output queue dump: {queue_dump[:1000]}")
            self.cleanup_session(process_id=process_id)
            with self.lock:
                self.current_parallel_run -= 1 # Although it's a timeout, we still need to clean up the process table
                self.status_map[process_id] = 0
            return ExecutionResult(  # Considered as running timeout
                term_out=[msg, queue_dump],
                exec_time=0,
                exc_type="RuntimeError",
                exc_info={},
                exc_stack=[],
            )
        assert state[0] == "state:ready", state
        start_time = time.time()

        # this flag indicates that the child ahs exceeded the time limit and an interrupt was sent
        # if the child process dies without this flag being set, it's an unexpected termination
        child_in_overtime = False
        child_force_killed = False
        while True:
            try:
                # check if the child is done
                state = self.event_outq[process_id].get(timeout=1)  # wait for state:finished
                assert state[0] == "state:finished", state
                exec_time = time.time() - start_time
                break
            except queue.Empty:
                # we haven't heard back from the child -> check if it's still alive (assuming overtime interrupt wasn't sent yet)
                if not child_in_overtime and not self.process[process_id].is_alive():
                    msg = "REPL child process died unexpectedly"
                    logger.critical(msg)
                    queue_dump = ""
                    while not self.result_outq[process_id].empty():
                        queue_dump = self.result_outq[process_id].get()
                        logger.error(f"REPL output queue dump: {queue_dump[:1000]}")
                    self.cleanup_session(process_id=process_id)
                    with self.lock:
                        self.current_parallel_run -= 1 # Although it's a timeout, we still need to clean up the process table
                        self.status_map[process_id] = 0
                    return ExecutionResult(
                        term_out=[msg, queue_dump],
                        exec_time=0,
                        exc_type="RuntimeError",
                        exc_info={},
                        exc_stack=[],
                    )

                # child is alive and still executing -> check if we should sigint..
                if self.timeout is None:
                    continue
                running_time = time.time() - start_time
                if running_time > self.timeout:

                    # [TODO] handle this in a better way
                    assert reset_session, "Timeout ocurred in interactive session"

                    # send interrupt to child
                    os.kill(self.process[process_id].pid, signal.SIGINT)  # type: ignore
                    child_in_overtime = True
                    # terminate if we're overtime by more than a minute
                    if running_time > self.timeout + 60:
                        logger.warning("Child failed to terminate, killing it..")
                        self.cleanup_session(process_id=process_id)
                        child_force_killed = True

                        state = (None, "TimeoutError", {}, [])
                        exec_time = self.timeout
                        break

        output: list[str] = []
        # read all stdout/stderr from child up to the EOF marker
        # waiting until the queue is empty is not enough since
        # the feeder thread in child might still be adding to the queue
        if child_force_killed:
            # The killed child cannot send its usual EOF marker. Drain what it
            # already queued, then return the timeout instead of blocking here.
            while True:
                try:
                    res = self.result_outq[process_id].get(timeout=0.2)
                except queue.Empty:
                    break
                if res == "<|EOF|>":
                    break
                output.append(res)
        else:
            while not self.result_outq[process_id].empty() or not output or output[-1] != "<|EOF|>":
                res = self.result_outq[process_id].get()
                output.append(res)
            output.pop()  # remove the EOF marker

        e_cls_name, exc_info, exc_stack = state[1:]

        if e_cls_name == "TimeoutError":
            output.append(
                f"TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
            )
        else:
            output.append(
                f"Execution time: {humanize.naturaldelta(exec_time)} seconds (time limit is {humanize.naturaldelta(self.timeout)})."
            )
        print("execution done",ExecutionResult(output, exec_time, e_cls_name, exc_info, exc_stack))
        self.cleanup_session(process_id=process_id) # Clean up the process after running it
        with self.lock:
            self.current_parallel_run -= 1
            self.status_map[process_id] = 0
        return ExecutionResult(output, exec_time, e_cls_name, exc_info, exc_stack)

    def _run_host_subprocess_candidate(self, code: str, id) -> ExecutionResult:
        """Execute one generated candidate without inheriting controller memory or secrets."""
        from localml_scheduler.execution.credential_env import (
            isolated_candidate_identity, without_sensitive_environment,
        )

        with self.lock:
            try:
                process_id = self.status_map.index(0)
            except ValueError as error:
                raise ValueError("reach max process parallel number") from error
            self.status_map[process_id] = 1
            self.current_parallel_run += 1
        runfile = self.working_dir / self.agent_file_name[process_id]
        runfile_created = False
        try:
            cpu_number_per_session = max(1, self.cpu_number // self.max_parallel_run)
            allowed_cpu_ids = sorted(os.sched_getaffinity(0))
            if len(allowed_cpu_ids) < self.cpu_number:
                raise RuntimeError("fewer allowed CPU cores than the configured candidate allocation")
            configured_cpu_ids = list(range(self.start_cpu_id, self.start_cpu_id + self.cpu_number))
            selected_cpu_ids = (configured_cpu_ids if set(configured_cpu_ids) <= set(allowed_cpu_ids)
                                else allowed_cpu_ids[:self.cpu_number])
            cpu_start = process_id * cpu_number_per_session
            cpu_set = set(selected_cpu_ids[cpu_start:cpu_start + cpu_number_per_session])
            source = (
                "import os\nos.sched_setaffinity(0, {cpu_set})\n".format(cpu_set=cpu_set)
                + self.replace_submission_name(code, _id=id)
            )
            candidate_identity = isolated_candidate_identity(os.environ)
            descriptor = os.open(
                runfile,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o660 if candidate_identity else 0o600,
            )
            runfile_created = True
            with os.fdopen(descriptor, "w") as stream:
                stream.write(source)
            environment = without_sensitive_environment(os.environ)
            environment["PYTHONUNBUFFERED"] = "1"
            started = time.monotonic()
            process = subprocess.Popen(
                [sys.executable, str(runfile)],
                cwd=self.working_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
                start_new_session=True,
                **candidate_identity,
            )
            try:
                stdout, stderr = process.communicate(timeout=self.timeout)
                elapsed = time.monotonic() - started
                exc_type = None if process.returncode == 0 else "RuntimeError"
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
                elapsed = float(self.timeout)
                exc_type = "TimeoutError"
            output = (stdout + stderr).splitlines(keepends=True)
            if exc_type == "TimeoutError":
                output.append(
                    f"TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
                )
            else:
                output.append(
                    f"Execution time: {humanize.naturaldelta(elapsed)} seconds "
                    f"(time limit is {humanize.naturaldelta(self.timeout)})."
                )
            return ExecutionResult(output, elapsed, exc_type, {}, [])
        finally:
            if runfile_created:
                runfile.unlink(missing_ok=True)
            with self.lock:
                self.current_parallel_run -= 1
                self.status_map[process_id] = 0

if __name__ == "__main__":
    cfg = SimpleNamespace()
    cfg.start_cpu_id = 0
    cfg.cpu_number = 10
    cfg.agent = SimpleNamespace()
    cfg.agent.search = SimpleNamespace()
    cfg.agent.search.parallel_search_num = 2

    # create tmo directory
    working_dir = f"./test"

    # create Interpreter
    interpreter = Interpreter(
        working_dir=working_dir,
        cfg=cfg
    )

    # test code
    test_code = """import os
import json
import tarfile
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.data import Mixup, create_transform
from timm.models import efficientnet_b4
from torch.optim import AdamW
from timm.utils import ModelEma
from PIL import Image

# Configuration
BATCH_SIZE = 64
IMG_SIZE = 380
NUM_CLASSES = 1010
NUM_EPOCHS = 5  # Reduced from 15 to fit time constraints
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Improved extraction handling both gzipped and plain tar
def extract_tar_file(tar_path, extract_path):
    if not os.path.exists(extract_path):
        os.makedirs(extract_path, exist_ok=True)
        print(f"Extracting {tar_path} to {extract_path}...")
        try:
            # First try gzip compression
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=extract_path)
        except tarfile.ReadError:
            print("Failed as gzip, trying plain tar...")
            # Fallback to plain tar extraction
            with tarfile.open(tar_path, "r") as tar:
                tar.extractall(path=extract_path)


# Data preparation
class INaturalistDataset(Dataset):
    def __init__(self, root_dir, json_path, transform=None, split="train"):
        self.root_dir = root_dir
        self.transform = transform
        with open(json_path) as f:
            data = json.load(f)

        if split in ["train", "val"]:
            categories = data["categories"]
            self.cat_id_to_index = {
                cat["id"]: idx for idx, cat in enumerate(categories)
            }
            self.image_data = {img["id"]: img for img in data["images"]}
            self.annotations = {
                ann["image_id"]: ann["category_id"] for ann in data["annotations"]
            }
            self.ids = list(self.annotations.keys())
        else:  # test
            self.image_data = {img["id"]: img for img in data["images"]}
            self.ids = list(self.image_data.keys())
        self.split = split

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.image_data[img_id]
        img_path = os.path.join(self.root_dir, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.split in ["train", "val"]:
            label = self.annotations[img_id]
            label_index = self.cat_id_to_index[label]
            return image, label_index
        return image, img_id


# Augmentation strategy
def get_transform(train):
    if train:
        return create_transform(
            input_size=IMG_SIZE,
            is_training=True,
            color_jitter=0.4,
            auto_augment="rand-m9-mstd0.5",
            re_prob=0.25,
            re_mode="pixel",
            interpolation="bicubic",
        )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


# Create model
def create_model():
    model = efficientnet_b4(pretrained=True, num_classes=NUM_CLASSES)
    model.classifier = nn.Sequential(
        nn.Dropout(0.4), nn.Linear(model.classifier.in_features, NUM_CLASSES)
    )
    return model.to(DEVICE)


# Training function
def train_model():
    # Extract datasets with improved extraction
    if not os.path.exists("input/train_val2019"):
        extract_tar_file("input/train_val2019.tar.gz", "input/train_val2019")
    if not os.path.exists("input/test2019"):
        extract_tar_file("input/test2019.tar.gz", "input/test2019")

    # Prepare data
    train_data = INaturalistDataset(
        root_dir="input/train_val2019",
        json_path="input/train2019.json",
        transform=get_transform(True),
        split="train",
    )
    val_data = INaturalistDataset(
        root_dir="input/train_val2019",
        json_path="input/val2019.json",
        transform=get_transform(False),
        split="val",
    )

    # Create data loaders
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    # Compute class weights for loss
    with open("input/train2019.json") as f:
        train_json = json.load(f)
    categories = train_json["categories"]
    cat_id_to_index = {cat["id"]: idx for idx, cat in enumerate(categories)}
    train_annotations = train_json["annotations"]
    train_labels = [cat_id_to_index[ann["category_id"]] for ann in train_annotations]
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / np.sqrt(class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Initialize model and optimizer
    model = create_model()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    ema_model = ModelEma(model, decay=0.999)

    # Mixup augmentation
    mixup_fn = Mixup(
        mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5, mode="batch"
    )

    # Training loop
    best_acc = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            images, labels = mixup_fn(images, labels)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            ema_model.update(model)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = ema_model.module(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = correct / total
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Val Acc: {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(ema_model.module.state_dict(), "working/best_model.pth")

    print(f"Best Validation Accuracy: {best_acc:.4f}")
    return ema_model.module, best_acc


# Inference and submission
def create_submission(model):
    test_data = INaturalistDataset(
        root_dir="input/test2019",
        json_path="input/test2019.json",
        transform=get_transform(False),
        split="test",
    )
    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    # Create index to category ID mapping
    with open("input/train2019.json") as f:
        train_json = json.load(f)
    categories = train_json["categories"]
    index_to_cat_id = [cat["id"] for cat in categories]

    model.eval()
    predictions = []
    ids = []
    with torch.no_grad():
        for images, img_ids in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            topk_indices = torch.topk(outputs, k=5, dim=1)[1].cpu().numpy()
            for img_id, indices in zip(img_ids, topk_indices):
                pred_cat_ids = [index_to_cat_id[idx] for idx in indices]
                ids.append(img_id)
                predictions.append(" ".join(map(str, pred_cat_ids)))

    # Create submission
    submission = pd.DataFrame({"id": ids, "predicted": predictions})
    os.makedirs("submission", exist_ok=True)
    submission.to_csv("submission/submission.csv", index=False)


# Main execution
if __name__ == "__main__":
    # Train and evaluate
    model, val_acc = train_model()
    print(f"Validation Accuracy: {val_acc}")

    # Create submission
    create_submission(model)
    print("Submission file created at submission/submission.csv")
    """
    result = interpreter.replace_submission_name(test_code, _id="12345")
    print(result)
    


