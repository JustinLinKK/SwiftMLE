"""Process-group helpers for scheduler-managed worker trees."""

from __future__ import annotations

import os
import pwd
import re
import stat
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path


def start_new_session_kwargs() -> dict[str, bool]:
    """Return Popen kwargs that isolate child trees on POSIX."""
    return {"start_new_session": True} if os.name == "posix" else {}


def signal_process_tree(process: subprocess.Popen, sig: int) -> None:
    """Signal a process and its descendants when it owns a POSIX process group."""
    if process.poll() is not None:
        return
    _signal_process(process, pgid=_isolated_process_group_id(process), sig=sig)


def terminate_process_tree(process: subprocess.Popen, *, timeout: float = 2.0) -> None:
    """Terminate a process and its descendants when it owns a POSIX process group."""
    if process.poll() is not None:
        return

    _signal_process(process, pgid=_isolated_process_group_id(process), sig=signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass

    _signal_process(process, pgid=_isolated_process_group_id(process), sig=signal.SIGKILL)
    process.wait()


def _isolated_process_group_id(process: subprocess.Popen) -> int | None:
    pgid: int | None = None
    if os.name == "posix":
        try:
            pgid = os.getpgid(process.pid)
        except ProcessLookupError:
            pgid = None
        if pgid == os.getpgrp():
            pgid = None
    return pgid


def _signal_process(process: subprocess.Popen, *, pgid: int | None, sig: int) -> None:
    try:
        if pgid is not None:
            os.killpg(pgid, sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
    except ProcessLookupError:
        return


@dataclass(slots=True)
class CandidateWorkspaceAccess:
    """Grant a distinct candidate account access to one existing run workspace."""

    workspace: Path
    source: Path
    candidate_user: str

    def prepare(self) -> None:
        identity = pwd.getpwnam(self.candidate_user)
        if identity.pw_uid in {0, os.getuid()}:
            raise ValueError("candidate_user must be a distinct non-root account")
        workspace = Path(os.path.abspath(self.workspace))
        source = Path(os.path.abspath(self.source))
        if workspace == Path("/") or not source.is_relative_to(workspace):
            raise ValueError("candidate source must be inside a run workspace")
        for ancestor in (workspace, *workspace.parents):
            if ancestor.is_symlink():
                raise ValueError(f"candidate workspace ancestor is a symlink: {ancestor}")
        for path in (workspace, workspace / "input", workspace / "working", workspace / "submission"):
            if path.is_symlink() or not path.is_dir():
                raise ValueError(f"candidate workspace directory is invalid: {path}")
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"candidate source is invalid: {source}")
        for path in source.parents:
            if path == workspace:
                break
            if path.is_symlink():
                raise ValueError(f"candidate source ancestor is a symlink: {path}")
        for name in ("scheduler_runtime", "scheduler_sources", "scheduler_results"):
            private = workspace / "working" / name
            if private.exists() and (
                private.is_symlink()
                or not private.is_dir()
                or stat.S_IMODE(private.stat().st_mode) & 0o077
            ):
                raise ValueError(f"scheduler-private directory is not private: {private}")

        grants: list[tuple[Path, str]] = []
        for ancestor in reversed(workspace.parents):
            if ancestor != Path("/") and not ancestor.stat().st_mode & stat.S_IXOTH:
                grants.append((ancestor, "--x"))
        grants.extend(((workspace, "--x"), (workspace / "input", "r-x")))
        for name in ("working", "submission"):
            grants.append((workspace / name, "rwx"))
        for parent in source.parents:
            if parent == workspace:
                break
            if parent not in {workspace / "working", workspace / "submission", workspace / "input"}:
                grants.append((parent, "--x"))
        grants.append((source, "r--"))

        snapshots: dict[Path, str] = {}
        for path, _permissions in grants:
            if path not in snapshots:
                snapshots[path] = subprocess.run(
                    ["getfacl", "--absolute-names", str(path)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
        try:
            for path, permissions in grants:
                subprocess.run(
                    ["setfacl", "-m", f"u:{self.candidate_user}:{permissions}", str(path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            for name in ("working", "submission"):
                path = workspace / name
                path.chmod(stat.S_IMODE(path.stat().st_mode) | stat.S_ISVTX)
        except BaseException as error:
            rollback_errors: list[Exception] = []
            for snapshot in reversed(tuple(snapshots.values())):
                try:
                    subprocess.run(
                        ["setfacl", "--restore=-"],
                        input=snapshot,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except Exception as rollback_error:
                    rollback_errors.append(rollback_error)
            if rollback_errors:
                raise RuntimeError(
                    f"candidate access failed and {len(rollback_errors)} ACL rollback(s) failed"
                ) from error
            raise

    def restore_submission(self, node_id: str) -> bool:
        """Restore controller read access to only one completed node's scorer input."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", node_id):
            raise ValueError("invalid submission node id")
        submission = Path(os.path.abspath(self.workspace)) / "submission"
        if submission.is_symlink() or not submission.is_dir():
            raise ValueError("submission directory is invalid")
        output = submission / f"submission_{node_id}.csv"
        if output.is_symlink():
            raise ValueError("submission is not a regular file")
        if not output.exists():
            return False
        if not output.is_file():
            raise ValueError("submission is not a regular file")
        controller_user = pwd.getpwuid(os.getuid()).pw_name
        privilege = ["sudo", "-n"] if output.stat().st_uid != os.getuid() else []
        subprocess.run(
            [*privilege, "setfacl", "-m", f"u:{controller_user}:r--", str(output)],
            check=True,
            capture_output=True,
            text=True,
        )
        return True
