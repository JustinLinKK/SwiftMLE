"""Launch an ABA host-native run with project-only filesystem access.

This is a credential-read guard, not a container or a complete security
boundary.  It fails closed if Landlock cannot be enforced.  Run it before
loading the agent so generated child processes inherit the same restriction.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys


_LANDLOCK_CREATE_RULESET = 444  # x86_64 Linux syscall numbers
_LANDLOCK_ADD_RULE = 445
_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_EXECUTE = 1 << 0
_WRITE_FILE = 1 << 1
_READ_FILE = 1 << 2
_READ_DIR = 1 << 3
_REMOVE_DIR = 1 << 4
_REMOVE_FILE = 1 << 5
_MAKE_DIR = 1 << 7
_MAKE_REG = 1 << 8
_MAKE_SOCK = 1 << 9
_MAKE_FIFO = 1 << 10
_MAKE_SYM = 1 << 12
_REFER = 1 << 13
_TRUNCATE = 1 << 14

_READ_ONLY = _EXECUTE | _READ_FILE | _READ_DIR
_WRITE = (
    _WRITE_FILE
    | _REMOVE_DIR
    | _REMOVE_FILE
    | _MAKE_DIR
    | _MAKE_REG
    | _MAKE_SOCK
    | _MAKE_FIFO
    | _MAKE_SYM
    | _REFER
    | _TRUNCATE
)
_HANDLED = _READ_ONLY | _WRITE | (1 << 6) | (1 << 11)


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _syscall(number: int, *args: object) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(number, *args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return int(result)


def _add_path_rule(ruleset_fd: int, path: Path, access: int) -> None:
    if not path.exists():
        return
    path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    try:
        attr = _PathBeneathAttr(access, path_fd)
        _syscall(_LANDLOCK_ADD_RULE, ruleset_fd, _LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(attr), 0)
    finally:
        os.close(path_fd)


def restrict_to_project(project: Path) -> None:
    if os.uname().machine != "x86_64":
        raise RuntimeError("ABA guard requires x86_64 Linux")
    project = project.resolve(strict=True)
    if not project.is_dir() or len(project.parts) < 4:
        raise ValueError("project must be a narrow existing directory")

    abi = _syscall(_LANDLOCK_CREATE_RULESET, 0, 0, _LANDLOCK_CREATE_RULESET_VERSION)
    if abi < 3:
        raise RuntimeError(f"Landlock ABI {abi} is too old for truncate protection")
    attr = _RulesetAttr(_HANDLED)
    ruleset_fd = _syscall(_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        for name in ("/usr", "/bin", "/lib", "/lib64", "/etc", "/sys", "/opt"):
            _add_path_rule(ruleset_fd, Path(name), _READ_ONLY)
        # ABA's /etc/resolv.conf is a symlink outside /etc. Admit only the
        # resolved file, not the rest of the systemd-resolved directory.
        resolver_file = Path("/etc/resolv.conf").resolve()
        _add_path_rule(ruleset_fd, resolver_file, _READ_FILE)
        # CUDA names worker threads through /proc/self/task/<tid>/comm.  Child
        # PIDs differ from this launcher's PID, so a /proc/self-only rule fails.
        _add_path_rule(ruleset_fd, Path("/proc"), _READ_ONLY | _WRITE_FILE | _TRUNCATE)
        _add_path_rule(ruleset_fd, project, _READ_ONLY)
        for name in ("/tmp", "/dev"):
            _add_path_rule(ruleset_fd, Path(name), _READ_ONLY | _WRITE)
        for name in ("aba_runs", "aba_home", "aba_tmp", "aba_hf"):
            _add_path_rule(ruleset_fd, project / ".cache" / name, _READ_ONLY | _WRITE)

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        _syscall(_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)


def main(argv: list[str]) -> None:
    if len(argv) < 4 or argv[2] != "--":
        raise SystemExit("usage: aba_host_guard.py PROJECT -- COMMAND [ARGS...]")
    project = Path(argv[1]).resolve(strict=True)
    os.chdir(project)
    os.environ["HOME"] = str(project / ".cache" / "aba_home")
    os.environ["TMPDIR"] = str(project / ".cache" / "aba_tmp")
    os.environ["HF_HOME"] = str(project / ".cache" / "aba_hf")
    os.environ["TORCH_HOME"] = str(project / ".cache" / "aba_hf" / "torch")
    restrict_to_project(project)
    os.execvp(argv[3], argv[3:])


if __name__ == "__main__":
    main(sys.argv)
