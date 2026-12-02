"""Start a trusted ABA agent after protecting an ephemeral Codex relay token.

Run this *inside* ``aba_host_guard.py``.  The guard restricts filesystem
reads; this entry protects the controller's environment from same-user
``/proc`` reads before accepting a token on standard input.  The agent runs
in this Python process so no later exec resets the nondumpable flag.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import runpy
import sys


_PR_SET_DUMPABLE = 4
_TRUSTED_SCRIPTS = {
    "Agent/ML-Master/main_mcts.py",
    "Agent/MLEvolve/run.py",
}
_TOKEN = re.compile(rb"[0-9a-f]{64}\n?\Z")


def _protect_controller() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit("usage: aba_scoped_relay_entry.py AGENT_SCRIPT [ARGS...]")
    relative = Path(argv[1])
    if relative.is_absolute() or relative.as_posix() not in _TRUSTED_SCRIPTS:
        raise SystemExit("unsupported agent script")
    project = Path.cwd().resolve(strict=True)
    expected = project / relative
    script = expected.resolve(strict=True)
    if script != expected or not script.is_file():
        raise SystemExit("unsupported agent script")
    if "CODEX_RELAY_TOKEN" in os.environ:
        raise SystemExit("relay token must not be in the initial environment")

    _protect_controller()
    token = sys.stdin.buffer.readline(66)
    sys.stdin.close()
    if not _TOKEN.fullmatch(token):
        raise SystemExit("relay token must be 64 lowercase hexadecimal characters")

    os.environ.pop("CODEX_HOME", None)
    os.environ["LIGHTNING_HOST_CANDIDATE_ISOLATION"] = "1"
    os.environ["CODEX_RELAY_TOKEN"] = token.decode("ascii").strip()
    sys.argv = [str(script), *argv[2:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
