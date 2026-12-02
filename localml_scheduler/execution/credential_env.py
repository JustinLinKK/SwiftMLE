"""Keep known credential handles out of untrusted candidate child processes."""

from __future__ import annotations

from collections.abc import Mapping
import os
import re


_SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:API_KEY|ACCESS_KEY|PRIVATE_KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|AUTH|COOKIE)(?:_|$)"
)
_SENSITIVE_EXACT = {
    "CODEX_HOME",
    "SSH_AUTH_SOCK",
    "GIT_ASKPASS",
    "AWS_PROFILE",
    "AWS_CONFIG_FILE",
    "KRB5CCNAME",
    "BROWSER_USE_ACCESS_VERIFYING_IDENTITY",
    "CODEX_APP_TOOLS_PIPE_PATH",
}


def without_sensitive_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Remove credential names before launching a scheduler worker or script.

    This reduces direct inheritance only. It is not a same-user process or
    filesystem security boundary; controllers must protect their own secrets.
    """
    return {
        key: value
        for key, value in environment.items()
        if key.upper() not in _SENSITIVE_EXACT
        and _SENSITIVE_NAME.search(key.upper()) is None
    }


def isolated_candidate_identity(environment: Mapping[str, str]) -> dict[str, object]:
    """Drop direct-run candidates to the fixed unprivileged workspace user."""
    requested = environment.get("LIGHTNING_HOST_CANDIDATE_USER")
    if requested is None:
        return {}
    if (requested != "1002"
            or environment.get("LIGHTNING_HOST_CANDIDATE_ISOLATION") != "1"
            or os.geteuid() != 0):
        raise PermissionError("candidate user drop requires the trusted root baseline runner")
    return {"user": 1002, "group": 1002, "extra_groups": []}
