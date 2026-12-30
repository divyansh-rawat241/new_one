"""Cross-platform ungraceful process termination helpers for crash-safety demos and tests.

On POSIX (macOS/Linux) this uses real ``signal.SIGKILL``.
On Windows, where ``SIGKILL`` does not exist, child self-faults use ``os._exit(137)``
(immediate termination bypassing ``finally`` blocks, ``atexit``, and stdio buffers)
and parent-initiated kills use ``subprocess.Popen.kill()`` (``TerminateProcess``).
"""

from __future__ import annotations

import os
import signal
import subprocess
from typing import NoReturn

HAS_SIGKILL = hasattr(signal, "SIGKILL")
WINDOWS_HARD_EXIT_CODE = 137
KILL_MECHANISM = "SIGKILL" if HAS_SIGKILL else "hard-kill (Windows os._exit / TerminateProcess)"


def hard_kill_self() -> NoReturn:
    """Terminate the current process immediately without running cleanup handlers."""
    if HAS_SIGKILL:
        os.kill(os.getpid(), signal.SIGKILL)
        # Fallback in case signal delivery is deferred momentarily
        os._exit(137)  # pragma: no cover
    os._exit(WINDOWS_HARD_EXIT_CODE)


def hard_kill_process(proc: subprocess.Popen[str]) -> None:
    """Force-terminate a child process from its parent."""
    if HAS_SIGKILL:
        proc.send_signal(signal.SIGKILL)
    else:
        proc.kill()


def is_hard_killed(returncode: int | None, *, parent_initiated: bool = False) -> bool:
    """Return True if ``returncode`` matches an ungraceful hard kill on this platform."""
    if returncode is None:
        return False
    if HAS_SIGKILL:
        return returncode == -signal.SIGKILL
    if parent_initiated:
        # Windows Popen.kill() calls TerminateProcess(handle, 1) -> returncode 1
        return returncode in (1, WINDOWS_HARD_EXIT_CODE)
    return returncode == WINDOWS_HARD_EXIT_CODE
