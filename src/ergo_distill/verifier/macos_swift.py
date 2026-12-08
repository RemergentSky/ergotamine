"""Local Apple SDK execution for trusted tasks on a dedicated macOS worker."""

import subprocess
import sys
import time

from .docker_runner import _evaluate, _result, run_command
from .models import EvalTask, PatchApplyError
from .patcher import patched_workspace


def verify_macos(task: EvalTask, patch: str = "", *, runner=run_command, output_limit=65_536):
    start = time.monotonic()
    if sys.platform != "darwin":
        return _result(start, "infra_error", error="Apple SDK verification requires macOS")
    if task.backend != "macos_local" or task.language != "swift":
        return _result(start, "infra_error", error="Expected a macos_local Swift task")
    if task.argv[:2] != ("swift", "test") and task.argv[0] != "xcodebuild":
        return _result(start, "infra_error", error="Expected swift test or xcodebuild")
    try:
        with patched_workspace(task.workspace, patch) as repo:
            result = runner(
                task.argv, cwd=repo, timeout=task.timeout_seconds, output_limit=output_limit
            )
            return _evaluate(start, result)
    except PatchApplyError as exc:
        return _result(start, "patch_failed", error=str(exc))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return _result(start, "infra_error", error=str(exc))
