"""Execute local CLI clients with bounded pipe reads and process-group deadlines."""

import os
import selectors
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass

from .models import EvalTask, PatchApplyError, VerificationResult
from .patcher import patched_workspace

IMAGES = {
    "python": "ergo-verifier-python",
    "rust": "ergo-verifier-rust",
    "swift": "ergo-verifier-swift",
}
RUNTIMES = ("podman", "docker")


def default_container_runtime() -> str:
    configured = os.getenv("ERGO_CONTAINER_RUNTIME")
    if configured:
        if configured not in RUNTIMES:
            raise ValueError(f"Unsupported ERGO_CONTAINER_RUNTIME: {configured!r}")
        return configured
    return "podman" if shutil.which("podman") else "docker"


@dataclass(frozen=True)
class CommandResult:
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def run_command(argv, *, timeout, cwd=None, output_limit=65_536):
    if output_limit < 0:
        raise ValueError("output_limit must be nonnegative")
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    buffers = [bytearray(), bytearray()]
    truncated = [False, False]
    timed_out = False
    try:
        with selectors.DefaultSelector() as sel:
            for i, stream in enumerate((process.stdout, process.stderr)):
                sel.register(stream, selectors.EVENT_READ, i)
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                for key, _ in sel.select(remaining):
                    chunk = os.read(key.fd, 16384)
                    if not chunk:
                        sel.unregister(key.fd)
                        continue
                    i = key.data
                    capacity = output_limit - len(buffers[i])
                    buffers[i].extend(chunk[:capacity])
                    truncated[i] |= len(chunk) > capacity
            process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # A completed parent can still have descendants in its session.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        process.stdout.close()
        process.stderr.close()
    logs = [
        b.decode(errors="replace") + ("\n[truncated]" if cut else "")
        for b, cut in zip(buffers, truncated, strict=True)
    ]
    return CommandResult(process.returncode, *logs, timed_out)


def _result(start, category, command=None, error=""):
    return VerificationResult(
        passed=category == "passed",
        category=category,
        duration_seconds=time.monotonic() - start,
        exit_code=command.returncode if command else None,
        stdout=command.stdout if command else "",
        stderr=error or (command.stderr if command else ""),
    )


def _evaluate(start, result):
    if result.timed_out:
        return _result(start, "timeout", result)
    return _result(start, "passed" if result.returncode == 0 else "test_failed", result)


def verify_docker(
    task: EvalTask,
    patch: str = "",
    *,
    runner=run_command,
    image=None,
    runtime=None,
    memory="2g",
    cpus="2",
    output_limit=65_536,
):
    """Images must already contain dependencies. The source tree is never mounted."""
    start = time.monotonic()
    if task.backend != "docker":
        return _result(start, "infra_error", error="Expected a Docker task")
    try:
        engine = runtime or default_container_runtime()
        if engine not in RUNTIMES:
            raise ValueError(f"Unsupported container runtime: {engine!r}")
    except ValueError as exc:
        return _result(start, "infra_error", error=str(exc))
    name = "ergo-verify-" + uuid.uuid4().hex
    userns = ["--userns", "keep-id"] if engine == "podman" else []
    try:
        with patched_workspace(task.workspace, patch) as repo:
            create = [
                engine,
                "create",
                "--pull",
                "never",
                "--name",
                name,
                "--rm",
                "--network",
                "none",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,size=512m",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "256",
                "--memory",
                str(memory),
                "--cpus",
                str(cpus),
                *userns,
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--env",
                "HOME=/tmp",
                "--log-driver",
                "none",
                "--mount",
                f"type=bind,src={repo},dst=/workspace",
                "--workdir",
                "/workspace",
                image or IMAGES[task.language],
                *task.argv,
            ]
            deadline = time.monotonic() + task.timeout_seconds
            timed_out = False
            try:
                created = runner(create, timeout=task.timeout_seconds, output_limit=output_limit)
                timed_out = created.timed_out
                if created.returncode and not timed_out:
                    return _result(start, "infra_error", created)
                remaining = deadline - time.monotonic()
                timed_out |= remaining <= 0
                if timed_out:
                    result = _result(start, "timeout", created)
                else:
                    ran = runner(
                        [engine, "start", "--attach", name],
                        timeout=remaining,
                        output_limit=output_limit,
                    )
                    timed_out = ran.timed_out
                    result = _evaluate(start, ran)
            finally:
                try:
                    if timed_out:
                        runner([engine, "kill", name], timeout=10, output_limit=2048)
                finally:
                    removed = runner(
                        [engine, "rm", "--force", name], timeout=10, output_limit=2048
                    )
                if removed.timed_out or (
                    removed.returncode and "no such container" not in removed.stderr.lower()
                ):
                    raise OSError(f"Container cleanup unconfirmed for {name}: {removed.stderr}")
            return result
    except PatchApplyError as exc:
        return _result(start, "patch_failed", error=str(exc))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return _result(start, "infra_error", error=str(exc))
