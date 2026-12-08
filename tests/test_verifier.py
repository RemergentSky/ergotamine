import os
import sys
from pathlib import Path

import pytest

from ergo_distill.verifier import (
    EvalTask,
    PatchApplyError,
    patched_workspace,
    verify_docker,
    verify_macos,
)
from ergo_distill.verifier.docker_runner import (
    CommandResult,
    default_container_runtime,
    run_command,
)

PATCH = "--- a/value\n+++ b/value\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.fixture
def task(tmp_path):
    (tmp_path / "value").write_text("old\n")
    return EvalTask(workspace=tmp_path, language="python")


@pytest.mark.parametrize(
    "name", ["../outside", "/etc/passwd", ".git/config", "dir/../../bad", ".GiT/config", "dir\\bad"]
)
def test_bad_paths(task, name):
    with (
        pytest.raises(PatchApplyError),
        patched_workspace(task.workspace, PATCH.replace("value", name)),
    ):
        pytest.fail("unsafe path accepted")


def test_symlink(task, tmp_path):
    (tmp_path / "link").symlink_to(tmp_path.parent)
    with pytest.raises(PatchApplyError), patched_workspace(task.workspace, PATCH):
        pytest.fail("link accepted")


def test_patch_checks_and_cleanup(task):
    with patched_workspace(task.workspace, PATCH) as copy:
        assert (copy / "value").read_text() == "new\n"
    assert not copy.exists()
    assert (task.workspace / "value").read_text() == "old\n"
    failed = verify_docker(task, PATCH.replace("-old", "-absent"))
    assert failed.category == "patch_failed"


@pytest.mark.parametrize(
    ("code", "expired", "category"),
    [(0, False, "passed"), (1, False, "test_failed"), (-9, True, "timeout")],
)
def test_docker(task, code, expired, category):
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "create":
            mount = argv[argv.index("--mount") + 1]
            copy = Path(mount.split("src=")[1].split(",")[0])
            assert (copy / "value").read_text() == "new\n"
        if argv[1] == "start":
            return CommandResult(code, "output", "diagnostic", expired)
        return CommandResult(0)

    result = verify_docker(task, PATCH, runner=runner)
    assert result.category == category
    assert result.passed == (category == "passed")
    assert result.exit_code == code
    create = calls[0]
    for flag, value in {
        "--network": "none",
        "--cap-drop": "ALL",
        "--security-opt": "no-new-privileges",
        "--pids-limit": "256",
        "--memory": "2g",
        "--cpus": "2",
    }.items():
        assert create[create.index(flag) + 1] == value
    assert {"--read-only", "--rm", "--tmpfs"} <= set(create)
    assert create[-1] == "pytest"
    assert calls[-1][1] == "rm"
    assert any(call[1] == "kill" for call in calls) == expired


def test_bounded_output():
    result = run_command(
        [sys.executable, "-c", "import os; [os.write(i,b'x'*100000) for i in (1,2)]"],
        timeout=3,
        output_limit=20,
    )
    assert result.stdout == result.stderr == "x" * 20 + "\n[truncated]"


def test_process_group_timeout(tmp_path):
    result = run_command(
        [sys.executable, "-c", "import os,time; os.fork(); time.sleep(10)"], timeout=0.15
    )
    assert result.timed_out
    assert result.returncode == -9


def test_local_platform_and_timeout(task, monkeypatch):
    task = task.model_copy(update={"language": "swift", "backend": "macos_local"})
    monkeypatch.setattr(sys, "platform", "linux")
    assert "requires macOS" in verify_macos(task).stderr
    monkeypatch.setattr(sys, "platform", "darwin")
    copies = []

    def runner(argv, *, cwd, **kwargs):
        assert argv == ("swift", "test")
        assert (cwd / "value").read_text() == "new\n"
        copies.append(cwd)
        return CommandResult(-9, timed_out=True)

    assert verify_macos(task, PATCH, runner=runner).category == "timeout"
    assert not os.path.exists(copies[0])


def test_conflicting_header(task):
    patch = "diff --git a/other b/other\n" + PATCH
    with (
        pytest.raises(PatchApplyError, match="Conflicting"),
        patched_workspace(task.workspace, patch),
    ):
        pytest.fail("conflicting paths accepted")


def test_unconfirmed_cleanup(task):
    def runner(argv, **kwargs):
        if argv[1] == "rm":
            return CommandResult(1, stderr="daemon unavailable")
        return CommandResult(0)

    result = verify_docker(task, runner=runner)
    assert result.category == "infra_error"
    assert "cleanup unconfirmed for ergo-verify-" in result.stderr


def test_podman_runtime_flags_and_cleanup(task, monkeypatch):
    calls = []

    def runner(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "rm":
            return CommandResult(
                125, stderr=f'Error: no container with name or ID "{argv[-1]}" found: no such container'
            )
        return CommandResult(0)

    result = verify_docker(task, PATCH, runner=runner, runtime="podman")
    assert result.passed
    assert all(call[0] == "podman" for call in calls)
    create = calls[0]
    assert create[create.index("--userns") + 1] == "keep-id"
    assert create[create.index("--network") + 1] == "none"

    monkeypatch.setenv("ERGO_CONTAINER_RUNTIME", "podman")
    assert default_container_runtime() == "podman"
    monkeypatch.setenv("ERGO_CONTAINER_RUNTIME", "invalid")
    assert verify_docker(task, PATCH, runner=runner).category == "infra_error"


@pytest.mark.skipif(not os.getenv("ERGO_TEST_DOCKER_IMAGE"), reason="requires a local pytest image")
def test_docker_integration(task):
    (task.workspace / "test_value.py").write_text(
        "from pathlib import Path\ndef test_value():\n    assert Path('value').read_text() == 'new\\n'\n"
    )
    image = os.environ["ERGO_TEST_DOCKER_IMAGE"]
    assert verify_docker(task, PATCH, image=image).passed
    assert verify_docker(task, image=image).category == "test_failed"
