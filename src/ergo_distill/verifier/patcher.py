"""Apply ordinary text additions, edits and deletions in disposable workspaces."""

import os
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .models import PatchApplyError


def _reject(detail):
    raise PatchApplyError("invalid_patch", detail)


def _path(header, side):
    if header == "/dev/null":
        return None
    if not header.startswith(side + "/"):
        _reject("Expected a side-prefixed relative path")
    name = header[2:]
    if (
        any(c in name for c in '\\:"')
        or any(ord(c) < 32 for c in name)
        or any(p.casefold() in {"", ".", "..", ".git"} for p in name.split("/"))
    ):
        _reject("Unsafe patch path")
    return name


def _validate(patch):
    lines = patch.split("\n")
    i = 0
    while i < len(lines):
        if i == len(lines) - 1 and not lines[i]:
            break
        git_header = None
        mode = None
        if lines[i].startswith("diff --git "):
            git_header = lines[i]
            i += 1
            if i < len(lines) and re.fullmatch(
                r"(new file|deleted file) mode 100(?:644|755)", lines[i]
            ):
                mode = lines[i]
                i += 1
            if i < len(lines) and re.fullmatch(
                r"index [a-f0-9]+\.\.[a-f0-9]+(?: 100(?:644|755))?", lines[i]
            ):
                i += 1
        if (
            i + 1 >= len(lines)
            or not lines[i].startswith("--- ")
            or not lines[i + 1].startswith("+++ ")
        ):
            _reject("Expected unified text diff headers")
        old = _path(lines[i][4:], "a")
        new = _path(lines[i + 1][4:], "b")
        name = old or new
        if not name or (old and new and old != new):
            _reject("Unsupported rename or empty file target")
        if git_header and git_header != f"diff --git a/{name} b/{name}":
            _reject("Conflicting diff paths")
        if mode and (old if mode.startswith("new") else new):
            _reject("Conflicting file mode")
        i += 2
        start = i
        while i < len(lines) and lines[i].startswith("@@ "):
            hunk = re.fullmatch(
                r"@@ -\d{1,10}(?:,(\d{1,10}))? \+\d{1,10}(?:,(\d{1,10}))? @@.*", lines[i]
            )
            if not hunk:
                _reject("Invalid hunk header")
            before, after = (int(n or "1") for n in hunk.groups())
            i += 1
            while before or after:
                if i >= len(lines) or not lines[i] or lines[i][0] not in " +-":
                    _reject("Incomplete hunk")
                before -= lines[i][0] in " -"
                after -= lines[i][0] in " +"
                if min(before, after) < 0:
                    _reject("Invalid hunk length")
                i += 1
                if i < len(lines) and lines[i] == r"\ No newline at end of file":
                    i += 1
        if start == i:
            _reject("Missing text hunk")


def _ignore(directory, names):
    ignored = {n for n in names if n.casefold() == ".git"}
    for name in set(names) - ignored:
        mode = (Path(directory) / name).lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise PatchApplyError("unsafe_workspace", "Workspace contains a link or special file")
    return ignored


@contextmanager
def patched_workspace(workspace: Path, patch: str):
    """Yield an isolated patched copy of a trusted, quiescent source tree."""
    with tempfile.TemporaryDirectory(prefix="ergo-verify-") as directory:
        dest = Path(directory) / "repo"
        source = Path(workspace)
        if source.is_symlink() or dest.resolve().is_relative_to(source.resolve()):
            raise PatchApplyError("unsafe_workspace", "Unsafe workspace root")
        shutil.copytree(source, dest, ignore=_ignore, symlinks=True)
        if patch:
            _validate(patch)
            env = {
                "PATH": os.defpath,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CEILING_DIRECTORIES": directory,
            }
            for flags in (["--check"], []):
                result = subprocess.run(
                    ["git", "apply", "--no-index", "--whitespace=nowarn", *flags, "-"],
                    cwd=dest,
                    env=env,
                    input=patch.encode(),
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if result.returncode:
                    raise PatchApplyError(
                        "apply_failed", result.stderr[:2048].decode(errors="replace")
                    )
        yield dest
