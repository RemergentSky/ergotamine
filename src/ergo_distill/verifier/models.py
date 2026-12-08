from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Language = Literal["python", "rust", "swift"]
VerificationBackend = Literal["docker", "macos_local"]
Category = Literal["passed", "patch_failed", "timeout", "test_failed", "infra_error"]


class EvalTask(BaseModel):
    """Trusted manifest. Candidate input is supplied separately as patch text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    workspace: Path
    language: Language
    backend: VerificationBackend = "docker"
    test_command: tuple[str, ...] = ()
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_command(self):
        if self.backend == "macos_local" and self.language != "swift":
            raise ValueError("macos_local requires a Swift task")
        if any(not arg or "\0" in arg for arg in self.test_command):
            raise ValueError("test_command requires nonempty argv entries")
        return self

    @property
    def argv(self):
        defaults = {"python": ("pytest",), "rust": ("cargo", "test"), "swift": ("swift", "test")}
        return self.test_command or defaults[self.language]


class VerificationResult(BaseModel):
    passed: bool
    category: Category
    exit_code: int | None = None
    duration_seconds: float
    stdout: str = ""
    stderr: str = ""


class PatchApplyError(ValueError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(detail)
