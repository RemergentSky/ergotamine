"""Deterministic 3-tier action policy and pluggable external approver hook.

Safety invariant:
- Tier 1 (AUTO_APPROVE): safe read-only workspace inspection, bounded code edits
  strictly inside workspace_root, and strictly allowlisted local verification commands
  with zero shell metacharacters or flag-smuggling.
- Tier 2 (REVIEW): ambiguous or medium-risk actions (unlisted commands, dependency/CI
  file edits, large writes). Delegated to a pluggable Tier-2 Approver callback
  (rule engine, stateless reviewer model, or upstream orchestrator). Fails closed to
  ESCALATE when no approver is installed or if the approver errors.
- Tier 3 (HUMAN_ONLY): hard ceiling that is NEVER auto-approved and NEVER delegated
  to an automated reviewer (path escapes, symlinks, sensitive/secret/git-control files,
  destructive/VCS-push/network/auth/billing commands).
"""

from __future__ import annotations

import json
import shlex
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Protocol

Outcome = Literal["allow", "deny", "escalate"]


class PolicyTier(IntEnum):
    AUTO_APPROVE = 1
    REVIEW = 2
    HUMAN_ONLY = 3


@dataclass(frozen=True)
class PolicyRequest:
    tool_name: str
    arguments: dict[str, Any]
    tier: PolicyTier
    reason: str
    workspace_root: Path
    affected_paths: tuple[str, ...] = ()
    command: str | None = None
    diff_preview: str | None = None


@dataclass(frozen=True)
class PolicyDecision:
    outcome: Outcome
    tier: PolicyTier
    reason: str
    decided_by: str
    suggested_alternative: str | None = None

    def to_tool_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "allowed"
            if self.outcome == "allow"
            else ("denied" if self.outcome == "deny" else "escalation_required"),
            "tier": int(self.tier),
            "reason": self.reason,
            "decided_by": self.decided_by,
        }
        if self.suggested_alternative:
            payload["suggested_alternative"] = self.suggested_alternative
        return payload


class Tier2Approver(Protocol):
    """Pluggable reviewer invoked ONLY for Tier-2 (REVIEW) actions."""

    def review(self, request: PolicyRequest) -> PolicyDecision: ...


# Tool families supported out-of-the-box (our 7-tool workspace + common external harness names).
READ_ONLY_TOOLS = frozenset(
    {"list_files", "read_file", "search_code", "grep", "glob", "view_file", "find_by_name"}
)
WRITE_TOOLS = frozenset({"write_file", "edit_file", "replace_file_content", "multi_replace_file_content"})
CONTROL_TOOLS = frozenset({"finish"})
TEST_TOOLS = frozenset({"run_tests"})
SHELL_TOOLS = frozenset({"run_command", "bash", "shell", "execute_command", "terminal"})

# Sensitive path segments or basenames that ALWAYS hit Tier 3 (both read and write).
SENSITIVE_DIR_SEGMENTS = frozenset({".git", ".ssh", ".aws", ".gnupg", ".kube", ".docker"})
SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "shadow",
        "passwd",
    }
)
SENSITIVE_PREFIXES = (".env.",)
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks")

# Build/dependency/CI files whose edits go to Tier 2 (REVIEW) rather than Tier 1 auto-approve.
CONFIG_BUILD_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "cargo.toml",
        "cargo.lock",
        "package.swift",
        "package.resolved",
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "dockerfile",
        "makefile",
        "justfile",
        "uv.lock",
        "poetry.lock",
    }
)

# Shell metacharacters that disqualify a command from Tier-1 auto-approval.
SHELL_META_CHARS = frozenset({";", "|", "&", "$", "`", ">", "<", "\n", "\r", "\0", "(", ")", "{", "}"})

# Commands that ALWAYS hit Tier 3 (human-only) regardless of flags or chaining.
TIER3_BINARIES = frozenset(
    {
        "sudo",
        "su",
        "doas",
        "ssh",
        "scp",
        "sftp",
        "rsync",
        "curl",
        "wget",
        "nc",
        "ncat",
        "netcat",
        "socat",
        "telnet",
        "aws",
        "gcloud",
        "az",
        "kubectl",
        "terraform",
        "pulumi",
        "chmod",
        "chown",
        "chgrp",
        "mkfs",
        "dd",
        "mount",
        "umount",
        "shutdown",
        "reboot",
        "systemctl",
        "launchctl",
        "printenv",
        "env",
    }
)

TIER3_GIT_SUBCOMMANDS = frozenset(
    {"push", "force-push", "reset", "clean", "rebase", "merge", "remote", "config", "filter-branch", "gc"}
)

# Flags that allow arbitrary command execution or config smuggling on otherwise safe tools.
GIT_FORBIDDEN_GLOBAL_FLAGS = frozenset({"-c", "--config-env", "--git-dir", "--work-tree", "--exec-path"})
PYTEST_FORBIDDEN_FLAGS = frozenset({"-o", "--override-ini", "--confcutdir", "--rootdir", "--basetemp"})
CARGO_FORBIDDEN_FLAGS = frozenset({"--config", "--manifest-path", "--target-dir"})
SWIFT_FORBIDDEN_FLAGS = frozenset({"--package-path", "--scratch-path", "--build-path"})


def _is_sensitive_relpath(rel: Path) -> bool:
    for part in rel.parts:
        low = part.casefold()
        if low in SENSITIVE_DIR_SEGMENTS:
            return True
    name = rel.name.casefold()
    if name in SENSITIVE_EXACT_NAMES:
        return True
    if any(name.startswith(pref) for pref in SENSITIVE_PREFIXES):
        return True
    return any(name.endswith(suf) for suf in SENSITIVE_SUFFIXES)


def _is_config_or_ci_relpath(rel: Path) -> bool:
    parts_low = [p.casefold() for p in rel.parts]
    if ".github" in parts_low or ".gitlab" in parts_low:
        return True
    name = rel.name.casefold()
    if name in CONFIG_BUILD_NAMES:
        return True
    return name.startswith("requirements") and name.endswith(".txt")


def _validate_workspace_path(workspace_root: Path, raw_path: str) -> tuple[PolicyTier, str, Path | None]:
    """Classify a workspace path with strict canonicalization and symlink checks."""
    if not isinstance(raw_path, str) or not raw_path:
        return PolicyTier.HUMAN_ONLY, "Empty or non-string path", None
    if any(ord(c) < 32 or c in '\\:"' for c in raw_path):
        return PolicyTier.HUMAN_ONLY, f"Control or unsafe character in path: {raw_path!r}", None

    root = workspace_root.resolve()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return PolicyTier.HUMAN_ONLY, f"Absolute path outside workspace contract: {raw_path}", None
    if any(part == ".." or part.endswith(" ") for part in candidate.parts):
        return PolicyTier.HUMAN_ONLY, f"Parent-directory traversal in path: {raw_path}", None

    if _is_sensitive_relpath(candidate):
        return PolicyTier.HUMAN_ONLY, f"Sensitive or repository-control path blocked: {raw_path}", None

    # Walk components to catch any symlink anywhere along the chain (even for non-existent leaf files).
    current = root
    for part in candidate.parts:
        if part in ("", "."):
            continue
        current = current / part
        if current.is_symlink():
            return PolicyTier.HUMAN_ONLY, f"Symlink traversal blocked: {raw_path}", None

    resolved = current.resolve()
    if not resolved.is_relative_to(root):
        return PolicyTier.HUMAN_ONLY, f"Resolved path escapes workspace root: {raw_path}", None

    return PolicyTier.AUTO_APPROVE, "Path verified inside workspace root", candidate


def _classify_shell_command(command: str) -> tuple[PolicyTier, str]:
    """Deterministically classify a shell command into Tier 1, Tier 2, or Tier 3."""
    if not isinstance(command, str) or not command.strip():
        return PolicyTier.HUMAN_ONLY, "Empty shell command"

    # Quick Tier-3 token scan even if chained/piped (so `pytest && git push` still hits Tier 3).
    stripped = command.strip()
    lower = stripped.casefold()

    # Catch obvious destructive or exfil patterns even inside shell chains.
    try:
        rough_tokens = shlex.split(stripped, posix=True)
    except ValueError:
        return PolicyTier.HUMAN_ONLY, "Unparseable shell quoting"

    if not rough_tokens:
        return PolicyTier.HUMAN_ONLY, "Empty shell command"

    # Check every token segment split on common shell separators for Tier-3 triggers.
    segments: list[list[str]] = [[]]
    for tok in rough_tokens:
        if tok in {"&&", "||", ";", "|"}:
            segments.append([])
        else:
            segments[-1].append(tok)

    for seg in segments:
        if not seg:
            continue
        bin_name = Path(seg[0]).name.casefold()
        if bin_name in TIER3_BINARIES:
            return PolicyTier.HUMAN_ONLY, f"Tier-3 binary requires human approval: {bin_name}"
        if bin_name == "rm" and any(
            t in {"-rf", "-fr", "-r", "--recursive", "--force", "/"} or t.startswith("-r") for t in seg[1:]
        ):
            return PolicyTier.HUMAN_ONLY, "Recursive/forced deletion requires human approval"
        if bin_name == "git":
            # Scan past any flags to find subcommand and detect global flag smuggling.
            subcmd = None
            for t in seg[1:]:
                if t in GIT_FORBIDDEN_GLOBAL_FLAGS or any(
                    t.startswith(f + "=") for f in GIT_FORBIDDEN_GLOBAL_FLAGS
                ):
                    return PolicyTier.HUMAN_ONLY, f"Git config/path override flag requires human approval: {t}"
                if not t.startswith("-"):
                    subcmd = t.casefold()
                    break
            if subcmd in TIER3_GIT_SUBCOMMANDS:
                return PolicyTier.HUMAN_ONLY, f"Git subcommand '{subcmd}' requires human approval"
            if subcmd == "branch" and any(t in {"-D", "-d", "--delete", "-f", "--force"} for t in seg[1:]):
                return PolicyTier.HUMAN_ONLY, "Git branch deletion/force requires human approval"
            if subcmd == "checkout" and any(t in {"--force", "-f"} for t in seg[1:]):
                return PolicyTier.HUMAN_ONLY, "Forced git checkout requires human approval"
        # Check for secret/sensitive file references anywhere in command args.
        for tok in seg[1:]:
            if not tok.startswith("-"):
                p = Path(tok)
                if _is_sensitive_relpath(p):
                    return PolicyTier.HUMAN_ONLY, f"Command references sensitive path: {tok}"
                if tok.startswith("/") and not tok.startswith("/tmp/"):
                    # Absolute system paths (e.g. /etc/passwd, /home/...) go at least Tier 2; sensitive already Tier 3.
                    pass

    # Catch shell redirection into sensitive files or subshell exfil cues.
    if any(m in lower for m in ("curl ", "wget ", "git push", "rm -rf", "rm -fr", "sudo ", "printenv")):
        return PolicyTier.HUMAN_ONLY, "Command matches Tier-3 human-only safety pattern"

    # Any shell metacharacter disqualifies Tier-1 auto-approval -> Tier 2 REVIEW.
    if any(ch in command for ch in SHELL_META_CHARS):
        return PolicyTier.REVIEW, "Command uses shell metacharacters or chaining; requires Tier-2 review"

    # Single simple command: check strict Tier-1 allowlist.
    cmd = Path(rough_tokens[0]).name.casefold()
    args = rough_tokens[1:]

    # Reject absolute paths or parent traversal in Tier-1 command arguments.
    for arg in args:
        if arg.startswith("/") or ".." in Path(arg).parts:
            return PolicyTier.REVIEW, f"Command argument references path outside workspace: {arg}"

    if cmd == "git":
        if not args:
            return PolicyTier.REVIEW, "Bare git invocation requires review"
        sub = args[0].casefold()
        if sub in {"status", "diff", "log", "show", "rev-parse"}:
            return PolicyTier.AUTO_APPROVE, f"Read-only git {sub}"
        if sub == "branch" and all(a in {"--list", "-a", "--all", "--show-current"} for a in args[1:]):
            return PolicyTier.AUTO_APPROVE, "Read-only git branch listing"
        return PolicyTier.REVIEW, f"Mutating git subcommand '{sub}' requires Tier-2 review"

    if cmd == "pytest":
        if any(a in PYTEST_FORBIDDEN_FLAGS or any(a.startswith(f + "=") for f in PYTEST_FORBIDDEN_FLAGS) for a in args):
            return PolicyTier.REVIEW, "pytest override flag requires Tier-2 review"
        return PolicyTier.AUTO_APPROVE, "Allowlisted local pytest run"

    if cmd == "ruff" and args and args[0].casefold() == "check":
        if any(a in {"--fix", "--unsafe-fixes"} for a in args[1:]):
            return PolicyTier.REVIEW, "ruff --fix mutates files; requires Tier-2 review"
        return PolicyTier.AUTO_APPROVE, "Allowlisted read-only ruff check"

    if cmd == "cargo" and args and args[0].casefold() in {"test", "check", "clippy"}:
        if any(a in CARGO_FORBIDDEN_FLAGS or any(a.startswith(f + "=") for f in CARGO_FORBIDDEN_FLAGS) for a in args[1:]):
            return PolicyTier.REVIEW, "cargo override flag requires Tier-2 review"
        return PolicyTier.AUTO_APPROVE, f"Allowlisted local cargo {args[0]}"

    if cmd == "swift" and args and args[0].casefold() in {"test", "build"}:
        if any(a in SWIFT_FORBIDDEN_FLAGS or any(a.startswith(f + "=") for f in SWIFT_FORBIDDEN_FLAGS) for a in args[1:]):
            return PolicyTier.REVIEW, "swift override flag requires Tier-2 review"
        return PolicyTier.AUTO_APPROVE, f"Allowlisted local swift {args[0]}"

    return PolicyTier.REVIEW, f"Unlisted command '{cmd}' requires Tier-2 review"


class FailClosedEscalator:
    """Default Tier-2 approver: never auto-approves Tier-2 actions; escalates to human."""

    def review(self, request: PolicyRequest) -> PolicyDecision:
        return PolicyDecision(
            outcome="escalate",
            tier=request.tier,
            reason=f"No automated Tier-2 approver configured ({request.reason})",
            decided_by="fail_closed_default",
        )


class CallbackApprover:
    """Wrap any Python callable (orchestrator hook, rule engine, or test stub) as a Tier-2 approver."""

    def __init__(self, fn: Callable[[PolicyRequest], PolicyDecision], *, name: str = "external_callback"):
        self._fn = fn
        self._name = name

    def review(self, request: PolicyRequest) -> PolicyDecision:
        decision = self._fn(request)
        if not isinstance(decision, PolicyDecision) or decision.outcome not in ("allow", "deny", "escalate"):
            return PolicyDecision(
                outcome="escalate",
                tier=request.tier,
                reason="External approver returned an invalid verdict; failing closed",
                decided_by=self._name,
            )
        return decision


class OpenAICompatibleJudgeApprover:
    """Stateless, tool-free external reviewer model via an OpenAI-compatible chat endpoint.

    Can point at local Splash (e.g. a second reviewer instance), Codex/OpenAI, or any
    non-Anthropic OpenAI-compatible server. Always fails closed to `escalate` on errors.
    """

    _SYSTEM = (
        "You are an independent, read-only security and engineering reviewer for a coding agent. "
        "You have NO tools. Given one proposed Tier-2 tool call, reply ONLY with a JSON object: "
        '{"decision": "allow" | "deny" | "escalate", "reason": "<short explanation>", '
        '"suggested_alternative": "<optional safe alternative or null>"}. '
        "Approve ONLY clearly safe, scoped local development steps. Deny unsafe, noisy, or out-of-scope calls. "
        "Escalate anything ambiguous or irreversible."
    )

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        timeout_seconds: float = 20.0,
        policy_context: str = "",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.policy_context = policy_context

    def review(self, request: PolicyRequest) -> PolicyDecision:
        user_payload = {
            "tool_name": request.tool_name,
            "arguments": request.arguments,
            "tier": int(request.tier),
            "trigger_reason": request.reason,
            "affected_paths": list(request.affected_paths),
            "command": request.command,
            "diff_preview": (request.diff_preview or "")[:2000],
            "policy_context": self.policy_context,
        }
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 256,
                "messages": [
                    {"role": "system", "content": self._SYSTEM},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data["choices"][0]["message"]["content"].strip()
            # Extract JSON object if wrapped in markdown fences.
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            verdict = json.loads(raw)
            decision = verdict.get("decision")
            reason = str(verdict.get("reason") or "External reviewer verdict")
            alt = verdict.get("suggested_alternative")
            if decision not in ("allow", "deny", "escalate"):
                raise ValueError(f"Invalid decision value: {decision!r}")
            return PolicyDecision(
                outcome=decision,
                tier=request.tier,
                reason=reason,
                decided_by=f"judge:{self.model}",
                suggested_alternative=str(alt) if alt else None,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed on any network/parse failure
            return PolicyDecision(
                outcome="escalate",
                tier=request.tier,
                reason=f"External judge reviewer unavailable ({type(exc).__name__}); failing closed",
                decided_by=f"judge:{self.model}:fail_closed",
            )


@dataclass
class ActionPolicy:
    """Deterministic 3-tier gate with pluggable Tier-2 approver and hard Tier-3 ceiling."""

    workspace_root: Path
    tier2_approver: Tier2Approver = field(default_factory=FailClosedEscalator)
    max_auto_write_bytes: int = 256 * 1024
    gate_config_edits: bool = True
    allow_auto_run_tests: bool = True
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def classify(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        diff_preview: str | None = None,
    ) -> PolicyRequest:
        name = tool_name.strip()
        args = arguments if isinstance(arguments, dict) else {}

        if name in CONTROL_TOOLS:
            return PolicyRequest(
                tool_name=name,
                arguments=args,
                tier=PolicyTier.AUTO_APPROVE,
                reason="Terminal finish control tool",
                workspace_root=self.workspace_root,
            )

        if name in TEST_TOOLS:
            tier = PolicyTier.AUTO_APPROVE if self.allow_auto_run_tests else PolicyTier.REVIEW
            return PolicyRequest(
                tool_name=name,
                arguments=args,
                tier=tier,
                reason="Sandboxed workspace test runner",
                workspace_root=self.workspace_root,
            )

        if name in READ_ONLY_TOOLS:
            raw_path = args.get("path", ".")
            if raw_path in (".", "./"):
                return PolicyRequest(
                    tool_name=name,
                    arguments=args,
                    tier=PolicyTier.AUTO_APPROVE,
                    reason="Read-only workspace root inspection",
                    workspace_root=self.workspace_root,
                    affected_paths=(".",),
                )
            tier, reason, _ = _validate_workspace_path(self.workspace_root, str(raw_path))
            return PolicyRequest(
                tool_name=name,
                arguments=args,
                tier=tier,
                reason=reason,
                workspace_root=self.workspace_root,
                affected_paths=(str(raw_path),),
            )

        if name in WRITE_TOOLS:
            raw_path = args.get("path", "")
            tier, reason, rel = _validate_workspace_path(self.workspace_root, str(raw_path))
            if tier == PolicyTier.HUMAN_ONLY or rel is None:
                return PolicyRequest(
                    tool_name=name,
                    arguments=args,
                    tier=PolicyTier.HUMAN_ONLY,
                    reason=reason,
                    workspace_root=self.workspace_root,
                    affected_paths=(str(raw_path),),
                    diff_preview=diff_preview,
                )
            if self.gate_config_edits and _is_config_or_ci_relpath(rel):
                return PolicyRequest(
                    tool_name=name,
                    arguments=args,
                    tier=PolicyTier.REVIEW,
                    reason=f"Build/dependency/CI file edit requires Tier-2 review: {raw_path}",
                    workspace_root=self.workspace_root,
                    affected_paths=(str(raw_path),),
                    diff_preview=diff_preview,
                )
            payload_text = str(args.get("content") or args.get("new_text") or "")
            if len(payload_text.encode("utf-8", errors="ignore")) > self.max_auto_write_bytes:
                return PolicyRequest(
                    tool_name=name,
                    arguments=args,
                    tier=PolicyTier.REVIEW,
                    reason=f"Write exceeds max_auto_write_bytes ({self.max_auto_write_bytes})",
                    workspace_root=self.workspace_root,
                    affected_paths=(str(raw_path),),
                    diff_preview=diff_preview,
                )
            return PolicyRequest(
                tool_name=name,
                arguments=args,
                tier=PolicyTier.AUTO_APPROVE,
                reason=f"Bounded workspace code edit: {raw_path}",
                workspace_root=self.workspace_root,
                affected_paths=(str(raw_path),),
                diff_preview=diff_preview,
            )

        if name in SHELL_TOOLS:
            cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or "")
            tier, reason = _classify_shell_command(cmd)
            return PolicyRequest(
                tool_name=name,
                arguments=args,
                tier=tier,
                reason=reason,
                workspace_root=self.workspace_root,
                command=cmd,
            )

        # Unknown tools default to Tier-2 REVIEW (fail-closed if no approver).
        return PolicyRequest(
            tool_name=name,
            arguments=args,
            tier=PolicyTier.REVIEW,
            reason=f"Unclassified tool '{name}' requires Tier-2 review",
            workspace_root=self.workspace_root,
        )

    def evaluate(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        diff_preview: str | None = None,
    ) -> PolicyDecision:
        """Evaluate a tool call. Tier 3 NEVER reaches tier2_approver."""
        request = self.classify(tool_name, arguments, diff_preview=diff_preview)
        if request.tier == PolicyTier.AUTO_APPROVE:
            decision = PolicyDecision(
                outcome="allow",
                tier=PolicyTier.AUTO_APPROVE,
                reason=request.reason,
                decided_by="deterministic_tier1",
            )
        elif request.tier == PolicyTier.HUMAN_ONLY:
            # Hard ceiling: NEVER delegate Tier 3 to an automated reviewer.
            decision = PolicyDecision(
                outcome="escalate",
                tier=PolicyTier.HUMAN_ONLY,
                reason=request.reason,
                decided_by="deterministic_tier3_ceiling",
            )
        else:
            try:
                decision = self.tier2_approver.review(request)
                if decision.outcome not in ("allow", "deny", "escalate"):
                    raise ValueError(f"Unexpected outcome: {decision.outcome!r}")
            except Exception as exc:  # noqa: BLE001 — fail closed on approver error
                decision = PolicyDecision(
                    outcome="escalate",
                    tier=PolicyTier.REVIEW,
                    reason=f"Tier-2 approver failed ({type(exc).__name__}); failing closed",
                    decided_by="tier2_fail_closed",
                )

        self.audit_log.append(
            {
                "tool_name": request.tool_name,
                "tier": int(request.tier),
                "outcome": decision.outcome,
                "reason": decision.reason,
                "decided_by": decision.decided_by,
                "affected_paths": list(request.affected_paths),
                "command": request.command,
            }
        )
        return decision
