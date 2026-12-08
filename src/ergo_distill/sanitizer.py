"""Offline redaction. Findings contain counts only, never matched content."""

import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass


class SensitiveContentError(ValueError):
    """Output cannot be released."""


@dataclass(frozen=True)
class SanitizeConfig:
    blocklist: tuple[str, ...] = ()
    blocklist_regexes: tuple[str, ...] = ()
    fail_closed: bool = True
    include_entropy: bool = True
    include_emails: bool = True


@dataclass(frozen=True)
class SanitizeFinding:
    kind: str
    count: int


@dataclass(frozen=True)
class SanitizeReport:
    findings: tuple[SanitizeFinding, ...]


_RULES = {
    "PRIVATE_KEY": r"-----BEGIN ([A-Z0-9 ]*PRIVATE KEY)-----[\s\S]*?(?:-----END \1-----|\Z)",
    "AUTH": (
        r"(?i)\b(?:Bearer[ \t]+[A-Za-z0-9._~+/=:-]+"
        r"|Authorization:[ \t]*Basic[ \t]+\S+"
        r"|Basic[ \t]+(?=[A-Za-z0-9+/=]{8,}(?![A-Za-z0-9._~+/=:-]))(?=[A-Za-z0-9+/=]*(?:(?-i:[A-Z])|[0-9+/=]))[A-Za-z0-9+/=]{8,}"
        r"|Basic[ \t]+[^\s:]+:[^\s:]+)"
    ),
    "AWS_KEY": r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "TOKEN": (
        r"(?<![A-Za-z0-9_-])(?:gh[pousr]_|github_pat_|glpat-|hf_|sk-(?:proj-|svcacct-)?|"
        r"xox[baprs]-|[sr]k_(?:live|test)_)[A-Za-z0-9_-]{8,}"
    ),
    "JWT": r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*",
    "EMAIL": r"(?<![\w.%+'-])[\w.%+'-]+@[\w.-]+\.[A-Za-z]{2,}",
    "IP": r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w.])",
    "HOME": r"/(?:Users|home)/[^/\s'\"<>:]+",
}
_PATTERNS = {key: re.compile(value) for key, value in _RULES.items()}
_ASSIGN = re.compile(
    r"(?m)^(?P<prefix>[ \t]*(?:export[ \t]+)?(?P<key>[A-Za-z_]\w*)[ \t]*=[ \t]*)"
    r"""(?P<value>"(?:\\[\s\S]|[^"\\])*(?:"|\Z)|'(?:[^'])*(?:'|\Z)|[^\r\n]+)"""
)
_SECRET_NAME = re.compile(
    r"(?i)secret|passw(?:or)?d|token|api_?key|access_?key|auth_?key|signing_?key|credential|private_?key"
)
_ENTROPY = re.compile(r"(?<![\w+/-])[A-Za-z0-9_+/-]{32,}={0,2}(?![\w+/-])")
_HASH_CONTEXT = re.compile(
    r"(?i)\b(?:commit|sha|revision|sha1|sha256|sha384|sha512|integrity|checksum)"
    r"""[ "'\t:=(-]*$"""
)
_UUID = re.compile(r"(?i)[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}")
_MARKER = re.compile(r"<(?:USER_HOME|REDACTED_[A-Z_]+)>")


def _scan(text, config, dotenv=False):
    # Match the original text so a partial custom match cannot hide a longer secret.
    spans = []

    def add(start, end, kind):
        if start < end:
            spans.append((start, end, kind))

    for literal in set(config.blocklist):
        if literal:
            for match in re.finditer(re.escape(literal), text):
                add(*match.span(), "CUSTOM")
    for pattern in config.blocklist_regexes:
        for match in re.finditer(pattern, text):
            add(*match.span(), "CUSTOM")
    for kind, pattern in _PATTERNS.items():
        if kind == "EMAIL" and not config.include_emails:
            continue
        for match in pattern.finditer(text):
            add(*match.span(), kind)

    for m in _ASSIGN.finditer(text):
        raw = m["value"]
        if not raw.startswith(('"', "'")):
            raw = re.split(r"[ \t]+#", raw, maxsplit=1)[0]
        value = raw.strip()
        if not (dotenv or _SECRET_NAME.search(m["key"])):
            continue
        if value and not _MARKER.fullmatch(value.strip("\"'")):
            if (
                not dotenv
                and not _SECRET_NAME.search(m["key"])
                and (_UUID.fullmatch(value) or _HASH_CONTEXT.fullmatch(m["key"] + "="))
            ):
                continue
            add(m.start("value"), m.start("value") + len(raw.rstrip()), "SECRET")

    for m in _ENTROPY.finditer(text) if config.include_entropy else ():
        token = m[0]
        prefix = text[max(0, m.start() - 80) : m.start()]
        if _UUID.fullmatch(token):
            continue
        if (
            token == token.lower()
            and token.count("/") >= 2
            and (
                max(len(seg) for seg in token.split("/")) < 32
                or re.fullmatch(
                    r"(?:target/(?:debug|release)/(?:build|deps)/)[a-z0-9_/-]+-[0-9a-f]{16}",
                    token,
                )
            )
        ):
            continue
        if (
            _HASH_CONTEXT.search(prefix)
            and re.fullmatch(r"(?i)[a-f0-9]+", token)
            and len(token) in (40, 64, 96, 128)
        ):
            continue
        if re.fullmatch(
            r"(?:sha256-[A-Za-z0-9+/]{43}=|sha384-[A-Za-z0-9+/]{64}|sha512-[A-Za-z0-9+/]{86}==)",
            token,
        ):
            continue
        freq = Counter(token)
        bits = -sum(n / len(token) * math.log2(n / len(token)) for n in freq.values())
        threshold = 3.4 if re.fullmatch(r"(?i)[a-f0-9]+", token) else 4.4
        if bits >= threshold:
            add(*m.span(), "SECRET")

    merged = []
    for start, end, kind in sorted(spans, key=lambda s: (s[0], -s[1], s[2] == "SECRET", s[2])):
        if merged and start < merged[-1][1]:
            prev, stop, prev_kind = merged[-1]
            merged[-1] = (prev, max(stop, end), prev_kind)
        else:
            merged.append((start, end, kind))
    parts = []
    pos = 0
    counts = Counter()
    for start, end, kind in merged:
        parts.extend((text[pos:start], "<USER_HOME>" if kind == "HOME" else f"<REDACTED_{kind}>"))
        counts[kind] += 1
        pos = end
    parts.append(text[pos:])
    return "".join(parts), counts


def assert_clean(text: str, config: SanitizeConfig = SanitizeConfig()) -> None:
    _, counts = _scan(text, config)
    if counts:
        raise SensitiveContentError("Residual sensitive content: " + ", ".join(sorted(counts)))


def _report(counts):
    return SanitizeReport(tuple(SanitizeFinding(k, n) for k, n in sorted(counts.items())))


def sanitize_text(
    text: str, config: SanitizeConfig = SanitizeConfig()
) -> tuple[str, SanitizeReport]:
    result, counts = _scan(text, config)
    if config.fail_closed:
        assert_clean(result, config)
    return result, _report(counts)


def sanitize_files(
    files_dict: Mapping[str, str], config: SanitizeConfig = SanitizeConfig()
) -> tuple[dict[str, str], SanitizeReport]:
    files = {}
    total = Counter()
    for path, content in files_dict.items():
        name, path_counts = _scan(path, config)
        filename = path.rsplit("/", 1)[-1]
        dotenv = filename == ".env" or filename.startswith(".env.")
        value, counts = _scan(content, config, dotenv)
        if config.fail_closed:
            assert_clean(name, config)
            _, remaining = _scan(value, config, dotenv)
            if remaining:
                raise SensitiveContentError("Residual sensitive file content")
        if name in files:
            raise SensitiveContentError("Redacted filenames collide")
        files[name] = value
        total.update(path_counts)
        total.update(counts)
    return files, _report(total)
