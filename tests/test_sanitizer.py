import pytest

from ergo_distill.sanitizer import (
    SanitizeConfig,
    SensitiveContentError,
    assert_clean,
    sanitize_files,
    sanitize_text,
)


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("AKIA" + "J" * 16, "AWS_KEY"),
        ("ASIA" + "K" * 16, "AWS_KEY"),
        *[
            (p + "example12345", "TOKEN")
            for p in ("ghp_", "github_pat_", "glpat-", "hf_", "sk-proj-", "xoxb-", "sk_live_")
        ],
        ("Bearer abc.123", "AUTH"),
        ("Basic YS5iOmMuZA==", "AUTH"),
        ("eyJabc.abcdefgh.abc", "JWT"),
        ("user+tag@example.test", "EMAIL"),
        ("100.64.12.99", "IP"),
        ("192.168.10.1", "IP"),
        ("-----BEGIN RSA PRIVATE KEY-----\nabc\ndef\n-----END RSA PRIVATE KEY-----", "PRIVATE_KEY"),
        ("-----BEGIN PRIVATE KEY-----\nunfinished", "PRIVATE_KEY"),
        ("9d88f9147cabe891bf802a1ca37d168b8161d547", "SECRET"),
        ("kp8rDd7quGvMGg2pJHo3n8Az9/FZW2Nrecfh", "SECRET"),
    ],
)
def test_redaction(value, kind):
    with pytest.raises(SensitiveContentError):
        assert_clean(value)
    result, report = sanitize_text(value)
    assert result == f"<REDACTED_{kind}>"
    assert report.findings[0].count == 1
    assert value not in repr(report)
    assert_clean(result)


def test_env_paths_and_files():
    files, _ = sanitize_files(
        {
            "/Users/example/app/.env.local": 'export SECRET="two\nlines"\nlower=weak\nKEY=one two # note'
        }
    )
    assert files == {
        "<USER_HOME>/app/.env.local": "export SECRET=<REDACTED_SECRET>\nlower=<REDACTED_SECRET>\nKEY=<REDACTED_SECRET> # note"
    }
    assert sanitize_text("/home/example/dev")[0] == "<USER_HOME>/dev"


def test_identifiers_and_integrity():
    sha = "9d88f9147cabe891bf802a1ca37d168b8161d547"
    sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    sample = (
        f"commit {sha}\n"
        f'checksum = "{sha256}"\n'
        f"UUID=7fb88a02-bbf7-4523-a131-81e49806f583\n"
        f"sha384-{'i/XA' * 16}"
    )
    assert sanitize_text(sample)[0] == sample
    assert sanitize_text(f'SECRET_CHECKSUM = "{sha256}"')[0] == "SECRET_CHECKSUM = <REDACTED_SECRET>"
    assert (
        sanitize_text('checksum = "kp8rDd7quGvMGg2pJHo3n8Az9/FZW2Nrecfh"')[0]
        == 'checksum = "<REDACTED_SECRET>"'
    )
    env_files, _ = sanitize_files({".env": f"checksum={sha256}"})
    assert env_files == {".env": "checksum=<REDACTED_SECRET>"}


def test_source_code_and_build_paths_not_false_positives():
    code = (
        "/// Basic usage:\n"
        "Restore basic functionality on 3.14 (#1329)\n"
        "SLG-0006-task-local-logger.md\n"
        "_OBJ_SETATTR = object.__setattr__\n"
        'NL = "\\n    "\n'
        "Running tests/flatten_ok.rs (target/debug/build/itertools/010603934432d784/out/flatten_ok-010603934432d784)\n"
        "Running tests/adaptors_no_collect.rs (target/debug/build/itertools/4c2286b8b87809fa/out/adaptors_no_collect-4c2286b8b87809fa)\n"
    )
    assert sanitize_text(code)[0] == code
    assert sanitize_text("Basic admin:hunter2")[0] == "<REDACTED_AUTH>"
    assert sanitize_text("Authorization: Basic lowercaseonly")[0] == "<REDACTED_AUTH>"
    assert sanitize_text("ACCESS_KEY = 'abc'")[0] == "ACCESS_KEY = <REDACTED_SECRET>"
    assert sanitize_text("a/b/kp8rDd7quGvMGg2pJHo3n8Az9FZW2Nrecfh")[0] == "<REDACTED_SECRET>"


def test_custom_overlap_and_fail_closed():
    cfg = SanitizeConfig(blocklist=("example", "CUSTOM"), blocklist_regexes=(r"org-\d+",))
    with pytest.raises(SensitiveContentError):
        sanitize_text("example org-77", cfg)
    cfg = SanitizeConfig(blocklist=("example",), blocklist_regexes=(r"org-\d+",))
    result, _ = sanitize_text("ghp_example12345 org-77", cfg)
    assert result == "<REDACTED_TOKEN> <REDACTED_CUSTOM>"
    assert (
        sanitize_text(
            "example", SanitizeConfig(blocklist=("example", "CUSTOM"), fail_closed=False)
        )[0]
        == "<REDACTED_CUSTOM>"
    )
