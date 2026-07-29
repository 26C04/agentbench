"""Value-safe normalization for browser pytest JUnit reports."""
# ruff: noqa: C901, PLR0912

from __future__ import annotations

from typing import TYPE_CHECKING, Final
from xml.etree import ElementTree as ET

from agentbench.ci_artifacts import (
    CiArtifactError,
    read_bounded_file,
    write_exclusive_file,
)

if TYPE_CHECKING:
    from pathlib import Path

_JUNIT_MAX_BYTES: Final[int] = 4_194_304
_SANITIZED_JUNIT_MAX_BYTES: Final[int] = 1_048_576
_MAX_TEST_CASES: Final[int] = 10_000


class JunitSanitizationError(ValueError):
    """Reject malformed or oversized raw test output without reflecting values."""


def _tag_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def sanitize_junit_report(
    source: Path,
    target: Path,
) -> None:
    """Write only stable case identities/statuses and discard all raw text."""
    try:
        content = read_bounded_file(source, max_bytes=_JUNIT_MAX_BYTES)
    except CiArtifactError as error:
        msg = "invalid JUnit report"
        raise JunitSanitizationError(msg) from error
    try:
        root = ET.fromstring(content)  # noqa: S314
    except ET.ParseError as error:
        msg = "invalid JUnit report"
        raise JunitSanitizationError(msg) from error
    if _tag_name(root.tag) not in {"testsuite", "testsuites"}:
        msg = "invalid JUnit report"
        raise JunitSanitizationError(msg)

    statuses: list[str] = []
    for case in root.iter():
        if _tag_name(case.tag) != "testcase":
            continue
        if len(statuses) >= _MAX_TEST_CASES:
            msg = "invalid JUnit report"
            raise JunitSanitizationError(msg)
        child_tags = tuple(_tag_name(child.tag) for child in case)
        terminal_tags = tuple(
            tag for tag in child_tags if tag in {"error", "failure", "skipped"}
        )
        if len(terminal_tags) > 1:
            msg = "invalid JUnit report"
            raise JunitSanitizationError(msg)
        status = (
            "error"
            if terminal_tags == ("error",)
            else "failed"
            if terminal_tags == ("failure",)
            else "skipped"
            if terminal_tags == ("skipped",)
            else "passed"
        )
        statuses.append(status)

    failures = statuses.count("failed")
    errors = statuses.count("error")
    skipped = statuses.count("skipped")
    attributes = (
        f'tests="{len(statuses)}" failures="{failures}" '
        f'errors="{errors}" skipped="{skipped}"'
    )
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<testsuites {attributes}>",
        f'  <testsuite name="agentbench-browser" {attributes}>',
    ]
    for index, status in enumerate(statuses, start=1):
        case_prefix = (
            f'    <testcase classname="agentbench.browser" name="case-{index:04d}"'
        )
        if status == "passed":
            lines.append(f"{case_prefix} />")
        elif status == "skipped":
            lines.extend((f"{case_prefix}>", "      <skipped />", "    </testcase>"))
        elif status == "failed":
            lines.extend(
                (
                    f"{case_prefix}>",
                    '      <failure type="browser-test-failure" />',
                    "    </testcase>",
                )
            )
        else:
            lines.extend(
                (
                    f"{case_prefix}>",
                    '      <error type="browser-test-error" />',
                    "    </testcase>",
                )
            )
    lines.extend(("  </testsuite>", "</testsuites>", ""))
    output = "\n".join(lines).encode("ascii")
    try:
        write_exclusive_file(
            target,
            output,
            max_bytes=_SANITIZED_JUNIT_MAX_BYTES,
        )
    except (CiArtifactError, FileExistsError) as error:
        msg = "invalid JUnit report"
        raise JunitSanitizationError(msg) from error


__all__ = ["JunitSanitizationError", "sanitize_junit_report"]
