"""CLI tests for T12 model and prompt registry commands."""

from __future__ import annotations

import json
from io import StringIO
from typing import TYPE_CHECKING, cast

from agentbench.cli import build_parser, main
from agentbench.model_contract import GenerationSettings, ModelDescriptor
from agentbench.model_registry import ModelProbeResult

if TYPE_CHECKING:
    from pathlib import Path


MODEL_DIGEST = "a" * 64


class CliProbe:
    """Deterministic provider-neutral CLI model probe."""

    def __init__(self) -> None:
        """Initialize observable call accounting."""
        self.calls = 0

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Return the requested exact model identity."""
        self.calls += 1
        return ModelProbeResult(
            ModelDescriptor.normalize(
                provider=provider,
                model_id=model_id,
                digest=f"sha256:{MODEL_DIGEST}",
            ),
            GenerationSettings.create(seed=11),
        )


class FailingCliProbe:
    """Probe that proves CLI error redaction."""

    def probe(self, provider: str, model_id: str) -> ModelProbeResult:
        """Raise provider text that must not reach output."""
        del provider, model_id
        message = "provider-secret-cli"
        raise RuntimeError(message)


def invoke(
    argv: list[str],
    *,
    probe: CliProbe | FailingCliProbe | None = None,
    stdin_text: str = "",
) -> tuple[int, str, str]:
    """Run the dependency-injected CLI and capture streams."""
    stdout = StringIO()
    stderr = StringIO()
    status = main(
        argv,
        stdin=StringIO(stdin_text),
        stdout=stdout,
        stderr=stderr,
        model_probe=probe,
    )
    return status, stdout.getvalue(), stderr.getvalue()


def test_parser_exposes_all_model_and_prompt_commands(tmp_path: Path) -> None:
    """The planned T12 command surface is available from the root parser."""
    parser = build_parser()
    registry = str(tmp_path)
    cases = (
        ["model", "probe", "--provider", "local", "--model-id", "m"],
        [
            "model",
            "register",
            "--registry",
            registry,
            "--provider",
            "local",
            "--model-id",
            "m",
        ],
        ["model", "list", "--registry", registry],
        [
            "prompt",
            "add",
            "--registry",
            registry,
            "--prompt-id",
            "common",
            "--version",
            "1.0.0",
            "--content",
            "-",
        ],
        ["prompt", "list", "--registry", registry],
        ["prompt", "show", "--registry", registry, "a" * 64],
        [
            "prompt",
            "activate",
            "--registry",
            registry,
            "--prompt-id",
            "common",
            "a" * 64,
        ],
        [
            "prompt",
            "rollback",
            "--registry",
            registry,
            "--prompt-id",
            "common",
        ],
    )

    assert all(parser.parse_args(case).command in {"model", "prompt"} for case in cases)


def test_model_probe_register_and_list_are_machine_reproducible(tmp_path: Path) -> None:
    """Probe is read-only; register persists the same canonical record."""
    probe = CliProbe()
    probe_args = [
        "model",
        "probe",
        "--provider",
        "local",
        "--model-id",
        "model-a",
    ]
    status, output, errors = invoke(probe_args, probe=probe)
    probed = json.loads(output)

    assert status == 0
    assert errors == ""
    assert probed["descriptor"]["model_id"] == "model-a"
    assert probe.calls == 1

    register_args = [
        "model",
        "register",
        "--registry",
        str(tmp_path),
        "--provider",
        "local",
        "--model-id",
        "model-a",
    ]
    status, output, errors = invoke(register_args, probe=probe)
    registered = json.loads(output)
    assert status == 0
    assert errors == ""
    assert registered == probed

    status, output, _ = invoke(["model", "list", "--registry", str(tmp_path)])
    assert status == 0
    assert json.loads(output) == {"models": [registered]}


def test_model_cli_fails_stably_without_probe_and_redacts_provider_errors() -> None:
    """An unavailable/raising provider produces only stable registry codes."""
    args = [
        "model",
        "probe",
        "--provider",
        "local",
        "--model-id",
        "model-a",
    ]
    status, output, _ = invoke(args)
    assert status == 2
    assert json.loads(output) == {"error": "registry.model_probe_unavailable"}

    status, output, errors = invoke(args, probe=FailingCliProbe())
    assert status == 2
    assert errors == ""
    assert json.loads(output) == {"error": "registry.model_probe_failed"}
    assert "provider-secret" not in output


def _add_prompt(
    root: Path,
    version: str,
    content: str,
) -> dict[str, object]:
    status, output, errors = invoke(
        [
            "prompt",
            "add",
            "--registry",
            str(root),
            "--prompt-id",
            "common",
            "--version",
            version,
            "--content",
            "-",
        ],
        stdin_text=content,
    )
    assert status == 0
    assert errors == ""
    decoded = json.loads(output)
    assert type(decoded) is dict
    return cast("dict[str, object]", decoded)


def test_prompt_cli_full_lifecycle_preserves_content_history(tmp_path: Path) -> None:
    """Add/list/show/activate/rollback operate on exact immutable IDs."""
    first = _add_prompt(tmp_path, "1.0.0", "first")
    second = _add_prompt(tmp_path, "1.0.1", "second")
    first_id = str(first["prompt_version_id"])
    second_id = str(second["prompt_version_id"])

    status, output, _ = invoke(
        ["prompt", "list", "--registry", str(tmp_path), "--prompt-id", "common"]
    )
    listed = json.loads(output)
    assert status == 0
    assert [item["prompt_version_id"] for item in listed["prompts"]] == [
        first_id,
        second_id,
    ]
    assert "content" not in output

    status, output, _ = invoke(
        ["prompt", "show", "--registry", str(tmp_path), second_id]
    )
    assert status == 0
    assert json.loads(output)["prompt"]["content"] == "second"

    for prompt_version_id in (first_id, second_id):
        status, _, _ = invoke(
            [
                "prompt",
                "activate",
                "--registry",
                str(tmp_path),
                "--prompt-id",
                "common",
                prompt_version_id,
            ]
        )
        assert status == 0

    status, output, _ = invoke(
        [
            "prompt",
            "rollback",
            "--registry",
            str(tmp_path),
            "--prompt-id",
            "common",
        ]
    )
    rolled_back = json.loads(output)
    assert status == 0
    assert rolled_back["action"] == "rollback"
    assert rolled_back["prompt_version_id"] == first_id
    assert rolled_back["sequence"] == 3


def test_prompt_cli_rejects_version_fork_and_unreadable_content(tmp_path: Path) -> None:
    """Semantic version reuse and I/O failure have stable separate statuses."""
    _add_prompt(tmp_path, "1.0.0", "first")
    status, output, _ = invoke(
        [
            "prompt",
            "add",
            "--registry",
            str(tmp_path),
            "--prompt-id",
            "common",
            "--version",
            "1.0.0",
            "--content",
            "-",
        ],
        stdin_text="different",
    )
    assert status == 2
    assert json.loads(output) == {"error": "registry.immutable_conflict"}

    status, output, errors = invoke(
        [
            "prompt",
            "add",
            "--registry",
            str(tmp_path),
            "--prompt-id",
            "common",
            "--version",
            "1.0.1",
            "--content",
            str(tmp_path / "missing.txt"),
        ]
    )
    assert status == 1
    assert json.loads(output) == {"error": "registry.invalid_input"}
    assert errors == "agentbench: registry input or output could not be accessed\n"
