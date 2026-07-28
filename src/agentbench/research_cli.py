"""CLI parser and handlers for model and prompt registry operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

from agentbench.agent_contract import AgentContractError, PublicPrompt
from agentbench.model_registry import ModelProbe, ModelRegistry, probe_model
from agentbench.prompt_registry import PromptRegistry
from agentbench.registry_storage import RegistryError, RegistryErrorCode

if TYPE_CHECKING:
    import argparse
    from typing import TextIO


REGISTRY_INPUT_FAILED = 1
REGISTRY_VALIDATION_FAILED = 2


def add_research_registry_parsers(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add T12 model and prompt registry commands."""
    model_parser = commands.add_parser(
        "model",
        help="Probe and register immutable model/settings identities.",
    )
    model_commands = model_parser.add_subparsers(
        dest="model_command",
        required=True,
    )
    probe_parser = model_commands.add_parser(
        "probe",
        help="Probe one model through the configured provider adapter.",
    )
    _add_model_identity(probe_parser)
    register_parser = model_commands.add_parser(
        "register",
        help="Probe and persist one immutable model registration.",
    )
    _add_registry_root(register_parser)
    _add_model_identity(register_parser)
    list_models_parser = model_commands.add_parser(
        "list",
        help="List verified immutable model registrations.",
    )
    _add_registry_root(list_models_parser)

    prompt_parser = commands.add_parser(
        "prompt",
        help="Manage immutable prompt versions and activation history.",
    )
    prompt_commands = prompt_parser.add_subparsers(
        dest="prompt_command",
        required=True,
    )
    add_parser = prompt_commands.add_parser(
        "add",
        help="Add one content-addressed prompt version.",
    )
    _add_registry_root(add_parser)
    add_parser.add_argument("--prompt-id", required=True)
    add_parser.add_argument("--version", required=True)
    add_parser.add_argument(
        "--content",
        required=True,
        metavar="PATH",
        help="UTF-8 prompt file, or '-' for standard input.",
    )
    list_prompts_parser = prompt_commands.add_parser(
        "list",
        help="List prompt identities without rendering content.",
    )
    _add_registry_root(list_prompts_parser)
    list_prompts_parser.add_argument("--prompt-id")
    show_parser = prompt_commands.add_parser(
        "show",
        help="Show one exact immutable prompt version.",
    )
    _add_registry_root(show_parser)
    show_parser.add_argument("prompt_version_id")
    activate_parser = prompt_commands.add_parser(
        "activate",
        help="Append an activation for future runs.",
    )
    _add_registry_root(activate_parser)
    activate_parser.add_argument("--prompt-id", required=True)
    activate_parser.add_argument("prompt_version_id")
    rollback_parser = prompt_commands.add_parser(
        "rollback",
        help="Append an activation of the nearest prior prompt version.",
    )
    _add_registry_root(rollback_parser)
    rollback_parser.add_argument("--prompt-id", required=True)


def _add_registry_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="Research registry root.",
    )


def _add_model_identity(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model-id", required=True)


def _write_json(value: object, stdout: TextIO) -> None:
    stdout.write(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )


def _write_registry_error(
    error: RegistryError,
    stdout: TextIO,
    *,
    exit_code: int = REGISTRY_VALIDATION_FAILED,
) -> int:
    _write_json({"error": error.reason_code.value}, stdout)
    return exit_code


def handle_research_registry_command(
    arguments: argparse.Namespace,
    *,
    model_probe: ModelProbe | None,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Execute one T12 command with stable machine-readable output."""
    try:
        if arguments.command == "model":
            return _model_command(
                arguments,
                model_probe=model_probe,
                stdout=stdout,
            )
        if arguments.command == "prompt":
            return _prompt_command(
                arguments,
                stdin=stdin,
                stdout=stdout,
            )
    except RegistryError as error:
        return _write_registry_error(error, stdout)
    except OSError, UnicodeError:
        stderr.write("agentbench: registry input or output could not be accessed\n")
        return _write_registry_error(
            RegistryError(RegistryErrorCode.INVALID_INPUT),
            stdout,
            exit_code=REGISTRY_INPUT_FAILED,
        )
    raise RegistryError(RegistryErrorCode.INVALID_INPUT)


def _model_command(
    arguments: argparse.Namespace,
    *,
    model_probe: ModelProbe | None,
    stdout: TextIO,
) -> int:
    if arguments.model_command == "probe":
        registration = probe_model(
            model_probe,
            provider=str(arguments.provider),
            model_id=str(arguments.model_id),
        )
    elif arguments.model_command == "register":
        registration = ModelRegistry(arguments.registry).probe_and_register(
            model_probe,
            provider=str(arguments.provider),
            model_id=str(arguments.model_id),
        )
    else:
        registrations = ModelRegistry(arguments.registry).list()
        _write_json(
            {
                "models": [
                    registration.to_json_value() for registration in registrations
                ]
            },
            stdout,
        )
        return 0
    _write_json(registration.to_json_value(), stdout)
    return 0


def _prompt_command(
    arguments: argparse.Namespace,
    *,
    stdin: TextIO,
    stdout: TextIO,
) -> int:
    registry = PromptRegistry(arguments.registry)
    if arguments.prompt_command == "add":
        content_path = str(arguments.content)
        content = (
            stdin.read()
            if content_path == "-"
            else Path(content_path).read_text(encoding="utf-8")
        )
        try:
            prompt = PublicPrompt.create(
                prompt_id=str(arguments.prompt_id),
                version=str(arguments.version),
                content=content,
            )
        except AgentContractError:
            raise RegistryError(RegistryErrorCode.INVALID_INPUT) from None
        result: object = registry.add(prompt).to_json_value()
    elif arguments.prompt_command == "list":
        prompt_id = cast("str | None", arguments.prompt_id)
        result = {
            "prompts": [version.to_summary() for version in registry.list(prompt_id)]
        }
    elif arguments.prompt_command == "show":
        result = registry.get(str(arguments.prompt_version_id)).to_json_value()
    elif arguments.prompt_command == "activate":
        result = registry.activate(
            str(arguments.prompt_id),
            str(arguments.prompt_version_id),
        ).to_json_value()
    else:
        result = registry.rollback(str(arguments.prompt_id)).to_json_value()
    _write_json(result, stdout)
    return 0


__all__ = [
    "REGISTRY_INPUT_FAILED",
    "REGISTRY_VALIDATION_FAILED",
    "add_research_registry_parsers",
    "handle_research_registry_command",
]
