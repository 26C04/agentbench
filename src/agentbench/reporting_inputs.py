"""Strict file parsing for T17-owned candidate-selection inputs.

T15 owns result-snapshot loading and T16 owns execution. This module only
parses the immutable T12 inputs needed by ``select pick-best``.
"""

from __future__ import annotations

import json
import os
import stat
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from agentbench.agent_contract import (
    AgentContractError,
    AgentRunMetadata,
    ContractVersion,
    EpisodeBudget,
    PromptDescriptor,
)
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelContractError,
    ModelDescriptor,
)
from agentbench.registry_storage import (
    MAX_RECORD_BYTES,
    RegistryError,
    canonical_bytes,
    exact_object,
    parse_json_bytes,
)
from agentbench.reporting import ReportError, ReportIssueCode
from agentbench.research_tracks import (
    CandidateResultRecord,
    DatasetSplit,
    ExperimentCandidate,
    ExperimentManifest,
    MetricDirection,
    MetricValue,
    OptimizationEvidence,
    ResearchContractError,
    ResearchTrack,
    RunDefinition,
    SelectionCriterion,
    SelectionRule,
    budget_contract_id,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from agentbench.input_contract import JsonValue

_VERSION_PART_COUNT = 2
SELECTION_INPUT_SCHEMA_VERSION = 1
_MANIFEST_FIELDS = frozenset(
    {
        "budget",
        "budget_id",
        "candidates",
        "common_prompt_id",
        "dataset_fingerprint",
        "dataset_schema_version",
        "evaluation_split",
        "experiment_id",
        "manifest_id",
        "schema_version",
        "tool_contract_version",
        "track",
    }
)
_CANDIDATE_FIELDS = frozenset(
    {
        "candidate_id",
        "model_registration_id",
        "optimization_evidence",
        "prompt_override_id",
    }
)
_EVIDENCE_FIELDS = frozenset({"dataset_fingerprint", "split", "study_id"})
_RESULT_FIELDS = frozenset(
    {
        "candidate_id",
        "dataset_fingerprint",
        "eligible",
        "exclusion_reason",
        "experiment_manifest_id",
        "metrics",
        "run_definition_id",
        "track",
    }
)


def _invalid() -> ReportError:
    return ReportError(ReportIssueCode.INVALID_INPUT)


def _parse_canonical_object(raw: bytes) -> dict[str, object]:
    """Require the repository's unique UTF-8 JSON byte representation."""
    try:
        body = parse_json_bytes(raw)
        expected = canonical_bytes(cast("JsonValue", body))
    except RegistryError, TypeError, ValueError:
        raise _invalid() from None
    if raw != expected:
        raise _invalid()
    return body


def _object(value: object, fields: frozenset[str]) -> dict[str, object]:
    try:
        return exact_object(value, fields)
    except RegistryError:
        raise _invalid() from None


def _list(value: object) -> list[object]:
    if type(value) is not list:
        raise _invalid()
    return cast("list[object]", value)


def _string(value: object) -> str:
    if type(value) is not str:
        raise _invalid()
    return value


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return _string(value)


def _int(value: object) -> int:
    if type(value) is not int:
        raise _invalid()
    return value


def _float(value: object) -> float:
    if type(value) is not float:
        raise _invalid()
    return value


def _bool(value: object) -> bool:
    if type(value) is not bool:
        raise _invalid()
    return value


def _contract_version(value: object) -> ContractVersion:
    parts = _string(value).split(".")
    if (
        len(parts) != _VERSION_PART_COUNT
        or any(not part.isascii() or not part.isdecimal() for part in parts)
        or any(part != "0" and part.startswith("0") for part in parts)
    ):
        raise _invalid()
    try:
        return ContractVersion(int(parts[0]), int(parts[1]))
    except AgentContractError:
        raise _invalid() from None


def _enum_value[EnumT](enum_type: type[EnumT], value: object) -> EnumT:
    try:
        constructor = cast("Callable[[str], EnumT]", enum_type)
        return constructor(_string(value))
    except TypeError, ValueError:
        raise _invalid() from None


def _budget(value: object) -> EpisodeBudget:
    body = _object(value, frozenset({"limits", "schema_version"}))
    if _int(body["schema_version"]) != SELECTION_INPUT_SCHEMA_VERSION:
        raise _invalid()
    limits = _object(
        body["limits"],
        frozenset(
            {
                "max_consecutive_tool_errors",
                "max_elapsed_seconds",
                "max_failed_action_repeats",
                "max_tool_calls",
            }
        ),
    )
    try:
        return EpisodeBudget(
            max_tool_calls=_int(limits["max_tool_calls"]),
            max_elapsed_seconds=_float(limits["max_elapsed_seconds"]),
            max_consecutive_tool_errors=_int(limits["max_consecutive_tool_errors"]),
            max_failed_action_repeats=_int(limits["max_failed_action_repeats"]),
        )
    except AgentContractError:
        raise _invalid() from None


def _evidence(value: object) -> OptimizationEvidence:
    body = _object(value, _EVIDENCE_FIELDS)
    return OptimizationEvidence(
        study_id=_string(body["study_id"]),
        dataset_fingerprint=_string(body["dataset_fingerprint"]),
        split=_enum_value(DatasetSplit, body["split"]),
    )


def _candidate(value: object) -> ExperimentCandidate:
    body = _object(value, _CANDIDATE_FIELDS)
    return ExperimentCandidate(
        candidate_id=_string(body["candidate_id"]),
        model_registration_id=_string(body["model_registration_id"]),
        prompt_override_id=_optional_string(body["prompt_override_id"]),
        optimization_evidence=tuple(
            _evidence(item) for item in _list(body["optimization_evidence"])
        ),
    )


def parse_experiment_manifest(raw: bytes) -> ExperimentManifest:
    """Parse and revalidate one exact canonical T12 experiment manifest."""
    try:
        body = _object(_parse_canonical_object(raw), _MANIFEST_FIELDS)
        budget = _budget(body["budget"])
        manifest = ExperimentManifest(
            experiment_id=_string(body["experiment_id"]),
            track=_enum_value(ResearchTrack, body["track"]),
            common_prompt_id=_string(body["common_prompt_id"]),
            tool_contract_version=_contract_version(body["tool_contract_version"]),
            budget=budget,
            dataset_fingerprint=_string(body["dataset_fingerprint"]),
            dataset_schema_version=_int(body["dataset_schema_version"]),
            evaluation_split=_enum_value(DatasetSplit, body["evaluation_split"]),
            candidates=tuple(_candidate(item) for item in _list(body["candidates"])),
            manifest_id=_string(body["manifest_id"]),
            schema_version=_int(body["schema_version"]),
        )
        if (
            _string(body["budget_id"]) != budget_contract_id(budget)
            or manifest.to_json_value() != body
        ):
            raise _invalid()
    except RegistryError, ResearchContractError:
        raise _invalid() from None
    return manifest


def _criterion(value: object) -> SelectionCriterion:
    body = _object(value, frozenset({"direction", "metric"}))
    return SelectionCriterion(
        metric=_string(body["metric"]),
        direction=_enum_value(MetricDirection, body["direction"]),
    )


def parse_selection_rule(raw: bytes) -> SelectionRule:
    """Parse one content-identified primary metric and tie-break sequence."""
    try:
        body = _object(
            _parse_canonical_object(raw),
            frozenset({"criteria", "rule_id", "schema_version"}),
        )
        if _int(body["schema_version"]) != SELECTION_INPUT_SCHEMA_VERSION:
            raise _invalid()
        criteria = tuple(_criterion(item) for item in _list(body["criteria"]))
        if not criteria:
            raise _invalid()
        rule = SelectionRule(criteria[0], criteria[1:])
        if _string(body["rule_id"]) != rule.rule_id:
            raise _invalid()
    except RegistryError, ResearchContractError:
        raise _invalid() from None
    return rule


def _metric(value: object) -> MetricValue:
    body = _object(value, frozenset({"name", "value"}))
    metric_value = body["value"]
    if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)):
        raise _invalid()
    return MetricValue(_string(body["name"]), metric_value)


def _candidate_result(value: object) -> CandidateResultRecord:
    body = _object(value, _RESULT_FIELDS)
    return CandidateResultRecord(
        candidate_id=_string(body["candidate_id"]),
        track=_enum_value(ResearchTrack, body["track"]),
        experiment_manifest_id=_string(body["experiment_manifest_id"]),
        run_definition_id=_string(body["run_definition_id"]),
        dataset_fingerprint=_string(body["dataset_fingerprint"]),
        metrics=tuple(_metric(item) for item in _list(body["metrics"])),
        eligible=_bool(body["eligible"]),
        exclusion_reason=_optional_string(body["exclusion_reason"]),
    )


def parse_candidate_results(raw: bytes) -> tuple[CandidateResultRecord, ...]:
    """Parse a canonical ordered set of immutable T12 candidate results."""
    try:
        body = _object(
            _parse_canonical_object(raw),
            frozenset({"records", "schema_version"}),
        )
        if _int(body["schema_version"]) != SELECTION_INPUT_SCHEMA_VERSION:
            raise _invalid()
        records = tuple(_candidate_result(item) for item in _list(body["records"]))
        candidate_ids = tuple(record.candidate_id for record in records)
        if (
            not records
            or candidate_ids != tuple(sorted(candidate_ids))
            or len(candidate_ids) != len(set(candidate_ids))
        ):
            raise _invalid()
    except RegistryError, ResearchContractError:
        raise _invalid() from None
    return records


def _json_object(value: object) -> dict[str, object]:
    if type(value) is not dict:
        raise _invalid()
    return cast("dict[str, object]", value)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _int(value)


def _parse_generation_settings(value: object) -> GenerationSettings:
    body = _object(
        value,
        frozenset(
            {
                "extensions",
                "max_output_tokens",
                "seed",
                "stop_sequences",
                "temperature",
                "top_p",
            }
        ),
    )
    stop_sequences = _list(body["stop_sequences"])
    try:
        return GenerationSettings.create(
            temperature=_float(body["temperature"]),
            top_p=_float(body["top_p"]),
            max_output_tokens=_int(body["max_output_tokens"]),
            seed=_optional_int(body["seed"]),
            stop_sequences=tuple(_string(item) for item in stop_sequences),
            extensions=_json_object(body["extensions"]),
        )
    except ModelContractError:
        raise _invalid() from None


def _parse_model_descriptor(value: object) -> ModelDescriptor:
    body = _object(
        value,
        frozenset(
            {
                "digest",
                "digest_unavailable",
                "display_name",
                "extensions",
                "model_id",
                "provider",
            }
        ),
    )
    digest = _optional_string(body["digest"])
    unavailable = body["digest_unavailable"]
    unavailable_reason = (
        None
        if unavailable is None
        else _enum_value(DigestUnavailableReason, unavailable)
    )
    try:
        return ModelDescriptor.normalize(
            provider=_string(body["provider"]),
            model_id=_string(body["model_id"]),
            display_name=_string(body["display_name"]),
            digest=digest,
            digest_unavailable=unavailable_reason,
            extensions=_json_object(body["extensions"]),
        )
    except ModelContractError:
        raise _invalid() from None


def parse_stored_agent_run_metadata(value: object) -> AgentRunMetadata:
    """Map one exact stored public metadata value into the T03 contract."""
    body = _object(
        value,
        frozenset(
            {
                "adapter",
                "contracts",
                "generation_settings",
                "generation_settings_sha256",
                "model",
                "prompt",
                "schema_version",
            }
        ),
    )
    adapter = _object(body["adapter"], frozenset({"id", "version"}))
    contracts = _object(
        body["contracts"],
        frozenset({"agent", "input_schema", "tool"}),
    )
    prompt = _object(body["prompt"], frozenset({"id", "sha256", "version"}))
    try:
        settings = _parse_generation_settings(body["generation_settings"])
        metadata = AgentRunMetadata(
            schema_version=_int(body["schema_version"]),
            adapter_id=_string(adapter["id"]),
            adapter_version=_string(adapter["version"]),
            agent_contract_version=_contract_version(contracts["agent"]),
            tool_contract_version=_contract_version(contracts["tool"]),
            input_schema_version=_int(contracts["input_schema"]),
            model=_parse_model_descriptor(body["model"]),
            generation_settings=settings,
            prompt=PromptDescriptor(
                prompt_id=_string(prompt["id"]),
                version=_string(prompt["version"]),
                sha256=_string(prompt["sha256"]),
            ),
        )
        if (
            _string(body["generation_settings_sha256"]) != settings.fingerprint
            or json.loads(metadata.to_json()) != body
        ):
            raise _invalid()
    except AgentContractError, ModelContractError, TypeError, ValueError:
        raise _invalid() from None
    return metadata


def parse_stored_run_definition(value: object) -> RunDefinition:
    """Map one exact stored T12 run definition and recheck its content ID."""
    body = _object(
        value,
        frozenset(
            {
                "budget_id",
                "budget_schema_version",
                "candidate_id",
                "dataset_fingerprint",
                "dataset_schema_version",
                "definition_id",
                "generation_settings_fingerprint",
                "model_registration_id",
                "model_registration_schema_version",
                "prompt_version_id",
                "prompt_version_schema_version",
                "schema_version",
                "tool_contract_version",
                "track",
                "track_manifest_id",
                "track_manifest_schema_version",
            }
        ),
    )
    try:
        definition = RunDefinition(
            candidate_id=_string(body["candidate_id"]),
            model_registration_id=_string(body["model_registration_id"]),
            model_registration_schema_version=_int(
                body["model_registration_schema_version"]
            ),
            generation_settings_fingerprint=_string(
                body["generation_settings_fingerprint"]
            ),
            prompt_version_id=_string(body["prompt_version_id"]),
            prompt_version_schema_version=_int(body["prompt_version_schema_version"]),
            tool_contract_version=_contract_version(body["tool_contract_version"]),
            budget_id=_string(body["budget_id"]),
            budget_schema_version=_int(body["budget_schema_version"]),
            dataset_fingerprint=_string(body["dataset_fingerprint"]),
            dataset_schema_version=_int(body["dataset_schema_version"]),
            track=_enum_value(ResearchTrack, body["track"]),
            track_manifest_id=_string(body["track_manifest_id"]),
            track_manifest_schema_version=_int(body["track_manifest_schema_version"]),
            definition_id=_string(body["definition_id"]),
            schema_version=_int(body["schema_version"]),
        )
    except ResearchContractError:
        raise _invalid() from None
    if definition.to_json_value() != body:
        raise _invalid()
    return definition


def _reject_reparse_components(path: Path) -> None:
    """Reject a final or ancestor symlink/junction without resolving through it."""
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        if component.is_symlink() or component.is_junction():
            raise _invalid()


def _require_regular_file(metadata: os.stat_result) -> None:
    if not stat.S_ISREG(metadata.st_mode):
        raise OSError


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    """Bind identity and mutation-relevant metadata across every read phase."""
    return (
        os.path.samestat(left, right)
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
        # Windows reports creation time through st_ctime and may materialize it
        # asynchronously for a newly created file even without content mutation.
        and (os.name == "nt" or left.st_ctime_ns == right.st_ctime_ns)
    )


def _same_preopen_state(left: os.stat_result, right: os.stat_result) -> bool:
    """Allow Windows to materialize creation metadata when opening a new file."""
    return (
        os.path.samestat(left, right)
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
    )


def _snapshot_regular_path(path: Path) -> os.stat_result:
    """Take an alias-free stable snapshot without following the final path."""
    _reject_reparse_components(path)
    first = path.stat(follow_symlinks=False)
    _require_regular_file(first)
    _reject_reparse_components(path)
    second = path.stat(follow_symlinks=False)
    _require_regular_file(second)
    if not _same_file_state(first, second):
        raise _invalid()
    return second


def _verify_input_binding(
    path: Path,
    expected: os.stat_result,
    *opened: os.stat_result,
) -> None:
    """Revalidate aliases, path identity, and opened state after a read phase."""
    try:
        current = _snapshot_regular_path(path)
    except OSError:
        raise _invalid() from None
    if any(
        not _same_file_state(expected, candidate) for candidate in (*opened, current)
    ):
        raise _invalid()


def _read_bounded(path: Path) -> bytes:
    """Read a bounded file bound before open, after open, and after read."""
    descriptor: int | None = None
    raw: bytes
    try:
        before_open = _snapshot_regular_path(path)
        if before_open.st_size > MAX_RECORD_BYTES:
            raise _invalid()
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        descriptor = os.open(path, flags)
        initially_opened = os.fstat(descriptor)
        _require_regular_file(initially_opened)
        post_open = _snapshot_regular_path(path)
        opened = os.fstat(descriptor)
        _require_regular_file(opened)
        if any(
            not _same_preopen_state(before_open, candidate)
            for candidate in (initially_opened, post_open, opened)
        ) or not _same_file_state(post_open, opened):
            raise _invalid()
        _verify_input_binding(path, opened, opened)
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = None
            raw = stream.read(MAX_RECORD_BYTES + 1)
            after_first_read = os.fstat(stream.fileno())
            _require_regular_file(after_first_read)
            _verify_input_binding(path, opened, after_first_read)
            stream.seek(0)
            repeated = stream.read(MAX_RECORD_BYTES + 1)
            after_read = os.fstat(stream.fileno())
            _require_regular_file(after_read)
            _verify_input_binding(
                path,
                opened,
                after_first_read,
                after_read,
            )
            if raw != repeated:
                raise _invalid()
    except ReportError:
        raise
    except OSError, UnicodeError, ValueError:
        raise ReportError(ReportIssueCode.INPUT_OUTPUT_FAILED) from None
    finally:
        if descriptor is not None:
            with suppress(OSError):
                os.close(descriptor)
    if len(raw) > MAX_RECORD_BYTES or len(raw) != after_read.st_size:
        raise _invalid()
    return raw


@dataclass(frozen=True, slots=True)
class FileSelectionInputLoader:
    """Load T12 selection inputs without depending on T15 storage internals."""

    def load_manifest(self, path: Path) -> ExperimentManifest:
        """Load one bounded strict experiment manifest."""
        return parse_experiment_manifest(_read_bounded(path))

    def load_records(self, path: Path) -> tuple[CandidateResultRecord, ...]:
        """Load one bounded strict candidate-result set."""
        return parse_candidate_results(_read_bounded(path))

    def load_rule(self, path: Path) -> SelectionRule:
        """Load one bounded strict selection rule."""
        return parse_selection_rule(_read_bounded(path))


__all__ = [
    "SELECTION_INPUT_SCHEMA_VERSION",
    "FileSelectionInputLoader",
    "parse_candidate_results",
    "parse_experiment_manifest",
    "parse_selection_rule",
    "parse_stored_agent_run_metadata",
    "parse_stored_run_definition",
]
