"""Strict T17 candidate-selection input and decision tests."""
# ruff: noqa: D103, SLF001

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from agentbench import reporting_inputs
from agentbench.agent_contract import (
    BROWSER_TOOL_CONTRACT_VERSION,
    AgentRunMetadata,
    ContractVersion,
    EpisodeBudget,
    PromptDescriptor,
)
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.registry_storage import (
    MAX_RECORD_BYTES,
    canonical_bytes,
    content_id,
)
from agentbench.reporting import (
    ReportError,
    ReportIssueCode,
    build_selection_decision,
    render_json,
    render_markdown,
)
from agentbench.reporting_inputs import (
    FileSelectionInputLoader,
    parse_candidate_results,
    parse_experiment_manifest,
    parse_selection_rule,
    parse_stored_agent_run_metadata,
    parse_stored_run_definition,
)
from agentbench.research_tracks import (
    CandidateResultRecord,
    DatasetSplit,
    ExperimentCandidate,
    ExperimentManifest,
    MetricDirection,
    MetricValue,
    ResearchTrack,
    RunDefinition,
    SelectionCriterion,
    SelectionRule,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import BinaryIO, Self

    from agentbench.input_contract import JsonValue


def _material() -> tuple[
    ExperimentManifest,
    tuple[CandidateResultRecord, ...],
    SelectionRule,
]:
    manifest = ExperimentManifest.create(
        experiment_id="selection-experiment",
        track=ResearchTrack.COMMON_PROMPT,
        common_prompt_id="a" * 64,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget=EpisodeBudget(20, 120.0, 3, 3),
        dataset_fingerprint="d" * 64,
        evaluation_split=DatasetSplit.SELECTION,
        candidates=(
            ExperimentCandidate("alpha", "1" * 64),
            ExperimentCandidate("beta", "2" * 64),
        ),
    )
    records = tuple(
        CandidateResultRecord(
            candidate_id=candidate_id,
            track=manifest.track,
            experiment_manifest_id=manifest.manifest_id,
            run_definition_id=run_id,
            dataset_fingerprint=manifest.dataset_fingerprint,
            metrics=(
                MetricValue("latency", latency),
                MetricValue("strict_pass", strict_pass),
            ),
        )
        for candidate_id, run_id, strict_pass, latency in (
            ("alpha", "3" * 64, 0.8, 10.0),
            ("beta", "4" * 64, 0.8, 8.0),
        )
    )
    rule = SelectionRule(
        SelectionCriterion("strict_pass", MetricDirection.HIGHER_IS_BETTER),
        (SelectionCriterion("latency", MetricDirection.LOWER_IS_BETTER),),
    )
    return manifest, records, rule


def _bytes(value: object) -> bytes:
    return canonical_bytes(cast("JsonValue", value))


def _manifest_bytes(manifest: ExperimentManifest) -> bytes:
    return _bytes(manifest.to_json_value())


def _records_bytes(records: tuple[CandidateResultRecord, ...]) -> bytes:
    return _bytes(
        {
            "records": [record.to_json_value() for record in records],
            "schema_version": 1,
        }
    )


def _rule_bytes(rule: SelectionRule) -> bytes:
    return _bytes(
        {
            "criteria": [criterion.to_json_value() for criterion in rule.criteria],
            "rule_id": rule.rule_id,
            "schema_version": 1,
        }
    )


def test_selection_inputs_round_trip_and_decision_is_auditable() -> None:
    manifest, records, rule = _material()
    document = build_selection_decision(
        parse_experiment_manifest(_manifest_bytes(manifest)),
        parse_candidate_results(_records_bytes(records)),
        parse_selection_rule(_rule_bytes(rule)),
    )
    value = document.to_json_value()
    decision = cast("dict[str, object]", value["decision"])
    inputs = cast("dict[str, object]", value["inputs"])
    assert decision["selected_candidate_id"] == "beta"
    assert decision["ranked_candidate_ids"] == ["beta", "alpha"]
    assert inputs["records"] == [record.to_json_value() for record in records]
    assert "## Declared rule" in render_markdown(document)
    assert json.loads(render_json(document))["decision"] == decision


@pytest.mark.parametrize(
    ("parser", "raw"),
    [
        (
            parse_selection_rule,
            b'{"criteria":[],"criteria":[],"rule_id":"x","schema_version":1}',
        ),
        (
            parse_candidate_results,
            b'{"records":[],"schema_version":1,"unknown":true}',
        ),
        (parse_experiment_manifest, b'{"schema_version":1}'),
    ],
)
def test_selection_parsers_reject_corrupt_or_noncanonical_input(
    parser: Callable[[bytes], object],
    raw: bytes,
) -> None:
    with pytest.raises(ReportError) as raised:
        parser(raw)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_semantically_valid_noncanonical_json_is_rejected() -> None:
    manifest, records, rule = _material()
    cases = (
        (
            parse_experiment_manifest,
            manifest.to_json_value(),
        ),
        (
            parse_candidate_results,
            {
                "records": [record.to_json_value() for record in records],
                "schema_version": 1,
            },
        ),
        (
            parse_selection_rule,
            {
                "criteria": [criterion.to_json_value() for criterion in rule.criteria],
                "rule_id": rule.rule_id,
                "schema_version": 1,
            },
        ),
    )

    for parser, value in cases:
        noncanonical = json.dumps(value, sort_keys=True).encode()
        with pytest.raises(ReportError) as raised:
            parser(noncanonical)
        assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_boolean_integer_coercions_and_nested_duplicates_are_rejected() -> None:
    manifest, records, rule = _material()
    manifest_value = manifest.to_json_value()
    manifest_value["schema_version"] = True
    records_value = json.loads(_records_bytes(records))
    records_value["records"][0]["eligible"] = 1
    rule_value = json.loads(_rule_bytes(rule))
    rule_value["schema_version"] = True

    for parser, raw in (
        (parse_experiment_manifest, _bytes(manifest_value)),
        (parse_candidate_results, _bytes(records_value)),
        (parse_selection_rule, _bytes(rule_value)),
        (
            parse_selection_rule,
            (
                b'{"criteria":[{"direction":"higher_is_better",'
                b'"metric":"x","metric":"x"}],"rule_id":"x",'
                b'"schema_version":1}\n'
            ),
        ),
    ):
        with pytest.raises(ReportError) as raised:
            parser(raw)
        assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_manifest_content_identity_tamper_is_rejected() -> None:
    manifest, _, _ = _material()
    value = manifest.to_json_value()
    value["dataset_fingerprint"] = "e" * 64
    with pytest.raises(ReportError) as raised:
        parse_experiment_manifest(_bytes(value))
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_candidate_order_and_rule_identity_are_strict() -> None:
    _, records, rule = _material()
    with pytest.raises(ReportError):
        parse_candidate_results(_records_bytes(tuple(reversed(records))))

    value = json.loads(_rule_bytes(rule))
    value["rule_id"] = "f" * 64
    with pytest.raises(ReportError):
        parse_selection_rule(_bytes(value))


def test_file_loader_reads_bounded_inputs(tmp_path: Path) -> None:
    manifest, records, rule = _material()
    manifest_path = tmp_path / "manifest.json"
    records_path = tmp_path / "records.json"
    rule_path = tmp_path / "rule.json"
    manifest_path.write_bytes(_manifest_bytes(manifest))
    records_path.write_bytes(_records_bytes(records))
    rule_path.write_bytes(_rule_bytes(rule))
    loader = FileSelectionInputLoader()
    assert loader.load_manifest(manifest_path) == manifest
    assert loader.load_records(records_path) == records
    assert loader.load_rule(rule_path) == rule


def test_input_identity_is_reverified_after_the_bounded_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, rule = _material()
    path = tmp_path / "rule.json"
    other = tmp_path / "other.json"
    path.write_bytes(_rule_bytes(rule))
    other.write_bytes(_rule_bytes(rule))
    original = reporting_inputs._verify_input_binding
    calls = 0

    def change_after_read(
        candidate: Path,
        expected: os.stat_result,
        *opened: os.stat_result,
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            original(candidate, expected, *opened, other.stat())
        else:
            original(candidate, expected, *opened)

    monkeypatch.setattr(
        reporting_inputs,
        "_verify_input_binding",
        change_after_read,
    )
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)

    assert calls == 2
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert str(raised.value) == "report.invalid_input"


def test_bounded_reader_rejects_same_size_metadata_preserving_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, rule = _material()
    path = tmp_path / "rule.json"
    raw = _rule_bytes(rule)
    alternate = b"[" + raw[1:]
    assert len(alternate) == len(raw)
    path.write_bytes(raw)
    original_fdopen = os.fdopen

    class MutatingReader:
        def __init__(self, stream: BinaryIO) -> None:
            self.stream = stream
            self.reads = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            del exc
            self.stream.close()

        def read(self, size: int) -> bytes:
            value = self.stream.read(size)
            self.reads += 1
            if self.reads == 1:
                path.write_bytes(alternate)
            return value

        def seek(self, offset: int) -> int:
            return self.stream.seek(offset)

        def fileno(self) -> int:
            return self.stream.fileno()

    def mutating_fdopen(descriptor: int, mode: str) -> MutatingReader:
        return MutatingReader(cast("BinaryIO", original_fdopen(descriptor, mode)))

    monkeypatch.setattr(reporting_inputs, "_same_file_state", lambda *_: True)
    monkeypatch.setattr(os, "fdopen", mutating_fdopen)

    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)

    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert str(raised.value) == "report.invalid_input"


def test_missing_file_is_stable_nonreflecting_io_error(tmp_path: Path) -> None:
    path = tmp_path / "private-filename-sentinel.json"
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)
    assert raised.value.reason_code is ReportIssueCode.INPUT_OUTPUT_FAILED
    assert str(raised.value) == "report.input_output_failed"


def test_oversized_input_is_rejected_after_bounded_read(tmp_path: Path) -> None:
    path = tmp_path / "oversized.json"
    path.write_bytes(b"x" * (MAX_RECORD_BYTES + 1))
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_symlink_input_is_rejected(tmp_path: Path) -> None:
    _, _, rule = _material()
    target = tmp_path / "rule.json"
    link = tmp_path / "rule-link.json"
    target.write_bytes(_rule_bytes(rule))
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(link)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_nonfinite_json_constants_are_rejected(constant: bytes) -> None:
    with pytest.raises(ReportError) as raised:
        parse_selection_rule(constant)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_invalid_utf8_is_rejected_as_input_not_reflected_io(tmp_path: Path) -> None:
    path = tmp_path / "invalid-utf8.json"
    path.write_bytes(b"\xff")

    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)

    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert str(raised.value) == "report.invalid_input"


def test_non_regular_input_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(tmp_path)
    assert raised.value.reason_code is ReportIssueCode.INPUT_OUTPUT_FAILED


def test_symlink_parent_component_is_rejected(tmp_path: Path) -> None:
    _, _, rule = _material()
    target_directory = tmp_path / "target"
    linked_directory = tmp_path / "linked"
    target_directory.mkdir()
    (target_directory / "rule.json").write_bytes(_rule_bytes(rule))
    try:
        linked_directory.symlink_to(target_directory, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlink creation is unavailable")

    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(linked_directory / "rule.json")

    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_junction_component_is_rejected_without_platform_specific_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, rule = _material()
    path = tmp_path / "rule.json"
    path.write_bytes(_rule_bytes(rule))
    original = Path.is_junction

    def report_test_junction(candidate: Path) -> bool:
        return candidate == path or original(candidate)

    monkeypatch.setattr(Path, "is_junction", report_test_junction)
    with pytest.raises(ReportError) as raised:
        FileSelectionInputLoader().load_rule(path)

    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT


def test_unknown_field_wins_before_unsupported_schema_is_consumed() -> None:
    _, _, rule = _material()
    value = json.loads(_rule_bytes(rule))
    value["schema_version"] = 2
    value["private_unknown"] = "must-not-be-reflected"
    with pytest.raises(ReportError) as raised:
        parse_selection_rule(_bytes(value))
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert str(raised.value) == "report.invalid_input"


def _stored_provenance() -> tuple[AgentRunMetadata, RunDefinition]:
    settings = GenerationSettings.create(
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=256,
        seed=17,
    )
    metadata = AgentRunMetadata(
        schema_version=1,
        adapter_id="adapter-offline",
        adapter_version="1.0.0",
        agent_contract_version=ContractVersion(1, 0),
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        input_schema_version=1,
        model=ModelDescriptor.normalize(
            provider="local",
            model_id="model-offline",
            digest_unavailable=DigestUnavailableReason.NOT_APPLICABLE,
        ),
        generation_settings=settings,
        prompt=PromptDescriptor("prompt-offline", "1.0.0", "a" * 64),
    )
    body: dict[str, JsonValue] = {
        "budget_id": "b" * 64,
        "budget_schema_version": 1,
        "candidate_id": "candidate-offline",
        "dataset_fingerprint": "c" * 64,
        "dataset_schema_version": 1,
        "generation_settings_fingerprint": settings.fingerprint,
        "model_registration_id": "d" * 64,
        "model_registration_schema_version": 1,
        "prompt_version_id": "e" * 64,
        "prompt_version_schema_version": 1,
        "schema_version": 1,
        "tool_contract_version": BROWSER_TOOL_CONTRACT_VERSION.serialized,
        "track": ResearchTrack.COMMON_PROMPT.value,
        "track_manifest_id": "f" * 64,
        "track_manifest_schema_version": 1,
    }
    definition = RunDefinition(
        candidate_id="candidate-offline",
        model_registration_id="d" * 64,
        model_registration_schema_version=1,
        generation_settings_fingerprint=settings.fingerprint,
        prompt_version_id="e" * 64,
        prompt_version_schema_version=1,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget_id="b" * 64,
        budget_schema_version=1,
        dataset_fingerprint="c" * 64,
        dataset_schema_version=1,
        track=ResearchTrack.COMMON_PROMPT,
        track_manifest_id="f" * 64,
        track_manifest_schema_version=1,
        definition_id=content_id("run-definition", cast("JsonValue", body)),
    )
    return metadata, definition


def test_stored_run_provenance_maps_to_existing_typed_contracts() -> None:
    metadata, definition = _stored_provenance()

    assert parse_stored_agent_run_metadata(json.loads(metadata.to_json())) == metadata
    assert parse_stored_run_definition(definition.to_json_value()) == definition


def test_stored_run_provenance_rejects_tamper_and_unknown_fields() -> None:
    metadata, definition = _stored_provenance()
    metadata_value = json.loads(metadata.to_json())
    metadata_value["generation_settings_sha256"] = "0" * 64
    definition_value = definition.to_json_value()
    definition_value["private_unknown"] = True

    with pytest.raises(ReportError) as metadata_error:
        parse_stored_agent_run_metadata(metadata_value)
    with pytest.raises(ReportError) as definition_error:
        parse_stored_run_definition(definition_value)

    assert metadata_error.value.reason_code is ReportIssueCode.INVALID_INPUT
    assert definition_error.value.reason_code is ReportIssueCode.INVALID_INPUT


@pytest.mark.parametrize(
    ("parser", "value"),
    [
        (
            parse_stored_agent_run_metadata,
            {
                "adapter": {"id": "adapter-offline", "version": "1.0.0"},
                "schema_version": 1,
            },
        ),
        (
            parse_stored_run_definition,
            {
                "candidate_id": "candidate-offline",
                "definition_id": "7" * 64,
                "track": "common_prompt",
            },
        ),
    ],
)
def test_partial_parent_provenance_is_not_accepted(
    parser: Callable[[object], object],
    value: object,
) -> None:
    with pytest.raises(ReportError) as raised:
        parser(value)
    assert raised.value.reason_code is ReportIssueCode.INVALID_INPUT
