"""Adversarial runtime and persisted-record boundaries for T12."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.agent_contract import BROWSER_TOOL_CONTRACT_VERSION
from agentbench.model_registry import (
    ModelProbeResult,
    ModelRegistration,
    ModelRegistry,
    parse_model_registration,
)
from agentbench.prompt_registry import (
    ActivationAction,
    PromptActivation,
    PromptRegistry,
    PromptVersion,
    parse_prompt_activation,
    parse_prompt_version,
)
from agentbench.registry_storage import (
    RegistryError,
    RegistryErrorCode,
    canonical_bytes,
    content_id,
    exact_object,
    parse_json_bytes,
    require_content_id,
)
from agentbench.research_tracks import (
    CandidateResultRecord,
    CandidateSelectionDecision,
    DatasetSplit,
    ExperimentCandidate,
    ExperimentManifest,
    MetricDirection,
    MetricValue,
    OptimizationEvidence,
    ResearchContractError,
    ResearchContractErrorCode,
    ResearchTrack,
    SelectionCriterion,
    SelectionRule,
    aggregation_track,
    budget_contract_id,
    build_run_definition,
    select_best_candidate,
)
from test_model_prompt_registries import (
    make_prompt as make_public_prompt,
)
from test_model_prompt_registries import (
    make_registration,
)
from test_research_tracks import (
    DATASET_ID,
    development_evidence,
    make_budget,
    make_candidate,
    make_common_manifest,
    make_model,
    make_prompt,
    make_result,
    selection_rule,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from agentbench.agent_contract import EpisodeBudget, PublicPrompt
    from agentbench.input_contract import JsonValue
    from agentbench.model_contract import ModelDescriptor


RUNTIME_TRUE: object = True
TRUE_AS_INT = cast("int", RUNTIME_TRUE)


@contextmanager
def passthrough_context() -> Iterator[None]:
    """Exercise exception traceback assignment performed by contextlib."""
    yield


def test_stable_errors_propagate_through_generator_context_manager() -> None:
    """Stable contract errors remain usable when contextlib assigns traceback."""
    with pytest.raises(RegistryError) as registry_error, passthrough_context():
        raise RegistryError(RegistryErrorCode.REGISTRY_CORRUPT)
    assert registry_error.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT

    with (
        pytest.raises(ResearchContractError) as research_error,
        passthrough_context(),
    ):
        raise ResearchContractError(ResearchContractErrorCode.RESULT_RECORD_MISMATCH)
    assert research_error.value.reason_code is (
        ResearchContractErrorCode.RESULT_RECORD_MISMATCH
    )


def test_storage_helpers_reject_invalid_ids_objects_and_json() -> None:
    """Strict storage primitives fail closed on malformed runtime data."""
    with pytest.raises(RegistryError) as content:
        require_content_id("short")
    assert content.value.reason_code is RegistryErrorCode.INVALID_INPUT

    with pytest.raises(RegistryError) as domain:
        content_id("Bad Domain", cast("JsonValue", {}))
    assert domain.value.reason_code is RegistryErrorCode.INVALID_INPUT

    with pytest.raises(RegistryError) as shape:
        exact_object([], frozenset())
    assert shape.value.reason_code is RegistryErrorCode.INVALID_RECORD

    for raw in (
        b"[]\n",
        b'{"value":NaN}\n',
        b'{"value":1,"value":2}\n',
        b"{",
        b"x" * (4 * 1024 * 1024 + 1),
    ):
        with pytest.raises(RegistryError) as parsed:
            parse_json_bytes(raw)
        assert parsed.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_model_runtime_constructors_and_parser_fail_stably() -> None:
    """Annotation impostors and malformed nested records never leak raw errors."""
    registration = make_registration()
    with pytest.raises(RegistryError) as created:
        ModelRegistration.create(
            cast("ModelDescriptor", object()),
            registration.generation_settings,
        )
    assert created.value.reason_code is RegistryErrorCode.INVALID_INPUT

    with pytest.raises(RegistryError) as schema:
        replace(registration, schema_version=TRUE_AS_INT)
    assert schema.value.reason_code is RegistryErrorCode.INVALID_RECORD

    payload = registration.to_json_value()
    descriptor = cast("dict[str, object]", payload["descriptor"])
    descriptor["provider"] = []
    with pytest.raises(RegistryError) as invalid_descriptor:
        parse_model_registration(canonical_bytes(cast("JsonValue", payload)))
    assert invalid_descriptor.value.reason_code is RegistryErrorCode.INVALID_RECORD

    payload = registration.to_json_value()
    settings = cast("dict[str, object]", payload["generation_settings"])
    settings["temperature"] = True
    with pytest.raises(RegistryError) as invalid_settings:
        parse_model_registration(canonical_bytes(cast("JsonValue", payload)))
    assert invalid_settings.value.reason_code is RegistryErrorCode.INVALID_RECORD

    with pytest.raises(RegistryError) as probe_result:
        ModelProbeResult(
            cast("ModelDescriptor", object()),
            registration.generation_settings,
        )
    assert probe_result.value.reason_code is RegistryErrorCode.INVALID_RECORD


def test_model_registry_missing_invalid_and_filename_boundaries(tmp_path: Path) -> None:
    """Registry access validates root, IDs, filenames, and stored addresses."""
    with pytest.raises(RegistryError) as root:
        ModelRegistry(cast("Path", "not-a-path"))
    assert root.value.reason_code is RegistryErrorCode.INVALID_INPUT

    registry = ModelRegistry(tmp_path)
    assert registry.root == tmp_path
    with pytest.raises(RegistryError) as invalid_registration:
        registry.register(cast("ModelRegistration", object()))
    assert invalid_registration.value.reason_code is RegistryErrorCode.INVALID_INPUT

    with pytest.raises(RegistryError) as missing:
        registry.get("a" * 64)
    assert missing.value.reason_code is RegistryErrorCode.MODEL_NOT_FOUND

    directory = tmp_path / "models" / "objects"
    directory.mkdir(parents=True)
    (directory / "bad.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RegistryError) as bad_name:
        registry.list()
    assert bad_name.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_model_registry_detects_filename_content_mismatch(tmp_path: Path) -> None:
    """A valid record stored under another digest cannot be selected."""
    registration = make_registration()
    directory = tmp_path / "models" / "objects"
    directory.mkdir(parents=True)
    (directory / f"{'b' * 64}.json").write_bytes(registration.canonical_bytes())

    with pytest.raises(RegistryError) as mismatch:
        ModelRegistry(tmp_path).list()
    assert mismatch.value.reason_code is RegistryErrorCode.CONTENT_ID_MISMATCH


def test_prompt_runtime_parser_and_missing_boundaries(tmp_path: Path) -> None:
    """Prompt APIs normalize invalid runtime and persisted values."""
    with pytest.raises(RegistryError) as invalid_create:
        PromptVersion.create(cast("PublicPrompt", object()))
    assert invalid_create.value.reason_code is RegistryErrorCode.INVALID_INPUT

    version = PromptVersion.create(make_public_prompt("1.0.0", "first"))
    payload = version.to_json_value()
    prompt = cast("dict[str, object]", payload["prompt"])
    prompt["sha256"] = "b" * 64
    with pytest.raises(RegistryError) as digest:
        parse_prompt_version(canonical_bytes(cast("JsonValue", payload)))
    assert digest.value.reason_code is RegistryErrorCode.INVALID_RECORD

    noncanonical = json.dumps(version.to_json_value()).encode()
    with pytest.raises(RegistryError) as canonical:
        parse_prompt_version(noncanonical)
    assert canonical.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT

    registry = PromptRegistry(tmp_path)
    assert registry.root == tmp_path
    assert registry.list() == ()
    assert registry.history("common") == ()
    with pytest.raises(RegistryError) as missing:
        registry.get("a" * 64)
    assert missing.value.reason_code is RegistryErrorCode.PROMPT_NOT_FOUND

    with pytest.raises(RegistryError) as invalid_filter:
        registry.list("Bad Prompt")
    assert invalid_filter.value.reason_code is RegistryErrorCode.INVALID_INPUT


def test_prompt_registry_detects_bad_filename_and_missing_event(tmp_path: Path) -> None:
    """Prompt object filenames and activation head targets are verified."""
    object_directory = tmp_path / "prompts" / "objects"
    object_directory.mkdir(parents=True)
    (object_directory / "bad.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RegistryError) as bad_name:
        PromptRegistry(tmp_path).list()
    assert bad_name.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT

    object_directory.joinpath("bad.json").unlink()
    head = tmp_path / "prompts" / "heads" / "common.json"
    head.parent.mkdir(parents=True)
    head.write_bytes(canonical_bytes(cast("JsonValue", {"event_id": "a" * 64})))
    with pytest.raises(RegistryError) as missing_event:
        PromptRegistry(tmp_path).active("common")
    assert missing_event.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_activation_factory_parser_and_history_sequence_are_strict(
    tmp_path: Path,
) -> None:
    """Invalid factory values and non-contiguous event chains fail closed."""
    factories: tuple[Callable[[], PromptActivation], ...] = (
        lambda: PromptActivation.create(
            prompt_id="Bad Prompt",
            prompt_version_id="a" * 64,
            action=ActivationAction.ACTIVATE,
            sequence=1,
            previous_event_id=None,
        ),
        lambda: PromptActivation.create(
            prompt_id="common",
            prompt_version_id="a" * 64,
            action=cast("ActivationAction", "activate"),
            sequence=1,
            previous_event_id=None,
        ),
        lambda: PromptActivation.create(
            prompt_id="common",
            prompt_version_id="a" * 64,
            action=ActivationAction.ACTIVATE,
            sequence=TRUE_AS_INT,
            previous_event_id=None,
        ),
    )
    for factory in factories:
        with pytest.raises(RegistryError) as invalid:
            factory()
        assert invalid.value.reason_code is RegistryErrorCode.INVALID_INPUT

    first = PromptActivation.create(
        prompt_id="common",
        prompt_version_id="a" * 64,
        action=ActivationAction.ACTIVATE,
        sequence=1,
        previous_event_id=None,
    )
    noncanonical = json.dumps(first.to_json_value()).encode()
    with pytest.raises(RegistryError) as parsed:
        parse_prompt_activation(noncanonical)
    assert parsed.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT

    event_directory = tmp_path / "prompts" / "events"
    event_directory.mkdir(parents=True)
    event_directory.joinpath(f"{first.event_id}.json").write_bytes(
        first.canonical_bytes()
    )
    third = PromptActivation.create(
        prompt_id="common",
        prompt_version_id="a" * 64,
        action=ActivationAction.ACTIVATE,
        sequence=3,
        previous_event_id=first.event_id,
    )
    event_directory.joinpath(f"{third.event_id}.json").write_bytes(
        third.canonical_bytes()
    )
    head = tmp_path / "prompts" / "heads" / "common.json"
    head.parent.mkdir(parents=True)
    head.write_bytes(canonical_bytes(cast("JsonValue", {"event_id": third.event_id})))
    with pytest.raises(RegistryError) as sequence:
        PromptRegistry(tmp_path).history("common")
    assert sequence.value.reason_code is RegistryErrorCode.REGISTRY_CORRUPT


def test_tuned_no_override_evidence_and_same_prompt_override_are_rejected() -> None:
    """Tuning evidence needs a real model-specific prompt override."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    with pytest.raises(ResearchContractError) as stray:
        ExperimentManifest.create(
            experiment_id="stray-evidence",
            track=ResearchTrack.TUNED,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(
                make_candidate(
                    "alpha",
                    model,
                    evidence=(development_evidence(),),
                ),
            ),
        )
    assert stray.value.reason_code is ResearchContractErrorCode.OPTIMIZATION_LEAKAGE

    with pytest.raises(ResearchContractError) as same:
        ExperimentManifest.create(
            experiment_id="same-override",
            track=ResearchTrack.TUNED,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(
                make_candidate(
                    "alpha",
                    model,
                    prompt_override_id=common.prompt_version_id,
                    evidence=(development_evidence(),),
                ),
            ),
        )
    assert same.value.reason_code is ResearchContractErrorCode.INVALID_MANIFEST


def test_manifest_candidate_and_evidence_order_are_strict() -> None:
    """Canonical ordering and uniqueness prevent order-dependent identities."""
    alpha = make_model("alpha")
    beta = make_model("beta")
    common = make_prompt("1.0.0", "common")
    with pytest.raises(ResearchContractError) as unsorted:
        ExperimentManifest.create(
            experiment_id="unsorted",
            track=ResearchTrack.COMMON_PROMPT,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(make_candidate("beta", beta), make_candidate("alpha", alpha)),
        )
    assert unsorted.value.reason_code is ResearchContractErrorCode.INVALID_MANIFEST

    evidence = development_evidence()
    with pytest.raises(ResearchContractError) as duplicate:
        ExperimentCandidate(
            "alpha",
            alpha.registration_id,
            optimization_evidence=(evidence, evidence),
        )
    assert duplicate.value.reason_code is ResearchContractErrorCode.INVALID_MANIFEST


def test_manifest_factory_and_budget_runtime_impostors_are_stable() -> None:
    """Factories validate enum/class values before accessing their attributes."""
    common = make_prompt("1.0.0", "common")
    with pytest.raises(ResearchContractError) as track:
        ExperimentManifest.create(
            experiment_id="invalid-track",
            track=cast("ResearchTrack", "common_prompt"),
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(),
        )
    assert track.value.reason_code is ResearchContractErrorCode.INVALID_MANIFEST

    with pytest.raises(ResearchContractError) as budget:
        budget_contract_id(cast("EpisodeBudget", object()))
    assert budget.value.reason_code is ResearchContractErrorCode.INVALID_MANIFEST


def test_selection_runtime_boundaries_and_decision_shape() -> None:
    """Empty/malformed aggregation, records, and decisions fail explicitly."""
    with pytest.raises(ResearchContractError) as empty:
        aggregation_track(())
    assert empty.value.reason_code is ResearchContractErrorCode.RESULT_RECORD_MISMATCH

    manifest = make_common_manifest()
    alpha = make_result(manifest, "alpha", strict_pass=0.9, latency=3.0)
    beta = make_result(manifest, "beta", strict_pass=0.8, latency=2.0)
    wrong_track = (
        replace(alpha, track=ResearchTrack.TUNED),
        replace(beta, track=ResearchTrack.TUNED),
    )
    with pytest.raises(ResearchContractError) as track:
        select_best_candidate(manifest, wrong_track, selection_rule())
    assert (
        track.value.reason_code is ResearchContractErrorCode.TRACK_AGGREGATION_FORBIDDEN
    )

    with pytest.raises(ResearchContractError) as decision:
        CandidateSelectionDecision("alpha", (), "a" * 64, "b" * 64, "c" * 64)
    assert (
        decision.value.reason_code is ResearchContractErrorCode.RESULT_RECORD_MISMATCH
    )

    with pytest.raises(ResearchContractError) as record:
        CandidateResultRecord(
            "alpha",
            ResearchTrack.COMMON_PROMPT,
            "a" * 64,
            "b" * 64,
            "c" * 64,
            (MetricValue("strict_pass", 1.0),),
            eligible=True,
            exclusion_reason="should_not_exist",
        )
    assert record.value.reason_code is ResearchContractErrorCode.RESULT_RECORD_MISMATCH


def test_selection_record_duplicate_metrics_and_invalid_rule_are_rejected() -> None:
    """Metric names and rule criteria must be unique and canonical."""
    with pytest.raises(ResearchContractError) as duplicate_metrics:
        CandidateResultRecord(
            "alpha",
            ResearchTrack.COMMON_PROMPT,
            "a" * 64,
            "b" * 64,
            "c" * 64,
            (MetricValue("score", 1), MetricValue("score", 2)),
        )
    assert duplicate_metrics.value.reason_code is (
        ResearchContractErrorCode.RESULT_RECORD_MISMATCH
    )

    with pytest.raises(ResearchContractError) as invalid_rule:
        SelectionRule(cast("SelectionCriterion", object()))
    assert (
        invalid_rule.value.reason_code
        is ResearchContractErrorCode.INVALID_SELECTION_RULE
    )

    with pytest.raises(ResearchContractError) as invalid_direction:
        SelectionCriterion("score", cast("MetricDirection", "higher_is_better"))
    assert invalid_direction.value.reason_code is (
        ResearchContractErrorCode.INVALID_SELECTION_RULE
    )


def test_run_definition_runtime_and_direct_forgery_boundaries() -> None:
    """Run builder and direct records reject wrong classes and changed fields."""
    manifest = make_common_manifest()
    with pytest.raises(ResearchContractError) as invalid_model:
        build_run_definition(
            manifest=manifest,
            candidate_id="alpha",
            model=cast("ModelRegistration", object()),
            prompt=make_prompt("1.0.0", "common"),
        )
    assert invalid_model.value.reason_code is (
        ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
    )

    model = make_model("alpha")
    prompt = make_prompt("1.0.0", "common")
    one = ExperimentManifest.create(
        experiment_id="one-run",
        track=ResearchTrack.COMMON_PROMPT,
        common_prompt_id=prompt.prompt_version_id,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget=make_budget(),
        dataset_fingerprint=DATASET_ID,
        evaluation_split=DatasetSplit.SELECTION,
        candidates=(make_candidate("alpha", model),),
    )
    run = build_run_definition(
        manifest=one,
        candidate_id="alpha",
        model=model,
        prompt=prompt,
    )
    with pytest.raises(ResearchContractError) as version:
        replace(run, budget_schema_version=TRUE_AS_INT)
    assert version.value.reason_code is (
        ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: OptimizationEvidence("Bad Study", "a" * 64, DatasetSplit.DEVELOPMENT),
        lambda: ExperimentCandidate("alpha", "short"),
        lambda: MetricValue("Bad Metric", 1),
        lambda: CandidateResultRecord(
            "alpha",
            ResearchTrack.COMMON_PROMPT,
            "a" * 64,
            "b" * 64,
            "c" * 64,
            cast("tuple[MetricValue, ...]", []),
        ),
    ],
)
def test_additional_runtime_impostors_fail_stably(
    factory: Callable[[], object],
) -> None:
    """Remaining strict dataclass boundaries reject mutable or malformed values."""
    with pytest.raises(ResearchContractError):
        factory()
