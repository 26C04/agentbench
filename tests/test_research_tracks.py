"""Common/Tuned manifests, deterministic selection, and run identity tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.agent_contract import (
    BROWSER_TOOL_CONTRACT_VERSION,
    EpisodeBudget,
    PublicPrompt,
)
from agentbench.model_contract import GenerationSettings, ModelDescriptor
from agentbench.model_registry import ModelRegistration
from agentbench.prompt_registry import PromptRegistry, PromptVersion
from agentbench.research_tracks import (
    CandidateResultRecord,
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

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


DATASET_ID = "d" * 64
RUNTIME_TRUE: object = True
TRUE_AS_INT = cast("int", RUNTIME_TRUE)
DEVELOPMENT_ID = "e" * 64
RUN_IDS = {"alpha": "f" * 64, "beta": "e" * 64}
MODEL_DIGEST = "a" * 64


def make_budget(*, max_calls: int = 20) -> EpisodeBudget:
    """Build one exact T03 budget projection."""
    return EpisodeBudget(max_calls, 120.0, 3, 3)


def make_model(model_id: str) -> ModelRegistration:
    """Build one content-addressed model/settings record."""
    return ModelRegistration.create(
        ModelDescriptor.normalize(
            provider="local",
            model_id=model_id,
            digest=f"sha256:{MODEL_DIGEST}",
        ),
        GenerationSettings.create(seed=0),
    )


def make_prompt(version: str, content: str) -> PromptVersion:
    """Build one content-addressed prompt record."""
    return PromptVersion.create(
        PublicPrompt.create(
            prompt_id="research",
            version=version,
            content=content,
        )
    )


def make_candidate(
    candidate_id: str,
    model: ModelRegistration,
    *,
    prompt_override_id: str | None = None,
    evidence: tuple[OptimizationEvidence, ...] = (),
) -> ExperimentCandidate:
    """Build one strict experiment candidate."""
    return ExperimentCandidate(
        candidate_id,
        model.registration_id,
        prompt_override_id,
        evidence,
    )


def make_common_manifest(
    *,
    models: tuple[ModelRegistration, ...] | None = None,
    prompt: PromptVersion | None = None,
    budget: EpisodeBudget | None = None,
) -> ExperimentManifest:
    """Build a deterministic two-candidate Common Prompt manifest."""
    actual_models = models or (make_model("alpha"), make_model("beta"))
    actual_prompt = prompt or make_prompt("1.0.0", "common")
    return ExperimentManifest.create(
        experiment_id="experiment-common",
        track=ResearchTrack.COMMON_PROMPT,
        common_prompt_id=actual_prompt.prompt_version_id,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget=budget or make_budget(),
        dataset_fingerprint=DATASET_ID,
        evaluation_split=DatasetSplit.SELECTION,
        candidates=tuple(
            make_candidate(candidate_id, model)
            for candidate_id, model in zip(
                ("alpha", "beta"),
                actual_models,
                strict=True,
            )
        ),
    )


def development_evidence(study_id: str = "study-alpha") -> OptimizationEvidence:
    """Build declared development-only tuning evidence."""
    return OptimizationEvidence(
        study_id,
        DEVELOPMENT_ID,
        DatasetSplit.DEVELOPMENT,
    )


def make_result(  # noqa: PLR0913
    manifest: ExperimentManifest,
    candidate_id: str,
    *,
    strict_pass: float,
    latency: float,
    track: ResearchTrack | None = None,
    eligible: bool = True,
) -> CandidateResultRecord:
    """Build one complete selection record."""
    return CandidateResultRecord(
        candidate_id=candidate_id,
        track=manifest.track if track is None else track,
        experiment_manifest_id=manifest.manifest_id,
        run_definition_id=RUN_IDS[candidate_id],
        dataset_fingerprint=manifest.dataset_fingerprint,
        metrics=(
            MetricValue("latency", latency),
            MetricValue("strict_pass", strict_pass),
        ),
        eligible=eligible,
        exclusion_reason=None if eligible else "infrastructure_invalid",
    )


def selection_rule() -> SelectionRule:
    """Select pass rate first and latency second."""
    return SelectionRule(
        SelectionCriterion(
            "strict_pass",
            MetricDirection.HIGHER_IS_BETTER,
        ),
        (
            SelectionCriterion(
                "latency",
                MetricDirection.LOWER_IS_BETTER,
            ),
        ),
    )


def test_common_manifest_is_canonical_and_has_one_shared_contract() -> None:
    """Common candidates inherit one prompt/tool/budget declaration."""
    manifest = make_common_manifest()
    repeated = make_common_manifest()

    assert manifest == repeated
    assert manifest.canonical_bytes() == repeated.canonical_bytes()
    assert manifest.manifest_id == repeated.manifest_id
    assert all(
        candidate.effective_prompt_id(manifest.common_prompt_id)
        == manifest.common_prompt_id
        for candidate in manifest.candidates
    )
    assert budget_contract_id(manifest.budget) in manifest.canonical_bytes().decode()


def test_common_manifest_rejects_any_model_specific_override() -> None:
    """Common Prompt cannot smuggle overrides or tuning evidence."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    tuned = make_prompt("1.0.1", "tuned")
    candidate = make_candidate(
        "alpha",
        model,
        prompt_override_id=tuned.prompt_version_id,
        evidence=(development_evidence(),),
    )

    with pytest.raises(ResearchContractError) as raised:
        ExperimentManifest.create(
            experiment_id="invalid-common",
            track=ResearchTrack.COMMON_PROMPT,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(candidate,),
        )
    assert raised.value.reason_code is ResearchContractErrorCode.COMMON_PROMPT_OVERRIDE


def test_tuned_manifest_accepts_only_development_evidence_for_overrides() -> None:
    """Tuned prompts bind development evidence and blind selection evaluation."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    tuned = make_prompt("1.1.0", "tuned")
    evidence = development_evidence()

    manifest = ExperimentManifest.create(
        experiment_id="experiment-tuned",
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
                prompt_override_id=tuned.prompt_version_id,
                evidence=(evidence,),
            ),
        ),
    )

    assert manifest.track is ResearchTrack.TUNED
    assert manifest.candidates[0].optimization_evidence == (evidence,)
    assert manifest.candidates[0].effective_prompt_id(manifest.common_prompt_id) == (
        tuned.prompt_version_id
    )


@pytest.mark.parametrize("split", [DatasetSplit.SELECTION, DatasetSplit.FINAL])
def test_tuned_manifest_rejects_selection_or_final_optimization_leakage(
    split: DatasetSplit,
) -> None:
    """No evidence labeled selection/final may tune a prompt."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    tuned = make_prompt("1.1.0", "tuned")
    leaked = OptimizationEvidence("leaked-study", DEVELOPMENT_ID, split)

    with pytest.raises(ResearchContractError) as raised:
        ExperimentManifest.create(
            experiment_id="leaked-tuned",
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
                    prompt_override_id=tuned.prompt_version_id,
                    evidence=(leaked,),
                ),
            ),
        )
    assert raised.value.reason_code is ResearchContractErrorCode.OPTIMIZATION_LEAKAGE


def test_tuned_manifest_requires_evidence_and_blind_selection_split() -> None:
    """An override without evidence and a development evaluation both fail."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    tuned = make_prompt("1.1.0", "tuned")
    candidate = make_candidate(
        "alpha",
        model,
        prompt_override_id=tuned.prompt_version_id,
    )

    with pytest.raises(ResearchContractError) as missing:
        ExperimentManifest.create(
            experiment_id="missing-evidence",
            track=ResearchTrack.TUNED,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.SELECTION,
            candidates=(candidate,),
        )
    assert (
        missing.value.reason_code is ResearchContractErrorCode.TUNED_EVIDENCE_REQUIRED
    )

    with pytest.raises(ResearchContractError) as not_blind:
        ExperimentManifest.create(
            experiment_id="not-blind",
            track=ResearchTrack.TUNED,
            common_prompt_id=common.prompt_version_id,
            tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
            budget=make_budget(),
            dataset_fingerprint=DATASET_ID,
            evaluation_split=DatasetSplit.DEVELOPMENT,
            candidates=(make_candidate("alpha", model),),
        )
    assert not_blind.value.reason_code is ResearchContractErrorCode.OPTIMIZATION_LEAKAGE


def test_manifest_identity_changes_with_every_material_research_variable() -> None:
    """Prompt, budget, model/settings, and dataset changes alter identity."""
    baseline = make_common_manifest()
    changed_budget = make_common_manifest(budget=make_budget(max_calls=21))
    changed_prompt = make_common_manifest(prompt=make_prompt("1.0.1", "new"))
    changed_model = make_common_manifest(
        models=(make_model("alpha-new"), make_model("beta"))
    )

    assert (
        len(
            {
                baseline.manifest_id,
                changed_budget.manifest_id,
                changed_prompt.manifest_id,
                changed_model.manifest_id,
            }
        )
        == 4
    )


def test_selection_uses_declared_tie_breakers_and_is_order_independent() -> None:
    """Primary ties use latency, and input order cannot affect provenance."""
    manifest = make_common_manifest()
    alpha = make_result(manifest, "alpha", strict_pass=0.9, latency=5.0)
    beta = make_result(manifest, "beta", strict_pass=0.9, latency=3.0)
    rule = selection_rule()

    first = select_best_candidate(manifest, (alpha, beta), rule)
    second = select_best_candidate(manifest, (beta, alpha), rule)

    assert first == second
    assert first.selected_candidate_id == "beta"
    assert first.ranked_candidate_ids == ("beta", "alpha")
    assert first.rule_id == rule.rule_id


def test_selection_has_lexical_final_tie_break_and_filters_ineligible() -> None:
    """Candidate ID breaks exact ties; ineligible results never win."""
    manifest = make_common_manifest()
    alpha = make_result(manifest, "alpha", strict_pass=0.9, latency=3.0)
    beta = make_result(manifest, "beta", strict_pass=0.9, latency=3.0)

    tied = select_best_candidate(manifest, (beta, alpha), selection_rule())
    assert tied.selected_candidate_id == "alpha"

    excluded_alpha = replace(
        alpha,
        eligible=False,
        exclusion_reason="infrastructure_invalid",
    )
    eligible = select_best_candidate(
        manifest,
        (excluded_alpha, beta),
        selection_rule(),
    )
    assert eligible.ranked_candidate_ids == ("beta",)


def test_cross_track_aggregation_and_record_mismatch_fail_closed() -> None:
    """Mixed strata, missing candidates, and wrong provenance are rejected."""
    manifest = make_common_manifest()
    alpha = make_result(manifest, "alpha", strict_pass=0.9, latency=3.0)
    beta = make_result(manifest, "beta", strict_pass=0.8, latency=2.0)
    mixed = replace(beta, track=ResearchTrack.TUNED)

    with pytest.raises(ResearchContractError) as cross_track:
        aggregation_track((alpha, mixed))
    assert cross_track.value.reason_code is (
        ResearchContractErrorCode.TRACK_AGGREGATION_FORBIDDEN
    )

    with pytest.raises(ResearchContractError) as missing:
        select_best_candidate(manifest, (alpha,), selection_rule())
    assert missing.value.reason_code is ResearchContractErrorCode.RESULT_RECORD_MISMATCH

    wrong_dataset = replace(beta, dataset_fingerprint="c" * 64)
    with pytest.raises(ResearchContractError) as mismatch:
        select_best_candidate(manifest, (alpha, wrong_dataset), selection_rule())
    assert mismatch.value.reason_code is (
        ResearchContractErrorCode.RESULT_RECORD_MISMATCH
    )


def test_no_eligible_candidate_and_missing_metric_are_explicit() -> None:
    """Selection never invents a winner or silently defaults a metric."""
    manifest = make_common_manifest()
    alpha = make_result(
        manifest,
        "alpha",
        strict_pass=0.9,
        latency=3.0,
        eligible=False,
    )
    beta = make_result(
        manifest,
        "beta",
        strict_pass=0.8,
        latency=2.0,
        eligible=False,
    )
    with pytest.raises(ResearchContractError) as none:
        select_best_candidate(manifest, (alpha, beta), selection_rule())
    assert none.value.reason_code is ResearchContractErrorCode.NO_ELIGIBLE_CANDIDATE

    incomplete = replace(
        make_result(manifest, "alpha", strict_pass=0.9, latency=3.0),
        metrics=(MetricValue("strict_pass", 0.9),),
    )
    eligible_beta = make_result(manifest, "beta", strict_pass=0.8, latency=2.0)
    with pytest.raises(ResearchContractError) as metric:
        select_best_candidate(manifest, (incomplete, eligible_beta), selection_rule())
    assert metric.value.reason_code is ResearchContractErrorCode.RESULT_RECORD_MISMATCH


def test_run_definition_binds_every_immutable_research_variable() -> None:
    """Run identity covers model/settings, prompt, tool, budget, dataset, and track."""
    models = (make_model("alpha"), make_model("beta"))
    prompt = make_prompt("1.0.0", "common")
    manifest = make_common_manifest(models=models, prompt=prompt)

    first = build_run_definition(
        manifest=manifest,
        candidate_id="alpha",
        model=models[0],
        prompt=prompt,
    )
    second = build_run_definition(
        manifest=manifest,
        candidate_id="alpha",
        model=models[0],
        prompt=prompt,
    )
    payload = first.to_json_value()

    assert first == second
    assert first.canonical_bytes() == second.canonical_bytes()
    assert payload["model_registration_id"] == models[0].registration_id
    assert payload["generation_settings_fingerprint"] == (
        models[0].generation_settings.fingerprint
    )
    assert payload["prompt_version_id"] == prompt.prompt_version_id
    assert payload["tool_contract_version"] == "1.0"
    assert payload["dataset_fingerprint"] == DATASET_ID
    assert payload["track"] == ResearchTrack.COMMON_PROMPT.value
    with pytest.raises(FrozenInstanceError):
        first.candidate_id = "changed"  # type: ignore[misc]


def test_prompt_rollback_does_not_change_existing_run_definition(
    tmp_path: Path,
) -> None:
    """Activation is future-facing; prior runs retain exact prompt provenance."""
    registry = PromptRegistry(tmp_path)
    first = registry.add(make_prompt("1.0.0", "first").prompt)
    second = registry.add(make_prompt("1.0.1", "second").prompt)
    registry.activate("research", first.prompt_version_id)
    registry.activate("research", second.prompt_version_id)
    model = make_model("alpha")
    manifest = ExperimentManifest.create(
        experiment_id="rollback-run",
        track=ResearchTrack.COMMON_PROMPT,
        common_prompt_id=second.prompt_version_id,
        tool_contract_version=BROWSER_TOOL_CONTRACT_VERSION,
        budget=make_budget(),
        dataset_fingerprint=DATASET_ID,
        evaluation_split=DatasetSplit.SELECTION,
        candidates=(make_candidate("alpha", model),),
    )
    run = build_run_definition(
        manifest=manifest,
        candidate_id="alpha",
        model=model,
        prompt=second,
    )
    before = run.canonical_bytes()

    registry.rollback("research")

    assert registry.active("research") == first
    assert run.prompt_version_id == second.prompt_version_id
    assert run.canonical_bytes() == before


def test_run_definition_rejects_wrong_registry_records_and_forged_identity() -> None:
    """Candidate/model/prompt mismatches and direct ID forgery fail closed."""
    models = (make_model("alpha"), make_model("beta"))
    prompt = make_prompt("1.0.0", "common")
    other_prompt = make_prompt("1.0.1", "other")
    manifest = make_common_manifest(models=models, prompt=prompt)

    for candidate_id, model, selected_prompt in (
        ("missing", models[0], prompt),
        ("alpha", models[1], prompt),
        ("alpha", models[0], other_prompt),
    ):
        with pytest.raises(ResearchContractError) as raised:
            build_run_definition(
                manifest=manifest,
                candidate_id=candidate_id,
                model=model,
                prompt=selected_prompt,
            )
        assert raised.value.reason_code is (
            ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
        )

    valid = build_run_definition(
        manifest=manifest,
        candidate_id="alpha",
        model=models[0],
        prompt=prompt,
    )
    with pytest.raises(ResearchContractError) as forged:
        replace(valid, definition_id="b" * 64)
    assert forged.value.reason_code is (
        ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: MetricValue("strict_pass", float("nan")),
        lambda: MetricValue("strict_pass", TRUE_AS_INT),
        lambda: SelectionRule(
            SelectionCriterion("strict_pass", MetricDirection.HIGHER_IS_BETTER),
            (
                SelectionCriterion(
                    "strict_pass",
                    MetricDirection.LOWER_IS_BETTER,
                ),
            ),
        ),
        lambda: ExperimentCandidate(
            "alpha",
            "a" * 64,
            optimization_evidence=cast(
                "tuple[OptimizationEvidence, ...]",
                [],
            ),
        ),
    ],
)
def test_research_runtime_impostors_fail_stably(
    factory: Callable[[], object],
) -> None:
    """Numeric/container annotation impostors cannot cross pure boundaries."""
    with pytest.raises(ResearchContractError):
        factory()


def test_tuned_manifest_rejects_evaluation_fingerprint_relabeling() -> None:
    """Selection data cannot be relabeled development to bypass leakage checks."""
    model = make_model("alpha")
    common = make_prompt("1.0.0", "common")
    tuned = make_prompt("1.1.0", "tuned")
    relabeled = OptimizationEvidence(
        "relabeled-selection",
        DATASET_ID,
        DatasetSplit.DEVELOPMENT,
    )

    with pytest.raises(ResearchContractError) as raised:
        ExperimentManifest.create(
            experiment_id="relabel-leakage",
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
                    prompt_override_id=tuned.prompt_version_id,
                    evidence=(relabeled,),
                ),
            ),
        )
    assert raised.value.reason_code is ResearchContractErrorCode.OPTIMIZATION_LEAKAGE


def test_selection_rejects_duplicate_run_definition_provenance() -> None:
    """Distinct candidates cannot claim the same immutable run definition."""
    manifest = make_common_manifest()
    alpha = make_result(manifest, "alpha", strict_pass=0.9, latency=3.0)
    beta = make_result(manifest, "beta", strict_pass=0.8, latency=2.0)
    forged_beta = replace(beta, run_definition_id=alpha.run_definition_id)

    with pytest.raises(ResearchContractError) as duplicate:
        select_best_candidate(manifest, (alpha, forged_beta), selection_rule())
    assert duplicate.value.reason_code is (
        ResearchContractErrorCode.RESULT_RECORD_MISMATCH
    )
