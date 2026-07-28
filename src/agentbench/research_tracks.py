"""Research tracks, deterministic selection, and immutable run definitions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from agentbench.agent_contract import ContractVersion, EpisodeBudget
from agentbench.model_registry import ModelRegistration
from agentbench.prompt_registry import PromptVersion
from agentbench.registry_storage import (
    CONTENT_ID_PATTERN,
    canonical_bytes,
    content_id,
    valid_identifier,
)

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


EXPERIMENT_MANIFEST_SCHEMA_VERSION = 1
RUN_DEFINITION_SCHEMA_VERSION = 1
BUDGET_CONTRACT_SCHEMA_VERSION = 1
_DETAIL_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
_METRIC_PATTERN = re.compile(r"[a-z][a-z0-9._-]*")


class ResearchContractErrorCode(StrEnum):
    """Stable research-manifest, selection, and run-definition errors."""

    INVALID_MANIFEST = "research.invalid_manifest"
    COMMON_PROMPT_OVERRIDE = "research.common_prompt_override"
    TUNED_EVIDENCE_REQUIRED = "research.tuned_evidence_required"
    OPTIMIZATION_LEAKAGE = "research.optimization_leakage"
    TRACK_AGGREGATION_FORBIDDEN = "research.track_aggregation_forbidden"
    INVALID_SELECTION_RULE = "research.invalid_selection_rule"
    RESULT_RECORD_MISMATCH = "research.result_record_mismatch"
    NO_ELIGIBLE_CANDIDATE = "research.no_eligible_candidate"
    RUN_DEFINITION_MISMATCH = "research.run_definition_mismatch"


@dataclass(slots=True)
class ResearchContractError(ValueError):
    """A stable non-reflecting research contract failure."""

    reason_code: ResearchContractErrorCode

    def __str__(self) -> str:
        """Return only the stable reason code."""
        return self.reason_code.value


class ResearchTrack(StrEnum):
    """Research strata that must never be aggregated together."""

    COMMON_PROMPT = "common_prompt"
    TUNED = "tuned"


class DatasetSplit(StrEnum):
    """Declared source/evaluation dataset split."""

    DEVELOPMENT = "development"
    SELECTION = "selection"
    FINAL = "final"


@dataclass(frozen=True, slots=True)
class OptimizationEvidence:
    """One immutable development-only source used for prompt tuning."""

    study_id: str
    dataset_fingerprint: str
    split: DatasetSplit

    def __post_init__(self) -> None:
        """Validate declared provenance without trusting annotations."""
        if (
            not valid_identifier(self.study_id)
            or not isinstance(self.dataset_fingerprint, str)
            or CONTENT_ID_PATTERN.fullmatch(self.dataset_fingerprint) is None
            or not isinstance(self.split, DatasetSplit)
        ):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical optimization provenance."""
        return {
            "dataset_fingerprint": self.dataset_fingerprint,
            "split": self.split.value,
            "study_id": self.study_id,
        }


@dataclass(frozen=True, slots=True)
class ExperimentCandidate:
    """One declared model with an optional Tuned-track prompt override."""

    candidate_id: str
    model_registration_id: str
    prompt_override_id: str | None = None
    optimization_evidence: tuple[OptimizationEvidence, ...] = ()

    def __post_init__(self) -> None:
        """Require immutable sorted evidence and content-addressed references."""
        if (
            not valid_identifier(self.candidate_id)
            or not isinstance(self.model_registration_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.model_registration_id) is None
            or (
                self.prompt_override_id is not None
                and (
                    not isinstance(self.prompt_override_id, str)
                    or CONTENT_ID_PATTERN.fullmatch(self.prompt_override_id) is None
                )
            )
            or type(self.optimization_evidence) is not tuple
            or any(
                not isinstance(evidence, OptimizationEvidence)
                for evidence in self.optimization_evidence
            )
        ):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
        keys = tuple(
            (evidence.study_id, evidence.dataset_fingerprint)
            for evidence in self.optimization_evidence
        )
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)

    def effective_prompt_id(self, common_prompt_id: str) -> str:
        """Resolve the immutable prompt reference for this candidate."""
        return self.prompt_override_id or common_prompt_id

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical candidate data."""
        return {
            "candidate_id": self.candidate_id,
            "model_registration_id": self.model_registration_id,
            "optimization_evidence": [
                evidence.to_json_value() for evidence in self.optimization_evidence
            ],
            "prompt_override_id": self.prompt_override_id,
        }


def _budget_json(budget: EpisodeBudget) -> dict[str, JsonValue]:
    return {
        "limits": budget.to_public_dict(),
        "schema_version": BUDGET_CONTRACT_SCHEMA_VERSION,
    }


def budget_contract_id(budget: EpisodeBudget) -> str:
    """Return the immutable identity of one T03 budget contract."""
    if not isinstance(budget, EpisodeBudget):
        raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
    return content_id(
        "budget-contract",
        cast("JsonValue", _budget_json(budget)),
    )


def _manifest_body(  # noqa: PLR0913
    *,
    experiment_id: str,
    track: ResearchTrack,
    common_prompt_id: str,
    tool_contract_version: ContractVersion,
    budget: EpisodeBudget,
    dataset_fingerprint: str,
    dataset_schema_version: int,
    evaluation_split: DatasetSplit,
    candidates: tuple[ExperimentCandidate, ...],
) -> dict[str, JsonValue]:
    return {
        "budget": _budget_json(budget),
        "budget_id": budget_contract_id(budget),
        "candidates": [candidate.to_json_value() for candidate in candidates],
        "common_prompt_id": common_prompt_id,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_schema_version": dataset_schema_version,
        "evaluation_split": evaluation_split.value,
        "experiment_id": experiment_id,
        "schema_version": EXPERIMENT_MANIFEST_SCHEMA_VERSION,
        "tool_contract_version": tool_contract_version.serialized,
        "track": track.value,
    }


@dataclass(frozen=True, slots=True)
class ExperimentManifest:
    """Immutable Common-Prompt or Tuned experiment declaration."""

    experiment_id: str
    track: ResearchTrack
    common_prompt_id: str
    tool_contract_version: ContractVersion
    budget: EpisodeBudget
    dataset_fingerprint: str
    dataset_schema_version: int
    evaluation_split: DatasetSplit
    candidates: tuple[ExperimentCandidate, ...]
    manifest_id: str
    schema_version: int = EXPERIMENT_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate shared controls, track rules, and content identity."""
        if (
            not valid_identifier(self.experiment_id)
            or not isinstance(self.track, ResearchTrack)
            or not isinstance(self.common_prompt_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.common_prompt_id) is None
            or type(self.tool_contract_version) is not ContractVersion
            or not isinstance(self.budget, EpisodeBudget)
            or not isinstance(self.dataset_fingerprint, str)
            or CONTENT_ID_PATTERN.fullmatch(self.dataset_fingerprint) is None
            or type(self.dataset_schema_version) is not int
            or self.dataset_schema_version <= 0
            or not isinstance(self.evaluation_split, DatasetSplit)
            or type(self.candidates) is not tuple
            or not self.candidates
            or any(
                not isinstance(candidate, ExperimentCandidate)
                for candidate in self.candidates
            )
            or type(self.schema_version) is not int
            or self.schema_version != EXPERIMENT_MANIFEST_SCHEMA_VERSION
            or not isinstance(self.manifest_id, str)
            or CONTENT_ID_PATTERN.fullmatch(self.manifest_id) is None
        ):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
        candidate_ids = tuple(candidate.candidate_id for candidate in self.candidates)
        if candidate_ids != tuple(sorted(candidate_ids)) or len(candidate_ids) != len(
            set(candidate_ids)
        ):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
        self._validate_track_rules()
        expected = content_id(
            "experiment-manifest",
            cast("JsonValue", self._body()),
        )
        if self.manifest_id != expected:
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)

    def _validate_track_rules(self) -> None:
        if self.track is ResearchTrack.COMMON_PROMPT:
            if any(
                candidate.prompt_override_id is not None
                or candidate.optimization_evidence
                for candidate in self.candidates
            ):
                raise ResearchContractError(
                    ResearchContractErrorCode.COMMON_PROMPT_OVERRIDE
                )
            return
        if self.evaluation_split is not DatasetSplit.SELECTION:
            raise ResearchContractError(ResearchContractErrorCode.OPTIMIZATION_LEAKAGE)
        for candidate in self.candidates:
            if any(
                evidence.split is not DatasetSplit.DEVELOPMENT
                or evidence.dataset_fingerprint == self.dataset_fingerprint
                for evidence in candidate.optimization_evidence
            ):
                raise ResearchContractError(
                    ResearchContractErrorCode.OPTIMIZATION_LEAKAGE
                )
            if candidate.prompt_override_id is None:
                if candidate.optimization_evidence:
                    raise ResearchContractError(
                        ResearchContractErrorCode.OPTIMIZATION_LEAKAGE
                    )
                continue
            if candidate.prompt_override_id == self.common_prompt_id:
                raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
            if not candidate.optimization_evidence:
                raise ResearchContractError(
                    ResearchContractErrorCode.TUNED_EVIDENCE_REQUIRED
                )

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        *,
        experiment_id: str,
        track: ResearchTrack,
        common_prompt_id: str,
        tool_contract_version: ContractVersion,
        budget: EpisodeBudget,
        dataset_fingerprint: str,
        evaluation_split: DatasetSplit,
        candidates: tuple[ExperimentCandidate, ...],
        dataset_schema_version: int = 1,
    ) -> ExperimentManifest:
        """Create a validated content-addressed experiment manifest."""
        if (
            not isinstance(track, ResearchTrack)
            or type(tool_contract_version) is not ContractVersion
            or not isinstance(budget, EpisodeBudget)
            or not isinstance(evaluation_split, DatasetSplit)
            or type(candidates) is not tuple
        ):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
        body = _manifest_body(
            experiment_id=experiment_id,
            track=track,
            common_prompt_id=common_prompt_id,
            tool_contract_version=tool_contract_version,
            budget=budget,
            dataset_fingerprint=dataset_fingerprint,
            dataset_schema_version=dataset_schema_version,
            evaluation_split=evaluation_split,
            candidates=candidates,
        )
        return cls(
            experiment_id=experiment_id,
            track=track,
            common_prompt_id=common_prompt_id,
            tool_contract_version=tool_contract_version,
            budget=budget,
            dataset_fingerprint=dataset_fingerprint,
            dataset_schema_version=dataset_schema_version,
            evaluation_split=evaluation_split,
            candidates=candidates,
            manifest_id=content_id(
                "experiment-manifest",
                cast("JsonValue", body),
            ),
        )

    def _body(self) -> dict[str, JsonValue]:
        return _manifest_body(
            experiment_id=self.experiment_id,
            track=self.track,
            common_prompt_id=self.common_prompt_id,
            tool_contract_version=self.tool_contract_version,
            budget=self.budget,
            dataset_fingerprint=self.dataset_fingerprint,
            dataset_schema_version=self.dataset_schema_version,
            evaluation_split=self.evaluation_split,
            candidates=self.candidates,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the complete canonical manifest."""
        return {**self._body(), "manifest_id": self.manifest_id}

    def canonical_bytes(self) -> bytes:
        """Return byte-stable manifest bytes."""
        return canonical_bytes(cast("JsonValue", self.to_json_value()))

    def candidate(self, candidate_id: str) -> ExperimentCandidate:
        """Resolve one declared candidate without order dependence."""
        if not valid_identifier(candidate_id):
            raise ResearchContractError(ResearchContractErrorCode.INVALID_MANIFEST)
        for candidate in self.candidates:
            if candidate.candidate_id == candidate_id:
                return candidate
        raise ResearchContractError(ResearchContractErrorCode.RUN_DEFINITION_MISMATCH)


class MetricDirection(StrEnum):
    """Whether a declared selection metric is minimized or maximized."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


@dataclass(frozen=True, slots=True)
class MetricValue:
    """One finite named candidate metric."""

    name: str
    value: int | float

    def __post_init__(self) -> None:
        """Reject coercible, non-finite, or noncanonical metrics."""
        if (
            not isinstance(self.name, str)
            or _METRIC_PATTERN.fullmatch(self.name) is None
            or isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(self.value)
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.RESULT_RECORD_MISMATCH
            )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical metric data."""
        return {"name": self.name, "value": self.value}


@dataclass(frozen=True, slots=True)
class SelectionCriterion:
    """One declared primary or tie-break metric."""

    metric: str
    direction: MetricDirection

    def __post_init__(self) -> None:
        """Validate criterion name and ordering direction."""
        if (
            not isinstance(self.metric, str)
            or _METRIC_PATTERN.fullmatch(self.metric) is None
            or not isinstance(self.direction, MetricDirection)
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.INVALID_SELECTION_RULE
            )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical criterion data."""
        return {"direction": self.direction.value, "metric": self.metric}


@dataclass(frozen=True, slots=True)
class SelectionRule:
    """Primary metric and ordered deterministic tie-breakers."""

    primary: SelectionCriterion
    tie_breakers: tuple[SelectionCriterion, ...] = ()

    def __post_init__(self) -> None:
        """Require immutable, unique, explicitly ordered criteria."""
        if (
            not isinstance(self.primary, SelectionCriterion)
            or type(self.tie_breakers) is not tuple
            or any(
                not isinstance(criterion, SelectionCriterion)
                for criterion in self.tie_breakers
            )
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.INVALID_SELECTION_RULE
            )
        metrics = tuple(criterion.metric for criterion in self.criteria)
        if len(metrics) != len(set(metrics)):
            raise ResearchContractError(
                ResearchContractErrorCode.INVALID_SELECTION_RULE
            )

    @property
    def criteria(self) -> tuple[SelectionCriterion, ...]:
        """Return primary followed by declared tie-breakers."""
        return (self.primary, *self.tie_breakers)

    @property
    def rule_id(self) -> str:
        """Return the content identity of the selection rule."""
        return content_id(
            "selection-rule",
            cast(
                "JsonValue",
                {
                    "criteria": [
                        criterion.to_json_value() for criterion in self.criteria
                    ],
                    "schema_version": 1,
                },
            ),
        )


@dataclass(frozen=True, slots=True)
class CandidateResultRecord:
    """Selection result provenance for exactly one declared candidate."""

    candidate_id: str
    track: ResearchTrack
    experiment_manifest_id: str
    run_definition_id: str
    dataset_fingerprint: str
    metrics: tuple[MetricValue, ...]
    eligible: bool = True
    exclusion_reason: str | None = None

    def __post_init__(self) -> None:
        """Require complete immutable provenance and coherent eligibility."""
        if (
            not valid_identifier(self.candidate_id)
            or not isinstance(self.track, ResearchTrack)
            or any(
                not isinstance(identifier, str)
                or CONTENT_ID_PATTERN.fullmatch(identifier) is None
                for identifier in (
                    self.experiment_manifest_id,
                    self.run_definition_id,
                    self.dataset_fingerprint,
                )
            )
            or type(self.metrics) is not tuple
            or any(not isinstance(metric, MetricValue) for metric in self.metrics)
            or not isinstance(self.eligible, bool)
            or (self.eligible and self.exclusion_reason is not None)
            or (
                not self.eligible
                and (
                    not isinstance(self.exclusion_reason, str)
                    or _DETAIL_PATTERN.fullmatch(self.exclusion_reason) is None
                )
            )
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.RESULT_RECORD_MISMATCH
            )
        names = tuple(metric.name for metric in self.metrics)
        if names != tuple(sorted(names)) or len(names) != len(set(names)):
            raise ResearchContractError(
                ResearchContractErrorCode.RESULT_RECORD_MISMATCH
            )

    def metric(self, name: str) -> int | float:
        """Return a declared metric or fail the reproducibility check."""
        for metric in self.metrics:
            if metric.name == name:
                return metric.value
        raise ResearchContractError(ResearchContractErrorCode.RESULT_RECORD_MISMATCH)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return canonical candidate result provenance."""
        return {
            "candidate_id": self.candidate_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "eligible": self.eligible,
            "exclusion_reason": self.exclusion_reason,
            "experiment_manifest_id": self.experiment_manifest_id,
            "metrics": [metric.to_json_value() for metric in self.metrics],
            "run_definition_id": self.run_definition_id,
            "track": self.track.value,
        }


def aggregation_track(
    records: tuple[CandidateResultRecord, ...],
) -> ResearchTrack:
    """Return the sole track or reject cross-track aggregation."""
    if (
        type(records) is not tuple
        or not records
        or any(not isinstance(record, CandidateResultRecord) for record in records)
    ):
        raise ResearchContractError(ResearchContractErrorCode.RESULT_RECORD_MISMATCH)
    tracks = {record.track for record in records}
    if len(tracks) != 1:
        raise ResearchContractError(
            ResearchContractErrorCode.TRACK_AGGREGATION_FORBIDDEN
        )
    return next(iter(tracks))


def _records_id(records: tuple[CandidateResultRecord, ...]) -> str:
    return content_id(
        "candidate-result-records",
        cast(
            "JsonValue",
            {
                "records": [
                    record.to_json_value()
                    for record in sorted(records, key=lambda item: item.candidate_id)
                ],
                "schema_version": 1,
            },
        ),
    )


@dataclass(frozen=True, slots=True)
class CandidateSelectionDecision:
    """Reproducible ranked selection derived from manifest and records."""

    selected_candidate_id: str
    ranked_candidate_ids: tuple[str, ...]
    experiment_manifest_id: str
    rule_id: str
    records_id: str

    def __post_init__(self) -> None:
        """Validate immutable decision provenance."""
        if (
            not valid_identifier(self.selected_candidate_id)
            or type(self.ranked_candidate_ids) is not tuple
            or not self.ranked_candidate_ids
            or self.ranked_candidate_ids[0] != self.selected_candidate_id
            or any(
                not valid_identifier(candidate_id)
                for candidate_id in self.ranked_candidate_ids
            )
            or len(self.ranked_candidate_ids) != len(set(self.ranked_candidate_ids))
            or any(
                not isinstance(identifier, str)
                or CONTENT_ID_PATTERN.fullmatch(identifier) is None
                for identifier in (
                    self.experiment_manifest_id,
                    self.rule_id,
                    self.records_id,
                )
            )
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.RESULT_RECORD_MISMATCH
            )


def select_best_candidate(
    manifest: ExperimentManifest,
    records: tuple[CandidateResultRecord, ...],
    rule: SelectionRule,
) -> CandidateSelectionDecision:
    """Select deterministically using declared metrics and tie-breakers."""
    if not isinstance(manifest, ExperimentManifest) or not isinstance(
        rule, SelectionRule
    ):
        raise ResearchContractError(ResearchContractErrorCode.RESULT_RECORD_MISMATCH)
    if aggregation_track(records) is not manifest.track:
        raise ResearchContractError(
            ResearchContractErrorCode.TRACK_AGGREGATION_FORBIDDEN
        )
    expected_ids = {candidate.candidate_id for candidate in manifest.candidates}
    actual_ids = {record.candidate_id for record in records}
    run_definition_ids = {record.run_definition_id for record in records}
    if (
        len(records) != len(actual_ids)
        or len(records) != len(run_definition_ids)
        or actual_ids != expected_ids
    ):
        raise ResearchContractError(ResearchContractErrorCode.RESULT_RECORD_MISMATCH)
    for record in records:
        if (
            record.experiment_manifest_id != manifest.manifest_id
            or record.dataset_fingerprint != manifest.dataset_fingerprint
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.RESULT_RECORD_MISMATCH
            )
        if record.eligible:
            for criterion in rule.criteria:
                record.metric(criterion.metric)
    ranked = sorted(
        (record for record in records if record.eligible),
        key=lambda item: item.candidate_id,
    )
    if not ranked:
        raise ResearchContractError(ResearchContractErrorCode.NO_ELIGIBLE_CANDIDATE)
    for criterion in reversed(rule.criteria):
        metric_name = criterion.metric
        ranked.sort(
            key=lambda item: item.metric(metric_name),
            reverse=criterion.direction is MetricDirection.HIGHER_IS_BETTER,
        )
    ranked_ids = tuple(record.candidate_id for record in ranked)
    return CandidateSelectionDecision(
        selected_candidate_id=ranked_ids[0],
        ranked_candidate_ids=ranked_ids,
        experiment_manifest_id=manifest.manifest_id,
        rule_id=rule.rule_id,
        records_id=_records_id(records),
    )


def _run_body(
    *,
    candidate_id: str,
    model: ModelRegistration,
    prompt: PromptVersion,
    manifest: ExperimentManifest,
) -> dict[str, JsonValue]:
    return {
        "budget_id": budget_contract_id(manifest.budget),
        "budget_schema_version": BUDGET_CONTRACT_SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "dataset_fingerprint": manifest.dataset_fingerprint,
        "dataset_schema_version": manifest.dataset_schema_version,
        "generation_settings_fingerprint": model.generation_settings.fingerprint,
        "model_registration_id": model.registration_id,
        "model_registration_schema_version": model.schema_version,
        "prompt_version_id": prompt.prompt_version_id,
        "prompt_version_schema_version": prompt.schema_version,
        "schema_version": RUN_DEFINITION_SCHEMA_VERSION,
        "tool_contract_version": manifest.tool_contract_version.serialized,
        "track": manifest.track.value,
        "track_manifest_id": manifest.manifest_id,
        "track_manifest_schema_version": manifest.schema_version,
    }


@dataclass(frozen=True, slots=True)
class RunDefinition:
    """Complete immutable pre-run identity for one candidate evaluation."""

    candidate_id: str
    model_registration_id: str
    model_registration_schema_version: int
    generation_settings_fingerprint: str
    prompt_version_id: str
    prompt_version_schema_version: int
    tool_contract_version: ContractVersion
    budget_id: str
    budget_schema_version: int
    dataset_fingerprint: str
    dataset_schema_version: int
    track: ResearchTrack
    track_manifest_id: str
    track_manifest_schema_version: int
    definition_id: str
    schema_version: int = RUN_DEFINITION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Reject partial, mutable, annotation-only, or forged identities."""
        content_ids = (
            self.model_registration_id,
            self.generation_settings_fingerprint,
            self.prompt_version_id,
            self.budget_id,
            self.dataset_fingerprint,
            self.track_manifest_id,
            self.definition_id,
        )
        version_values = (
            self.model_registration_schema_version,
            self.prompt_version_schema_version,
            self.budget_schema_version,
            self.dataset_schema_version,
            self.track_manifest_schema_version,
        )
        if (
            not valid_identifier(self.candidate_id)
            or any(
                not isinstance(identifier, str)
                or CONTENT_ID_PATTERN.fullmatch(identifier) is None
                for identifier in content_ids
            )
            or any(
                type(version) is not int or version <= 0 for version in version_values
            )
            or type(self.tool_contract_version) is not ContractVersion
            or not isinstance(self.track, ResearchTrack)
            or type(self.schema_version) is not int
            or self.schema_version != RUN_DEFINITION_SCHEMA_VERSION
        ):
            raise ResearchContractError(
                ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
            )
        body = self.to_json_value()
        del body["definition_id"]
        expected = content_id("run-definition", cast("JsonValue", body))
        if self.definition_id != expected:
            raise ResearchContractError(
                ResearchContractErrorCode.RUN_DEFINITION_MISMATCH
            )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return complete immutable run provenance."""
        return {
            "budget_id": self.budget_id,
            "budget_schema_version": self.budget_schema_version,
            "candidate_id": self.candidate_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_schema_version": self.dataset_schema_version,
            "definition_id": self.definition_id,
            "generation_settings_fingerprint": self.generation_settings_fingerprint,
            "model_registration_id": self.model_registration_id,
            "model_registration_schema_version": self.model_registration_schema_version,
            "prompt_version_id": self.prompt_version_id,
            "prompt_version_schema_version": self.prompt_version_schema_version,
            "schema_version": self.schema_version,
            "tool_contract_version": self.tool_contract_version.serialized,
            "track": self.track.value,
            "track_manifest_id": self.track_manifest_id,
            "track_manifest_schema_version": self.track_manifest_schema_version,
        }

    def canonical_bytes(self) -> bytes:
        """Return byte-stable run-definition bytes."""
        return canonical_bytes(cast("JsonValue", self.to_json_value()))


def build_run_definition(
    *,
    manifest: ExperimentManifest,
    candidate_id: str,
    model: ModelRegistration,
    prompt: PromptVersion,
) -> RunDefinition:
    """Bind exact registry records to one immutable experiment candidate."""
    if (
        not isinstance(manifest, ExperimentManifest)
        or not isinstance(model, ModelRegistration)
        or not isinstance(prompt, PromptVersion)
    ):
        raise ResearchContractError(ResearchContractErrorCode.RUN_DEFINITION_MISMATCH)
    candidate = manifest.candidate(candidate_id)
    if (
        candidate.model_registration_id != model.registration_id
        or candidate.effective_prompt_id(manifest.common_prompt_id)
        != prompt.prompt_version_id
    ):
        raise ResearchContractError(ResearchContractErrorCode.RUN_DEFINITION_MISMATCH)
    body = _run_body(
        candidate_id=candidate_id,
        model=model,
        prompt=prompt,
        manifest=manifest,
    )
    return RunDefinition(
        candidate_id=candidate_id,
        model_registration_id=model.registration_id,
        model_registration_schema_version=model.schema_version,
        generation_settings_fingerprint=model.generation_settings.fingerprint,
        prompt_version_id=prompt.prompt_version_id,
        prompt_version_schema_version=prompt.schema_version,
        tool_contract_version=manifest.tool_contract_version,
        budget_id=budget_contract_id(manifest.budget),
        budget_schema_version=BUDGET_CONTRACT_SCHEMA_VERSION,
        dataset_fingerprint=manifest.dataset_fingerprint,
        dataset_schema_version=manifest.dataset_schema_version,
        track=manifest.track,
        track_manifest_id=manifest.manifest_id,
        track_manifest_schema_version=manifest.schema_version,
        definition_id=content_id(
            "run-definition",
            cast("JsonValue", body),
        ),
    )


__all__ = [
    "BUDGET_CONTRACT_SCHEMA_VERSION",
    "EXPERIMENT_MANIFEST_SCHEMA_VERSION",
    "RUN_DEFINITION_SCHEMA_VERSION",
    "CandidateResultRecord",
    "CandidateSelectionDecision",
    "DatasetSplit",
    "ExperimentCandidate",
    "ExperimentManifest",
    "MetricDirection",
    "MetricValue",
    "OptimizationEvidence",
    "ResearchContractError",
    "ResearchContractErrorCode",
    "ResearchTrack",
    "RunDefinition",
    "SelectionCriterion",
    "SelectionRule",
    "aggregation_track",
    "budget_contract_id",
    "build_run_definition",
    "select_best_candidate",
]
