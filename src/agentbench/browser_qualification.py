"""Typed T18 browser qualification adapters for T15-T17 public contracts."""

from __future__ import annotations

import hashlib
import re
from dataclasses import InitVar, dataclass
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

from agentbench.artifact_core import canonical_json_text
from agentbench.browser_ci import (
    DEFAULT_RUN_TIMEOUT_SECONDS,
    BrowserCiConfigurationError,
    BrowserDeterminism,
    BrowserInstallationEvidence,
    BrowserRuntimeLock,
    JsonValue,
    expected_public_browser_outcomes,
    logical_outcome_document,
)
from agentbench.ci_artifacts import FileEvidence
from agentbench.policy import Environment
from agentbench.resilience import SuiteMode
from agentbench.results import (
    ArtifactKind,
    ArtifactRecord,
    ArtifactSanitizer,
    ArtifactStore,
    RunRecord,
    VerifiedArtifactSnapshot,
)
from agentbench.runner import (
    CapturedArtifact,
    EpisodeExecution,
    FrozenRunPlan,
    PlannedEpisode,
    VerifiedEpisodeExecution,
    execution_outcome_class,
    persisted_result_fingerprint,
    suite_ledger_run_id,
    suite_run_plan,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._:-]{0,255}")
_BROWSER_VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){3}")
_MAX_RUNS = 100
_BROWSER_LOCK_MAX_BYTES = 16_384
_DEPENDENCY_LOCK_MAX_BYTES = 16 * 1024 * 1024
_BROWSER_METADATA_MAX_BYTES = 1024 * 1024
_BROWSER_EXECUTABLE_MAX_BYTES = 512 * 1024 * 1024
_ARTIFACT_MANIFEST_MAX_BYTES = 1024 * 1024
_EXPECTED_LOGICAL_SHA256 = hashlib.sha256(
    logical_outcome_document(expected_public_browser_outcomes())
).hexdigest()
_EVIDENCE_FIELDS = frozenset(
    {
        "artifact_manifests",
        "attempted_runs",
        "browser_lock",
        "browser_lock_file",
        "completed_runs",
        "dependency_lock",
        "determinism",
        "first_failure_reason",
        "first_failure_run",
        "installation",
        "logical_outcome_sha256",
        "platform",
        "process_tree_reaped",
        "requested_runs",
        "run_timeout_seconds",
        "schema_version",
    }
)
_DETERMINISM_FIELDS = frozenset(
    {
        "animations",
        "clock",
        "locale",
        "reduced_motion",
        "retries",
        "seed",
        "timezone",
        "viewport",
        "workers",
    }
)
_INSTALLATION_FIELDS = frozenset(
    {
        "browser_metadata",
        "chromium_executable",
        "launched_chromium_version",
    }
)
_LINK_FIELDS = frozenset(
    {
        "browser_fingerprint",
        "dependency_lock_fingerprint",
        "episode_id",
        "evidence_sha256",
        "plan_id",
        "result_fingerprint",
        "suite",
    }
)
_QUALIFICATION_METADATA_FIELDS = frozenset({"kind", "linkage", "schema_version"})
_QUALIFICATION_PAYLOAD_FIELDS = frozenset(
    {"evidence", "kind", "linkage", "schema_version"}
)
_FINGERPRINT_FIELDS = frozenset(
    {
        "agent",
        "browser",
        "dataset",
        "dependency_lock",
        "environment",
        "protocol",
        "simulator",
        "source_commit",
    }
)
_QUALIFICATION_KIND = "browser_ci_qualification"
_EVIDENCE_MARKER = object()
_PROVIDER_MARKER = object()


def _invalid() -> BrowserCiConfigurationError:
    return BrowserCiConfigurationError("invalid browser qualification")


def _object(value: object, fields: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != fields:
        raise _invalid()
    return cast("dict[str, object]", value)


def _integer(value: object, *, minimum: int = 0, maximum: int | None = None) -> int:
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise _invalid()
    return value


def _string(value: object) -> str:
    if type(value) is not str:
        raise _invalid()
    return value


def _hash(value: object) -> str:
    text = _string(value)
    if _SHA256.fullmatch(text) is None:
        raise _invalid()
    return text


def _file_evidence(value: object, *, maximum: int) -> FileEvidence:
    body = _object(value, frozenset({"sha256", "size_bytes"}))
    size = _integer(
        body["size_bytes"],
        minimum=1,
        maximum=maximum,
    )
    return FileEvidence(size_bytes=size, sha256=_hash(body["sha256"]))


def _file_evidence_value(value: FileEvidence) -> dict[str, JsonValue]:
    return {"sha256": value.sha256, "size_bytes": value.size_bytes}


def _determinism(value: object) -> BrowserDeterminism:
    body = _object(value, _DETERMINISM_FIELDS)
    viewport = _object(body["viewport"], frozenset({"height", "width"}))
    for field in ("retries", "seed", "workers"):
        _integer(body[field])
    for field in (
        "animations",
        "clock",
        "locale",
        "reduced_motion",
        "timezone",
    ):
        _string(body[field])
    return BrowserDeterminism(
        timezone=cast("str", body["timezone"]),
        locale=cast("str", body["locale"]),
        viewport_width=_integer(viewport["width"], minimum=1),
        viewport_height=_integer(viewport["height"], minimum=1),
        clock_iso=cast("str", body["clock"]),
        animations=cast("str", body["animations"]),
        reduced_motion=cast("str", body["reduced_motion"]),
        seed=cast("int", body["seed"]),
        retries=cast("int", body["retries"]),
        workers=cast("int", body["workers"]),
    )


def _installation(
    value: object,
    *,
    expected: BrowserRuntimeLock,
) -> BrowserInstallationEvidence:
    body = _object(value, _INSTALLATION_FIELDS)
    launched_version = _string(body["launched_chromium_version"])
    if (
        _BROWSER_VERSION.fullmatch(launched_version) is None
        or launched_version != expected.chromium_version
    ):
        raise _invalid()
    return BrowserInstallationEvidence(
        launched_chromium_version=launched_version,
        browser_metadata=_file_evidence(
            body["browser_metadata"],
            maximum=_BROWSER_METADATA_MAX_BYTES,
        ),
        chromium_executable=_file_evidence(
            body["chromium_executable"],
            maximum=_BROWSER_EXECUTABLE_MAX_BYTES,
        ),
    )


def _canonical_hash(value: Mapping[str, JsonValue]) -> str:
    return hashlib.sha256(canonical_json_text(dict(value)).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class BrowserCiEvidence:
    """Successful, path-free browser repetition evidence."""

    platform: str
    browser_lock: BrowserRuntimeLock
    browser_lock_file: FileEvidence
    dependency_lock: FileEvidence
    installation: BrowserInstallationEvidence
    determinism: BrowserDeterminism
    requested_runs: int
    attempted_runs: int
    completed_runs: int
    logical_outcome_sha256: str
    artifact_manifests: tuple[tuple[int, FileEvidence], ...]
    schema_version: int = 1
    _marker: InitVar[object] = None

    def __post_init__(self, _marker: object) -> None:
        """Allow construction only through the exact-schema parser."""
        if (
            _marker is not _EVIDENCE_MARKER
            or self.platform not in {"linux", "windows"}
            or not isinstance(self.browser_lock, BrowserRuntimeLock)
            or not isinstance(self.browser_lock_file, FileEvidence)
            or not isinstance(self.dependency_lock, FileEvidence)
            or not isinstance(self.installation, BrowserInstallationEvidence)
            or not isinstance(self.determinism, BrowserDeterminism)
            or type(self.requested_runs) is not int
            or not 1 <= self.requested_runs <= _MAX_RUNS
            or self.attempted_runs != self.requested_runs
            or self.completed_runs != self.requested_runs
            or _SHA256.fullmatch(self.logical_outcome_sha256) is None
            or type(self.artifact_manifests) is not tuple
            or tuple(run for run, _ in self.artifact_manifests)
            != tuple(range(1, self.requested_runs + 1))
        ):
            raise _invalid()

    @classmethod
    def from_json(cls, value: object) -> BrowserCiEvidence:
        """Parse only complete successful output from ``run_browser_repeats``."""
        body = _object(value, _EVIDENCE_FIELDS)
        if (
            _integer(body["schema_version"], minimum=1, maximum=1) != 1
            or body["first_failure_reason"] is not None
            or body["first_failure_run"] is not None
            or body["process_tree_reaped"] is not True
            or _integer(
                body["run_timeout_seconds"],
                minimum=DEFAULT_RUN_TIMEOUT_SECONDS,
                maximum=DEFAULT_RUN_TIMEOUT_SECONDS,
            )
            != DEFAULT_RUN_TIMEOUT_SECONDS
        ):
            raise _invalid()
        requested = _integer(
            body["requested_runs"],
            minimum=1,
            maximum=_MAX_RUNS,
        )
        if (
            _integer(body["attempted_runs"], minimum=1, maximum=_MAX_RUNS) != requested
            or _integer(body["completed_runs"], minimum=1, maximum=_MAX_RUNS)
            != requested
        ):
            raise _invalid()
        platform_name = _string(body["platform"])
        if platform_name not in {"linux", "windows"}:
            raise _invalid()
        lock_body = _object(
            body["browser_lock"],
            frozenset(
                {
                    "chromium_revision",
                    "chromium_version",
                    "playwright_python",
                    "schema_version",
                }
            ),
        )
        lock = BrowserRuntimeLock.from_json(lock_body)
        dependency = _object(
            body["dependency_lock"],
            frozenset({"name", "sha256", "size_bytes"}),
        )
        if dependency["name"] != "uv.lock":
            raise _invalid()
        raw_manifests = body["artifact_manifests"]
        if not isinstance(raw_manifests, list) or len(raw_manifests) != requested:
            raise _invalid()
        manifests: list[tuple[int, FileEvidence]] = []
        for expected_run, raw_manifest in enumerate(raw_manifests, 1):
            manifest = _object(
                raw_manifest,
                frozenset({"run", "sha256", "size_bytes"}),
            )
            if _integer(manifest["run"], minimum=1, maximum=_MAX_RUNS) != expected_run:
                raise _invalid()
            manifests.append(
                (
                    expected_run,
                    _file_evidence(
                        {
                            "sha256": manifest["sha256"],
                            "size_bytes": manifest["size_bytes"],
                        },
                        maximum=_ARTIFACT_MANIFEST_MAX_BYTES,
                    ),
                )
            )
        logical_sha256 = _hash(body["logical_outcome_sha256"])
        if logical_sha256 != _EXPECTED_LOGICAL_SHA256:
            raise _invalid()
        return cls(
            platform=platform_name,
            browser_lock=lock,
            browser_lock_file=_file_evidence(
                body["browser_lock_file"],
                maximum=_BROWSER_LOCK_MAX_BYTES,
            ),
            dependency_lock=_file_evidence(
                {
                    "sha256": dependency["sha256"],
                    "size_bytes": dependency["size_bytes"],
                },
                maximum=_DEPENDENCY_LOCK_MAX_BYTES,
            ),
            installation=_installation(body["installation"], expected=lock),
            determinism=_determinism(body["determinism"]),
            requested_runs=requested,
            attempted_runs=requested,
            completed_runs=requested,
            logical_outcome_sha256=logical_sha256,
            artifact_manifests=tuple(manifests),
            _marker=_EVIDENCE_MARKER,
        )

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return the exact safe evidence schema persisted by T15."""
        return {
            "artifact_manifests": [
                {
                    "run": run,
                    **_file_evidence_value(evidence),
                }
                for run, evidence in self.artifact_manifests
            ],
            "attempted_runs": self.attempted_runs,
            "browser_lock": self.browser_lock.to_json_value(),
            "browser_lock_file": _file_evidence_value(self.browser_lock_file),
            "completed_runs": self.completed_runs,
            "dependency_lock": {
                "name": "uv.lock",
                **_file_evidence_value(self.dependency_lock),
            },
            "determinism": self.determinism.to_json_value(),
            "first_failure_reason": None,
            "first_failure_run": None,
            "installation": self.installation.to_json_value(),
            "logical_outcome_sha256": self.logical_outcome_sha256,
            "platform": self.platform,
            "process_tree_reaped": True,
            "requested_runs": self.requested_runs,
            "run_timeout_seconds": DEFAULT_RUN_TIMEOUT_SECONDS,
            "schema_version": self.schema_version,
        }

    @property
    def sha256(self) -> str:
        """Hash the canonical path-free evidence value."""
        return _canonical_hash(self.to_json_value())


@dataclass(frozen=True, slots=True)
class _EpisodeBinding:
    episode_id: str
    fingerprint: str
    sequence: int


@dataclass(frozen=True, slots=True)
class BrowserCiArtifactProvider:
    """Attach one successful public qualification to one selected T16 result."""

    evidence: BrowserCiEvidence
    sanitizer: ArtifactSanitizer
    suite: SuiteMode
    suite_plan_id: str
    suite_run_id: str
    selected_episode_id: str
    browser_fingerprint: str
    dependency_lock_fingerprint: str
    episodes: tuple[_EpisodeBinding, ...]
    _marker: InitVar[object] = None

    def __post_init__(self, _marker: object) -> None:
        """Allow construction only through the fully validated binder."""
        if (
            _marker is not _PROVIDER_MARKER
            or not isinstance(self.evidence, BrowserCiEvidence)
            or not isinstance(self.sanitizer, ArtifactSanitizer)
            or not isinstance(self.suite, SuiteMode)
            or _SHA256.fullmatch(self.suite_plan_id) is None
            or _SHA256.fullmatch(self.browser_fingerprint) is None
            or _SHA256.fullmatch(self.dependency_lock_fingerprint) is None
            or type(self.episodes) is not tuple
            or not self.episodes
            or self.selected_episode_id
            not in {item.episode_id for item in self.episodes}
        ):
            raise _invalid()

    @classmethod
    def bind(  # noqa: PLR0913
        cls,
        *,
        evidence: BrowserCiEvidence,
        parent_run: RunRecord,
        plan: FrozenRunPlan,
        suite: SuiteMode,
        sanitizer: ArtifactSanitizer,
        selected_episode_id: str,
    ) -> BrowserCiArtifactProvider:
        """Bind evidence to one benchmark-only public suite before mutation."""
        if (
            not isinstance(evidence, BrowserCiEvidence)
            or not isinstance(parent_run, RunRecord)
            or not isinstance(plan, FrozenRunPlan)
            or not isinstance(suite, SuiteMode)
            or not isinstance(sanitizer, ArtifactSanitizer)
            or type(selected_episode_id) is not str
            or parent_run.environment is not Environment.BENCHMARK
            or parent_run.run_id != plan.run_id
            or parent_run.campaign_id != plan.campaign_id
        ):
            raise _invalid()
        scoped = suite_run_plan(plan, suite)
        if (
            any(
                item.spec.visibility != "public" or item.spec.split == "final"
                for item in scoped.episodes
            )
            or selected_episode_id not in {item.episode_id for item in scoped.episodes}
            or plan.fingerprints.browser != evidence.browser_lock_file.sha256
            or plan.fingerprints.dependency_lock != evidence.dependency_lock.sha256
        ):
            raise _invalid()
        return cls(
            evidence=evidence,
            sanitizer=sanitizer,
            suite=suite,
            suite_plan_id=scoped.plan_id,
            suite_run_id=suite_ledger_run_id(plan, suite),
            selected_episode_id=selected_episode_id,
            browser_fingerprint=plan.fingerprints.browser,
            dependency_lock_fingerprint=plan.fingerprints.dependency_lock,
            episodes=tuple(
                _EpisodeBinding(
                    item.episode_id,
                    item.spec.fingerprint,
                    item.sequence,
                )
                for item in scoped.episodes
            ),
            _marker=_PROVIDER_MARKER,
        )

    def __call__(
        self,
        planned: PlannedEpisode,
        execution: EpisodeExecution,
    ) -> tuple[CapturedArtifact, ...]:
        """Create one T15 capability only for the explicitly selected result."""
        if not isinstance(planned, PlannedEpisode) or not isinstance(
            execution, EpisodeExecution
        ):
            raise _invalid()
        binding = next(
            (item for item in self.episodes if item.episode_id == planned.episode_id),
            None,
        )
        if (
            binding is None
            or planned.suite is not self.suite
            or binding.fingerprint != planned.spec.fingerprint
            or binding.sequence != planned.sequence
            or execution.episode_id != planned.episode_id
            or execution.sequence != planned.sequence
        ):
            raise _invalid()
        if planned.episode_id != self.selected_episode_id:
            return ()
        outcome = execution_outcome_class(execution)
        result_fingerprint = persisted_result_fingerprint(
            execution,
            plan_id=self.suite_plan_id,
            suite=self.suite,
            sanitizer=self.sanitizer,
            environment=Environment.BENCHMARK,
        )
        linkage: dict[str, JsonValue] = {
            "browser_fingerprint": self.browser_fingerprint,
            "dependency_lock_fingerprint": self.dependency_lock_fingerprint,
            "episode_id": planned.episode_id,
            "evidence_sha256": self.evidence.sha256,
            "plan_id": self.suite_plan_id,
            "result_fingerprint": result_fingerprint,
            "suite": self.suite.value,
        }
        payload = self.sanitizer.sanitize_for(
            {
                "evidence": self.evidence.to_json_value(),
                "kind": _QUALIFICATION_KIND,
                "linkage": linkage,
                "schema_version": 1,
            },
            environment=Environment.BENCHMARK,
            outcome=outcome,
            artifact_kind=ArtifactKind.ARTIFACT,
        )
        metadata = self.sanitizer.sanitize_for(
            {
                "kind": _QUALIFICATION_KIND,
                "linkage": linkage,
                "schema_version": 1,
            },
            environment=Environment.BENCHMARK,
            outcome=outcome,
            artifact_kind=ArtifactKind.ARTIFACT,
        )
        content = canonical_json_text(payload.to_json_value()).encode()
        record = ArtifactRecord.create(
            run_id=self.suite_run_id,
            episode_id=planned.episode_id,
            artifact_id=(
                f"browser-ci-{self.evidence.sha256[:16]}-{result_fingerprint[:16]}"
            ),
            terminal_outcome=outcome,
            media_type="application/json",
            content_sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            metadata=metadata,
        )
        return (CapturedArtifact(record=record, content=payload),)


@dataclass(frozen=True, slots=True)
class BrowserCiQualificationLink:
    """Verified report-facing link to one immutable browser qualification."""

    artifact_record_id: str
    evidence_sha256: str
    platform: str
    completed_runs: int
    browser_version: str
    episode_id: str
    result_fingerprint: str

    def __post_init__(self) -> None:
        """Reject forged or partial report provenance values."""
        if (
            type(self.artifact_record_id) is not str
            or _SHA256.fullmatch(self.artifact_record_id) is None
            or type(self.evidence_sha256) is not str
            or _SHA256.fullmatch(self.evidence_sha256) is None
            or type(self.platform) is not str
            or self.platform not in {"linux", "windows"}
            or type(self.completed_runs) is not int
            or not 1 <= self.completed_runs <= _MAX_RUNS
            or type(self.browser_version) is not str
            or _BROWSER_VERSION.fullmatch(self.browser_version) is None
            or type(self.episode_id) is not str
            or _IDENTIFIER.fullmatch(self.episode_id) is None
            or type(self.result_fingerprint) is not str
            or _SHA256.fullmatch(self.result_fingerprint) is None
        ):
            raise _invalid()


def load_browser_ci_qualification(  # noqa: C901
    store: ArtifactStore,
    snapshot: VerifiedArtifactSnapshot,
    executions: tuple[VerifiedEpisodeExecution, ...],
) -> BrowserCiQualificationLink | None:
    """Validate every artifact that explicitly claims the T18 qualification kind."""
    if (
        not isinstance(store, ArtifactStore)
        or not isinstance(snapshot, VerifiedArtifactSnapshot)
        or type(executions) is not tuple
        or any(not isinstance(item, VerifiedEpisodeExecution) for item in executions)
    ):
        raise _invalid()
    claimed: list[ArtifactRecord] = []
    for artifact in snapshot.artifacts:
        metadata = artifact.metadata.to_json_value()
        if isinstance(metadata, dict) and metadata.get("kind") == _QUALIFICATION_KIND:
            claimed.append(artifact)
    if not claimed:
        return None
    if len(claimed) != 1 or snapshot.run is None:
        raise _invalid()
    artifact = claimed[0]
    qualification_metadata = _object(
        artifact.metadata.to_json_value(),
        _QUALIFICATION_METADATA_FIELDS,
    )
    if (
        qualification_metadata["kind"] != _QUALIFICATION_KIND
        or qualification_metadata["schema_version"] != 1
    ):
        raise _invalid()
    metadata_link = _object(qualification_metadata["linkage"], _LINK_FIELDS)
    payload = _object(
        store.load_verified_json_artifact(
            snapshot,
            artifact.record_id,
        ).to_json_value(),
        _QUALIFICATION_PAYLOAD_FIELDS,
    )
    if (
        payload["kind"] != _QUALIFICATION_KIND
        or payload["schema_version"] != 1
        or payload["linkage"] != metadata_link
    ):
        raise _invalid()
    evidence = BrowserCiEvidence.from_json(payload["evidence"])
    linkage = _object(payload["linkage"], _LINK_FIELDS)
    for field in (
        "browser_fingerprint",
        "dependency_lock_fingerprint",
        "evidence_sha256",
        "plan_id",
        "result_fingerprint",
    ):
        _hash(linkage[field])
    episode_id = _string(linkage["episode_id"])
    if _string(linkage["suite"]) not in {item.value for item in SuiteMode}:
        raise _invalid()
    execution = next(
        (item for item in executions if item.episode.episode_id == episode_id),
        None,
    )
    configuration = snapshot.run.effective_configuration.to_json_value()
    if not isinstance(configuration, dict):
        raise _invalid()
    fingerprints = _object(configuration.get("fingerprints"), _FINGERPRINT_FIELDS)
    if (
        execution is None
        or artifact.episode_id != episode_id
        or execution.suite.value != linkage["suite"]
        or execution.plan_id != linkage["plan_id"]
        or execution.result_fingerprint != linkage["result_fingerprint"]
        or evidence.sha256 != linkage["evidence_sha256"]
        or evidence.browser_lock_file.sha256 != linkage["browser_fingerprint"]
        or evidence.dependency_lock.sha256 != linkage["dependency_lock_fingerprint"]
        or fingerprints["browser"] != linkage["browser_fingerprint"]
        or fingerprints["dependency_lock"] != linkage["dependency_lock_fingerprint"]
    ):
        raise _invalid()
    expected_artifact_id = (
        f"browser-ci-{evidence.sha256[:16]}-{execution.result_fingerprint[:16]}"
    )
    if artifact.artifact_id != expected_artifact_id:
        raise _invalid()
    return BrowserCiQualificationLink(
        artifact_record_id=artifact.record_id,
        evidence_sha256=evidence.sha256,
        platform=evidence.platform,
        completed_runs=evidence.completed_runs,
        browser_version=evidence.installation.launched_chromium_version,
        episode_id=episode_id,
        result_fingerprint=execution.result_fingerprint,
    )


__all__ = [
    "BrowserCiArtifactProvider",
    "BrowserCiEvidence",
    "BrowserCiQualificationLink",
    "load_browser_ci_qualification",
]
