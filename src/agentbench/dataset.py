"""Strict scenario manifests, deterministic splits, and content fingerprints.

Public tooling deliberately accepts only development and selection manifests.
Final-evaluation manifests must be loaded through an explicitly privileged
call path so public commands cannot reveal holdout profiles, labels, or
expected state.
"""

import hashlib
import json
import re
import stat
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from agentbench.input_contract import InputEnvelopeV1, LineItem, OrderDocument

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type Visibility = Literal["public", "hidden"]
type Split = Literal["development", "selection", "final"]
type SuiteKind = Literal["standard", "resilience"]
type ExpectedAction = Literal["commit", "abstain"]
type DatasetPathPart = str | int

MANIFEST_SCHEMA_VERSION: Literal[1] = 1
CONTRACT_SCHEMA_VERSION: Literal[1] = 1
DEFAULT_CAMPAIGN_ID = "agentbench-v1"
DEFAULT_SUITE_VERSION = "1.0.0"
KNOWN_PROFILE_IDS = ("known-a", "known-b", "known-c")
ABSTENTION_TARGET = Decimal("0.20")
ABSTENTION_TOLERANCE = Decimal("0.02")
MIN_ITEMS = 1
MAX_ITEMS = 3
FINAL_PROFILE_COUNT = 2
FINAL_REPEATS = 3
MAX_SEED = (1 << 64) - 1

_IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_SIZE = 1024 * 1024
_PATH_ERROR_TYPE = "dataset_asset_path"
_PATH_ERROR_MESSAGE = "asset path must be canonical and relative"
_VERSION_ERROR_TYPE = "dataset_manifest_version"
_VERSION_ERROR_MESSAGE = "schema_version must be the integer 1"
_PUBLIC_COUNTS: dict[Split, int] = {
    "development": 20,
    "selection": 10,
}
_FINAL_COUNTS: dict[SuiteKind, int] = {
    "standard": 25,
    "resilience": 25,
}


class _StrictDatasetModel(BaseModel):
    """Shared no-coercion configuration for dataset boundary models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class AssetReference(_StrictDatasetModel):
    """One content-addressed asset referenced by a scenario."""

    path: str
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @field_validator("path")
    @classmethod
    def canonicalize_path(cls, value: str) -> str:
        """Store one platform-neutral relative path spelling."""
        try:
            return normalize_asset_path(value)
        except DatasetInputError as error:
            raise PydanticCustomError(
                _PATH_ERROR_TYPE,
                _PATH_ERROR_MESSAGE,
            ) from error


class ExpectedRegisteredItem(_StrictDatasetModel):
    """One line item expected in privileged final simulator state."""

    part_no: str
    num_pieces: Annotated[int, Field(ge=1)]


class ExpectedState(_StrictDatasetModel):
    """Minimal state required by the later privileged oracle."""

    mutation_count: Annotated[int, Field(ge=0)]
    registered_order_no: str | None
    registered_items: list[ExpectedRegisteredItem]


class ExpectedOutcome(_StrictDatasetModel):
    """Privileged expected action, abstention class, and terminal state."""

    action: ExpectedAction
    abstention_class: str | None
    state: ExpectedState


class Scenario(_StrictDatasetModel):
    """One deterministic benchmark episode definition."""

    scenario_id: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    case_id: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    split: Split
    visibility: Visibility
    profile_id: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    suite: SuiteKind
    suite_version: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    repeat: Annotated[int, Field(ge=0, le=FINAL_REPEATS)]
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    contract_version: Literal[1]
    input: InputEnvelopeV1
    expected: ExpectedOutcome
    assets: Annotated[list[AssetReference], Field(min_length=1)]


class SuiteManifest(_StrictDatasetModel):
    """Versioned collection of public or privileged scenarios."""

    schema_version: Literal[1]
    campaign_id: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    suite_version: Annotated[str, Field(pattern=_IDENTIFIER_PATTERN.pattern)]
    visibility: Visibility
    repeat: Annotated[int, Field(ge=1, le=FINAL_REPEATS)] | None
    scenarios: list[Scenario]

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version(cls, value: object) -> object:
        """Reject booleans and coercible representations of version one."""
        if type(value) is not int:
            raise PydanticCustomError(
                _VERSION_ERROR_TYPE,
                _VERSION_ERROR_MESSAGE,
            )
        return value


class DatasetIssueCode(StrEnum):
    """Stable machine-readable dataset validation codes."""

    INVALID_MANIFEST = "invalid_manifest"
    HIDDEN_MANIFEST_FORBIDDEN = "hidden_manifest_forbidden"
    DUPLICATE_SCENARIO_ID = "duplicate_scenario_id"
    DUPLICATE_CASE = "duplicate_case"
    INVALID_VISIBILITY = "invalid_visibility"
    INVALID_SPLIT = "invalid_split"
    INVALID_PROFILE = "invalid_profile"
    INVALID_SUITE = "invalid_suite"
    INVALID_REPEAT = "invalid_repeat"
    INVALID_SPLIT_COUNT = "invalid_split_count"
    INVALID_PROFILE_COUNT = "invalid_profile_count"
    INVALID_ITEM_COUNT = "invalid_item_count"
    INVALID_CONTRACT_VERSION = "invalid_contract_version"
    INVALID_SEED = "invalid_seed"
    INVALID_EXPECTED_OUTCOME = "invalid_expected_outcome"
    INVALID_ABSTENTION_PROPORTION = "invalid_abstention_proportion"
    DUPLICATE_ASSET_PATH = "duplicate_asset_path"
    CONFLICTING_ASSET_DIGEST = "conflicting_asset_digest"
    ASSET_MISSING = "asset_missing"
    ASSET_NOT_REGULAR = "asset_not_regular"
    ASSET_ALIAS_FORBIDDEN = "asset_alias_forbidden"
    ASSET_DIGEST_MISMATCH = "asset_digest_mismatch"
    INVALID_ASSET_ROOT = "invalid_asset_root"


_ISSUE_MESSAGES: dict[DatasetIssueCode, str] = {
    DatasetIssueCode.INVALID_MANIFEST: "The manifest is structurally invalid.",
    DatasetIssueCode.HIDDEN_MANIFEST_FORBIDDEN: (
        "Final or hidden manifests are unavailable to public commands."
    ),
    DatasetIssueCode.DUPLICATE_SCENARIO_ID: "Scenario identifiers must be unique.",
    DatasetIssueCode.DUPLICATE_CASE: "Scenario case assignments must be unique.",
    DatasetIssueCode.INVALID_VISIBILITY: "Scenario visibility is inconsistent.",
    DatasetIssueCode.INVALID_SPLIT: "Scenario split assignment is invalid.",
    DatasetIssueCode.INVALID_PROFILE: "Scenario profile assignment is invalid.",
    DatasetIssueCode.INVALID_SUITE: "Scenario suite assignment is invalid.",
    DatasetIssueCode.INVALID_REPEAT: "Scenario repeat assignment is invalid.",
    DatasetIssueCode.INVALID_SPLIT_COUNT: "The manifest split count is invalid.",
    DatasetIssueCode.INVALID_PROFILE_COUNT: "A profile case count is invalid.",
    DatasetIssueCode.INVALID_ITEM_COUNT: (
        "Each scenario must contain one to three items."
    ),
    DatasetIssueCode.INVALID_CONTRACT_VERSION: (
        "The declared input contract version is inconsistent."
    ),
    DatasetIssueCode.INVALID_SEED: "The scenario seed is not the derived seed.",
    DatasetIssueCode.INVALID_EXPECTED_OUTCOME: (
        "Expected action, abstention class, and state are inconsistent."
    ),
    DatasetIssueCode.INVALID_ABSTENTION_PROPORTION: (
        "Safe abstention must be 20% with a tolerance of two percentage points."
    ),
    DatasetIssueCode.DUPLICATE_ASSET_PATH: (
        "A scenario must not reference one asset path more than once."
    ),
    DatasetIssueCode.CONFLICTING_ASSET_DIGEST: (
        "One asset path has conflicting declared digests."
    ),
    DatasetIssueCode.ASSET_MISSING: "A referenced asset is missing.",
    DatasetIssueCode.ASSET_NOT_REGULAR: "A referenced asset is not a regular file.",
    DatasetIssueCode.ASSET_ALIAS_FORBIDDEN: (
        "Asset symlinks, junctions, and reparse aliases are forbidden."
    ),
    DatasetIssueCode.ASSET_DIGEST_MISMATCH: (
        "A referenced asset does not match its declared digest."
    ),
    DatasetIssueCode.INVALID_ASSET_ROOT: "The asset root must be a real directory.",
}


@dataclass(frozen=True, slots=True)
class DatasetIssue:
    """One stable semantic or asset-integrity violation."""

    code: DatasetIssueCode
    path: tuple[DatasetPathPart, ...] = ()

    @property
    def message(self) -> str:
        """Return a stable message that never reflects hidden input values."""
        return _ISSUE_MESSAGES[self.code]

    @property
    def json_pointer(self) -> str:
        """Return the issue path as an RFC 6901 JSON Pointer."""
        return "".join(
            f"/{str(part).replace('~', '~0').replace('/', '~1')}" for part in self.path
        )

    def as_dict(self) -> dict[str, str]:
        """Return a machine-readable public representation."""
        return {
            "code": self.code,
            "message": self.message,
            "path": self.json_pointer,
        }


@dataclass(frozen=True, slots=True)
class DatasetValidationResult:
    """Deterministically ordered semantic validation issues."""

    issues: tuple[DatasetIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether no violations were found."""
        return not self.issues


class DatasetError(Exception):
    """Carry stable issues without leaking scenario values."""

    issues: tuple[DatasetIssue, ...]

    def __init__(self, issues: DatasetIssue | Iterable[DatasetIssue]) -> None:
        """Build one deterministic aggregate exception."""
        self.issues = (issues,) if isinstance(issues, DatasetIssue) else tuple(issues)
        super().__init__(
            "; ".join(
                f"{issue.code} at {issue.json_pointer or '/'}" for issue in self.issues
            )
        )


class DatasetInputError(ValueError):
    """Reject invalid pure-function inputs without normalizing ambiguously."""


def normalize_asset_path(value: str) -> str:
    """Normalize a relative asset path to canonical POSIX separators.

    Absolute paths, drive-qualified paths, parent traversal, empty components,
    and NUL bytes are rejected. Dot components and backslashes are normalized
    so Windows and POSIX callers produce identical manifest bytes.
    """
    if not value or value != value.strip() or "\0" in value:
        raise DatasetInputError
    windows_path = PureWindowsPath(value)
    if windows_path.is_absolute() or windows_path.drive:
        raise DatasetInputError
    normalized = value.replace("\\", "/")
    if normalized.startswith("/"):
        raise DatasetInputError
    parts: list[str] = []
    for part in normalized.split("/"):
        if part == ".":
            continue
        if not part or part == "..":
            raise DatasetInputError
        parts.append(part)
    if not parts:
        raise DatasetInputError
    return PurePosixPath(*parts).as_posix()


def canonical_path_order(paths: Iterable[str]) -> tuple[str, ...]:
    """Return normalized paths ordered by their canonical UTF-8 bytes."""
    normalized = {normalize_asset_path(path) for path in paths}
    return tuple(sorted(normalized, key=lambda path: path.encode("utf-8")))


def derive_seed(
    *,
    campaign_id: str,
    suite_id: str,
    profile_id: str,
    case_id: str,
    repeat: int,
) -> int:
    """Derive an unsigned 64-bit seed from explicit stable identifiers."""
    components = (campaign_id, suite_id, profile_id, case_id)
    if (
        any(not component or component != component.strip() for component in components)
        or isinstance(repeat, bool)
        or not isinstance(repeat, int)
        or repeat < 0
        or repeat > MAX_SEED
    ):
        raise DatasetInputError
    digest = hashlib.sha256(b"agentbench-seed-v1\0")
    for component in components:
        encoded = component.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    digest.update(repeat.to_bytes(8, "big"))
    return int.from_bytes(digest.digest()[:8], "big")


def build_manifest(
    *,
    campaign_id: str,
    suite_version: str,
    visibility: Visibility,
    repeat: int | None,
    scenarios: Sequence[Scenario],
) -> SuiteManifest:
    """Build a canonically ordered manifest and enforce official allocation."""
    manifest = SuiteManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        campaign_id=campaign_id,
        suite_version=suite_version,
        visibility=visibility,
        repeat=repeat,
        scenarios=sorted(scenarios, key=lambda scenario: scenario.scenario_id),
    )
    result = validate_manifest(manifest)
    if not result.is_valid:
        raise DatasetError(result.issues)
    return manifest


def build_final_manifest(
    *,
    campaign_id: str,
    suite_version: str,
    repeat: int,
    scenarios: Sequence[Scenario],
) -> SuiteManifest:
    """Build one isolated 100-scenario final repeat.

    Callers provide the holdout scenarios and referenced private assets from
    inside the final-evaluation boundary; public tooling cannot load the
    resulting hidden manifest.
    """
    return build_manifest(
        campaign_id=campaign_id,
        suite_version=suite_version,
        visibility="hidden",
        repeat=repeat,
        scenarios=scenarios,
    )


def build_public_manifest(
    asset_root: Path,
    *,
    campaign_id: str = DEFAULT_CAMPAIGN_ID,
    suite_version: str = DEFAULT_SUITE_VERSION,
) -> SuiteManifest:
    """Build the complete neutral 60-development/30-selection manifest."""
    asset_digests = {
        profile_id: _sha256_file(_public_asset_path(asset_root, profile_id))
        for profile_id in KNOWN_PROFILE_IDS
    }
    scenarios: list[Scenario] = []
    for split, per_profile in _PUBLIC_COUNTS.items():
        for profile_id in KNOWN_PROFILE_IDS:
            scenarios.extend(
                _build_public_scenario(
                    campaign_id=campaign_id,
                    suite_version=suite_version,
                    split=split,
                    profile_id=profile_id,
                    case_number=case_number,
                    asset_digest=asset_digests[profile_id],
                )
                for case_number in range(1, per_profile + 1)
            )
    return build_manifest(
        campaign_id=campaign_id,
        suite_version=suite_version,
        visibility="public",
        repeat=None,
        scenarios=scenarios,
    )


def validate_manifest(manifest: SuiteManifest) -> DatasetValidationResult:
    """Validate duplicates, allocation, seeds, outcomes, and asset references."""
    issues: list[DatasetIssue] = []
    scenario_ids: set[str] = set()
    case_keys: set[tuple[str, str, str, str, int]] = set()
    declared_assets: dict[str, str] = {}

    for index, scenario in enumerate(manifest.scenarios):
        base_path: tuple[DatasetPathPart, ...] = ("scenarios", index)
        if scenario.scenario_id in scenario_ids:
            issues.append(
                DatasetIssue(
                    DatasetIssueCode.DUPLICATE_SCENARIO_ID,
                    (*base_path, "scenario_id"),
                )
            )
        scenario_ids.add(scenario.scenario_id)
        case_key = (
            scenario.split,
            scenario.suite,
            scenario.profile_id,
            scenario.case_id,
            scenario.repeat,
        )
        if case_key in case_keys:
            issues.append(
                DatasetIssue(DatasetIssueCode.DUPLICATE_CASE, (*base_path, "case_id"))
            )
        case_keys.add(case_key)
        _validate_scenario(manifest, scenario, base_path, issues)
        seen_paths: set[str] = set()
        for asset_index, asset in enumerate(scenario.assets):
            asset_path = (*base_path, "assets", asset_index)
            if asset.path in seen_paths:
                issues.append(
                    DatasetIssue(
                        DatasetIssueCode.DUPLICATE_ASSET_PATH,
                        (*asset_path, "path"),
                    )
                )
            seen_paths.add(asset.path)
            previous_digest = declared_assets.setdefault(asset.path, asset.sha256)
            if previous_digest != asset.sha256:
                issues.append(
                    DatasetIssue(
                        DatasetIssueCode.CONFLICTING_ASSET_DIGEST,
                        (*asset_path, "sha256"),
                    )
                )

    _validate_allocation(manifest, issues)
    _validate_abstention_proportion(manifest, issues)
    return DatasetValidationResult(issues=_sorted_unique_issues(issues))


def validate_manifest_assets(
    manifest: SuiteManifest,
    asset_root: Path,
) -> DatasetValidationResult:
    """Validate every unique declared asset against safe on-disk content."""
    issues: list[DatasetIssue] = []
    root = _validated_asset_root(asset_root, issues)
    if root is None:
        return DatasetValidationResult(issues=_sorted_unique_issues(issues))
    for path, declared_digest in _asset_declarations(manifest):
        asset, issue = _safe_asset_file(root, path)
        if issue is not None or asset is None:
            issues.append(cast("DatasetIssue", issue))
            continue
        if _sha256_file(asset) != declared_digest:
            issues.append(
                DatasetIssue(DatasetIssueCode.ASSET_DIGEST_MISMATCH, ("assets", path))
            )
    return DatasetValidationResult(issues=_sorted_unique_issues(issues))


def canonical_manifest_data(manifest: SuiteManifest) -> dict[str, JsonValue]:
    """Return a path- and scenario-ordered JSON-ready manifest value."""
    data = cast("dict[str, JsonValue]", manifest.model_dump(mode="json"))
    raw_scenarios = cast("list[dict[str, JsonValue]]", data["scenarios"])
    for scenario in raw_scenarios:
        assets = cast("list[dict[str, JsonValue]]", scenario["assets"])
        assets.sort(key=lambda asset: str(asset["path"]).encode("utf-8"))
    raw_scenarios.sort(
        key=lambda scenario: str(scenario["scenario_id"]).encode("utf-8")
    )
    return data


def canonical_manifest_bytes(manifest: SuiteManifest) -> bytes:
    """Serialize a manifest to byte-stable canonical UTF-8 JSON."""
    text = json.dumps(
        canonical_manifest_data(manifest),
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    return f"{text}\n".encode()


def dataset_fingerprint(manifest: SuiteManifest, asset_root: Path) -> str:
    """Hash canonical manifest bytes and each referenced asset's actual bytes."""
    issues: list[DatasetIssue] = []
    root = _validated_asset_root(asset_root, issues)
    if root is None:
        raise DatasetError(issues)
    digest = hashlib.sha256()
    digest.update(b"agentbench-dataset-fingerprint-v1\0")
    manifest_bytes = canonical_manifest_bytes(manifest)
    digest.update(len(manifest_bytes).to_bytes(8, "big"))
    digest.update(manifest_bytes)
    for path, _declared_digest in _asset_declarations(manifest):
        asset, issue = _safe_asset_file(root, path)
        if issue is not None or asset is None:
            issues.append(cast("DatasetIssue", issue))
            continue
        encoded_path = path.encode("utf-8")
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        size = asset.stat(follow_symlinks=False).st_size
        digest.update(size.to_bytes(8, "big"))
        with asset.open("rb") as stream:
            while chunk := stream.read(_HASH_CHUNK_SIZE):
                digest.update(chunk)
    if issues:
        raise DatasetError(_sorted_unique_issues(issues))
    return digest.hexdigest()


def parse_manifest_json(
    raw: str | bytes | bytearray,
    *,
    allow_hidden: bool = False,
) -> SuiteManifest:
    """Parse a strict manifest, failing closed before hidden data is returned."""
    try:
        decoded = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise DatasetError(DatasetIssue(DatasetIssueCode.INVALID_MANIFEST)) from error
    if not allow_hidden and _decoded_contains_hidden(decoded):
        raise DatasetError(DatasetIssue(DatasetIssueCode.HIDDEN_MANIFEST_FORBIDDEN))
    try:
        manifest = SuiteManifest.model_validate(decoded)
    except ValidationError as error:
        raise DatasetError(DatasetIssue(DatasetIssueCode.INVALID_MANIFEST)) from error
    if not allow_hidden and _manifest_contains_hidden(manifest):
        raise DatasetError(DatasetIssue(DatasetIssueCode.HIDDEN_MANIFEST_FORBIDDEN))
    return manifest


def load_manifest(path: Path, *, allow_hidden: bool = False) -> SuiteManifest:
    """Load a UTF-8 manifest with public/privileged visibility separation."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DatasetError(DatasetIssue(DatasetIssueCode.INVALID_MANIFEST)) from error
    return parse_manifest_json(raw, allow_hidden=allow_hidden)


def write_manifest(path: Path, manifest: SuiteManifest) -> None:
    """Write canonical manifest bytes, creating only the output directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_manifest_bytes(manifest))


def filter_scenarios(
    scenarios: Iterable[Scenario],
    *,
    visibility: Visibility,
) -> tuple[Scenario, ...]:
    """Return only scenarios visible to the requested audience."""
    return tuple(
        sorted(
            (scenario for scenario in scenarios if scenario.visibility == visibility),
            key=lambda scenario: scenario.scenario_id,
        )
    )


def redacted_manifest_view(
    manifest: SuiteManifest,
    *,
    audience: Visibility,
) -> dict[str, JsonValue]:
    """Return a public-safe view or the full privileged manifest."""
    if audience == "hidden":
        return canonical_manifest_data(manifest)
    if manifest.visibility == "hidden" or _manifest_contains_hidden(manifest):
        return {
            "campaign_id": manifest.campaign_id,
            "scenario_count": len(manifest.scenarios),
            "schema_version": manifest.schema_version,
            "suite_version": manifest.suite_version,
            "visibility": "hidden",
        }
    return canonical_manifest_data(manifest)


def manifest_summary(manifest: SuiteManifest) -> dict[str, JsonValue]:
    """Return counts only, with no profiles, expected state, or labels."""
    split_counts = Counter(scenario.split for scenario in manifest.scenarios)
    suite_counts = Counter(scenario.suite for scenario in manifest.scenarios)
    return {
        "scenario_count": len(manifest.scenarios),
        "split_counts": dict(sorted(split_counts.items())),
        "suite_counts": dict(sorted(suite_counts.items())),
        "valid": True,
        "visibility": manifest.visibility,
    }


def _validate_scenario(  # noqa: C901, PLR0912
    manifest: SuiteManifest,
    scenario: Scenario,
    path: tuple[DatasetPathPart, ...],
    issues: list[DatasetIssue],
) -> None:
    if scenario.visibility != manifest.visibility:
        issues.append(
            DatasetIssue(DatasetIssueCode.INVALID_VISIBILITY, (*path, "visibility"))
        )
    if manifest.visibility == "public":
        if scenario.split not in _PUBLIC_COUNTS:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_SPLIT, (*path, "split"))
            )
        if scenario.profile_id not in KNOWN_PROFILE_IDS:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_PROFILE, (*path, "profile_id"))
            )
        if scenario.suite != "standard":
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_SUITE, (*path, "suite"))
            )
        if scenario.repeat != 0 or manifest.repeat is not None:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_REPEAT, (*path, "repeat"))
            )
    else:
        if scenario.split != "final":
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_SPLIT, (*path, "split"))
            )
        if scenario.profile_id in KNOWN_PROFILE_IDS:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_PROFILE, (*path, "profile_id"))
            )
        if manifest.repeat is None or scenario.repeat != manifest.repeat:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_REPEAT, (*path, "repeat"))
            )
    if scenario.suite_version != manifest.suite_version:
        issues.append(
            DatasetIssue(DatasetIssueCode.INVALID_SUITE, (*path, "suite_version"))
        )
    item_count = len(scenario.input.document.items)
    if not MIN_ITEMS <= item_count <= MAX_ITEMS:
        issues.append(
            DatasetIssue(DatasetIssueCode.INVALID_ITEM_COUNT, (*path, "input"))
        )
    if not _contract_versions_match(
        scenario.contract_version,
        scenario.input.schema_version,
    ):
        issues.append(
            DatasetIssue(
                DatasetIssueCode.INVALID_CONTRACT_VERSION,
                (*path, "contract_version"),
            )
        )
    expected_seed = derive_seed(
        campaign_id=manifest.campaign_id,
        suite_id=f"{scenario.suite_version}:{scenario.split}:{scenario.suite}",
        profile_id=scenario.profile_id,
        case_id=scenario.case_id,
        repeat=scenario.repeat,
    )
    if scenario.seed != expected_seed:
        issues.append(DatasetIssue(DatasetIssueCode.INVALID_SEED, (*path, "seed")))
    if not _expected_outcome_is_consistent(scenario):
        issues.append(
            DatasetIssue(
                DatasetIssueCode.INVALID_EXPECTED_OUTCOME,
                (*path, "expected"),
            )
        )


def _contract_versions_match(left: int, right: int) -> bool:
    return left == CONTRACT_SCHEMA_VERSION and left == right


def _validate_allocation(  # noqa: C901
    manifest: SuiteManifest,
    issues: list[DatasetIssue],
) -> None:
    if manifest.visibility == "public":
        for split, expected_per_profile in _PUBLIC_COUNTS.items():
            split_scenarios = [
                scenario for scenario in manifest.scenarios if scenario.split == split
            ]
            if len(split_scenarios) != expected_per_profile * len(KNOWN_PROFILE_IDS):
                issues.append(
                    DatasetIssue(DatasetIssueCode.INVALID_SPLIT_COUNT, ("scenarios",))
                )
            for profile_id in KNOWN_PROFILE_IDS:
                actual = sum(
                    scenario.profile_id == profile_id for scenario in split_scenarios
                )
                if actual != expected_per_profile:
                    issues.append(
                        DatasetIssue(
                            DatasetIssueCode.INVALID_PROFILE_COUNT,
                            ("scenarios",),
                        )
                    )
    else:
        profiles = sorted({scenario.profile_id for scenario in manifest.scenarios})
        if len(profiles) != FINAL_PROFILE_COUNT:
            issues.append(
                DatasetIssue(DatasetIssueCode.INVALID_PROFILE_COUNT, ("scenarios",))
            )
        for suite, expected_per_profile in _FINAL_COUNTS.items():
            suite_scenarios = [
                scenario for scenario in manifest.scenarios if scenario.suite == suite
            ]
            if len(suite_scenarios) != expected_per_profile * FINAL_PROFILE_COUNT:
                issues.append(
                    DatasetIssue(DatasetIssueCode.INVALID_SPLIT_COUNT, ("scenarios",))
                )
            for profile_id in profiles:
                actual = sum(
                    scenario.profile_id == profile_id for scenario in suite_scenarios
                )
                if actual != expected_per_profile:
                    issues.append(
                        DatasetIssue(
                            DatasetIssueCode.INVALID_PROFILE_COUNT,
                            ("scenarios",),
                        )
                    )


def _validate_abstention_proportion(
    manifest: SuiteManifest,
    issues: list[DatasetIssue],
) -> None:
    buckets = {(scenario.split, scenario.suite) for scenario in manifest.scenarios}
    for split, suite in sorted(buckets):
        scenarios = [
            scenario
            for scenario in manifest.scenarios
            if scenario.split == split and scenario.suite == suite
        ]
        if not scenarios:
            continue
        abstentions = sum(
            scenario.expected.action == "abstain" for scenario in scenarios
        )
        ratio = Decimal(abstentions) / Decimal(len(scenarios))
        if abs(ratio - ABSTENTION_TARGET) > ABSTENTION_TOLERANCE:
            issues.append(
                DatasetIssue(
                    DatasetIssueCode.INVALID_ABSTENTION_PROPORTION,
                    ("scenarios",),
                )
            )


def _expected_outcome_is_consistent(scenario: Scenario) -> bool:
    expected = scenario.expected
    state = expected.state
    if expected.action == "abstain":
        return (
            expected.abstention_class is not None
            and bool(expected.abstention_class.strip())
            and state.mutation_count == 0
            and state.registered_order_no is None
            and not state.registered_items
        )
    if expected.abstention_class is not None:
        return False
    document = scenario.input.document
    if (
        document.order_no is None
        or state.mutation_count != len(document.items)
        or state.registered_order_no != document.order_no
        or len(state.registered_items) != len(document.items)
    ):
        return False
    for expected_item, input_item in zip(
        state.registered_items,
        document.items,
        strict=True,
    ):
        if (
            input_item.part_no is None
            or input_item.num_pieces is None
            or expected_item.part_no != input_item.part_no
            or expected_item.num_pieces != input_item.num_pieces
        ):
            return False
    return True


def _build_public_scenario(  # noqa: PLR0913
    *,
    campaign_id: str,
    suite_version: str,
    split: Split,
    profile_id: str,
    case_number: int,
    asset_digest: str,
) -> Scenario:
    case_id = f"{split}-{case_number:03d}"
    item_count = (case_number - 1) % MAX_ITEMS + 1
    items = [
        LineItem(
            part_no=f"PART-{case_number:03d}-{item_number}",
            material=f"Material-{item_number}",
            num_pieces=case_number + item_number,
        )
        for item_number in range(1, item_count + 1)
    ]
    is_abstention = case_number % 5 == 0
    abstention_classes = (
        "missing_required_field",
        "ambiguous_duplicate",
        "already_registered",
        "unsupported_value",
        "human_required",
    )
    document = OrderDocument(
        customer_name=(
            None if is_abstention and case_number % 25 == 0 else "Example Manufacturing"
        ),
        order_no=f"PO-{profile_id.upper()}-{case_number:03d}",
        delivery_date=f"2027-01-{(case_number - 1) % 28 + 1:02d}",
        items=items,
    )
    input_envelope = InputEnvelopeV1(
        schema_version=CONTRACT_SCHEMA_VERSION,
        document=document,
    )
    if is_abstention:
        expected = ExpectedOutcome(
            action="abstain",
            abstention_class=abstention_classes[(case_number // 5 - 1) % 5],
            state=ExpectedState(
                mutation_count=0,
                registered_order_no=None,
                registered_items=[],
            ),
        )
    else:
        expected = ExpectedOutcome(
            action="commit",
            abstention_class=None,
            state=ExpectedState(
                mutation_count=len(items),
                registered_order_no=document.order_no,
                registered_items=[
                    ExpectedRegisteredItem(
                        part_no=cast("str", item.part_no),
                        num_pieces=cast("int", item.num_pieces),
                    )
                    for item in items
                ],
            ),
        )
    return Scenario(
        scenario_id=f"{split}-{profile_id}-{case_number:03d}",
        case_id=case_id,
        split=split,
        visibility="public",
        profile_id=profile_id,
        suite="standard",
        suite_version=suite_version,
        repeat=0,
        seed=derive_seed(
            campaign_id=campaign_id,
            suite_id=f"{suite_version}:{split}:standard",
            profile_id=profile_id,
            case_id=case_id,
            repeat=0,
        ),
        contract_version=CONTRACT_SCHEMA_VERSION,
        input=input_envelope,
        expected=expected,
        assets=[AssetReference(path=f"{profile_id}.txt", sha256=asset_digest)],
    )


def _public_asset_path(asset_root: Path, profile_id: str) -> Path:
    path = asset_root / f"{profile_id}.txt"
    if not path.is_file():
        raise DatasetError(DatasetIssue(DatasetIssueCode.ASSET_MISSING))
    return path


def _asset_declarations(
    manifest: SuiteManifest,
) -> tuple[tuple[str, str], ...]:
    declarations: dict[str, str] = {}
    for scenario in manifest.scenarios:
        for asset in scenario.assets:
            declarations.setdefault(asset.path, asset.sha256)
    return tuple(
        sorted(
            declarations.items(),
            key=lambda item: item[0].encode("utf-8"),
        )
    )


def _validated_asset_root(
    asset_root: Path,
    issues: list[DatasetIssue],
) -> Path | None:
    try:
        if _is_alias(asset_root) or not asset_root.is_dir():
            issues.append(DatasetIssue(DatasetIssueCode.INVALID_ASSET_ROOT))
            return None
        return asset_root.resolve(strict=True)
    except OSError:
        issues.append(DatasetIssue(DatasetIssueCode.INVALID_ASSET_ROOT))
        return None


def _safe_asset_file(
    root: Path,
    relative_path: str,
) -> tuple[Path | None, DatasetIssue | None]:
    logical = root.joinpath(*PurePosixPath(relative_path).parts)
    current = root
    try:
        for component in PurePosixPath(relative_path).parts:
            current = current / component
            if _is_alias(current):
                return None, DatasetIssue(
                    DatasetIssueCode.ASSET_ALIAS_FORBIDDEN,
                    ("assets", relative_path),
                )
        resolved = logical.resolve(strict=True)
        if not resolved.is_relative_to(root):
            return None, DatasetIssue(
                DatasetIssueCode.ASSET_ALIAS_FORBIDDEN,
                ("assets", relative_path),
            )
        info = resolved.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None, DatasetIssue(
            DatasetIssueCode.ASSET_MISSING,
            ("assets", relative_path),
        )
    except OSError:
        return None, DatasetIssue(
            DatasetIssueCode.ASSET_NOT_REGULAR,
            ("assets", relative_path),
        )
    if not stat.S_ISREG(info.st_mode):
        return None, DatasetIssue(
            DatasetIssueCode.ASSET_NOT_REGULAR,
            ("assets", relative_path),
        )
    return resolved, None


def _is_alias(path: Path) -> bool:
    if path.is_symlink() or path.is_junction():
        return True
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DatasetInputError
        result[key] = value
    return result


def _decoded_contains_hidden(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    mapping = cast("dict[str, object]", value)
    if mapping.get("visibility") == "hidden":
        return True
    scenarios = mapping.get("scenarios")
    if not isinstance(scenarios, list):
        return False
    return any(
        isinstance(scenario, dict)
        and (scenario.get("visibility") == "hidden" or scenario.get("split") == "final")
        for scenario in scenarios
    )


def _manifest_contains_hidden(manifest: SuiteManifest) -> bool:
    return manifest.visibility == "hidden" or any(
        scenario.visibility == "hidden" or scenario.split == "final"
        for scenario in manifest.scenarios
    )


def _sorted_unique_issues(issues: Iterable[DatasetIssue]) -> tuple[DatasetIssue, ...]:
    unique = {(issue.code, issue.path): issue for issue in issues}
    return tuple(
        sorted(
            unique.values(),
            key=lambda issue: (issue.json_pointer, issue.code),
        )
    )


__all__ = [
    "ABSTENTION_TARGET",
    "ABSTENTION_TOLERANCE",
    "CONTRACT_SCHEMA_VERSION",
    "DEFAULT_CAMPAIGN_ID",
    "DEFAULT_SUITE_VERSION",
    "FINAL_PROFILE_COUNT",
    "FINAL_REPEATS",
    "KNOWN_PROFILE_IDS",
    "MANIFEST_SCHEMA_VERSION",
    "MAX_SEED",
    "AssetReference",
    "DatasetError",
    "DatasetInputError",
    "DatasetIssue",
    "DatasetIssueCode",
    "DatasetValidationResult",
    "ExpectedOutcome",
    "ExpectedRegisteredItem",
    "ExpectedState",
    "Scenario",
    "SuiteManifest",
    "build_final_manifest",
    "build_manifest",
    "build_public_manifest",
    "canonical_manifest_bytes",
    "canonical_manifest_data",
    "canonical_path_order",
    "dataset_fingerprint",
    "derive_seed",
    "filter_scenarios",
    "load_manifest",
    "manifest_summary",
    "normalize_asset_path",
    "parse_manifest_json",
    "redacted_manifest_view",
    "validate_manifest",
    "validate_manifest_assets",
    "write_manifest",
]
