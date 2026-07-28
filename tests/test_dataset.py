"""Pure-function and allocation tests for versioned dataset manifests."""

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import cast

import pytest

from agentbench.dataset import (
    ABSTENTION_TARGET,
    ABSTENTION_TOLERANCE,
    KNOWN_PROFILE_IDS,
    AssetReference,
    DatasetError,
    DatasetInputError,
    DatasetIssueCode,
    Scenario,
    SuiteManifest,
    build_manifest,
    build_public_manifest,
    canonical_manifest_bytes,
    canonical_path_order,
    dataset_fingerprint,
    derive_seed,
    filter_scenarios,
    load_manifest,
    normalize_asset_path,
    parse_manifest_json,
    redacted_manifest_view,
    validate_manifest,
    validate_manifest_assets,
    write_manifest,
)
from agentbench.input_contract import InputEnvelopeV1, OrderDocument

PUBLIC_ASSETS = Path(__file__).parents[1] / "datasets" / "v1" / "public" / "assets"
EXPECTED_PUBLIC_FINGERPRINT = (
    "c9ff6ecdb1af4c9d981beec8f3c56635043e32b183073f6581d54f7b035c0b13"
)


@pytest.fixture(scope="module")
def public_manifest() -> SuiteManifest:
    """Build the deterministic checked-in public allocation once."""
    return build_public_manifest(PUBLIC_ASSETS)


def _hidden_manifest(
    public_manifest: SuiteManifest,
    *,
    repeat: int = 1,
) -> SuiteManifest:
    scenarios: list[Scenario] = []
    source_scenarios = public_manifest.scenarios
    for suite in ("standard", "resilience"):
        for profile_id in ("holdout-x", "holdout-y"):
            for case_number in range(1, 26):
                source = source_scenarios[(case_number - 1) % len(source_scenarios)]
                case_id = f"{suite}-{case_number:03d}"
                scenarios.append(
                    source.model_copy(
                        update={
                            "case_id": case_id,
                            "profile_id": profile_id,
                            "repeat": repeat,
                            "scenario_id": (
                                f"final-{suite}-{profile_id}-{case_number:03d}"
                            ),
                            "seed": derive_seed(
                                campaign_id=public_manifest.campaign_id,
                                suite_id=(
                                    f"{public_manifest.suite_version}:final:{suite}"
                                ),
                                profile_id=profile_id,
                                case_id=case_id,
                                repeat=repeat,
                            ),
                            "split": "final",
                            "suite": suite,
                            "visibility": "hidden",
                        }
                    )
                )
    return build_manifest(
        campaign_id=public_manifest.campaign_id,
        suite_version=public_manifest.suite_version,
        visibility="hidden",
        repeat=repeat,
        scenarios=scenarios,
    )


def _issue_codes(manifest: SuiteManifest) -> set[str]:
    return {issue.code for issue in validate_manifest(manifest).issues}


def test_public_allocation_matches_adr_and_is_exactly_twenty_percent_abstain(
    public_manifest: SuiteManifest,
) -> None:
    """Public V1 has 60 development and 30 selection cases across A/B/C."""
    split_counts = Counter(scenario.split for scenario in public_manifest.scenarios)

    assert split_counts == {"development": 60, "selection": 30}
    for split, expected_count in (("development", 20), ("selection", 10)):
        profile_counts = Counter(
            scenario.profile_id
            for scenario in public_manifest.scenarios
            if scenario.split == split
        )
        assert profile_counts == dict.fromkeys(KNOWN_PROFILE_IDS, expected_count)
    abstentions = sum(
        scenario.expected.action == "abstain" for scenario in public_manifest.scenarios
    )
    assert abstentions == 18
    assert ABSTENTION_TARGET == ABSTENTION_TOLERANCE * 10
    assert validate_manifest(public_manifest).is_valid


def test_public_scenarios_record_all_reproducibility_fields(
    public_manifest: SuiteManifest,
) -> None:
    """Every scenario has 1-3 items, explicit assets, contract, and derived seed."""
    for scenario in public_manifest.scenarios:
        assert 1 <= len(scenario.input.document.items) <= 3
        assert scenario.contract_version == scenario.input.schema_version == 1
        assert scenario.assets
        assert scenario.seed == derive_seed(
            campaign_id=public_manifest.campaign_id,
            suite_id=(f"{scenario.suite_version}:{scenario.split}:{scenario.suite}"),
            profile_id=scenario.profile_id,
            case_id=scenario.case_id,
            repeat=scenario.repeat,
        )
    serialized = canonical_manifest_bytes(public_manifest)
    assert b"created_at" not in serialized
    assert b"timestamp" not in serialized


def test_final_allocation_is_one_hundred_per_repeat(
    public_manifest: SuiteManifest,
) -> None:
    """Each privileged repeat has 50 standard and 50 resilience episodes."""
    hidden = _hidden_manifest(public_manifest, repeat=2)

    assert len(hidden.scenarios) == 100
    assert Counter(scenario.suite for scenario in hidden.scenarios) == {
        "standard": 50,
        "resilience": 50,
    }
    for suite in ("standard", "resilience"):
        assert Counter(
            scenario.profile_id
            for scenario in hidden.scenarios
            if scenario.suite == suite
        ) == {"holdout-x": 25, "holdout-y": 25}
    assert (
        sum(scenario.expected.action == "abstain" for scenario in hidden.scenarios)
        == 20
    )
    assert validate_manifest(hidden).is_valid


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("drop-case", DatasetIssueCode.INVALID_SPLIT_COUNT),
        ("duplicate-id", DatasetIssueCode.DUPLICATE_SCENARIO_ID),
        ("duplicate-case", DatasetIssueCode.DUPLICATE_CASE),
        ("wrong-profile", DatasetIssueCode.INVALID_PROFILE),
        ("wrong-seed", DatasetIssueCode.INVALID_SEED),
    ],
)
def test_manifest_validation_table(
    public_manifest: SuiteManifest,
    mutation: str,
    expected_code: str,
) -> None:
    """Allocation, duplicate, profile, and seed violations are independent."""
    scenarios = list(public_manifest.scenarios)
    if mutation == "drop-case":
        scenarios.pop()
    elif mutation == "duplicate-id":
        scenarios[1] = scenarios[1].model_copy(
            update={"scenario_id": scenarios[0].scenario_id}
        )
    elif mutation == "duplicate-case":
        scenarios[1] = scenarios[1].model_copy(
            update={
                "case_id": scenarios[0].case_id,
                "profile_id": scenarios[0].profile_id,
                "seed": scenarios[0].seed,
            }
        )
    elif mutation == "wrong-profile":
        scenarios[0] = scenarios[0].model_copy(update={"profile_id": "holdout-secret"})
    else:
        scenarios[0] = scenarios[0].model_copy(update={"seed": scenarios[0].seed + 1})
    mutated = public_manifest.model_copy(update={"scenarios": scenarios})

    assert expected_code in _issue_codes(mutated)


@pytest.mark.parametrize("item_count", [0, 4])
def test_item_count_constraint_is_one_to_three(
    public_manifest: SuiteManifest,
    item_count: int,
) -> None:
    """T02's nullable ingestion remains separate from scenario item limits."""
    scenario = public_manifest.scenarios[0]
    source_items = scenario.input.document.items
    items = (
        []
        if item_count == 0
        else [*source_items, *source_items, *source_items, *source_items]
    )
    items = items[:item_count]
    document = scenario.input.document.model_copy(update={"items": items})
    input_envelope = scenario.input.model_copy(update={"document": document})
    scenarios = list(public_manifest.scenarios)
    scenarios[0] = scenario.model_copy(update={"input": input_envelope})
    mutated = public_manifest.model_copy(update={"scenarios": scenarios})

    assert DatasetIssueCode.INVALID_ITEM_COUNT in _issue_codes(mutated)


def test_manifest_schema_rejects_extra_fields_and_type_coercion(
    public_manifest: SuiteManifest,
) -> None:
    """Strict Pydantic boundaries reject extras and stringified integers."""
    value = json.loads(canonical_manifest_bytes(public_manifest))
    value["unexpected"] = True
    with pytest.raises(DatasetError) as extra_error:
        parse_manifest_json(json.dumps(value))
    assert extra_error.value.issues[0].code == DatasetIssueCode.INVALID_MANIFEST

    del value["unexpected"]
    value["scenarios"][0]["seed"] = str(value["scenarios"][0]["seed"])
    with pytest.raises(DatasetError) as type_error:
        parse_manifest_json(json.dumps(value))
    assert type_error.value.issues[0].code == DatasetIssueCode.INVALID_MANIFEST


def test_manifest_parser_rejects_duplicate_json_keys() -> None:
    """Duplicate object members are rejected rather than last-value-wins."""
    raw = '{"schema_version":1,"schema_version":1}'

    with pytest.raises(DatasetError) as captured:
        parse_manifest_json(raw)

    assert captured.value.issues[0].code == DatasetIssueCode.INVALID_MANIFEST


@pytest.mark.parametrize(
    ("raw_path", "canonical"),
    [
        ("images/order.png", "images/order.png"),
        (r"images\order.png", "images/order.png"),
        ("./images/./order.png", "images/order.png"),
        ("é/order.png", "é/order.png"),
    ],
)
def test_cross_platform_asset_path_normalization(
    raw_path: str,
    canonical: str,
) -> None:
    """Equivalent Windows and POSIX relative paths share one spelling."""
    assert normalize_asset_path(raw_path) == canonical


@pytest.mark.parametrize(
    "raw_path",
    [
        "",
        " ",
        "/absolute.png",
        r"C:\absolute.png",
        "../escape.png",
        "assets/../escape.png",
        "assets//file.png",
        "assets/\0file.png",
    ],
)
def test_unsafe_asset_paths_are_rejected(raw_path: str) -> None:
    """Absolute, ambiguous, and traversing asset paths fail closed."""
    with pytest.raises(DatasetInputError):
        normalize_asset_path(raw_path)


def test_canonical_path_order_is_normalized_deduplicated_and_utf8_sorted() -> None:
    """Path ordering is independent of platform separator and input order."""
    paths = ["z/file", r"a\file", "é/file", "a/file"]

    assert canonical_path_order(paths) == ("a/file", "z/file", "é/file")


def _derive_from_mapping(arguments: dict[str, object]) -> int:
    return derive_seed(
        campaign_id=cast("str", arguments["campaign_id"]),
        suite_id=cast("str", arguments["suite_id"]),
        profile_id=cast("str", arguments["profile_id"]),
        case_id=cast("str", arguments["case_id"]),
        repeat=cast("int", arguments["repeat"]),
    )


def test_seed_derivation_has_a_golden_value_and_uses_every_identifier() -> None:
    """Seed derivation is deterministic and sensitive to all five inputs."""
    arguments = {
        "campaign_id": "campaign-1",
        "suite_id": "suite-1:final:standard",
        "profile_id": "holdout-x",
        "case_id": "case-007",
        "repeat": 2,
    }
    expected = 13517080308261111257

    assert _derive_from_mapping(arguments) == expected
    for key in ("campaign_id", "suite_id", "profile_id", "case_id"):
        changed = dict(arguments)
        changed[key] = f"{changed[key]}-changed"
        assert _derive_from_mapping(changed) != expected
    changed_repeat = {**arguments, "repeat": 3}
    assert _derive_from_mapping(changed_repeat) != expected


@pytest.mark.parametrize(
    "arguments",
    [
        {
            "campaign_id": "",
            "suite_id": "suite",
            "profile_id": "profile",
            "case_id": "case",
            "repeat": 0,
        },
        {
            "campaign_id": "campaign",
            "suite_id": "suite",
            "profile_id": "profile",
            "case_id": "case",
            "repeat": -1,
        },
        {
            "campaign_id": "campaign",
            "suite_id": "suite",
            "profile_id": "profile",
            "case_id": "case",
            "repeat": True,
        },
    ],
)
def test_seed_derivation_rejects_implicit_or_invalid_inputs(
    arguments: dict[str, object],
) -> None:
    """No missing identifier or boolean/negative repeat can affect a seed."""
    with pytest.raises(DatasetInputError):
        _derive_from_mapping(arguments)


def test_canonical_serialization_ignores_manifest_list_order(
    public_manifest: SuiteManifest,
) -> None:
    """Scenario order is canonical rather than inherited from source traversal."""
    reversed_manifest = public_manifest.model_copy(
        update={"scenarios": list(reversed(public_manifest.scenarios))}
    )

    assert canonical_manifest_bytes(reversed_manifest) == canonical_manifest_bytes(
        public_manifest
    )


def test_manifest_and_asset_changes_change_fingerprint(
    public_manifest: SuiteManifest,
    tmp_path: Path,
) -> None:
    """One manifest value or one asset byte changes content identity."""
    asset_root = tmp_path / "assets"
    shutil.copytree(PUBLIC_ASSETS, asset_root)
    original = dataset_fingerprint(public_manifest, asset_root)
    changed_manifest = public_manifest.model_copy(
        update={"campaign_id": "agentbench-v1-changed"}
    )
    manifest_changed = dataset_fingerprint(changed_manifest, asset_root)
    changed_asset = asset_root / "known-a.txt"
    changed_asset.write_bytes(changed_asset.read_bytes() + b"x")
    asset_changed = dataset_fingerprint(public_manifest, asset_root)

    assert original == EXPECTED_PUBLIC_FINGERPRINT
    assert manifest_changed != original
    assert asset_changed != original


def test_asset_integrity_reports_one_byte_tamper(
    public_manifest: SuiteManifest,
    tmp_path: Path,
) -> None:
    """Declared hashes make referenced asset tampering explicit."""
    asset_root = tmp_path / "assets"
    shutil.copytree(PUBLIC_ASSETS, asset_root)
    changed_asset = asset_root / "known-b.txt"
    changed_asset.write_bytes(changed_asset.read_bytes() + b"x")

    result = validate_manifest_assets(public_manifest, asset_root)

    assert {issue.code for issue in result.issues} == {
        DatasetIssueCode.ASSET_DIGEST_MISMATCH
    }


def test_write_and_load_manifest_are_byte_stable(
    public_manifest: SuiteManifest,
    tmp_path: Path,
) -> None:
    """Rewriting an identical manifest produces identical bytes and model."""
    first = tmp_path / "one" / "manifest.json"
    second = tmp_path / "two" / "manifest.json"
    write_manifest(first, public_manifest)
    write_manifest(second, public_manifest)

    assert first.read_bytes() == second.read_bytes()
    assert load_manifest(first) == public_manifest


def test_public_loading_rejects_hidden_final_before_returning_labels(
    public_manifest: SuiteManifest,
) -> None:
    """The default loader cannot import privileged final manifests."""
    hidden = _hidden_manifest(public_manifest)
    raw = canonical_manifest_bytes(hidden)

    with pytest.raises(DatasetError) as captured:
        parse_manifest_json(raw)

    assert captured.value.issues == (captured.value.issues[0],)
    assert captured.value.issues[0].code == (DatasetIssueCode.HIDDEN_MANIFEST_FORBIDDEN)
    assert "holdout-x" not in str(captured.value)
    assert parse_manifest_json(raw, allow_hidden=True) == hidden


def test_visibility_filtering_and_redaction_hide_final_details(
    public_manifest: SuiteManifest,
) -> None:
    """Public views contain no final profile, label, order, or expected state."""
    hidden = _hidden_manifest(public_manifest)
    mixed = (*public_manifest.scenarios[:2], *hidden.scenarios[:2])

    public_scenarios = filter_scenarios(mixed, visibility="public")
    hidden_view = redacted_manifest_view(hidden, audience="public")
    rendered = json.dumps(hidden_view, sort_keys=True)

    assert len(public_scenarios) == 2
    assert all(scenario.visibility == "public" for scenario in public_scenarios)
    assert hidden_view["scenario_count"] == 100
    assert "holdout" not in rendered
    assert "expected" not in rendered
    assert "registered" not in rendered
    assert "PO-" not in rendered


def test_asset_reference_normalizes_windows_paths() -> None:
    """Strict schema storage uses canonical paths before serialization."""
    digest = "0" * 64
    asset = AssetReference(path=r"folder\asset.txt", sha256=digest)

    assert asset.path == "folder/asset.txt"


def test_input_document_can_be_nullable_but_commit_expectation_cannot(
    public_manifest: SuiteManifest,
) -> None:
    """Incomplete-but-valid OCR remains an abstention concern, not coercion."""
    scenario = public_manifest.scenarios[0]
    incomplete = InputEnvelopeV1(
        schema_version=1,
        document=OrderDocument(
            customer_name=None,
            order_no=None,
            delivery_date=None,
            items=scenario.input.document.items,
        ),
    )
    scenarios = list(public_manifest.scenarios)
    scenarios[0] = scenario.model_copy(update={"input": incomplete})
    manifest = public_manifest.model_copy(update={"scenarios": scenarios})

    assert DatasetIssueCode.INVALID_EXPECTED_OUTCOME in _issue_codes(manifest)
