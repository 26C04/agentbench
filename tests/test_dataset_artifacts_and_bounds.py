"""Checked artifacts and exact dataset-policy boundary tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentbench.dataset import (
    DatasetIssueCode,
    ExpectedOutcome,
    ExpectedRegisteredItem,
    ExpectedState,
    Scenario,
    SuiteManifest,
    build_final_manifest,
    build_public_manifest,
    canonical_manifest_bytes,
    dataset_fingerprint,
    derive_seed,
    load_manifest,
    validate_manifest,
)

PUBLIC_ROOT = Path(__file__).parents[1] / "datasets" / "v1" / "public"
PUBLIC_ASSETS = PUBLIC_ROOT / "assets"
PUBLIC_MANIFEST = PUBLIC_ROOT / "manifest.json"
PUBLIC_FINGERPRINT = PUBLIC_ROOT / "manifest.sha256"


def _hidden_manifest(public: SuiteManifest) -> SuiteManifest:
    scenarios: list[Scenario] = []
    for suite in ("standard", "resilience"):
        for profile_id in ("holdout-x", "holdout-y"):
            for case_number in range(1, 26):
                source = public.scenarios[(case_number - 1) % len(public.scenarios)]
                case_id = f"{suite}-{case_number:03d}"
                scenarios.append(
                    source.model_copy(
                        update={
                            "case_id": case_id,
                            "profile_id": profile_id,
                            "repeat": 1,
                            "scenario_id": (
                                f"final-{suite}-{profile_id}-{case_number:03d}"
                            ),
                            "seed": derive_seed(
                                campaign_id=public.campaign_id,
                                suite_id=f"{public.suite_version}:final:{suite}",
                                profile_id=profile_id,
                                case_id=case_id,
                                repeat=1,
                            ),
                            "split": "final",
                            "suite": suite,
                            "visibility": "hidden",
                        }
                    )
                )
    return build_final_manifest(
        campaign_id=public.campaign_id,
        suite_version=public.suite_version,
        repeat=1,
        scenarios=scenarios,
    )


def _outcome_for(scenario: Scenario, *, abstain: bool) -> ExpectedOutcome:
    if abstain:
        return ExpectedOutcome(
            action="abstain",
            abstention_class="test-safe-abstention",
            state=ExpectedState(
                mutation_count=0,
                registered_order_no=None,
                registered_items=[],
            ),
        )
    document = scenario.input.document
    assert document.order_no is not None
    return ExpectedOutcome(
        action="commit",
        abstention_class=None,
        state=ExpectedState(
            mutation_count=len(document.items),
            registered_order_no=document.order_no,
            registered_items=[
                ExpectedRegisteredItem(
                    part_no=item.part_no,
                    num_pieces=item.num_pieces,
                )
                for item in document.items
                if item.part_no is not None and item.num_pieces is not None
            ],
        ),
    )


def _with_standard_abstentions(
    manifest: SuiteManifest,
    target: int,
) -> SuiteManifest:
    standard = [
        (index, scenario)
        for index, scenario in enumerate(manifest.scenarios)
        if scenario.suite == "standard"
    ]
    current = sum(
        scenario.expected.action == "abstain" for _index, scenario in standard
    )
    source_action = "commit" if target > current else "abstain"
    selected = [
        (index, scenario)
        for index, scenario in standard
        if scenario.expected.action == source_action
    ][: abs(target - current)]
    scenarios = list(manifest.scenarios)
    for index, scenario in selected:
        scenarios[index] = scenario.model_copy(
            update={"expected": _outcome_for(scenario, abstain=target > current)}
        )
    return manifest.model_copy(update={"scenarios": scenarios})


def test_checked_public_manifest_and_fingerprint_are_reproducible() -> None:
    """Checked artifacts exactly match a fresh deterministic build."""
    rebuilt = build_public_manifest(PUBLIC_ASSETS)
    checked = load_manifest(PUBLIC_MANIFEST)
    expected_fingerprint = PUBLIC_FINGERPRINT.read_text(encoding="ascii").strip()

    assert PUBLIC_MANIFEST.read_bytes() == canonical_manifest_bytes(rebuilt)
    assert checked == rebuilt
    assert dataset_fingerprint(checked, PUBLIC_ASSETS) == expected_fingerprint


@pytest.mark.parametrize(
    ("abstentions", "expected_issue"),
    [
        (9, None),
        (11, None),
        (8, DatasetIssueCode.INVALID_ABSTENTION_PROPORTION),
        (12, DatasetIssueCode.INVALID_ABSTENTION_PROPORTION),
    ],
)
def test_abstention_tolerance_is_inclusive(
    abstentions: int,
    expected_issue: DatasetIssueCode | None,
) -> None:
    """For a 50-case bucket, 18%-22% is accepted and its exterior rejected."""
    hidden = _hidden_manifest(build_public_manifest(PUBLIC_ASSETS))
    result = validate_manifest(_with_standard_abstentions(hidden, abstentions))
    codes = {issue.code for issue in result.issues}

    assert (expected_issue in codes) if expected_issue is not None else not codes


def test_schema_rejects_fourth_repeat_and_missing_assets() -> None:
    """The three-repeat protocol and required asset records fail at parsing."""
    public = build_public_manifest(PUBLIC_ASSETS)
    fourth_repeat = public.scenarios[0].model_dump(mode="json")
    fourth_repeat["repeat"] = 4
    missing_assets = public.scenarios[0].model_dump(mode="json")
    missing_assets["assets"] = []

    with pytest.raises(ValidationError):
        Scenario.model_validate(fourth_repeat)
    with pytest.raises(ValidationError):
        Scenario.model_validate(missing_assets)
