"""Regression tests for cross-task dataset semantics and seed boundaries."""

from pathlib import Path

import pytest

from agentbench.dataset import (
    MAX_SEED,
    DatasetInputError,
    DatasetIssueCode,
    SuiteManifest,
    build_public_manifest,
    derive_seed,
    validate_manifest,
)

PUBLIC_ASSETS = Path(__file__).parents[1] / "datasets" / "v1" / "public" / "assets"


@pytest.fixture(scope="module")
def public_manifest() -> SuiteManifest:
    """Build the deterministic public suite once."""
    return build_public_manifest(PUBLIC_ASSETS)


@pytest.mark.parametrize("item_count", [1, 2, 3])
def test_commit_mutation_count_equals_registered_row_count(
    public_manifest: SuiteManifest,
    item_count: int,
) -> None:
    """Commit truth counts one business mutation for every registered row."""
    scenario = next(
        candidate
        for candidate in public_manifest.scenarios
        if candidate.expected.action == "commit"
        and len(candidate.input.document.items) == item_count
    )

    assert scenario.expected.state.mutation_count == item_count

    invalid_count = 2 if item_count == 1 else 1
    invalid_state = scenario.expected.state.model_copy(
        update={"mutation_count": invalid_count}
    )
    invalid_expected = scenario.expected.model_copy(update={"state": invalid_state})
    scenarios = list(public_manifest.scenarios)
    index = scenarios.index(scenario)
    scenarios[index] = scenario.model_copy(update={"expected": invalid_expected})
    invalid_manifest = public_manifest.model_copy(update={"scenarios": scenarios})
    issue_codes = {issue.code for issue in validate_manifest(invalid_manifest).issues}

    assert DatasetIssueCode.INVALID_EXPECTED_OUTCOME in issue_codes


def _seed_for_repeat(repeat: int) -> int:
    return derive_seed(
        campaign_id="campaign-1",
        suite_id="suite-1:final:standard",
        profile_id="holdout-x",
        case_id="case-007",
        repeat=repeat,
    )


def test_seed_derivation_accepts_uint64_max_and_rejects_overflow() -> None:
    """The exported seed boundary fails closed instead of leaking OverflowError."""
    maximum_seed = _seed_for_repeat(MAX_SEED)

    assert 0 <= maximum_seed <= MAX_SEED
    with pytest.raises(DatasetInputError):
        _seed_for_repeat(MAX_SEED + 1)
