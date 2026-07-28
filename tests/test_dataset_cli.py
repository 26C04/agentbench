"""CLI tests for public dataset build, validation, and fingerprinting."""

import json
from io import StringIO
from pathlib import Path
from typing import cast

from agentbench.cli import main
from agentbench.dataset import (
    DatasetIssueCode,
    SuiteManifest,
    build_public_manifest,
    canonical_manifest_bytes,
)

PUBLIC_ASSETS = Path(__file__).parents[1] / "datasets" / "v1" / "public" / "assets"
_VALIDATION_FAILED = 2


def _output(stream: StringIO) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(stream.getvalue()))


def test_dataset_build_manifest_writes_canonical_public_output(
    tmp_path: Path,
) -> None:
    """The build command deterministically writes all 90 public scenarios."""
    output_path = tmp_path / "manifest.json"
    stdout = StringIO()

    exit_code = main(
        [
            "dataset",
            "build-manifest",
            "--asset-root",
            str(PUBLIC_ASSETS),
            "--output",
            str(output_path),
        ],
        stdout=stdout,
        stderr=StringIO(),
    )

    result = _output(stdout)
    assert exit_code == 0
    assert result["scenario_count"] == 90
    assert result["split_counts"] == {"development": 60, "selection": 30}
    assert len(cast("str", result["fingerprint"])) == 64
    assert output_path.read_bytes() == canonical_manifest_bytes(
        build_public_manifest(PUBLIC_ASSETS)
    )


def test_dataset_validate_outputs_aggregates_without_labels(
    tmp_path: Path,
) -> None:
    """Public validation output contains counts but no scenario truth."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(
        canonical_manifest_bytes(build_public_manifest(PUBLIC_ASSETS))
    )
    stdout = StringIO()

    exit_code = main(
        [
            "dataset",
            "validate",
            str(manifest_path),
            "--asset-root",
            str(PUBLIC_ASSETS),
        ],
        stdout=stdout,
        stderr=StringIO(),
    )

    rendered = stdout.getvalue()
    assert exit_code == 0
    assert _output(stdout)["valid"] is True
    assert "profile_id" not in rendered
    assert "scenario_id" not in rendered
    assert "expected" not in rendered
    assert "order_no" not in rendered


def test_dataset_fingerprint_outputs_only_digest(
    tmp_path: Path,
) -> None:
    """Fingerprint output has no manifest labels or expected state."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(
        canonical_manifest_bytes(build_public_manifest(PUBLIC_ASSETS))
    )
    stdout = StringIO()

    exit_code = main(
        [
            "dataset",
            "fingerprint",
            str(manifest_path),
            "--asset-root",
            str(PUBLIC_ASSETS),
        ],
        stdout=stdout,
        stderr=StringIO(),
    )

    result = _output(stdout)
    assert exit_code == 0
    assert set(result) == {"fingerprint"}
    assert len(cast("str", result["fingerprint"])) == 64


def test_public_cli_refuses_hidden_manifest_without_leaking_values(
    tmp_path: Path,
) -> None:
    """A hidden envelope is rejected before final profile or truth is rendered."""
    public = build_public_manifest(PUBLIC_ASSETS)
    secret_scenario = public.scenarios[0].model_copy(
        update={
            "profile_id": "holdout-secret-label",
            "split": "final",
            "visibility": "hidden",
        }
    )
    hidden = SuiteManifest(
        schema_version=1,
        campaign_id=public.campaign_id,
        suite_version=public.suite_version,
        visibility="hidden",
        repeat=1,
        scenarios=[secret_scenario],
    )
    manifest_path = tmp_path / "hidden.json"
    manifest_path.write_bytes(canonical_manifest_bytes(hidden))
    stdout = StringIO()

    exit_code = main(
        [
            "dataset",
            "validate",
            str(manifest_path),
            "--asset-root",
            str(PUBLIC_ASSETS),
        ],
        stdout=stdout,
        stderr=StringIO(),
    )

    rendered = stdout.getvalue()
    errors = cast("list[dict[str, object]]", _output(stdout)["errors"])
    assert exit_code == _VALIDATION_FAILED
    assert errors[0]["code"] == DatasetIssueCode.HIDDEN_MANIFEST_FORBIDDEN
    assert "holdout-secret-label" not in rendered
    assert "expected" not in rendered


def test_dataset_validate_reports_asset_tamper(
    tmp_path: Path,
) -> None:
    """The CLI refuses a valid manifest whose referenced asset changed."""
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    for source in PUBLIC_ASSETS.iterdir():
        (asset_root / source.name).write_bytes(source.read_bytes())
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(
        canonical_manifest_bytes(build_public_manifest(asset_root))
    )
    (asset_root / "known-c.txt").write_bytes(b"tampered")
    stdout = StringIO()

    exit_code = main(
        [
            "dataset",
            "validate",
            str(manifest_path),
            "--asset-root",
            str(asset_root),
        ],
        stdout=stdout,
        stderr=StringIO(),
    )

    errors = cast("list[dict[str, object]]", _output(stdout)["errors"])
    assert exit_code == _VALIDATION_FAILED
    assert errors[0]["code"] == DatasetIssueCode.ASSET_DIGEST_MISMATCH
