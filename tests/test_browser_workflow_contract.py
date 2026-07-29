"""Static regression checks for the deterministic GitHub Actions boundary."""

from __future__ import annotations

import re
from pathlib import Path

_PINNED_ACTION = re.compile(r"^\s*uses:\s+[^@\s]+@[0-9a-f]{40}(?:\s+#.*)?$")


def _workflow(root: Path, name: str) -> str:
    return (root / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _step(workflow: str, name: str) -> str:
    match = re.search(
        rf"^      - name: {re.escape(name)}\n(?P<body>.*?)(?=^      - name: |\Z)",
        workflow,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"missing workflow step: {name}"
    return match.group("body")


def _matrix_operating_systems(workflow: str) -> list[str]:
    match = re.search(
        r"^        os:\n(?P<body>(?:^          - \S+\n)+)",
        workflow,
        flags=re.MULTILINE,
    )
    assert match is not None, "missing matrix.os values"
    return re.findall(r"^          - (\S+)$", match.group("body"), re.MULTILINE)


def test_public_browser_matrix_is_pinned_sanitized_and_always_uploaded() -> None:
    """Both OSes, parity, and value-safe always-upload paths remain required."""
    root = Path(__file__).parents[1]
    workflow = _workflow(root, "browser-e2e.yml")
    action_lines = [line for line in workflow.splitlines() if "uses:" in line]

    assert action_lines
    assert all(_PINNED_ACTION.fullmatch(line) for line in action_lines)
    assert "ubuntu-24.04" in workflow
    assert "windows-2025" in workflow
    assert "fail-fast: false" in workflow
    assert "if: always()" in workflow
    assert "junit.sanitized.xml" in workflow
    assert "junit.raw.xml" not in workflow
    assert "failures/*.trace.json" in workflow
    assert "failures/*.screenshot.png" in workflow
    assert "logical-parity:" in workflow
    assert "agentbench.browser_ci compare" in workflow
    assert workflow.count("persist-credentials: false") == 2
    assert "permissions:\n  contents: read" in workflow
    assert "secrets." not in workflow
    assert "artifact-manifest.json" in workflow


def test_public_browser_artifact_names_and_parity_paths_have_one_exact_key() -> None:
    """Matrix keys must survive download directory expansion without renaming."""
    root = Path(__file__).parents[1]
    workflow = _workflow(root, "browser-e2e.yml")
    operating_systems = _matrix_operating_systems(workflow)
    assert operating_systems == ["ubuntu-24.04", "windows-2025"]
    assert len(operating_systems) == len(set(operating_systems))

    upload_step = _step(workflow, "Upload sanitized browser evidence")
    upload_name = re.search(
        r"^          name: (.+)$",
        upload_step,
        flags=re.MULTILINE,
    )
    assert upload_name is not None
    assert upload_name.group(1) == "browser-e2e-${{ matrix.os }}"
    artifact_names = [f"browser-e2e-{os_name}" for os_name in operating_systems]

    download_step = _step(workflow, "Download both logical evidence artifacts")
    download_contract = re.findall(
        r"^          (pattern|merge-multiple|path): (\S+)$",
        download_step,
        flags=re.MULTILINE,
    )
    assert download_contract == [
        ("pattern", "browser-e2e-*"),
        ("merge-multiple", "false"),
        ("path", "artifacts/cross-os"),
    ]

    compare_step = _step(workflow, "Compare logical outcomes")
    compare_command = re.search(
        r"^        run: (.+)$",
        compare_step,
        flags=re.MULTILINE,
    )
    assert compare_command is not None
    expected_paths = [
        f"artifacts/cross-os/{artifact_name}/run-01/logical-outcomes.json"
        for artifact_name in artifact_names
    ]
    assert compare_command.group(1).split() == [
        "uv",
        "run",
        "python",
        "-m",
        "agentbench.browser_ci",
        "compare",
        *expected_paths,
    ]


def test_default_quality_excludes_browser_collection_and_opt_in_markers() -> None:
    """Native browser code and external systems never load in default quality."""
    root = Path(__file__).parents[1]
    workflow = _workflow(root, "quality.yml")
    action_lines = [line for line in workflow.splitlines() if "uses:" in line]

    assert all(_PINNED_ACTION.fullmatch(line) for line in action_lines)
    assert "runs-on: ubuntu-24.04" in workflow
    assert "--ignore=tests/browser_e2e" in workflow
    assert "not browser and not holdout and not local_model" in workflow
    assert "not staging and not isolation" in workflow
    assert "junit.sanitized.xml" in workflow
    assert "always() && hashFiles('artifacts/quality/junit.raw.xml') != ''" in workflow
    upload_section = workflow.split("- name: Upload test and coverage artifacts", 1)[1]
    assert "junit.raw.xml" not in upload_section
    assert "artifacts/quality/coverage.xml" in upload_section
    assert "artifacts/quality/junit.sanitized.xml" in upload_section


def test_holdout_workflow_is_manual_protected_and_publishes_no_content() -> None:
    """External profile conformance stays outside every public/default trigger."""
    root = Path(__file__).parents[1]
    workflow = _workflow(root, "holdout-browser-e2e.yml")
    script = (root / ".github" / "scripts" / "run-protected-holdout.sh").read_text(
        encoding="utf-8"
    )
    action_lines = [line for line in workflow.splitlines() if "uses:" in line]

    assert all(_PINNED_ACTION.fullmatch(line) for line in action_lines)
    assert "workflow_dispatch:" in workflow
    assert "pull_request:" not in workflow
    assert "environment: holdout-browser-e2e" in workflow
    assert "${{ secrets.AGENTBENCH_HOLDOUT_PACKAGE_SPEC }}" in workflow
    assert "${{ vars." not in workflow
    assert "bash .github/scripts/run-protected-holdout.sh" in workflow
    assert "uv pip install" not in workflow
    assert "uv run pytest" not in workflow
    assert "upload-artifact" not in workflow
    assert "if: github.ref == 'refs/heads/main'" in workflow
    assert "ref: ${{ github.sha }}" in workflow
    assert "persist-credentials: false" in workflow
    assert "inputs:" not in workflow
    assert workflow.index("if: github.ref") < workflow.index(
        "environment: holdout-browser-e2e"
    )
    assert workflow.index("environment: holdout-browser-e2e") < workflow.index(
        "secrets.AGENTBENCH_HOLDOUT_PACKAGE_SPEC"
    )
    assert 'uv pip install --quiet --requirement "$spec_file"' in script
    assert "browser and holdout" in script
    assert "--tb=no -q" in script
    assert '>"$install_log" 2>&1' in script
    assert '>"$test_log" 2>&1' in script
    assert "unset HOLDOUT_PACKAGE_SPEC" in script
    assert 'rm -f -- "$spec_file"' in script
    assert 'rm -f -- "$install_log"' in script
