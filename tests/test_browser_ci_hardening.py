"""Hardening tests for browser CI process, evidence, and fake MCP seams."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.browser_adapters import (
    InProcessPlaywrightAdapter,
    MCPBrowserAdapter,
)
from agentbench.browser_ci import (
    DEFAULT_RUN_TIMEOUT_SECONDS,
    BrowserCiConfigurationError,
    BrowserDeterminism,
    BrowserProcessResult,
    BrowserRuntimeLock,
    DirectoryBrowserFailureEvidenceSink,
    browser_subprocess_environment,
    capture_failure_evidence_best_effort,
    run_browser_repeats,
    sanitized_browser_trace,
)
from agentbench.browser_contract import (
    BrowserAction,
    BrowserActionPolicy,
    BrowserAdapterError,
    BrowserEffectBoundary,
    BrowserErrorCode,
    BrowserEventKind,
    BrowserToolEvent,
    BrowserToolExecutor,
    NavigateRequest,
    NavigationResult,
)
from agentbench.policy import Environment, RuntimeConfiguration, resolve_runtime_policy
from t18_browser_ci_support import fake_installation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_ORIGIN = "http://browser-ci.localhost"
_INHERITED_ENVIRONMENT_KEYS = {
    "APPDATA",
    "COMSPEC",
    "HOME",
    "LOCALAPPDATA",
    "PATH",
    "PATHEXT",
    "PLAYWRIGHT_BROWSERS_PATH",
    "PROGRAMDATA",
    "RUNNER_TEMP",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USERPROFILE",
    "WINDIR",
}
_FIXED_ENVIRONMENT_KEYS = {
    "CI",
    "LANG",
    "LC_ALL",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    "PYTHONHASHSEED",
    "TZ",
}


def _event() -> BrowserToolEvent:
    return BrowserToolEvent(
        sequence=1,
        kind=BrowserEventKind.DISPATCH_FAILED,
        action=BrowserAction.NAVIGATE,
        action_signature=f"navigate:{'a' * 64}",
        detail_code="browser.adapter_failure",
    )


@dataclass(slots=True)
class ExplodingCapture:
    """Typed evidence capture that simulates a Playwright adapter failure."""

    calls: int = 0

    def capture_failure(
        self,
        *,
        node_id: str,
        events: Sequence[BrowserToolEvent],
        forbidden_sentinels: Sequence[str],
    ) -> str:
        """Fail after observing only non-sensitive typed arguments."""
        assert node_id
        assert events
        assert forbidden_sentinels
        self.calls += 1
        raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)


@dataclass(slots=True)
class DeterministicFakeMcp:
    """Narrow in-memory external boundary with no network or secret dependency."""

    calls: list[tuple[str, Mapping[str, object]]] = field(default_factory=list)

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        _boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Return one deterministic navigation mapping."""
        self.calls.append((tool_name, arguments))
        return {
            "kind": "navigation",
            "url": cast("str", arguments["url"]),
        }


@dataclass(slots=True)
class DeterministicInProcess:
    """Equivalent in-memory provider used to prove mapping/event parity."""

    calls: list[tuple[str, Mapping[str, object]]] = field(default_factory=list)

    def perform(
        self,
        action: str,
        arguments: Mapping[str, object],
        _boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Return the same mapping as the fake MCP endpoint."""
        self.calls.append((action, arguments))
        return {
            "kind": "navigation",
            "url": cast("str", arguments["url"]),
        }


def _executor(adapter: object) -> BrowserToolExecutor:
    return BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(_ORIGIN,),
            )
        ),
        action_policy=BrowserActionPolicy(
            allowed_actions=frozenset({BrowserAction.NAVIGATE}),
        ),
        adapter=cast("MCPBrowserAdapter", adapter),
    )


def test_evidence_errors_cannot_replace_original_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The pytest hook's helper swallows typed evidence errors without output."""
    capture = ExplodingCapture()

    capture_failure_evidence_best_effort(
        capture,
        node_id="original-failed-test",
        events=(_event(),),
        forbidden_sentinels=("credential-value",),
    )

    assert capture.calls == 1
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "artifact_id",
    ["../escape", "..", "nested/path", r"nested\path", "UPPER", "token.json"],
)
def test_evidence_sink_rejects_path_and_token_injection(
    artifact_id: str,
    tmp_path: Path,
) -> None:
    """Only a narrow lowercase token can become an evidence filename."""
    sink = DirectoryBrowserFailureEvidenceSink(tmp_path / "evidence")

    with pytest.raises(BrowserCiConfigurationError):
        sink.write_sanitized_trace(artifact_id, b"{}\n")

    assert not tuple(tmp_path.rglob("*.json"))


def test_non_ascii_sentinel_is_detected_in_json_escaped_form() -> None:
    """ensure_ascii cannot hide a forbidden non-ASCII value from the scan."""
    sentinel = "秘密の値"
    forged = _event()
    object.__setattr__(forged, "detail_code", sentinel)

    with pytest.raises(BrowserCiConfigurationError):
        sanitized_browser_trace(
            (forged,),
            forbidden_sentinels=(sentinel,),
        )


def test_browser_subprocess_environment_is_an_exact_safe_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partner credentials and arbitrary parent variables never reach pytest."""
    for key in _INHERITED_ENVIRONMENT_KEYS:
        monkeypatch.setenv(key, f"system-value-{key.lower()}")
    monkeypatch.setenv("PARTNER_API_TOKEN", "must-not-cross")
    monkeypatch.setenv("AGENTBENCH_STAGING_PASSWORD", "must-not-cross")

    environment = browser_subprocess_environment(BrowserDeterminism())

    assert set(environment) == (_INHERITED_ENVIRONMENT_KEYS | _FIXED_ENVIRONMENT_KEYS)
    assert environment["CI"] == "true"
    assert environment["PYTHONHASHSEED"] == "18061"
    assert environment["TZ"] == "UTC"
    assert "PARTNER_API_TOKEN" not in environment
    assert "AGENTBENCH_STAGING_PASSWORD" not in environment


def test_repeat_runner_times_out_with_value_safe_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A hung browser run is bounded and records only a stable timeout code."""
    lock = BrowserRuntimeLock(
        playwright_python="1.61.0",
        chromium_revision="1228",
        chromium_version="149.0.7827.55",
    )
    lock_path = tmp_path / "browser-lock.json"
    lock_path.write_text(json.dumps(lock.to_json_value()), encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes(b"version = 1\n")
    observed_timeout: list[object] = []

    def timeout_run(*_args: object, **kwargs: object) -> BrowserProcessResult:
        timeout = cast("float", kwargs["timeout_seconds"])
        observed_timeout.append(timeout)
        return BrowserProcessResult(
            returncode=1,
            timed_out=True,
            process_tree_reaped=True,
        )

    monkeypatch.setattr(
        "agentbench.browser_ci.collect_installed_browser_evidence",
        fake_installation,
    )
    monkeypatch.setattr("agentbench.browser_ci.platform.system", lambda: "Windows")
    monkeypatch.setattr("agentbench.browser_ci._run_browser_process", timeout_run)
    monkeypatch.setenv("PARTNER_API_TOKEN", "must-not-cross")
    artifact_root = tmp_path / "artifacts"

    status = run_browser_repeats(
        project_root=tmp_path,
        artifact_root=artifact_root,
        lock_path=lock_path,
        runs=1,
    )

    evidence = json.loads((artifact_root / "browser-evidence.json").read_bytes())
    assert status == 1
    assert observed_timeout == [DEFAULT_RUN_TIMEOUT_SECONDS]
    assert evidence["first_failure_reason"] == "timeout"
    assert evidence["first_failure_run"] == 1
    assert "must-not-cross" not in json.dumps(evidence)


def test_fake_mcp_boundary_matches_in_process_typed_result_and_events() -> None:
    """The external adapter mapping is deterministic and semantically identical."""
    request = NavigateRequest(f"{_ORIGIN}/login")
    mcp = DeterministicFakeMcp()
    in_process = DeterministicInProcess()
    mcp_executor = _executor(MCPBrowserAdapter(mcp))
    in_process_executor = _executor(InProcessPlaywrightAdapter(in_process))

    mcp_call = mcp_executor.invoke(
        request,
        current_url=None,
        elapsed_seconds=1.0,
    )
    in_process_call = in_process_executor.invoke(
        request,
        current_url=None,
        elapsed_seconds=1.0,
    )

    assert isinstance(mcp_call.outcome, NavigationResult)
    assert mcp_call.outcome == in_process_call.outcome
    assert mcp_call.events == in_process_call.events
    assert mcp.calls == [("browser.navigate", {"url": f"{_ORIGIN}/login"})]
    assert in_process.calls == [("navigate", {"url": f"{_ORIGIN}/login"})]


def test_holdout_marker_is_registered_and_public_default_is_explicit() -> None:
    """Strict collection recognizes protected tests and public CI excludes them."""
    configuration = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    markers = configuration["tool"]["pytest"]["ini_options"]["markers"]
    workflow = (
        Path(__file__).parents[1] / ".github" / "workflows" / "quality.yml"
    ).read_text(encoding="utf-8")

    assert any(marker.startswith("holdout:") for marker in markers)
    assert "not holdout" in workflow
