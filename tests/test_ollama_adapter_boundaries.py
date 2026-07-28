"""Exhaustive Ollama transport, browser conversion, and safety boundary tests."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

import pytest

import agentbench.ollama_adapter as ollama_adapter_module
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AdapterCapabilities,
    AdapterDescriptor,
    AgentAdapterConfiguration,
    AgentFailureReason,
    AllowedToolSet,
    EpisodeBudget,
    EpisodeContext,
    FailedOutcome,
    PublicPrompt,
    project_public_input,
)
from agentbench.browser_contract import (
    AccessibilityNode,
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserCallResult,
    BrowserErrorCode,
    BrowserRequest,
    BrowserToolError,
    ClickRequest,
    DialogAction,
    DialogResult,
    DownloadRequest,
    DownloadResult,
    FillRequest,
    FillSecretRequest,
    HandleDialogRequest,
    HoverRequest,
    NavigateRequest,
    NavigationResult,
    PressKeyRequest,
    ResizeRequest,
    ScreenshotRequest,
    ScreenshotResult,
    StableElementRef,
)
from agentbench.input_contract import InputEnvelopeV1, JsonValue
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.ollama_adapter import (
    OLLAMA_ADAPTER_VERSION,
    OllamaAdapter,
    OllamaAdapterError,
    OllamaEndpointIdentity,
    OllamaErrorCode,
    OllamaProbeFailure,
    OllamaProbeFailureReason,
    OllamaProbeSuccess,
    OllamaStopReason,
    OllamaUsage,
    OllamaUsageMetric,
    OllamaUsageUnavailableReason,
    ParsedToolCalls,
    SystemMonotonicClock,
    UrllibOllamaTransport,
    configuration_from_probe,
    ollama_tool_schema,
    parse_ollama_response,
)
from agentbench.policy import BudgetState, PolicyReasonCode

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from http.client import HTTPMessage


LOCAL_URL = "http://localhost:8765/login"
ENDPOINT_IDENTITY = OllamaEndpointIdentity("e" * 64)
MODEL_DIGEST = "sha256:" + ("d" * 64)
REF_VALUE: dict[str, JsonValue] = {
    "element_id": "element-1",
    "page_id": "page-1",
    "snapshot_id": "snapshot-1",
}


class FakeHttpResponse:
    """Context-managed response that records the requested read bound."""

    def __init__(self, body: bytes) -> None:
        """Store raw response bytes."""
        self.body = body
        self.read_limit: int | None = None

    def __enter__(self) -> Self:
        """Enter the fake response context."""
        return self

    def __exit__(self, *_: object) -> None:
        """Leave the fake response context."""

    def read(self, amount: int) -> bytes:
        """Record the bounded read size and return the scripted body."""
        self.read_limit = amount
        return self.body


def test_urllib_transport_success_serializes_post_and_bounds_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stdlib transport sends canonical JSON and performs a bounded read."""
    response = FakeHttpResponse(b'{"done":true}')
    observed: dict[str, object] = {}

    def fake_urlopen(
        request: urllib.request.Request,
        *,
        timeout: float,
    ) -> FakeHttpResponse:
        observed.update(
            {
                "data": request.data,
                "method": request.get_method(),
                "timeout": timeout,
                "url": request.full_url,
            }
        )
        return response

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    transport = UrllibOllamaTransport()

    result = transport.request_json(
        "POST",
        "/api/chat",
        {"model": "qwen3:8b", "stream": False},
        timeout_seconds=2.5,
    )

    assert result == {"done": True}
    assert observed == {
        "data": b'{"model":"qwen3:8b","stream":false}',
        "method": "POST",
        "timeout": 2.5,
        "url": "http://localhost:11434/api/chat",
    }
    assert response.read_limit == (8 * 1024 * 1024) + 1


def test_urllib_transport_get_has_no_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET probes carry no encoded request body."""
    response = FakeHttpResponse(b'{"version":"0.12.6"}')
    observed_data: list[bytes | None] = []

    def fake_urlopen(
        request: urllib.request.Request,
        *,
        timeout: float,
    ) -> FakeHttpResponse:
        del timeout
        observed_data.append(cast("bytes | None", request.data))
        return response

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    result = UrllibOllamaTransport().request_json(
        "GET",
        "/api/version",
        None,
        timeout_seconds=1,
    )

    assert result == {"version": "0.12.6"}
    assert observed_data == [None]


@pytest.mark.parametrize("body", [b"\xff", b"{"])
def test_urllib_transport_rejects_malformed_utf8_or_json(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
) -> None:
    """Malformed provider bytes normalize to one stable response code."""
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeHttpResponse(body),
    )

    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        UrllibOllamaTransport().request_json(
            "GET",
            "/api/version",
            None,
            timeout_seconds=1,
        )


@pytest.mark.parametrize(
    "body",
    [
        b'{"done":true,"done":false}',
        b'{"message":{"role":"assistant","role":"user"}}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'{"value":-Infinity}',
        b'{"value":1e999}',
        (b"[" * 2_000) + b"0" + (b"]" * 2_000),
    ],
)
def test_urllib_transport_rejects_ambiguous_or_nonstandard_json(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
) -> None:
    """Duplicates, constants, and excessive nesting fail with a stable code."""
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeHttpResponse(body),
    )

    with pytest.raises(OllamaAdapterError) as raised:
        UrllibOllamaTransport().request_json(
            "GET",
            "/api/version",
            None,
            timeout_seconds=1,
        )

    assert raised.value.reason_code is OllamaErrorCode.INVALID_RESPONSE


@pytest.mark.parametrize("decoded", [{"bad": object()}, {1: "value"}, ("tuple",)])
def test_urllib_transport_rejects_non_json_runtime_shapes(
    monkeypatch: pytest.MonkeyPatch,
    decoded: object,
) -> None:
    """Only built-in JSON values with string object keys cross the boundary."""

    def fake_loads(*_args: object, **_kwargs: object) -> object:
        return decoded

    monkeypatch.setattr(json, "loads", fake_loads)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeHttpResponse(b"{}"),
    )

    with pytest.raises(OllamaAdapterError) as raised:
        UrllibOllamaTransport().request_json(
            "GET",
            "/api/version",
            None,
            timeout_seconds=1,
        )

    assert raised.value.reason_code is OllamaErrorCode.INVALID_RESPONSE


def test_urllib_transport_rejects_oversized_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response one byte over the hard read bound fails closed."""
    oversized = b"x" * ((8 * 1024 * 1024) + 1)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeHttpResponse(oversized),
    )

    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.RESPONSE_TOO_LARGE.value,
    ):
        UrllibOllamaTransport().request_json(
            "GET",
            "/api/version",
            None,
            timeout_seconds=1,
        )


def _http_error() -> Exception:
    return urllib.error.HTTPError(
        "http://localhost:11434/api/chat",
        500,
        "provider response text",
        cast("HTTPMessage", None),
        None,
    )


@pytest.mark.parametrize(
    ("exception_factory", "expected"),
    [
        (_http_error, OllamaErrorCode.PROVIDER_REJECTED),
        (
            lambda: urllib.error.URLError("sensitive endpoint error"),
            OllamaErrorCode.PROVIDER_UNAVAILABLE,
        ),
        (
            lambda: TimeoutError("sensitive timeout"),
            OllamaErrorCode.PROVIDER_UNAVAILABLE,
        ),
        (lambda: OSError("sensitive socket"), OllamaErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_urllib_transport_normalizes_network_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    exception_factory: Callable[[], Exception],
    expected: OllamaErrorCode,
) -> None:
    """Provider exception types map to stable codes without reflected text."""

    def fake_urlopen(*_args: object, **_kwargs: object) -> FakeHttpResponse:
        raise exception_factory()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(OllamaAdapterError, match=expected.value) as raised:
        UrllibOllamaTransport().request_json(
            "GET",
            "/api/version",
            None,
            timeout_seconds=1,
        )

    assert "sensitive" not in str(raised.value)
    assert "localhost" not in str(raised.value)


@pytest.mark.parametrize(
    ("method", "path", "timeout", "expected"),
    [
        ("DELETE", "/api/version", 1.0, OllamaErrorCode.INVALID_RESPONSE),
        ("GET", "/not-api/version", 1.0, OllamaErrorCode.INVALID_RESPONSE),
        ("GET", "/api/version", 0.0, OllamaErrorCode.INVALID_TIMEOUT),
        ("GET", "/api/version", math.inf, OllamaErrorCode.INVALID_TIMEOUT),
    ],
)
def test_urllib_transport_rejects_invalid_request_boundary(
    method: str,
    path: str,
    timeout: float,
    expected: OllamaErrorCode,
) -> None:
    """Invalid methods, paths, and timeouts fail before network access."""
    with pytest.raises(OllamaAdapterError, match=expected.value):
        UrllibOllamaTransport().request_json(
            method,
            path,
            None,
            timeout_seconds=timeout,
        )


def test_urllib_transport_normalizes_non_json_payload_values() -> None:
    """Non-finite payload values cannot leak a raw JSON encoder exception."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        UrllibOllamaTransport().request_json(
            "POST",
            "/api/chat",
            cast("Mapping[str, JsonValue]", {"temperature": math.nan}),
            timeout_seconds=1,
        )


@pytest.mark.parametrize("action", list(BrowserAction))
def test_every_browser_action_has_a_strict_ollama_schema(
    action: BrowserAction,
) -> None:
    """Every internal action maps to one exact, closed function schema."""
    (tool,) = ollama_tool_schema(frozenset({action}))
    function = cast("dict[str, JsonValue]", tool["function"])
    parameters = cast("dict[str, JsonValue]", function["parameters"])

    assert function["name"] == f"browser_{action.value}"
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        (cast("frozenset[BrowserAction]", {"click"}), OllamaErrorCode.INVALID_RESPONSE),
        (
            cast("frozenset[BrowserAction]", [BrowserAction.CLICK]),
            OllamaErrorCode.INVALID_RESPONSE,
        ),
    ],
)
def test_tool_schema_rejects_runtime_collection_impostors(
    actions: frozenset[BrowserAction],
    expected: OllamaErrorCode,
) -> None:
    """Mutable and non-enum capability values cannot become model tools."""
    with pytest.raises(OllamaAdapterError, match=expected.value):
        ollama_tool_schema(actions)


def _native_response(name: str, arguments: object) -> dict[str, object]:
    return {
        "done": True,
        "message": {
            "content": "",
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "arguments": arguments,
                        "name": name,
                    },
                    "type": "function",
                }
            ],
        },
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"type":"complete","type":"tool_call","name":"browser_click","arguments":{}}',
        (
            '{"type":"tool_call","name":"browser_click","arguments":{"ref":'
            '{"page_id":"p","snapshot_id":"s","element_id":"e",'
            '"element_id":"other"}}}'
        ),
        (
            '{"type":"tool_call","name":"browser_resize",'
            '"arguments":{"width":800,"height":NaN}}'
        ),
        (
            '{"type":"tool_call","name":"browser_resize",'
            '"arguments":{"width":800,"height":Infinity}}'
        ),
        (
            '{"type":"tool_call","name":"browser_resize",'
            '"arguments":{"width":800,"height":-Infinity}}'
        ),
    ],
)
def test_fallback_rejects_duplicate_keys_and_nonfinite_nested_arguments(
    content: str,
) -> None:
    """Fallback envelopes retain strict JSON semantics at every depth."""
    response = {
        "done": True,
        "message": {"content": content, "role": "assistant"},
    }

    with pytest.raises(OllamaAdapterError) as raised:
        parse_ollama_response(response)

    assert raised.value.reason_code is OllamaErrorCode.INVALID_RESPONSE


@pytest.mark.parametrize(
    ("action", "arguments", "expected_type"),
    [
        (BrowserAction.ACCESSIBILITY_SNAPSHOT, {}, AccessibilitySnapshotRequest),
        (BrowserAction.SCREENSHOT, {"full_page": True}, ScreenshotRequest),
        (BrowserAction.CLICK, {"ref": REF_VALUE}, ClickRequest),
        (BrowserAction.FILL, {"ref": REF_VALUE, "value": "public"}, FillRequest),
        (BrowserAction.HOVER, {"ref": REF_VALUE}, HoverRequest),
        (
            BrowserAction.PRESS_KEY,
            {"key": "Enter", "ref": REF_VALUE},
            PressKeyRequest,
        ),
        (BrowserAction.RESIZE, {"height": 600, "width": 800}, ResizeRequest),
        (BrowserAction.DOWNLOAD, {"ref": REF_VALUE}, DownloadRequest),
        (
            BrowserAction.HANDLE_DIALOG,
            {"action": "accept", "prompt_text": "public"},
            HandleDialogRequest,
        ),
        (
            BrowserAction.NAVIGATE,
            {"url": "http://localhost:8765/next"},
            NavigateRequest,
        ),
        (
            BrowserAction.FILL_SECRET,
            {"ref": REF_VALUE, "secret_handle": "opaque-handle"},
            FillSecretRequest,
        ),
    ],
)
def test_every_browser_action_parses_to_exact_request_type(
    action: BrowserAction,
    arguments: dict[str, JsonValue],
    expected_type: type[object],
) -> None:
    """All supported native calls become strict browser contract values."""
    parsed, _ = parse_ollama_response(
        _native_response(f"browser_{action.value}", arguments)
    )

    assert isinstance(parsed, ParsedToolCalls)
    assert isinstance(parsed.calls[0].request, expected_type)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("browser_accessibility_snapshot", {"extra": True}),
        ("browser_screenshot", {"full_page": 1}),
        ("browser_click", {"button": "left", "ref": REF_VALUE}),
        ("browser_fill", {"ref": REF_VALUE, "value": None}),
        ("browser_hover", {"ref": None}),
        ("browser_press_key", {"key": None}),
        ("browser_press_key", {"key": "Enter", "ref": {"page_id": "only"}}),
        ("browser_resize", {"height": 600, "width": True}),
        ("browser_resize", {"height": 99, "width": 800}),
        ("browser_download", {"extra": 1, "ref": REF_VALUE}),
        ("browser_handle_dialog", {"action": "close"}),
        ("browser_handle_dialog", {"action": "accept", "prompt_text": 1}),
        ("browser_navigate", {"url": "http://localhost/\nunsafe"}),
        (
            "browser_fill_secret",
            {"ref": REF_VALUE, "secret_handle": "invalid handle"},
        ),
    ],
)
def test_every_browser_parser_fails_closed_on_wrong_runtime_values(
    name: str,
    arguments: object,
) -> None:
    """Wrong booleans, integers, nulls, enums, and extra keys are rejected."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        parse_ollama_response(_native_response(name, arguments))


@pytest.mark.parametrize(
    ("result", "expected_kind"),
    [
        (
            AccessibilitySnapshotResult(
                LOCAL_URL,
                "page-1",
                "snapshot-1",
                (
                    AccessibilityNode(
                        "button",
                        "Submit",
                        StableElementRef("page-1", "snapshot-1", "button-1"),
                    ),
                ),
            ),
            "accessibility_snapshot",
        ),
        (ScreenshotResult(LOCAL_URL, "artifact-1", 800, 600), "screenshot"),
        (
            DownloadResult(
                LOCAL_URL,
                "artifact-2",
                "document.pdf",
                "a" * 64,
                123,
            ),
            "download",
        ),
        (DialogResult(LOCAL_URL, DialogAction.ACCEPT), "dialog"),
        (ActionResult(LOCAL_URL), "action"),
        (NavigationResult(LOCAL_URL), "navigation"),
    ],
)
def test_every_browser_result_has_a_safe_model_payload(
    result: object,
    expected_kind: str,
) -> None:
    """Every typed success serializes only its normalized browser contract."""
    normalize = cast(
        "Callable[[object], dict[str, JsonValue]]",
        vars(ollama_adapter_module)["_safe_browser_result"],
    )

    payload = normalize(result)

    assert payload["ok"] is True
    assert payload["kind"] == expected_kind
    json.dumps(payload, allow_nan=False)


def test_browser_error_safe_payload_contains_only_stable_codes() -> None:
    """Tool errors serialize safe fields without exception or request text."""
    normalize = cast(
        "Callable[[object], dict[str, JsonValue]]",
        vars(ollama_adapter_module)["_safe_browser_result"],
    )
    error = BrowserToolError(
        BrowserErrorCode.ADAPTER_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        retryable=True,
    )

    payload = normalize(error)

    assert payload == {
        "error": {
            "detail_code": "browser.adapter_failure",
            "reason_code": "browser.adapter_failure",
            "retryable": True,
        },
        "ok": False,
    }


def _probe() -> OllamaProbeSuccess:
    return OllamaProbeSuccess(
        "0.12.6",
        "qwen3:8b",
        MODEL_DIGEST,
        None,
        ENDPOINT_IDENTITY,
        ("completion", "tools"),
    )


class BoundaryTransport:
    """Scripted adapter transport with configurable endpoint identity."""

    def __init__(
        self,
        responses: tuple[object, ...] = (),
        *,
        endpoint_identity: OllamaEndpointIdentity = ENDPOINT_IDENTITY,
    ) -> None:
        """Store response values and endpoint identity."""
        self._responses = list(responses)
        self._endpoint_identity = endpoint_identity

    @property
    def endpoint_identity(self) -> OllamaEndpointIdentity:
        """Return configured identity."""
        return self._endpoint_identity

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, JsonValue] | None,
        *,
        timeout_seconds: float,
    ) -> object:
        """Return the next scripted model response."""
        del method, path, payload, timeout_seconds
        if not self._responses:
            raise AssertionError
        return self._responses.pop(0)


class CountingBrowser:
    """Successful browser used to reach the independent model-turn cap."""

    def __init__(self) -> None:
        """Initialize call count."""
        self.calls = 0

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Return one successful action."""
        del request, current_url
        self.calls += 1
        return BrowserCallResult(
            ActionResult(LOCAL_URL),
            (),
            BudgetState(self.calls, elapsed_seconds),
        )


@dataclass(slots=True)
class FixedClock:
    """Simple deterministic clock."""

    value: float = 0.0

    def now(self) -> float:
        """Return fixed time."""
        return self.value


def _context(*, max_tool_calls: int = 100) -> EpisodeContext:
    envelope = InputEnvelopeV1.model_validate(
        {
            "schema_version": 1,
            "document": {
                "customer_name": "Public",
                "delivery_date": "2026-08-01",
                "items": [
                    {
                        "material": "Steel",
                        "num_pieces": 1,
                        "part_no": "P-1",
                    }
                ],
                "order_no": "PO-1",
            },
        }
    )
    return EpisodeContext(
        "boundary-episode",
        project_public_input(envelope),
        LOCAL_URL,
        AllowedToolSet(
            BROWSER_TOOL_CONTRACT_VERSION,
            frozenset({BrowserAction.CLICK}),
        ),
        EpisodeBudget(max_tool_calls, 30.0, 5, 5),
        PublicPrompt.create(
            prompt_id="boundary",
            version="1.0.0",
            content="Use tools.",
        ),
        (AGENT_CONTRACT_VERSION,),
    )


def _tool_turn() -> dict[str, object]:
    return _native_response("browser_click", {"ref": REF_VALUE})


def test_adapter_has_an_independent_model_turn_hard_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model cannot extend execution indefinitely below the tool-call budget."""
    monkeypatch.setattr(ollama_adapter_module, "_MAX_MODEL_TURNS", 2)
    transport = BoundaryTransport((_tool_turn(), _tool_turn()))
    adapter = OllamaAdapter(
        probe=_probe(),
        transport=transport,
        clock=FixedClock(),
    )
    browser = CountingBrowser()

    outcome = adapter.run(_context(), browser)

    assert outcome == FailedOutcome(
        AgentFailureReason.INVALID_MODEL_OUTPUT,
        "ollama.model_turn_limit",
        2,
        0.0,
    )
    assert browser.calls == 2
    provenance = adapter.last_run_provenance
    assert provenance is not None
    assert provenance.stop_reason is OllamaStopReason.MODEL_TURN_LIMIT
    assert provenance.model_turns == 2


def test_adapter_constructor_rejects_endpoint_mismatch_and_bad_timeout() -> None:
    """Probe evidence must match transport identity and valid timeout settings."""
    runtime_true: object = True
    mismatched = BoundaryTransport(endpoint_identity=OllamaEndpointIdentity("f" * 64))
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        OllamaAdapter(probe=_probe(), transport=mismatched)

    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_TIMEOUT.value,
    ):
        OllamaAdapter(
            probe=_probe(),
            transport=BoundaryTransport(),
            request_timeout_seconds=cast("float", runtime_true),
        )


def test_public_constructors_reject_runtime_impostors() -> None:
    """Public Ollama values fail with stable codes instead of raw type errors."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_ENDPOINT.value,
    ):
        OllamaEndpointIdentity(cast("str", None))
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        OllamaProbeFailure(
            cast("OllamaProbeFailureReason", "unavailable"),
            ENDPOINT_IDENTITY,
        )
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        configuration_from_probe(cast("OllamaProbeSuccess", object()))


def test_usage_values_reject_inconsistent_or_annotation_only_members() -> None:
    """Usage evidence requires exact metric dispositions and runtime types."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        OllamaUsageMetric(1, OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED)
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        OllamaUsage(
            cast("OllamaUsageMetric", object()),
            OllamaUsageMetric(1, None),
            OllamaUsageMetric(1, None),
        )


@pytest.mark.parametrize(
    "reason",
    [
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
    ],
)
def test_browser_budget_detail_mapping_accepts_each_t03_reason(
    reason: PolicyReasonCode,
) -> None:
    """Browser budget errors retain each exact T03 exhaustion reason."""
    normalize = cast(
        "Callable[[BrowserToolError], PolicyReasonCode | None]",
        vars(ollama_adapter_module)["_budget_reason_from_browser"],
    )
    error = BrowserToolError(
        BrowserErrorCode.BUDGET_EXHAUSTED,
        reason.value,
    )

    assert normalize(error) is reason


@pytest.mark.parametrize(
    "error",
    [
        BrowserToolError(
            BrowserErrorCode.ADAPTER_FAILURE,
            BrowserErrorCode.ADAPTER_FAILURE.value,
        ),
        BrowserToolError(
            BrowserErrorCode.BUDGET_EXHAUSTED,
            BrowserErrorCode.BUDGET_EXHAUSTED.value,
        ),
    ],
)
def test_browser_budget_detail_mapping_rejects_non_budget_details(
    error: BrowserToolError,
) -> None:
    """Non-budget and unknown budget details do not become exhaustion outcomes."""
    normalize = cast(
        "Callable[[BrowserToolError], PolicyReasonCode | None]",
        vars(ollama_adapter_module)["_budget_reason_from_browser"],
    )

    assert normalize(error) is None


def test_system_monotonic_clock_and_configuration_defaults() -> None:
    """Production clock is finite and default configuration is complete."""
    before = SystemMonotonicClock().now()
    after = SystemMonotonicClock().now()
    configuration = configuration_from_probe(_probe())

    assert math.isfinite(before)
    assert after >= before
    assert configuration.descriptor == AdapterDescriptor(
        "ollama",
        OLLAMA_ADAPTER_VERSION,
        AdapterCapabilities(
            (AGENT_CONTRACT_VERSION,),
            (BROWSER_TOOL_CONTRACT_VERSION,),
            (1,),
        ),
    )
    assert configuration.model == ModelDescriptor.normalize(
        provider="ollama",
        model_id="qwen3:8b",
        display_name="qwen3:8b",
        digest=MODEL_DIGEST,
        extensions={
            "ollama.capabilities": ["completion", "tools"],
            "ollama.endpoint_identity": ENDPOINT_IDENTITY.serialized,
            "ollama.model_tag": "qwen3:8b",
            "ollama.server_version": "0.12.6",
        },
    )
    assert configuration.generation_settings == GenerationSettings.create(seed=0)


def test_model_descriptor_digest_unavailable_configuration() -> None:
    """Configuration preserves an explicit unavailable model digest."""
    probe = OllamaProbeSuccess(
        "0.12.6",
        "qwen3:8b",
        None,
        DigestUnavailableReason.PROVIDER_NOT_EXPOSED,
        ENDPOINT_IDENTITY,
        ("tools",),
    )

    configuration = configuration_from_probe(probe)

    assert configuration.model.digest is None
    assert (
        configuration.model.digest_unavailable
        is DigestUnavailableReason.PROVIDER_NOT_EXPOSED
    )


def test_agent_configuration_runtime_type_remains_provider_neutral() -> None:
    """The constructed adapter exposes exactly the provider-neutral T10 type."""
    adapter = OllamaAdapter(
        probe=_probe(),
        transport=BoundaryTransport(),
        clock=FixedClock(),
    )

    assert isinstance(adapter.configuration, AgentAdapterConfiguration)
    assert adapter.last_run_provenance is None
