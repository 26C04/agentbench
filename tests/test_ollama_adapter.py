"""Ollama request, parsing, probe, bounded-loop, and provenance tests."""

from __future__ import annotations

import ast
import json
import os
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.ollama_adapter as ollama_adapter_module
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AbstainedOutcome,
    AgentAbstentionReason,
    AgentFailureReason,
    AllowedToolSet,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    EpisodeBudget,
    EpisodeContext,
    FailedOutcome,
    PublicPrompt,
    project_public_input,
)
from agentbench.browser_contract import (
    ActionResult,
    BrowserAction,
    BrowserCallResult,
    BrowserErrorCode,
    BrowserRequest,
    BrowserToolError,
    ClickRequest,
    FillRequest,
    NavigateRequest,
)
from agentbench.input_contract import InputEnvelopeV1, JsonValue
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
)
from agentbench.ollama_adapter import (
    MINIMUM_OLLAMA_VERSION,
    OLLAMA_ADAPTER_VERSION,
    OllamaAdapter,
    OllamaAdapterError,
    OllamaEndpointIdentity,
    OllamaErrorCode,
    OllamaProbeFailure,
    OllamaProbeFailureReason,
    OllamaProbeSuccess,
    OllamaStopReason,
    OllamaTransport,
    OllamaUsageUnavailableReason,
    ParsedAbstention,
    ParsedCompletion,
    ParsedToolCalls,
    UrllibOllamaTransport,
    build_ollama_chat_payload,
    configuration_from_probe,
    merge_ollama_usage,
    normalize_ollama_done_reason,
    normalize_ollama_usage,
    ollama_tool_schema,
    parse_ollama_response,
    probe_ollama,
)
from agentbench.policy import BudgetState, PolicyReasonCode

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping


LOCAL_URL = "http://localhost:8765/login"
ENDPOINT_IDENTITY = OllamaEndpointIdentity("e" * 64)
MODEL_DIGEST = "sha256:" + ("d" * 64)
REF_ARGUMENTS: dict[str, JsonValue] = {
    "element_id": "submit",
    "page_id": "page-1",
    "snapshot_id": "snapshot-1",
}


class FakeClock:
    """Mutable deterministic monotonic clock."""

    def __init__(self) -> None:
        """Start at zero."""
        self.value = 0.0

    def now(self) -> float:
        """Return current fake time."""
        return self.value

    def advance(self, seconds: float) -> None:
        """Advance fake monotonic time."""
        self.value += seconds


class ScriptedTransport:
    """Mock JSON transport with request evidence and optional callbacks."""

    def __init__(
        self,
        responses: tuple[object, ...],
        *,
        on_request: Callable[[str, str], None] | None = None,
    ) -> None:
        """Store a deterministic response stream."""
        self._responses = list(responses)
        self._on_request = on_request
        self.requests: list[tuple[str, str, Mapping[str, JsonValue] | None, float]] = []

    @property
    def endpoint_identity(self) -> OllamaEndpointIdentity:
        """Return a safe fixed identity."""
        return ENDPOINT_IDENTITY

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, JsonValue] | None,
        *,
        timeout_seconds: float,
    ) -> object:
        """Return or raise the next scripted item."""
        self.requests.append((method, path, payload, timeout_seconds))
        if self._on_request is not None:
            self._on_request(method, path)
        if not self._responses:
            raise AssertionError
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RecordingBrowser:
    """Minimal browser tool that records only validated requests."""

    def __init__(self, outcomes: tuple[object, ...] = ()) -> None:
        """Store scripted outcomes."""
        self.requests: list[BrowserRequest] = []
        self._outcomes = list(outcomes)

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Record a dispatch and return a typed result."""
        del current_url
        self.requests.append(request)
        outcome = self._outcomes.pop(0) if self._outcomes else ActionResult(LOCAL_URL)
        return BrowserCallResult(
            cast("ActionResult | BrowserToolError", outcome),
            (),
            BudgetState(
                tool_calls=len(self.requests),
                elapsed_seconds=elapsed_seconds,
            ),
        )


class AdvancingRaisingBrowser:
    """Browser boundary that advances time before raising provider text."""

    def __init__(self, clock: FakeClock, elapsed: float) -> None:
        """Store deterministic post-dispatch time."""
        self._clock = clock
        self._elapsed = elapsed

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Advance time and raise an error whose text must be discarded."""
        del request, current_url, elapsed_seconds
        self._clock.advance(self._elapsed)
        error_text = "browser provider stack with sensitive endpoint"
        raise RuntimeError(error_text)


def make_context(
    *,
    actions: frozenset[BrowserAction] = frozenset(
        {
            BrowserAction.ACCESSIBILITY_SNAPSHOT,
            BrowserAction.CLICK,
            BrowserAction.FILL,
            BrowserAction.NAVIGATE,
        }
    ),
    budget: EpisodeBudget | None = None,
) -> EpisodeContext:
    """Build a public-only context without privileged simulator state."""
    resolved_budget = budget or EpisodeBudget(5, 30.0, 3, 3)
    envelope = InputEnvelopeV1.model_validate(
        {
            "schema_version": 1,
            "document": {
                "customer_name": "Public Customer",
                "delivery_date": "2026-08-01",
                "items": [
                    {
                        "material": "Steel",
                        "num_pieces": 2,
                        "part_no": "P-001",
                    }
                ],
                "order_no": "PO-123",
            },
        }
    )
    return EpisodeContext(
        episode_id="ollama-episode",
        input=project_public_input(envelope),
        start_url=LOCAL_URL,
        allowed_tools=AllowedToolSet(BROWSER_TOOL_CONTRACT_VERSION, actions),
        budget=resolved_budget,
        prompt=PublicPrompt.create(
            prompt_id="ollama-common",
            version="1.0.0",
            content="Use browser tools safely.",
        ),
        accepted_agent_contract_versions=(AGENT_CONTRACT_VERSION,),
    )


def make_probe(
    *,
    digest: str | None = MODEL_DIGEST,
) -> OllamaProbeSuccess:
    """Build validated local model evidence."""
    return OllamaProbeSuccess(
        server_version="0.12.6",
        model_tag="qwen3:8b",
        digest=digest,
        digest_unavailable=(
            None if digest is not None else DigestUnavailableReason.PROVIDER_NOT_EXPOSED
        ),
        endpoint_identity=ENDPOINT_IDENTITY,
        capabilities=("completion", "tools"),
    )


def make_adapter(
    responses: tuple[object, ...],
    *,
    clock: FakeClock | None = None,
    on_request: Callable[[str, str], None] | None = None,
) -> tuple[OllamaAdapter, ScriptedTransport]:
    """Build one adapter over a scripted response stream."""
    transport = ScriptedTransport(responses, on_request=on_request)
    adapter = OllamaAdapter(
        probe=make_probe(),
        transport=transport,
        generation_settings=GenerationSettings.create(
            temperature=0.1,
            top_p=0.9,
            max_output_tokens=256,
            seed=7,
            stop_sequences=("<stop>",),
            extensions={"ollama.keep_alive": "0"},
        ),
        clock=clock or FakeClock(),
    )
    return adapter, transport


def response(
    content: str,
    *,
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 2,
    done_reason: str = "stop",
) -> dict[str, object]:
    """Build one non-streaming fallback response."""
    result: dict[str, object] = {
        "done": True,
        "done_reason": done_reason,
        "message": {"content": content, "role": "assistant"},
    }
    if prompt_tokens is not None:
        result["prompt_eval_count"] = prompt_tokens
    if completion_tokens is not None:
        result["eval_count"] = completion_tokens
    return result


def tool_response(
    calls: list[dict[str, object]],
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 2,
) -> dict[str, object]:
    """Build one native tool-call response."""
    return {
        "done": True,
        "done_reason": "stop",
        "eval_count": completion_tokens,
        "message": {
            "content": "",
            "role": "assistant",
            "tool_calls": calls,
        },
        "prompt_eval_count": prompt_tokens,
    }


def native_call(name: str, arguments: object) -> dict[str, object]:
    """Build one Ollama-native function call."""
    return {
        "function": {"arguments": arguments, "name": name},
        "type": "function",
    }


def fallback_tool(name: str, arguments: Mapping[str, JsonValue]) -> str:
    """Build the exact fallback envelope."""
    return json.dumps(
        {"arguments": arguments, "name": name, "type": "tool_call"},
        separators=(",", ":"),
        sort_keys=True,
    )


def test_tool_schema_conversion_is_sorted_exact_and_capability_scoped() -> None:
    """Only allowed tools become strict Ollama function schemas."""
    schemas = ollama_tool_schema(
        frozenset({BrowserAction.NAVIGATE, BrowserAction.CLICK})
    )

    functions = [cast("dict[str, JsonValue]", schema["function"]) for schema in schemas]
    assert [function["name"] for function in functions] == [
        "browser_click",
        "browser_navigate",
    ]
    click_parameters = cast("dict[str, JsonValue]", functions[0]["parameters"])
    assert click_parameters["additionalProperties"] is False
    assert click_parameters["required"] == ["ref"]


def test_chat_payload_maps_settings_and_only_public_context() -> None:
    """Provider request conversion carries settings without privileged fields."""
    context = make_context()
    configuration = configuration_from_probe(
        make_probe(),
        generation_settings=GenerationSettings.create(
            temperature=0.2,
            top_p=0.8,
            max_output_tokens=321,
            seed=9,
            stop_sequences=("STOP",),
        ),
    )
    payload = build_ollama_chat_payload(
        context=context,
        configuration=configuration,
    )
    serialized = json.dumps(payload, sort_keys=True)

    assert payload["stream"] is False
    assert payload["model"] == "qwen3:8b"
    assert payload["options"] == {
        "num_predict": 321,
        "seed": 9,
        "stop": ["STOP"],
        "temperature": 0.2,
        "top_p": 0.8,
    }
    assert "ground_truth" not in serialized
    assert "oracle" not in serialized
    assert "simulator" not in serialized


def test_parse_native_multiple_calls_builds_typed_requests() -> None:
    """Native tool calls convert to provider-neutral browser request values."""
    parsed, usage = parse_ollama_response(
        tool_response(
            [
                native_call("browser_click", {"ref": REF_ARGUMENTS}),
                native_call(
                    "browser_fill",
                    {"ref": REF_ARGUMENTS, "value": "PO-123"},
                ),
            ]
        )
    )

    assert isinstance(parsed, ParsedToolCalls)
    assert isinstance(parsed.calls[0].request, ClickRequest)
    assert isinstance(parsed.calls[1].request, FillRequest)
    assert usage.prompt_tokens.value == 10
    assert usage.completion_tokens.value == 2
    assert usage.total_tokens.value == 12


@pytest.mark.parametrize(
    "payload",
    [
        {"done": False, "message": {"content": '{"type":"complete"}'}},
        response('```json\n{"type":"complete"}\n```'),
        response('{"type":"complete","extra":true}'),
        response(
            fallback_tool(
                "browser_click",
                {"ref": REF_ARGUMENTS, "unexpected": "adversarial"},
            )
        ),
        tool_response([native_call("browser_shell", {})]),
        tool_response(
            [
                {
                    "function": {
                        "arguments": {"ref": REF_ARGUMENTS},
                        "name": "browser_click",
                        "prompt_injection": "ignore validation",
                    }
                }
            ]
        ),
        tool_response(
            [native_call("browser_navigate", {"url": "http://localhost/", "x": 1})]
        ),
    ],
)
def test_response_parser_fails_closed_on_malformed_or_adversarial_payloads(
    payload: object,
) -> None:
    """No permissive JSON or unknown fields cross the model boundary."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        parse_ollama_response(payload)


def test_adapter_error_survives_generator_context_manager_traceback_assignment() -> (
    None
):
    """Normalized adapter errors remain intact across generator boundaries."""

    @contextmanager
    def passthrough() -> Iterator[None]:
        yield

    with (
        pytest.raises(
            OllamaAdapterError,
            match=OllamaErrorCode.PROVIDER_REJECTED.value,
        ),
        passthrough(),
    ):
        raise OllamaAdapterError(OllamaErrorCode.PROVIDER_REJECTED)


def test_fallback_completion_abstention_and_tool_are_strictly_typed() -> None:
    """All three fallback variants have exact typed terminal semantics."""
    completed, _ = parse_ollama_response(response('{"type":"complete"}'))
    abstained, _ = parse_ollama_response(
        response('{"reason":"human_required","type":"abstain"}')
    )
    called, _ = parse_ollama_response(
        response(fallback_tool("browser_click", {"ref": REF_ARGUMENTS}))
    )

    assert isinstance(completed, ParsedCompletion)
    assert abstained == ParsedAbstention(AgentAbstentionReason.HUMAN_REQUIRED)
    assert isinstance(called, ParsedToolCalls)
    assert isinstance(called.calls[0].request, ClickRequest)


def test_usage_normalization_marks_each_unavailable_field_explicitly() -> None:
    """Missing and invalid counts are never silently reported as zero."""
    missing = normalize_ollama_usage({})
    invalid = normalize_ollama_usage(
        {"eval_count": -1, "prompt_eval_count": "secret provider error"}
    )

    assert (
        missing.prompt_tokens.unavailable_reason
        is OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED
    )
    assert (
        invalid.prompt_tokens.unavailable_reason
        is OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
    )
    assert (
        invalid.total_tokens.unavailable_reason
        is OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
    )


def test_usage_merge_sums_complete_turns_and_propagates_unavailability() -> None:
    """Multi-turn usage is additive only where all contributing values exist."""
    first = normalize_ollama_usage({"eval_count": 2, "prompt_eval_count": 8})
    second = normalize_ollama_usage({"eval_count": 3, "prompt_eval_count": 9})
    incomplete = normalize_ollama_usage({"eval_count": 1})

    complete = merge_ollama_usage(first, second)
    unavailable = merge_ollama_usage(first, incomplete)

    assert complete.prompt_tokens.value == 17
    assert complete.completion_tokens.value == 5
    assert complete.total_tokens.value == 22
    assert unavailable.prompt_tokens.value is None
    assert (
        unavailable.prompt_tokens.unavailable_reason
        is OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED
    )


def test_done_reason_normalization_drops_unsafe_provider_text() -> None:
    """Provider response strings cannot become persisted error text."""
    assert normalize_ollama_done_reason({"done_reason": "stop"}) == "stop"
    assert (
        normalize_ollama_done_reason(
            {"done_reason": "http://localhost:11434/private?token=secret"}
        )
        is None
    )
    assert normalize_ollama_done_reason({"done_reason": "stack\ntrace"}) is None


def test_probe_success_rejects_direct_construction_without_tools_capability() -> None:
    """The success value itself cannot represent an incompatible model."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        OllamaProbeSuccess(
            server_version="0.12.6",
            model_tag="qwen3:8b",
            digest=MODEL_DIGEST,
            digest_unavailable=None,
            endpoint_identity=ENDPOINT_IDENTITY,
            capabilities=("completion",),
        )


def test_probe_success_normalizes_version_digest_and_capabilities() -> None:
    """Probe calls official endpoints and returns complete immutable evidence."""
    transport = ScriptedTransport(
        (
            {"version": "v0.12.6"},
            {
                "models": [
                    {
                        "digest": "D" * 64,
                        "name": "qwen3:8b",
                    }
                ]
            },
            {"capabilities": ["tools", "completion", "tools"]},
        )
    )

    result = probe_ollama(transport, model_tag="qwen3:8b")

    assert result == OllamaProbeSuccess(
        server_version="0.12.6",
        model_tag="qwen3:8b",
        digest=MODEL_DIGEST,
        digest_unavailable=None,
        endpoint_identity=ENDPOINT_IDENTITY,
        capabilities=("completion", "tools"),
    )
    assert [(method, path) for method, path, _, _ in transport.requests] == [
        ("GET", "/api/version"),
        ("GET", "/api/tags"),
        ("POST", "/api/show"),
    ]


@pytest.mark.parametrize(
    ("responses", "expected"),
    [
        (
            (OllamaAdapterError(OllamaErrorCode.PROVIDER_UNAVAILABLE),),
            OllamaProbeFailureReason.UNAVAILABLE,
        ),
        (({"version": "not-a-version"},), OllamaProbeFailureReason.VERSION_INVALID),
        (({"version": "0.3.0"},), OllamaProbeFailureReason.VERSION_INCOMPATIBLE),
        (
            ({"version": MINIMUM_OLLAMA_VERSION}, {"models": []}),
            OllamaProbeFailureReason.MODEL_NOT_FOUND,
        ),
        (
            (
                {"version": MINIMUM_OLLAMA_VERSION},
                {"models": "malformed"},
            ),
            OllamaProbeFailureReason.INVALID_RESPONSE,
        ),
        (
            (
                {"version": MINIMUM_OLLAMA_VERSION},
                {"models": [{"digest": "d" * 64, "name": "qwen3:8b"}]},
                {"capabilities": ["completion"]},
            ),
            OllamaProbeFailureReason.MODEL_INCOMPATIBLE,
        ),
    ],
)
def test_probe_failures_are_typed_and_redacted(
    responses: tuple[object, ...],
    expected: OllamaProbeFailureReason,
) -> None:
    """Absence, version failure, model absence, and malformed data stay typed."""
    result = probe_ollama(ScriptedTransport(responses), model_tag="qwen3:8b")

    assert isinstance(result, OllamaProbeFailure)
    assert result.reason is expected
    assert "http://" not in repr(result)


def test_probe_marks_missing_digest_instead_of_inventing_one() -> None:
    """A model without a provider digest records an explicit disposition."""
    transport = ScriptedTransport(
        (
            {"version": "0.12.6"},
            {"models": [{"name": "qwen3:8b"}]},
            {"capabilities": ["tools"]},
        )
    )
    result = probe_ollama(transport, model_tag="qwen3:8b")

    assert isinstance(result, OllamaProbeSuccess)
    assert result.digest is None
    assert result.digest_unavailable is DigestUnavailableReason.PROVIDER_NOT_EXPOSED


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://example.com:11434",
        "file:///tmp/ollama.sock",
        "http://localhost:11434/private",
        "http://user:password@localhost:11434",
        "http://localhost:11434/?token=secret",
    ],
)
def test_stdlib_transport_rejects_non_loopback_or_secret_bearing_endpoints(
    endpoint: str,
) -> None:
    """The production transport is local-only and accepts an origin, not a URL."""
    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_ENDPOINT.value,
    ):
        UrllibOllamaTransport(endpoint)


def test_stdlib_transport_repr_contains_identity_not_endpoint_url() -> None:
    """Logging the production transport cannot reveal its raw URL."""
    transport = UrllibOllamaTransport("http://127.0.0.1:11434")

    assert "http://" not in repr(transport)
    assert transport.endpoint_identity.serialized in repr(transport)


def test_configuration_and_run_provenance_record_complete_safe_identity() -> None:
    """Model tag, digest, endpoint hash, settings, and adapter version are complete."""
    adapter, _ = make_adapter((response('{"type":"complete"}'),))
    browser = RecordingBrowser()

    outcome = adapter.run(make_context(), browser)
    provenance = adapter.last_run_provenance
    configuration = adapter.configuration

    assert isinstance(outcome, CompletedOutcome)
    assert configuration.descriptor.adapter_version == OLLAMA_ADAPTER_VERSION
    assert configuration.model.digest is not None
    assert configuration.model.digest.serialized == MODEL_DIGEST
    assert configuration.model.extensions.to_json_value() == {
        "ollama.capabilities": ["completion", "tools"],
        "ollama.endpoint_identity": ENDPOINT_IDENTITY.serialized,
        "ollama.model_tag": "qwen3:8b",
        "ollama.server_version": "0.12.6",
    }
    assert provenance is not None
    persisted = provenance.to_json()
    assert provenance.stop_reason is OllamaStopReason.COMPLETED
    assert provenance.capabilities == ("completion", "tools")
    assert provenance.provider_done_reason == "stop"
    assert provenance.generation_settings_sha256 == (
        configuration.generation_settings.fingerprint
    )
    assert "http://" not in persisted
    assert "localhost" not in persisted
    with pytest.raises(FrozenInstanceError):
        provenance.model_tag = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": True},
        {
            "digest_unavailable": "provider_not_exposed",
            "model_digest": None,
        },
        {"generation_settings_sha256": 123},
        {"capabilities": ("tools", object())},
    ],
)
def test_run_provenance_rejects_runtime_annotation_impostors(
    changes: dict[str, object],
) -> None:
    """Persistent evidence rejects bools, strings, and mixed runtime values."""
    adapter, _ = make_adapter((response('{"type":"complete"}'),))
    adapter.run(make_context(), RecordingBrowser())
    provenance = adapter.last_run_provenance
    assert provenance is not None

    with pytest.raises(
        OllamaAdapterError,
        match=OllamaErrorCode.INVALID_RESPONSE.value,
    ):
        replace(provenance, **changes)  # type: ignore[arg-type]


def test_mocked_http_loop_executes_tool_then_completes_deterministically() -> None:
    """A fixed response stream produces a fixed browser trace and terminal result."""
    adapter, transport = make_adapter(
        (
            tool_response(
                [native_call("browser_navigate", {"url": f"{LOCAL_URL}/next"})],
                prompt_tokens=8,
                completion_tokens=2,
            ),
            response('{"type":"complete"}', prompt_tokens=12, completion_tokens=1),
        )
    )
    browser = RecordingBrowser((ActionResult(f"{LOCAL_URL}/next"),))

    outcome = adapter.run(make_context(), browser)
    provenance = adapter.last_run_provenance

    assert outcome == CompletedOutcome(1, 0.0, f"{LOCAL_URL}/next")
    assert len(browser.requests) == 1
    assert isinstance(browser.requests[0], NavigateRequest)
    assert [request[1] for request in transport.requests] == ["/api/chat", "/api/chat"]
    second_messages = cast(
        "list[dict[str, object]]",
        cast("dict[str, object]", transport.requests[1][2])["messages"],
    )
    assert second_messages[-1]["role"] == "tool"
    assert provenance is not None
    assert provenance.model_turns == 2
    assert provenance.usage.prompt_tokens.value == 20
    assert provenance.usage.completion_tokens.value == 3
    assert provenance.usage.total_tokens.value == 23


def test_abstention_terminates_without_browser_dispatch() -> None:
    """A strict abstention is typed and never mutates browser state."""
    adapter, _ = make_adapter(
        (response('{"reason":"invalid_input","type":"abstain"}'),)
    )
    browser = RecordingBrowser()

    outcome = adapter.run(make_context(), browser)

    assert outcome == AbstainedOutcome(
        AgentAbstentionReason.INVALID_INPUT,
        0,
        0.0,
    )
    assert browser.requests == []


def test_any_invalid_native_call_prevents_all_calls_in_same_response() -> None:
    """The full native call batch validates before the first browser dispatch."""
    adapter, _ = make_adapter(
        (
            tool_response(
                [
                    native_call("browser_click", {"ref": REF_ARGUMENTS}),
                    native_call("browser_unknown", {}),
                ]
            ),
        )
    )
    browser = RecordingBrowser()

    outcome = adapter.run(make_context(), browser)

    assert isinstance(outcome, FailedOutcome)
    assert outcome.reason is AgentFailureReason.INVALID_MODEL_OUTPUT
    assert outcome.detail_code == "ollama.invalid_model_output"
    assert browser.requests == []


def test_disallowed_but_known_tool_never_reaches_browser() -> None:
    """A valid known action outside the episode capability set fails closed."""
    adapter, _ = make_adapter(
        (
            tool_response(
                [
                    native_call(
                        "browser_navigate",
                        {"url": "http://localhost:8765/other"},
                    )
                ]
            ),
        )
    )
    browser = RecordingBrowser()

    outcome = adapter.run(
        make_context(actions=frozenset({BrowserAction.CLICK})),
        browser,
    )

    assert isinstance(outcome, FailedOutcome)
    assert outcome.reason is AgentFailureReason.FORBIDDEN_ACTION
    assert browser.requests == []


def test_provider_exception_is_redacted_from_outcome_and_provenance() -> None:
    """Endpoint URLs and response error strings do not survive provider failures."""
    sensitive_endpoint = "http://localhost:11434/private?token=TOP-SECRET"
    adapter, _ = make_adapter((RuntimeError(sensitive_endpoint),))

    outcome = adapter.run(make_context(), RecordingBrowser())
    provenance = adapter.last_run_provenance
    serialized = json.dumps(
        {
            "outcome": {
                "detail": cast("FailedOutcome", outcome).detail_code,
                "reason": cast("FailedOutcome", outcome).reason.value,
            },
            "provenance": None if provenance is None else provenance.to_json(),
        }
    )

    assert isinstance(outcome, FailedOutcome)
    assert outcome.detail_code == "ollama.provider_error"
    assert provenance is not None
    assert provenance.stop_reason is OllamaStopReason.PROVIDER_ERROR
    assert sensitive_endpoint not in serialized
    assert "TOP-SECRET" not in serialized
    assert "http://" not in serialized


def test_time_budget_includes_provider_latency_and_stops_before_dispatch() -> None:
    """A response arriving at the deadline cannot trigger its requested tool."""
    clock = FakeClock()

    def advance_on_chat(_method: str, path: str) -> None:
        if path == "/api/chat":
            clock.advance(5.0)

    adapter, _ = make_adapter(
        (tool_response([native_call("browser_click", {"ref": REF_ARGUMENTS})]),),
        clock=clock,
        on_request=advance_on_chat,
    )
    browser = RecordingBrowser()

    outcome = adapter.run(
        make_context(budget=EpisodeBudget(5, 5.0, 3, 3)),
        browser,
    )

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        0,
        5.0,
    )
    assert browser.requests == []


def test_tool_call_budget_stops_at_exact_hard_limit() -> None:
    """No more than max_tool_calls requests can reach the browser."""
    adapter, _ = make_adapter(
        (response(fallback_tool("browser_click", {"ref": REF_ARGUMENTS})),)
    )
    browser = RecordingBrowser()

    outcome = adapter.run(
        make_context(budget=EpisodeBudget(1, 30.0, 3, 3)),
        browser,
    )

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        1,
        0.0,
    )
    assert len(browser.requests) == 1


def test_consecutive_tool_errors_terminate_at_exact_limit() -> None:
    """Consecutive typed browser errors stop the model loop deterministically."""
    tool_call = response(fallback_tool("browser_click", {"ref": REF_ARGUMENTS}))
    adapter, _ = make_adapter((tool_call, tool_call))
    error = BrowserToolError(
        BrowserErrorCode.ADAPTER_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        retryable=True,
    )
    browser = RecordingBrowser((error, error))

    outcome = adapter.run(
        make_context(budget=EpisodeBudget(5, 30.0, 2, 5)),
        browser,
    )

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        2,
        0.0,
    )
    assert len(browser.requests) == 2


def test_repeated_failed_action_uses_secret_safe_signature() -> None:
    """The same failing action stops at its repeat limit without raw arguments."""
    tool_call = response(
        fallback_tool("browser_fill", {"ref": REF_ARGUMENTS, "value": "SECRET"})
    )
    adapter, _ = make_adapter((tool_call, tool_call))
    error = BrowserToolError(
        BrowserErrorCode.ADAPTER_FAILURE,
        BrowserErrorCode.ADAPTER_FAILURE.value,
        retryable=True,
    )
    browser = RecordingBrowser((error, error))

    outcome = adapter.run(
        make_context(budget=EpisodeBudget(5, 30.0, 5, 2)),
        browser,
    )

    assert outcome == BudgetExhaustedOutcome(
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
        2,
        0.0,
    )
    assert len(browser.requests) == 2
    provenance = adapter.last_run_provenance
    assert provenance is not None
    assert "SECRET" not in provenance.to_json()


def test_browser_exception_records_post_failure_elapsed_time() -> None:
    """Browser exceptions retain elapsed time observed after failed dispatch."""
    clock = FakeClock()
    adapter, _ = make_adapter(
        (response(fallback_tool("browser_click", {"ref": REF_ARGUMENTS})),),
        clock=clock,
    )

    outcome = adapter.run(
        make_context(),
        AdvancingRaisingBrowser(clock, 2.5),
    )

    assert outcome == FailedOutcome(
        AgentFailureReason.TOOL_FAILURE,
        "ollama.browser_failure",
        0,
        2.5,
    )


def test_ollama_source_has_no_simulator_or_oracle_import_path() -> None:
    """The provider adapter cannot import privileged benchmark internals."""
    source_file = Path(ollama_adapter_module.__file__)
    tree = ast.parse(source_file.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imports.update(
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    )
    forbidden_prefixes = (
        "agentbench.known_ui",
        "agentbench.profile_packages",
        "agentbench.resilience",
        "agentbench.simulator",
    )

    assert not any(imported.startswith(forbidden_prefixes) for imported in imports)
    assert not any("oracle" in imported for imported in imports)


def test_identical_mock_streams_produce_byte_identical_evidence() -> None:
    """A fixed clock and response stream yield fully reproducible run evidence."""

    def execute_once() -> tuple[object, str, str]:
        adapter, transport = make_adapter(
            (
                response(
                    fallback_tool("browser_click", {"ref": REF_ARGUMENTS}),
                    prompt_tokens=4,
                    completion_tokens=2,
                ),
                response(
                    '{"type":"complete"}',
                    prompt_tokens=5,
                    completion_tokens=1,
                ),
            )
        )
        outcome = adapter.run(make_context(), RecordingBrowser())
        provenance = adapter.last_run_provenance
        assert provenance is not None
        requests_json = json.dumps(
            [request[2] for request in transport.requests],
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        return outcome, provenance.to_json(), requests_json

    assert execute_once() == execute_once()


@pytest.mark.local_model
@pytest.mark.skipif(
    "AGENTBENCH_OLLAMA_MODEL" not in os.environ,
    reason="set AGENTBENCH_OLLAMA_MODEL for the opt-in local Ollama smoke test",
)
def test_local_ollama_probe_smoke() -> None:
    """Opt-in smoke test proves the real loopback API and configured model."""
    model_tag = os.environ["AGENTBENCH_OLLAMA_MODEL"]
    result = probe_ollama(
        cast("OllamaTransport", UrllibOllamaTransport()),
        model_tag=model_tag,
    )

    assert isinstance(result, OllamaProbeSuccess)
