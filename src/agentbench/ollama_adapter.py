"""Ollama-only model adapter with strict tool parsing and bounded execution."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast
from urllib.parse import urlsplit

from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AbstainedOutcome,
    AdapterCapabilities,
    AdapterDescriptor,
    AgentAbstentionReason,
    AgentAdapterConfiguration,
    AgentFailureReason,
    AgentOutcome,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    EpisodeContext,
    FailedOutcome,
)
from agentbench.browser_contract import (
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserContractError,
    BrowserErrorCode,
    BrowserRequest,
    BrowserResult,
    BrowserTool,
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
    MouseButton,
    NavigateRequest,
    NavigationResult,
    PressKeyRequest,
    ResizeRequest,
    ScreenshotRequest,
    ScreenshotResult,
    StableElementRef,
    action_signature,
    browser_action,
)
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.policy import (
    BudgetState,
    DenyDecision,
    PolicyReasonCode,
    canonicalize_origin,
    decide_budget,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from agentbench.input_contract import JsonValue


OLLAMA_ADAPTER_VERSION = "1.0.0"
MINIMUM_OLLAMA_VERSION = "0.3.1"
_MAX_HTTP_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_JSON_DEPTH = 128
_MAX_MODEL_TURNS = 64
_MAX_MODEL_TAG_LENGTH = 256
_MODEL_TAG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:+-]*")
_VERSION_PATTERN = re.compile(r"v?([0-9]+)\.([0-9]+)\.([0-9]+)(?:[-+][A-Za-z0-9.-]+)?")
_SHA256_PATTERN = re.compile(r"(?:sha256:)?([0-9a-fA-F]{64})")
_ENDPOINT_IDENTITY_PATTERN = re.compile(r"[0-9a-f]{64}")
_DETAIL_CODE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")


class OllamaErrorCode(StrEnum):
    """Stable construction and provider failure codes."""

    INVALID_ENDPOINT = "ollama.invalid_endpoint"
    INVALID_MODEL_TAG = "ollama.invalid_model_tag"
    INVALID_TIMEOUT = "ollama.invalid_timeout"
    INVALID_VERSION = "ollama.invalid_version"
    INVALID_RESPONSE = "ollama.invalid_response"
    RESPONSE_TOO_LARGE = "ollama.response_too_large"
    PROVIDER_UNAVAILABLE = "ollama.provider_unavailable"
    PROVIDER_REJECTED = "ollama.provider_rejected"


@dataclass(slots=True)
class OllamaAdapterError(ValueError):
    """A non-reflecting Ollama boundary error."""

    reason_code: OllamaErrorCode

    def __str__(self) -> str:
        """Return a stable code without endpoint or response data."""
        return self.reason_code.value


class _StrictJsonError(ValueError):
    """Internal marker for JSON forms forbidden at the provider boundary."""


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _StrictJsonError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> object:
    raise _StrictJsonError


def _validate_json_shape(value: object) -> None:
    pending: list[tuple[object, int]] = [(value, 0)]
    while pending:
        node, depth = pending.pop()
        if depth > _MAX_JSON_DEPTH:
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        if node is None or type(node) in {str, int, bool}:
            continue
        if type(node) is float:
            if not math.isfinite(node):
                raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
            continue
        if type(node) is list:
            pending.extend((item, depth + 1) for item in cast("list[object]", node))
            continue
        if type(node) is dict:
            for key, item in cast("dict[object, object]", node).items():
                if type(key) is not str:
                    raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
                pending.append((item, depth + 1))
            continue
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


def _strict_json_loads(value: str | bytes) -> object:
    """Decode JSON while rejecting ambiguous or non-portable JSON forms."""
    try:
        decoded = json.loads(
            value,
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
        )
    except UnicodeError, ValueError, OverflowError, RecursionError:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE) from None
    _validate_json_shape(decoded)
    return decoded


class OllamaProbeFailureReason(StrEnum):
    """Typed reasons why an Ollama adapter cannot be created."""

    UNAVAILABLE = "unavailable"
    VERSION_INVALID = "version_invalid"
    VERSION_INCOMPATIBLE = "version_incompatible"
    MODEL_NOT_FOUND = "model_not_found"
    MODEL_INCOMPATIBLE = "model_incompatible"
    INVALID_RESPONSE = "invalid_response"


class OllamaUsageUnavailableReason(StrEnum):
    """Why one usage metric could not be recorded."""

    PROVIDER_NOT_SUPPLIED = "provider_not_supplied"
    PROVIDER_VALUE_INVALID = "provider_value_invalid"
    PRE_GENERATION_FAILURE = "pre_generation_failure"


class OllamaStopReason(StrEnum):
    """Normalized per-run terminal evidence."""

    COMPLETED = "completed"
    ABSTAINED = "abstained"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    PROVIDER_ERROR = "provider_error"
    TOOL_FAILURE = "tool_failure"
    TOOL_CALL_BUDGET = "tool_call_budget"
    TIME_BUDGET = "time_budget"
    CONSECUTIVE_TOOL_ERRORS = "consecutive_tool_errors"
    REPEATED_FAILED_ACTION = "repeated_failed_action"
    MODEL_TURN_LIMIT = "model_turn_limit"


@dataclass(frozen=True, slots=True)
class OllamaEndpointIdentity:
    """A persistence-safe hash of an Ollama endpoint origin."""

    sha256: str

    def __post_init__(self) -> None:
        """Require a canonical SHA-256 value."""
        if (
            not isinstance(self.sha256, str)
            or _ENDPOINT_IDENTITY_PATTERN.fullmatch(self.sha256) is None
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_ENDPOINT)

    @property
    def serialized(self) -> str:
        """Return the namespaced endpoint identity."""
        return f"sha256:{self.sha256}"


class OllamaTransport(Protocol):
    """Minimal JSON transport kept inside the Ollama integration boundary."""

    @property
    def endpoint_identity(self) -> OllamaEndpointIdentity:
        """Return a persistence-safe endpoint identity."""
        ...

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, JsonValue] | None,
        *,
        timeout_seconds: float,
    ) -> object:
        """Perform one JSON request or raise a normalized adapter error."""
        ...


def _require_timeout(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_TIMEOUT)
    return float(value)


def _normalize_model_tag(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > _MAX_MODEL_TAG_LENGTH
        or _MODEL_TAG_PATTERN.fullmatch(value) is None
    ):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_MODEL_TAG)
    return value


def _parse_version(value: object) -> tuple[int, int, int]:
    if not isinstance(value, str):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_VERSION)
    match = _VERSION_PATTERN.fullmatch(value)
    if match is None:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_VERSION)
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _normalize_version(value: object) -> str:
    major, minor, patch = _parse_version(value)
    return f"{major}.{minor}.{patch}"


def _normalize_digest(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    match = _SHA256_PATTERN.fullmatch(value)
    if match is None:
        return None
    return f"sha256:{match.group(1).lower()}"


class UrllibOllamaTransport:
    """Small loopback-only Ollama JSON transport using the Python standard library."""

    def __init__(self, endpoint: str = "http://localhost:11434") -> None:
        """Validate and retain a private origin while exposing only its digest."""
        try:
            parsed = urlsplit(endpoint)
            origin = canonicalize_origin(endpoint)
        except ValueError:
            raise OllamaAdapterError(OllamaErrorCode.INVALID_ENDPOINT) from None
        if (
            not origin.is_localhost
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_ENDPOINT)
        self._origin = origin.serialized
        self._endpoint_identity = OllamaEndpointIdentity(
            hashlib.sha256(self._origin.encode("utf-8")).hexdigest()
        )

    def __repr__(self) -> str:
        """Avoid reflecting the raw endpoint in logs."""
        return (
            f"{type(self).__name__}(endpoint_identity="
            f"'{self._endpoint_identity.serialized}')"
        )

    @property
    def endpoint_identity(self) -> OllamaEndpointIdentity:
        """Return the safe endpoint hash."""
        return self._endpoint_identity

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, JsonValue] | None,
        *,
        timeout_seconds: float,
    ) -> object:
        """Perform one bounded request without surfacing provider text."""
        timeout = _require_timeout(timeout_seconds)
        if method not in {"GET", "POST"} or not path.startswith("/api/"):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        try:
            body = (
                None
                if payload is None
                else json.dumps(
                    payload,
                    allow_nan=False,
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            )
        except TypeError, ValueError:
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE) from None
        request = urllib.request.Request(  # noqa: S310
            f"{self._origin}{path}",
            data=body,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                raw = response.read(_MAX_HTTP_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError:
            raise OllamaAdapterError(OllamaErrorCode.PROVIDER_REJECTED) from None
        except urllib.error.URLError, TimeoutError, OSError:
            raise OllamaAdapterError(OllamaErrorCode.PROVIDER_UNAVAILABLE) from None
        if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
            raise OllamaAdapterError(OllamaErrorCode.RESPONSE_TOO_LARGE)
        return _strict_json_loads(raw)


@dataclass(frozen=True, slots=True)
class OllamaProbeFailure:
    """Safe typed failure returned without provider exception text."""

    reason: OllamaProbeFailureReason
    endpoint_identity: OllamaEndpointIdentity

    def __post_init__(self) -> None:
        """Reject runtime enum and identity impostors."""
        if not isinstance(self.reason, OllamaProbeFailureReason) or not isinstance(
            self.endpoint_identity, OllamaEndpointIdentity
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


def _valid_capabilities(value: object) -> bool:
    if type(value) is not tuple or any(
        not isinstance(capability, str)
        or not capability
        or capability != capability.strip().lower()
        for capability in cast("tuple[object, ...]", value)
    ):
        return False
    capabilities = cast("tuple[str, ...]", value)
    return "tools" in capabilities and capabilities == tuple(sorted(set(capabilities)))


@dataclass(frozen=True, slots=True)
class OllamaProbeSuccess:
    """Validated availability and immutable model metadata."""

    server_version: str
    model_tag: str
    digest: str | None
    digest_unavailable: DigestUnavailableReason | None
    endpoint_identity: OllamaEndpointIdentity
    capabilities: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate normalized probe evidence."""
        _parse_version(self.server_version)
        _normalize_model_tag(self.model_tag)
        if (
            (self.digest is None) == (self.digest_unavailable is None)
            or (
                self.digest is not None
                and _normalize_digest(self.digest) != self.digest
            )
            or (
                self.digest_unavailable is not None
                and not isinstance(self.digest_unavailable, DigestUnavailableReason)
            )
            or not isinstance(self.endpoint_identity, OllamaEndpointIdentity)
            or not _valid_capabilities(self.capabilities)
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


type OllamaProbeResult = OllamaProbeSuccess | OllamaProbeFailure


def _probe_failure(
    reason: OllamaProbeFailureReason,
    transport: OllamaTransport,
) -> OllamaProbeFailure:
    return OllamaProbeFailure(reason, transport.endpoint_identity)


def _response_object(value: object) -> dict[str, object]:
    if type(value) is not dict:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    return cast("dict[str, object]", value)


def _capabilities_from_show(response: dict[str, object]) -> tuple[str, ...]:
    raw = response.get("capabilities", ())
    if raw is None:
        return ()
    if type(raw) is not list or any(
        not isinstance(value, str) or not value or value != value.strip()
        for value in raw
    ):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    return tuple(sorted({value.lower() for value in cast("list[str]", raw)}))


def _model_digest_from_tags(response: dict[str, object], model_tag: str) -> str | None:
    models = response.get("models")
    if type(models) is not list:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    for raw_model in cast("list[object]", models):
        model = _response_object(raw_model)
        candidate_names = (model.get("name"), model.get("model"))
        if model_tag in candidate_names:
            return _normalize_digest(model.get("digest"))
    raise LookupError


def probe_ollama(  # noqa: PLR0911
    transport: OllamaTransport,
    *,
    model_tag: str,
    minimum_version: str = MINIMUM_OLLAMA_VERSION,
    timeout_seconds: float = 5.0,
) -> OllamaProbeResult:
    """Probe availability, compatible version, model presence, and metadata."""
    tag = _normalize_model_tag(model_tag)
    minimum = _normalize_version(minimum_version)
    timeout = _require_timeout(timeout_seconds)
    try:
        version_response = _response_object(
            transport.request_json("GET", "/api/version", None, timeout_seconds=timeout)
        )
        server_version = _normalize_version(version_response.get("version"))
    except OllamaAdapterError as error:
        if error.reason_code in {
            OllamaErrorCode.PROVIDER_UNAVAILABLE,
            OllamaErrorCode.PROVIDER_REJECTED,
        }:
            return _probe_failure(OllamaProbeFailureReason.UNAVAILABLE, transport)
        return _probe_failure(OllamaProbeFailureReason.VERSION_INVALID, transport)
    except Exception:  # noqa: BLE001
        return _probe_failure(OllamaProbeFailureReason.UNAVAILABLE, transport)
    if _parse_version(server_version) < _parse_version(minimum):
        return _probe_failure(OllamaProbeFailureReason.VERSION_INCOMPATIBLE, transport)
    try:
        tags_response = _response_object(
            transport.request_json("GET", "/api/tags", None, timeout_seconds=timeout)
        )
        digest = _model_digest_from_tags(tags_response, tag)
        show_response = _response_object(
            transport.request_json(
                "POST",
                "/api/show",
                {"model": tag},
                timeout_seconds=timeout,
            )
        )
        capabilities = _capabilities_from_show(show_response)
    except LookupError:
        return _probe_failure(OllamaProbeFailureReason.MODEL_NOT_FOUND, transport)
    except OllamaAdapterError as error:
        if error.reason_code in {
            OllamaErrorCode.PROVIDER_UNAVAILABLE,
            OllamaErrorCode.PROVIDER_REJECTED,
        }:
            return _probe_failure(OllamaProbeFailureReason.UNAVAILABLE, transport)
        return _probe_failure(OllamaProbeFailureReason.INVALID_RESPONSE, transport)
    except Exception:  # noqa: BLE001
        return _probe_failure(OllamaProbeFailureReason.UNAVAILABLE, transport)
    if "tools" not in capabilities:
        return _probe_failure(OllamaProbeFailureReason.MODEL_INCOMPATIBLE, transport)
    return OllamaProbeSuccess(
        server_version=server_version,
        model_tag=tag,
        digest=digest,
        digest_unavailable=(
            None if digest is not None else DigestUnavailableReason.PROVIDER_NOT_EXPOSED
        ),
        endpoint_identity=transport.endpoint_identity,
        capabilities=capabilities,
    )


def configuration_from_probe(
    probe: OllamaProbeSuccess,
    *,
    generation_settings: GenerationSettings | None = None,
) -> AgentAdapterConfiguration:
    """Build complete provider-neutral adapter configuration from probe evidence."""
    if not isinstance(probe, OllamaProbeSuccess):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    settings = generation_settings or GenerationSettings.create(seed=0)
    return AgentAdapterConfiguration(
        descriptor=AdapterDescriptor(
            adapter_id="ollama",
            adapter_version=OLLAMA_ADAPTER_VERSION,
            capabilities=AdapterCapabilities(
                agent_contract_versions=(AGENT_CONTRACT_VERSION,),
                tool_contract_versions=(BROWSER_TOOL_CONTRACT_VERSION,),
                input_schema_versions=(1,),
            ),
        ),
        model=ModelDescriptor.normalize(
            provider="ollama",
            model_id=probe.model_tag,
            display_name=probe.model_tag,
            digest=probe.digest,
            digest_unavailable=probe.digest_unavailable,
            extensions={
                "ollama.capabilities": list(probe.capabilities),
                "ollama.endpoint_identity": probe.endpoint_identity.serialized,
                "ollama.model_tag": probe.model_tag,
                "ollama.server_version": probe.server_version,
            },
        ),
        generation_settings=settings,
    )


def _object_schema(
    properties: dict[str, JsonValue],
    *,
    required: tuple[str, ...] = (),
) -> dict[str, JsonValue]:
    schema: dict[str, JsonValue] = {
        "additionalProperties": False,
        "properties": properties,
        "type": "object",
    }
    if required:
        schema["required"] = list(required)
    return schema


def _ref_schema() -> dict[str, JsonValue]:
    return _object_schema(
        {
            "element_id": {"type": "string"},
            "page_id": {"type": "string"},
            "snapshot_id": {"type": "string"},
        },
        required=("element_id", "page_id", "snapshot_id"),
    )


def _action_schema(  # noqa: C901, PLR0911
    action: BrowserAction,
) -> tuple[str, dict[str, JsonValue]]:
    ref = _ref_schema()
    if action is BrowserAction.ACCESSIBILITY_SNAPSHOT:
        return "Read the current accessibility tree.", _object_schema({})
    if action is BrowserAction.SCREENSHOT:
        return "Capture a redacted screenshot artifact.", _object_schema(
            {"full_page": {"type": "boolean"}}
        )
    if action is BrowserAction.CLICK:
        return "Click a stable element reference.", _object_schema(
            {
                "button": {
                    "enum": [button.value for button in MouseButton],
                    "type": "string",
                },
                "ref": ref,
            },
            required=("ref",),
        )
    if action is BrowserAction.FILL:
        return "Fill a public value into a stable field.", _object_schema(
            {"ref": ref, "value": {"type": "string"}},
            required=("ref", "value"),
        )
    if action is BrowserAction.HOVER:
        return "Hover over a stable element reference.", _object_schema(
            {"ref": ref}, required=("ref",)
        )
    if action is BrowserAction.PRESS_KEY:
        return "Press a named key, optionally on an element.", _object_schema(
            {"key": {"type": "string"}, "ref": ref}, required=("key",)
        )
    if action is BrowserAction.RESIZE:
        return "Resize the browser viewport.", _object_schema(
            {"height": {"type": "integer"}, "width": {"type": "integer"}},
            required=("height", "width"),
        )
    if action is BrowserAction.DOWNLOAD:
        return "Download from a stable element.", _object_schema(
            {"ref": ref}, required=("ref",)
        )
    if action is BrowserAction.HANDLE_DIALOG:
        return "Accept or dismiss the tracked dialog.", _object_schema(
            {
                "action": {
                    "enum": [dialog_action.value for dialog_action in DialogAction],
                    "type": "string",
                },
                "prompt_text": {"type": ["string", "null"]},
            },
            required=("action",),
        )
    if action is BrowserAction.NAVIGATE:
        return "Navigate to an authorized HTTP(S) URL.", _object_schema(
            {"url": {"type": "string"}}, required=("url",)
        )
    if action is BrowserAction.FILL_SECRET:
        return "Fill an opaque credential handle into a stable field.", _object_schema(
            {"ref": ref, "secret_handle": {"type": "string"}},
            required=("ref", "secret_handle"),
        )
    raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


def ollama_tool_schema(
    actions: frozenset[BrowserAction],
) -> tuple[dict[str, JsonValue], ...]:
    """Convert exact internal browser capabilities to Ollama function schemas."""
    if type(actions) is not frozenset or any(
        not isinstance(action, BrowserAction) for action in actions
    ):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    tools: list[dict[str, JsonValue]] = []
    for action in sorted(actions, key=lambda item: item.value):
        description, parameters = _action_schema(action)
        tools.append(
            {
                "function": {
                    "description": description,
                    "name": f"browser_{action.value}",
                    "parameters": parameters,
                },
                "type": "function",
            }
        )
    return tuple(tools)


def _initial_messages(context: EpisodeContext) -> list[dict[str, JsonValue]]:
    public_context = context.to_public_dict()
    prompt = cast("dict[str, JsonValue]", public_context["prompt"])
    prompt.pop("content")
    system = (
        f"{context.prompt.content}\n\n"
        "Return native tool calls when supported. Otherwise return exactly one JSON "
        "object with no markdown: "
        '{"type":"tool_call","name":"browser_<action>","arguments":{...}}, '
        '{"type":"complete"}, or '
        '{"type":"abstain","reason":"<allowed_reason>"}.'
    )
    return [
        {"content": system, "role": "system"},
        {
            "content": json.dumps(
                public_context,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ),
            "role": "user",
        },
    ]


def build_ollama_chat_payload(
    *,
    context: EpisodeContext,
    configuration: AgentAdapterConfiguration,
    messages: list[dict[str, JsonValue]] | None = None,
) -> dict[str, JsonValue]:
    """Convert provider-neutral context and settings into one Ollama request."""
    settings = configuration.generation_settings
    options: dict[str, JsonValue] = {
        "num_predict": settings.max_output_tokens,
        "temperature": float(settings.temperature),
        "top_p": float(settings.top_p),
    }
    if settings.seed is not None:
        options["seed"] = settings.seed
    if settings.stop_sequences:
        options["stop"] = list(settings.stop_sequences)
    return {
        "messages": cast(
            "JsonValue",
            _initial_messages(context) if messages is None else messages,
        ),
        "model": configuration.model.model_id,
        "options": options,
        "stream": False,
        "tools": list(ollama_tool_schema(context.allowed_tools.actions)),
    }


@dataclass(frozen=True, slots=True)
class OllamaUsageMetric:
    """One available token count or an explicit unavailability reason."""

    value: int | None
    unavailable_reason: OllamaUsageUnavailableReason | None

    def __post_init__(self) -> None:
        """Require exactly one disposition."""
        if (
            (self.value is None) == (self.unavailable_reason is None)
            or (
                self.value is not None
                and (
                    isinstance(self.value, bool)
                    or not isinstance(self.value, int)
                    or self.value < 0
                )
            )
            or (
                self.unavailable_reason is not None
                and not isinstance(
                    self.unavailable_reason, OllamaUsageUnavailableReason
                )
            )
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return stable explicit metric evidence."""
        return {
            "unavailable_reason": (
                None
                if self.unavailable_reason is None
                else self.unavailable_reason.value
            ),
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class OllamaUsage:
    """Prompt, completion, and total usage for all generation turns."""

    prompt_tokens: OllamaUsageMetric
    completion_tokens: OllamaUsageMetric
    total_tokens: OllamaUsageMetric

    def __post_init__(self) -> None:
        """Reject annotation-only metric values."""
        if any(
            not isinstance(metric, OllamaUsageMetric)
            for metric in (
                self.prompt_tokens,
                self.completion_tokens,
                self.total_tokens,
            )
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)

    def to_json_value(self) -> dict[str, JsonValue]:
        """Return stable per-field usage evidence."""
        return {
            "completion_tokens": self.completion_tokens.to_json_value(),
            "prompt_tokens": self.prompt_tokens.to_json_value(),
            "total_tokens": self.total_tokens.to_json_value(),
        }


def _usage_metric(
    response: Mapping[str, object],
    field_name: str,
) -> OllamaUsageMetric:
    if field_name not in response:
        return OllamaUsageMetric(
            None, OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED
        )
    value = response[field_name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return OllamaUsageMetric(
            None, OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
        )
    return OllamaUsageMetric(value, None)


def normalize_ollama_usage(response: Mapping[str, object]) -> OllamaUsage:
    """Normalize optional Ollama token counts without inventing missing values."""
    prompt = _usage_metric(response, "prompt_eval_count")
    completion = _usage_metric(response, "eval_count")
    total = (
        OllamaUsageMetric(prompt.value + completion.value, None)
        if prompt.value is not None and completion.value is not None
        else OllamaUsageMetric(
            None,
            (
                OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
                if OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
                in {prompt.unavailable_reason, completion.unavailable_reason}
                else OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED
            ),
        )
    )
    return OllamaUsage(prompt, completion, total)


def unavailable_ollama_usage(
    reason: OllamaUsageUnavailableReason = (
        OllamaUsageUnavailableReason.PRE_GENERATION_FAILURE
    ),
) -> OllamaUsage:
    """Create explicit usage evidence when no response was generated."""
    metric = OllamaUsageMetric(None, reason)
    return OllamaUsage(metric, metric, metric)


def _merge_metric(
    left: OllamaUsageMetric,
    right: OllamaUsageMetric,
) -> OllamaUsageMetric:
    if left.value is not None and right.value is not None:
        return OllamaUsageMetric(left.value + right.value, None)
    reasons = {left.unavailable_reason, right.unavailable_reason}
    reason = (
        OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
        if OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID in reasons
        else (
            OllamaUsageUnavailableReason.PRE_GENERATION_FAILURE
            if OllamaUsageUnavailableReason.PRE_GENERATION_FAILURE in reasons
            else OllamaUsageUnavailableReason.PROVIDER_NOT_SUPPLIED
        )
    )
    return OllamaUsageMetric(None, reason)


def merge_ollama_usage(left: OllamaUsage, right: OllamaUsage) -> OllamaUsage:
    """Add turn usage only when each contributing field is available."""
    return OllamaUsage(
        _merge_metric(left.prompt_tokens, right.prompt_tokens),
        _merge_metric(left.completion_tokens, right.completion_tokens),
        _merge_metric(left.total_tokens, right.total_tokens),
    )


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """A completely validated tool request safe to dispatch."""

    name: str
    request: BrowserRequest


@dataclass(frozen=True, slots=True)
class ParsedToolCalls:
    """One or more native or fallback calls."""

    calls: tuple[ParsedToolCall, ...]
    assistant_message: dict[str, JsonValue]

    def __post_init__(self) -> None:
        """Require non-empty immutable validated calls."""
        if (
            type(self.calls) is not tuple
            or not self.calls
            or any(not isinstance(call, ParsedToolCall) for call in self.calls)
            or type(self.assistant_message) is not dict
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


@dataclass(frozen=True, slots=True)
class ParsedCompletion:
    """A strict completion envelope."""


@dataclass(frozen=True, slots=True)
class ParsedAbstention:
    """A strict typed abstention envelope."""

    reason: AgentAbstentionReason


type ParsedModelAction = ParsedToolCalls | ParsedCompletion | ParsedAbstention


def _require_exact_keys(
    value: object,
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> dict[str, object]:
    obj = _response_object(value)
    keys = frozenset(obj)
    if not required.issubset(keys) or not keys.issubset(required | optional):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    return obj


def _ref_from_arguments(value: object) -> StableElementRef:
    obj = _require_exact_keys(
        value,
        required=frozenset({"page_id", "snapshot_id", "element_id"}),
    )
    return StableElementRef(
        page_id=cast("str", obj["page_id"]),
        snapshot_id=cast("str", obj["snapshot_id"]),
        element_id=cast("str", obj["element_id"]),
    )


def _optional_ref(value: object) -> StableElementRef | None:
    return None if value is None else _ref_from_arguments(value)


def _browser_request(action: BrowserAction, value: object) -> BrowserRequest:  # noqa: C901, PLR0911, PLR0912
    try:
        if action is BrowserAction.ACCESSIBILITY_SNAPSHOT:
            _require_exact_keys(value, required=frozenset())
            return AccessibilitySnapshotRequest()
        if action is BrowserAction.SCREENSHOT:
            arguments = _require_exact_keys(
                value,
                required=frozenset(),
                optional=frozenset({"full_page"}),
            )
            return ScreenshotRequest(cast("bool", arguments.get("full_page", False)))
        if action is BrowserAction.CLICK:
            arguments = _require_exact_keys(
                value,
                required=frozenset({"ref"}),
                optional=frozenset({"button"}),
            )
            raw_button = arguments.get("button", MouseButton.PRIMARY.value)
            if not isinstance(raw_button, str):
                raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
            return ClickRequest(
                _ref_from_arguments(arguments["ref"]),
                MouseButton(raw_button),
            )
        if action is BrowserAction.FILL:
            arguments = _require_exact_keys(value, required=frozenset({"ref", "value"}))
            return FillRequest(
                _ref_from_arguments(arguments["ref"]),
                cast("str", arguments["value"]),
            )
        if action is BrowserAction.HOVER:
            arguments = _require_exact_keys(value, required=frozenset({"ref"}))
            return HoverRequest(_ref_from_arguments(arguments["ref"]))
        if action is BrowserAction.PRESS_KEY:
            arguments = _require_exact_keys(
                value,
                required=frozenset({"key"}),
                optional=frozenset({"ref"}),
            )
            return PressKeyRequest(
                cast("str", arguments["key"]),
                _optional_ref(arguments.get("ref")),
            )
        if action is BrowserAction.RESIZE:
            arguments = _require_exact_keys(
                value, required=frozenset({"width", "height"})
            )
            return ResizeRequest(
                cast("int", arguments["width"]),
                cast("int", arguments["height"]),
            )
        if action is BrowserAction.DOWNLOAD:
            arguments = _require_exact_keys(value, required=frozenset({"ref"}))
            return DownloadRequest(_ref_from_arguments(arguments["ref"]))
        if action is BrowserAction.HANDLE_DIALOG:
            arguments = _require_exact_keys(
                value,
                required=frozenset({"action"}),
                optional=frozenset({"prompt_text"}),
            )
            raw_action = arguments["action"]
            if not isinstance(raw_action, str):
                raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
            return HandleDialogRequest(
                DialogAction(raw_action),
                cast("str | None", arguments.get("prompt_text")),
            )
        if action is BrowserAction.NAVIGATE:
            arguments = _require_exact_keys(value, required=frozenset({"url"}))
            return NavigateRequest(cast("str", arguments["url"]))
        if action is BrowserAction.FILL_SECRET:
            arguments = _require_exact_keys(
                value, required=frozenset({"ref", "secret_handle"})
            )
            return FillSecretRequest(
                _ref_from_arguments(arguments["ref"]),
                cast("str", arguments["secret_handle"]),
            )
    except BrowserContractError, TypeError, ValueError:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE) from None
    raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


def _tool_call(name: object, arguments: object) -> ParsedToolCall:
    if not isinstance(name, str) or not name.startswith("browser_"):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    raw_action = name.removeprefix("browser_")
    try:
        action = BrowserAction(raw_action)
    except ValueError:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE) from None
    return ParsedToolCall(name, _browser_request(action, arguments))


def _native_tool_calls(
    raw_calls: object,
    *,
    message: dict[str, object],
) -> ParsedToolCalls:
    if type(raw_calls) is not list or not raw_calls:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    parsed: list[ParsedToolCall] = []
    canonical_calls: list[JsonValue] = []
    for raw_call in cast("list[object]", raw_calls):
        call = _require_exact_keys(
            raw_call,
            required=frozenset({"function"}),
            optional=frozenset({"type"}),
        )
        if call.get("type", "function") != "function":
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        function = _require_exact_keys(
            call["function"],
            required=frozenset({"name", "arguments"}),
            optional=frozenset({"description", "index"}),
        )
        parsed_call = _tool_call(function["name"], function["arguments"])
        parsed.append(parsed_call)
        canonical_calls.append(
            {
                "function": {
                    "arguments": cast("JsonValue", function["arguments"]),
                    "name": parsed_call.name,
                },
                "type": "function",
            }
        )
    content = message.get("content", "")
    if not isinstance(content, str):
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    return ParsedToolCalls(
        tuple(parsed),
        {"content": content, "role": "assistant", "tool_calls": canonical_calls},
    )


def _fallback_action(content: str) -> ParsedModelAction:
    raw = _strict_json_loads(content)
    envelope = _response_object(raw)
    envelope_type = envelope.get("type")
    if envelope_type == "complete":
        _require_exact_keys(envelope, required=frozenset({"type"}))
        return ParsedCompletion()
    if envelope_type == "abstain":
        value = _require_exact_keys(envelope, required=frozenset({"type", "reason"}))
        try:
            return ParsedAbstention(AgentAbstentionReason(cast("str", value["reason"])))
        except TypeError, ValueError:
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE) from None
    if envelope_type == "tool_call":
        value = _require_exact_keys(
            envelope,
            required=frozenset({"type", "name", "arguments"}),
        )
        call = _tool_call(value["name"], value["arguments"])
        return ParsedToolCalls(
            (call,),
            {"content": content, "role": "assistant"},
        )
    raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)


def parse_ollama_response(response: object) -> tuple[ParsedModelAction, OllamaUsage]:
    """Strictly parse one native tool response or fallback action envelope."""
    root = _response_object(response)
    if root.get("done") is not True:
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    message = _response_object(root.get("message"))
    if message.get("role", "assistant") != "assistant":
        raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
    raw_calls = message.get("tool_calls")
    action: ParsedModelAction
    if raw_calls is not None and raw_calls != []:
        action = _native_tool_calls(raw_calls, message=message)
    else:
        content = message.get("content")
        if not isinstance(content, str):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        action = _fallback_action(content)
    return action, normalize_ollama_usage(root)


def normalize_ollama_done_reason(response: Mapping[str, object]) -> str | None:
    """Return a persistence-safe provider stop reason when one is supplied."""
    raw = response.get("done_reason")
    if raw is None:
        return None
    if (
        not isinstance(raw, str)
        or not raw
        or _DETAIL_CODE_PATTERN.fullmatch(raw) is None
    ):
        return None
    return raw


def _safe_browser_result(
    outcome: BrowserResult | BrowserToolError,
) -> dict[str, JsonValue]:
    if isinstance(outcome, BrowserToolError):
        return {
            "error": cast("dict[str, JsonValue]", outcome.to_safe_dict()),
            "ok": False,
        }
    payload: dict[str, JsonValue] = {"kind": outcome.kind.value, "ok": True}
    if isinstance(outcome, AccessibilitySnapshotResult):
        payload.update(
            {
                "nodes": [
                    cast("dict[str, JsonValue]", node.to_safe_dict())
                    for node in outcome.nodes
                ],
                "page_id": outcome.page_id,
                "snapshot_id": outcome.snapshot_id,
                "url": outcome.url,
            }
        )
    elif isinstance(outcome, ScreenshotResult):
        payload.update(
            {
                "artifact_id": outcome.artifact_id,
                "height": outcome.height,
                "url": outcome.url,
                "width": outcome.width,
            }
        )
    elif isinstance(outcome, DownloadResult):
        payload.update(
            {
                "artifact_id": outcome.artifact_id,
                "sha256": outcome.sha256,
                "size_bytes": outcome.size_bytes,
                "suggested_filename": outcome.suggested_filename,
                "url": outcome.url,
            }
        )
    elif isinstance(outcome, DialogResult):
        payload.update({"action": outcome.action.value, "url": outcome.url})
    elif isinstance(outcome, (ActionResult, NavigationResult)):
        payload["url"] = outcome.url
    return payload


class MonotonicClock(Protocol):
    """Injectable monotonic clock for deterministic timeout tests."""

    def now(self) -> float:
        """Return monotonic seconds."""
        ...


class SystemMonotonicClock:
    """Production monotonic clock."""

    def now(self) -> float:
        """Return monotonic seconds."""
        return time.monotonic()


@dataclass(frozen=True, slots=True)
class OllamaRunProvenance:
    """Complete persistence-safe Ollama-specific run evidence."""

    schema_version: int
    adapter_version: str
    model_tag: str
    model_digest: str | None
    digest_unavailable: DigestUnavailableReason | None
    endpoint_identity: OllamaEndpointIdentity
    server_version: str
    capabilities: tuple[str, ...]
    generation_settings_sha256: str
    stop_reason: OllamaStopReason
    provider_done_reason: str | None
    model_turns: int
    usage: OllamaUsage

    def __post_init__(self) -> None:
        """Reject incomplete or unsafe evidence."""
        if (
            type(self.schema_version) is not int
            or self.schema_version != 1
            or self.adapter_version != OLLAMA_ADAPTER_VERSION
            or _normalize_model_tag(self.model_tag) != self.model_tag
            or (
                self.model_digest is not None
                and _normalize_digest(self.model_digest) != self.model_digest
            )
            or (self.model_digest is None) == (self.digest_unavailable is None)
            or (
                self.digest_unavailable is not None
                and not isinstance(self.digest_unavailable, DigestUnavailableReason)
            )
            or not isinstance(self.endpoint_identity, OllamaEndpointIdentity)
            or _normalize_version(self.server_version) != self.server_version
            or not _valid_capabilities(self.capabilities)
            or not isinstance(self.generation_settings_sha256, str)
            or _ENDPOINT_IDENTITY_PATTERN.fullmatch(self.generation_settings_sha256)
            is None
            or not isinstance(self.stop_reason, OllamaStopReason)
            or (
                self.provider_done_reason is not None
                and (
                    not isinstance(self.provider_done_reason, str)
                    or _DETAIL_CODE_PATTERN.fullmatch(self.provider_done_reason) is None
                )
            )
            or isinstance(self.model_turns, bool)
            or not isinstance(self.model_turns, int)
            or self.model_turns < 0
            or not isinstance(self.usage, OllamaUsage)
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)

    def to_json(self) -> str:
        """Serialize safe provenance without an endpoint URL or provider text."""
        payload: dict[str, JsonValue] = {
            "adapter_version": self.adapter_version,
            "capabilities": list(self.capabilities),
            "digest_unavailable": (
                None
                if self.digest_unavailable is None
                else self.digest_unavailable.value
            ),
            "endpoint_identity": self.endpoint_identity.serialized,
            "generation_settings_sha256": self.generation_settings_sha256,
            "model_digest": self.model_digest,
            "model_tag": self.model_tag,
            "model_turns": self.model_turns,
            "provider_done_reason": self.provider_done_reason,
            "schema_version": self.schema_version,
            "server_version": self.server_version,
            "stop_reason": self.stop_reason.value,
            "usage": self.usage.to_json_value(),
        }
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )


def _stop_from_budget(reason: PolicyReasonCode) -> OllamaStopReason:
    mapping = {
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED: (
            OllamaStopReason.TOOL_CALL_BUDGET
        ),
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED: OllamaStopReason.TIME_BUDGET,
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED: (
            OllamaStopReason.CONSECUTIVE_TOOL_ERRORS
        ),
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED: (
            OllamaStopReason.REPEATED_FAILED_ACTION
        ),
    }
    return mapping[reason]


def _budget_reason_from_browser(error: BrowserToolError) -> PolicyReasonCode | None:
    if error.reason_code is not BrowserErrorCode.BUDGET_EXHAUSTED:
        return None
    try:
        reason = PolicyReasonCode(error.detail_code)
    except ValueError:
        return None
    if reason in {
        PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
        PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
        PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
        PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
    }:
        return reason
    return None


class OllamaAdapter:
    """Real local-model adapter with a deterministic, T03-bounded tool loop."""

    def __init__(
        self,
        *,
        probe: OllamaProbeSuccess,
        transport: OllamaTransport,
        generation_settings: GenerationSettings | None = None,
        request_timeout_seconds: float = 30.0,
        clock: MonotonicClock | None = None,
    ) -> None:
        """Create an adapter only from successful, endpoint-matched probe evidence."""
        if (
            not isinstance(probe, OllamaProbeSuccess)
            or transport.endpoint_identity != probe.endpoint_identity
        ):
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        self._probe = probe
        self._transport = transport
        self._configuration = configuration_from_probe(
            probe, generation_settings=generation_settings
        )
        self._request_timeout_seconds = _require_timeout(request_timeout_seconds)
        self._clock = clock or SystemMonotonicClock()
        self._last_run_provenance: OllamaRunProvenance | None = None
        self._lock = threading.RLock()

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return immutable provider-neutral configuration."""
        return self._configuration

    @property
    def last_run_provenance(self) -> OllamaRunProvenance | None:
        """Return immutable Ollama-specific evidence for the latest completed run."""
        with self._lock:
            return self._last_run_provenance

    def _provenance(
        self,
        *,
        stop_reason: OllamaStopReason,
        usage: OllamaUsage,
        model_turns: int,
        provider_done_reason: str | None = None,
    ) -> None:
        self._last_run_provenance = OllamaRunProvenance(
            schema_version=1,
            adapter_version=OLLAMA_ADAPTER_VERSION,
            model_tag=self._probe.model_tag,
            model_digest=self._probe.digest,
            digest_unavailable=self._probe.digest_unavailable,
            endpoint_identity=self._probe.endpoint_identity,
            server_version=self._probe.server_version,
            capabilities=self._probe.capabilities,
            generation_settings_sha256=(
                self._configuration.generation_settings.fingerprint
            ),
            stop_reason=stop_reason,
            provider_done_reason=provider_done_reason,
            model_turns=model_turns,
            usage=usage,
        )

    def _elapsed(self, started_at: float) -> float:
        elapsed = self._clock.now() - started_at
        if not math.isfinite(elapsed) or elapsed < 0:
            raise OllamaAdapterError(OllamaErrorCode.INVALID_RESPONSE)
        return elapsed

    def _budget_outcome(
        self,
        *,
        reason: PolicyReasonCode,
        state: BudgetState,
        usage: OllamaUsage,
        model_turns: int,
    ) -> BudgetExhaustedOutcome:
        self._provenance(
            stop_reason=_stop_from_budget(reason),
            usage=usage,
            model_turns=model_turns,
        )
        return BudgetExhaustedOutcome(
            reason,
            state.tool_calls,
            float(state.elapsed_seconds),
        )

    def _failed_outcome(  # noqa: PLR0913
        self,
        *,
        reason: AgentFailureReason,
        detail_code: str,
        state: BudgetState,
        usage: OllamaUsage,
        model_turns: int,
        stop_reason: OllamaStopReason,
    ) -> FailedOutcome:
        self._provenance(
            stop_reason=stop_reason,
            usage=usage,
            model_turns=model_turns,
        )
        return FailedOutcome(
            reason,
            detail_code,
            state.tool_calls,
            float(state.elapsed_seconds),
        )

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:  # noqa: C901, PLR0911, PLR0912, PLR0915
        """Execute one public-context-only loop bounded by all four T03 limits."""
        with self._lock:
            self._last_run_provenance = None
            started_at = self._clock.now()
            state = BudgetState()
            current_url = context.start_url
            messages = _initial_messages(context)
            cumulative_usage: OllamaUsage | None = None
            max_model_turns = min(context.budget.max_tool_calls + 1, _MAX_MODEL_TURNS)
            limits = context.budget.to_policy_limits()
            for model_turns in range(1, max_model_turns + 1):
                elapsed = self._elapsed(started_at)
                state = state.with_elapsed(elapsed)
                if elapsed >= limits.max_elapsed_seconds:
                    return self._budget_outcome(
                        reason=PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
                        state=state,
                        usage=(cumulative_usage or unavailable_ollama_usage()),
                        model_turns=model_turns - 1,
                    )
                payload = build_ollama_chat_payload(
                    context=context,
                    configuration=self._configuration,
                    messages=messages,
                )
                try:
                    raw_response = self._transport.request_json(
                        "POST",
                        "/api/chat",
                        payload,
                        timeout_seconds=min(
                            self._request_timeout_seconds,
                            limits.max_elapsed_seconds - elapsed,
                        ),
                    )
                except Exception:  # noqa: BLE001
                    state = state.with_elapsed(self._elapsed(started_at))
                    return self._failed_outcome(
                        reason=AgentFailureReason.ADAPTER_FAILURE,
                        detail_code="ollama.provider_error",
                        state=state,
                        usage=(cumulative_usage or unavailable_ollama_usage()),
                        model_turns=model_turns,
                        stop_reason=OllamaStopReason.PROVIDER_ERROR,
                    )
                elapsed = self._elapsed(started_at)
                state = state.with_elapsed(elapsed)
                if elapsed >= limits.max_elapsed_seconds:
                    return self._budget_outcome(
                        reason=PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
                        state=state,
                        usage=(cumulative_usage or unavailable_ollama_usage()),
                        model_turns=model_turns,
                    )
                try:
                    parsed, turn_usage = parse_ollama_response(raw_response)
                except Exception:  # noqa: BLE001
                    return self._failed_outcome(
                        reason=AgentFailureReason.INVALID_MODEL_OUTPUT,
                        detail_code="ollama.invalid_model_output",
                        state=state,
                        usage=(
                            cumulative_usage
                            or unavailable_ollama_usage(
                                OllamaUsageUnavailableReason.PROVIDER_VALUE_INVALID
                            )
                        ),
                        model_turns=model_turns,
                        stop_reason=OllamaStopReason.INVALID_MODEL_OUTPUT,
                    )
                cumulative_usage = (
                    turn_usage
                    if cumulative_usage is None
                    else merge_ollama_usage(cumulative_usage, turn_usage)
                )
                provider_done_reason = normalize_ollama_done_reason(
                    _response_object(raw_response)
                )
                if isinstance(parsed, ParsedCompletion):
                    self._provenance(
                        stop_reason=OllamaStopReason.COMPLETED,
                        usage=cumulative_usage,
                        model_turns=model_turns,
                        provider_done_reason=provider_done_reason,
                    )
                    return CompletedOutcome(
                        state.tool_calls,
                        float(state.elapsed_seconds),
                        current_url,
                    )
                if isinstance(parsed, ParsedAbstention):
                    self._provenance(
                        stop_reason=OllamaStopReason.ABSTAINED,
                        usage=cumulative_usage,
                        model_turns=model_turns,
                        provider_done_reason=provider_done_reason,
                    )
                    return AbstainedOutcome(
                        parsed.reason,
                        state.tool_calls,
                        float(state.elapsed_seconds),
                    )
                if any(
                    browser_action(call.request) not in context.allowed_tools.actions
                    for call in parsed.calls
                ):
                    return self._failed_outcome(
                        reason=AgentFailureReason.FORBIDDEN_ACTION,
                        detail_code="ollama.tool_not_allowed",
                        state=state,
                        usage=cumulative_usage,
                        model_turns=model_turns,
                        stop_reason=OllamaStopReason.INVALID_MODEL_OUTPUT,
                    )
                messages.append(parsed.assistant_message)
                for call in parsed.calls:
                    elapsed = self._elapsed(started_at)
                    state = state.with_elapsed(elapsed)
                    budget_decision = decide_budget(limits, state)
                    if isinstance(budget_decision, DenyDecision):
                        return self._budget_outcome(
                            reason=budget_decision.reason_code,
                            state=state,
                            usage=cumulative_usage,
                            model_turns=model_turns,
                        )
                    try:
                        result = browser.invoke(
                            call.request,
                            current_url=current_url,
                            elapsed_seconds=elapsed,
                        )
                    except Exception:  # noqa: BLE001
                        state = state.with_elapsed(self._elapsed(started_at))
                        return self._failed_outcome(
                            reason=AgentFailureReason.TOOL_FAILURE,
                            detail_code="ollama.browser_failure",
                            state=state,
                            usage=cumulative_usage,
                            model_turns=model_turns,
                            stop_reason=OllamaStopReason.TOOL_FAILURE,
                        )
                    outcome = result.outcome
                    signature = action_signature(call.request)
                    is_error = isinstance(outcome, BrowserToolError)
                    state = state.record_tool_result(
                        action_signature=signature,
                        tool_error=is_error,
                        action_failed=is_error,
                    )
                    state = state.with_elapsed(self._elapsed(started_at))
                    if isinstance(outcome, BrowserToolError):
                        browser_budget = _budget_reason_from_browser(outcome)
                        if browser_budget is not None:
                            return self._budget_outcome(
                                reason=browser_budget,
                                state=state,
                                usage=cumulative_usage,
                                model_turns=model_turns,
                            )
                    else:
                        current_url = outcome.url
                    messages.append(
                        {
                            "content": json.dumps(
                                _safe_browser_result(outcome),
                                allow_nan=False,
                                ensure_ascii=True,
                                separators=(",", ":"),
                                sort_keys=True,
                            ),
                            "role": "tool",
                            "tool_name": call.name,
                        }
                    )
                    budget_decision = decide_budget(limits, state)
                    if isinstance(budget_decision, DenyDecision):
                        return self._budget_outcome(
                            reason=budget_decision.reason_code,
                            state=state,
                            usage=cumulative_usage,
                            model_turns=model_turns,
                        )
            self._provenance(
                stop_reason=OllamaStopReason.MODEL_TURN_LIMIT,
                usage=cumulative_usage or unavailable_ollama_usage(),
                model_turns=max_model_turns,
            )
            return FailedOutcome(
                AgentFailureReason.INVALID_MODEL_OUTPUT,
                "ollama.model_turn_limit",
                state.tool_calls,
                float(state.elapsed_seconds),
            )


__all__ = [
    "MINIMUM_OLLAMA_VERSION",
    "OLLAMA_ADAPTER_VERSION",
    "MonotonicClock",
    "OllamaAdapter",
    "OllamaAdapterError",
    "OllamaEndpointIdentity",
    "OllamaErrorCode",
    "OllamaProbeFailure",
    "OllamaProbeFailureReason",
    "OllamaProbeResult",
    "OllamaProbeSuccess",
    "OllamaRunProvenance",
    "OllamaStopReason",
    "OllamaTransport",
    "OllamaUsage",
    "OllamaUsageMetric",
    "OllamaUsageUnavailableReason",
    "ParsedAbstention",
    "ParsedCompletion",
    "ParsedModelAction",
    "ParsedToolCall",
    "ParsedToolCalls",
    "SystemMonotonicClock",
    "UrllibOllamaTransport",
    "build_ollama_chat_payload",
    "configuration_from_probe",
    "merge_ollama_usage",
    "normalize_ollama_done_reason",
    "normalize_ollama_usage",
    "ollama_tool_schema",
    "parse_ollama_response",
    "probe_ollama",
    "unavailable_ollama_usage",
]
