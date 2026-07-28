"""Framework-independent agent execution, context, and outcome contracts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Protocol, cast

from agentbench.browser_contract import BrowserAction, BrowserTool
from agentbench.input_contract import InputEnvelopeV1, JsonValue
from agentbench.model_contract import GenerationSettings, ModelDescriptor
from agentbench.policy import BudgetLimits, PolicyReasonCode, canonicalize_origin


class AgentContractErrorCode(StrEnum):
    """Stable agent-boundary validation and negotiation errors."""

    INVALID_IDENTIFIER = "agent.invalid_identifier"
    INVALID_VERSION = "agent.invalid_version"
    INVALID_CAPABILITIES = "agent.invalid_capabilities"
    INVALID_CONTEXT = "agent.invalid_context"
    INVALID_OUTCOME = "agent.invalid_outcome"
    INVALID_ADAPTER_CONFIGURATION = "agent.invalid_adapter_configuration"
    UNSUPPORTED_AGENT_CONTRACT = "agent.unsupported_agent_contract"
    UNSUPPORTED_TOOL_CONTRACT = "agent.unsupported_tool_contract"
    UNSUPPORTED_INPUT_CONTRACT = "agent.unsupported_input_contract"


@dataclass(frozen=True, slots=True)
class AgentContractError(ValueError):
    """A fail-closed error raised before provider execution."""

    reason_code: AgentContractErrorCode

    def __str__(self) -> str:
        """Return a stable reason without reflecting provider or scenario data."""
        return self.reason_code.value


_IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
_VERSION_PATTERN = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[a-z0-9.-]+)?")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_DETAIL_CODE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
_MAX_IDENTIFIER_LENGTH = 256
_MAX_PROMPT_LENGTH = 1_000_000


def _require_identifier(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) > _MAX_IDENTIFIER_LENGTH
        or _IDENTIFIER_PATTERN.fullmatch(value) is None
    ):
        raise AgentContractError(AgentContractErrorCode.INVALID_IDENTIFIER)
    return value


def _require_detail_code(value: object) -> str:
    if not isinstance(value, str) or _DETAIL_CODE_PATTERN.fullmatch(value) is None:
        raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
    return value


def _require_non_negative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
    return value


def _require_elapsed(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
    return float(value)


@dataclass(frozen=True, slots=True, order=True)
class ContractVersion:
    """A comparable major/minor protocol version."""

    major: int
    minor: int

    def __post_init__(self) -> None:
        """Reject booleans, non-integers, and non-positive major versions."""
        if (
            isinstance(self.major, bool)
            or not isinstance(self.major, int)
            or self.major <= 0
            or isinstance(self.minor, bool)
            or not isinstance(self.minor, int)
            or self.minor < 0
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_VERSION)

    @property
    def serialized(self) -> str:
        """Return the canonical major.minor form."""
        return f"{self.major}.{self.minor}"


AGENT_CONTRACT_VERSION = ContractVersion(1, 0)
BROWSER_TOOL_CONTRACT_VERSION = ContractVersion(1, 0)
RUN_METADATA_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    """Contract versions one adapter can execute."""

    agent_contract_versions: tuple[ContractVersion, ...]
    tool_contract_versions: tuple[ContractVersion, ...]
    input_schema_versions: tuple[int, ...]

    def __post_init__(self) -> None:
        """Require sorted, unique, non-empty, runtime-valid version tuples."""
        if (
            not _valid_version_tuple(self.agent_contract_versions)
            or not _valid_version_tuple(self.tool_contract_versions)
            or type(self.input_schema_versions) is not tuple
            or not self.input_schema_versions
            or any(
                isinstance(version, bool)
                or not isinstance(version, int)
                or version <= 0
                for version in self.input_schema_versions
            )
            or self.input_schema_versions
            != tuple(sorted(set(self.input_schema_versions)))
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CAPABILITIES)


def _valid_version_tuple(values: object) -> bool:
    return (
        type(values) is tuple
        and bool(values)
        and all(isinstance(value, ContractVersion) for value in values)
        and values == tuple(sorted(set(values)))
    )


@dataclass(frozen=True, slots=True)
class AdapterDescriptor:
    """Framework-neutral adapter identity and compatibility declaration."""

    adapter_id: str
    adapter_version: str
    capabilities: AdapterCapabilities

    def __post_init__(self) -> None:
        """Validate canonical identity, SemVer, and capability types."""
        _require_identifier(self.adapter_id)
        if (
            not isinstance(self.adapter_version, str)
            or _VERSION_PATTERN.fullmatch(self.adapter_version) is None
            or not isinstance(self.capabilities, AdapterCapabilities)
        ):
            raise AgentContractError(
                AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
            )


@dataclass(frozen=True, slots=True)
class PromptDescriptor:
    """Immutable prompt identity recorded with every run."""

    prompt_id: str
    version: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate canonical prompt identity and digest."""
        _require_identifier(self.prompt_id)
        if (
            not isinstance(self.version, str)
            or _VERSION_PATTERN.fullmatch(self.version) is None
            or not isinstance(self.sha256, str)
            or _SHA256_PATTERN.fullmatch(self.sha256) is None
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_IDENTIFIER)


@dataclass(frozen=True, slots=True)
class PublicPrompt:
    """Agent-visible prompt content bound to immutable metadata."""

    descriptor: PromptDescriptor
    content: str

    def __post_init__(self) -> None:
        """Verify the content digest instead of trusting caller metadata."""
        if (
            not isinstance(self.descriptor, PromptDescriptor)
            or not isinstance(self.content, str)
            or not self.content
            or len(self.content) > _MAX_PROMPT_LENGTH
            or hashlib.sha256(self.content.encode("utf-8")).hexdigest()
            != self.descriptor.sha256
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)

    @classmethod
    def create(
        cls,
        *,
        prompt_id: str,
        version: str,
        content: str,
    ) -> PublicPrompt:
        """Bind prompt text to its immutable SHA-256 identity."""
        if not isinstance(content, str):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
        return cls(
            descriptor=PromptDescriptor(
                prompt_id=prompt_id,
                version=version,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            ),
            content=content,
        )


@dataclass(frozen=True, slots=True)
class PublicLineItem:
    """Deeply immutable projection of one OCR line item."""

    part_no: str | None
    material: str | None
    num_pieces: int | None

    def __post_init__(self) -> None:
        """Reject runtime values not accepted by the public input contract."""
        if (
            (self.part_no is not None and not isinstance(self.part_no, str))
            or (self.material is not None and not isinstance(self.material, str))
            or (
                self.num_pieces is not None
                and (
                    isinstance(self.num_pieces, bool)
                    or not isinstance(self.num_pieces, int)
                    or self.num_pieces <= 0
                )
            )
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return fresh JSON-ready line-item data."""
        return {
            "material": self.material,
            "num_pieces": self.num_pieces,
            "part_no": self.part_no,
        }


@dataclass(frozen=True, slots=True)
class PublicOrderDocument:
    """Deeply immutable OCR document projection."""

    customer_name: str | None
    order_no: str | None
    delivery_date: str | None
    items: tuple[PublicLineItem, ...]

    def __post_init__(self) -> None:
        """Reject mutable containers and annotation-only type impostors."""
        if (
            (self.customer_name is not None and not isinstance(self.customer_name, str))
            or (self.order_no is not None and not isinstance(self.order_no, str))
            or (
                self.delivery_date is not None
                and not isinstance(self.delivery_date, str)
            )
            or type(self.items) is not tuple
            or any(not isinstance(item, PublicLineItem) for item in self.items)
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return fresh JSON-ready document data."""
        return {
            "customer_name": self.customer_name,
            "delivery_date": self.delivery_date,
            "items": [item.to_public_dict() for item in self.items],
            "order_no": self.order_no,
        }


@dataclass(frozen=True, slots=True)
class PublicInputEnvelope:
    """Deeply immutable versioned input visible to an agent."""

    schema_version: int
    document: PublicOrderDocument

    def __post_init__(self) -> None:
        """Validate the copied version and document types."""
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version <= 0
            or not isinstance(self.document, PublicOrderDocument)
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return fresh JSON-ready input data."""
        return {
            "document": self.document.to_public_dict(),
            "schema_version": self.schema_version,
        }


def project_public_input(envelope: InputEnvelopeV1) -> PublicInputEnvelope:
    """Copy a validated Pydantic envelope into deeply immutable public values."""
    if not isinstance(envelope, InputEnvelopeV1):
        raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
    document = envelope.document
    return PublicInputEnvelope(
        schema_version=envelope.schema_version,
        document=PublicOrderDocument(
            customer_name=document.customer_name,
            order_no=document.order_no,
            delivery_date=document.delivery_date,
            items=tuple(
                PublicLineItem(
                    part_no=item.part_no,
                    material=item.material,
                    num_pieces=item.num_pieces,
                )
                for item in document.items
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class AllowedToolSet:
    """Exact browser actions and tool-contract version exposed to an agent."""

    contract_version: ContractVersion
    actions: frozenset[BrowserAction]

    def __post_init__(self) -> None:
        """Reject mutable sets and runtime enum impostors."""
        if (
            not isinstance(self.contract_version, ContractVersion)
            or type(self.actions) is not frozenset
            or any(not isinstance(action, BrowserAction) for action in self.actions)
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)


@dataclass(frozen=True, slots=True)
class EpisodeBudget:
    """Agent-visible immutable copy of the T03 hard limits."""

    max_tool_calls: int
    max_elapsed_seconds: float
    max_consecutive_tool_errors: int
    max_failed_action_repeats: int

    def __post_init__(self) -> None:
        """Delegate exact limit validation to the source-of-truth policy type."""
        try:
            self.to_policy_limits()
        except ValueError:
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT) from None

    @classmethod
    def from_policy_limits(cls, limits: BudgetLimits) -> EpisodeBudget:
        """Copy policy limits so no policy object leaks into model context."""
        if not isinstance(limits, BudgetLimits):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
        return cls(
            max_tool_calls=limits.max_tool_calls,
            max_elapsed_seconds=float(limits.max_elapsed_seconds),
            max_consecutive_tool_errors=limits.max_consecutive_tool_errors,
            max_failed_action_repeats=limits.max_failed_action_repeats,
        )

    def to_policy_limits(self) -> BudgetLimits:
        """Reconstruct strict limits for runner enforcement."""
        return BudgetLimits(
            max_tool_calls=self.max_tool_calls,
            max_elapsed_seconds=self.max_elapsed_seconds,
            max_consecutive_tool_errors=self.max_consecutive_tool_errors,
            max_failed_action_repeats=self.max_failed_action_repeats,
        )

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return JSON-ready hard limits."""
        return {
            "max_consecutive_tool_errors": self.max_consecutive_tool_errors,
            "max_elapsed_seconds": self.max_elapsed_seconds,
            "max_failed_action_repeats": self.max_failed_action_repeats,
            "max_tool_calls": self.max_tool_calls,
        }


@dataclass(frozen=True, slots=True)
class EpisodeContext:
    """The complete and intentionally non-privileged agent-visible context."""

    episode_id: str
    input: PublicInputEnvelope
    start_url: str
    allowed_tools: AllowedToolSet
    budget: EpisodeBudget
    prompt: PublicPrompt
    accepted_agent_contract_versions: tuple[ContractVersion, ...]

    def __post_init__(self) -> None:
        """Reject privileged-shaped or mutable runtime values."""
        _require_identifier(self.episode_id)
        if (
            not isinstance(self.input, PublicInputEnvelope)
            or not isinstance(self.allowed_tools, AllowedToolSet)
            or not isinstance(self.budget, EpisodeBudget)
            or not isinstance(self.prompt, PublicPrompt)
            or not _valid_version_tuple(self.accepted_agent_contract_versions)
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
        try:
            canonicalize_origin(self.start_url)
        except ValueError:
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT) from None

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Serialize only fields authorized for agent/model context."""
        return {
            "accepted_agent_contract_versions": [
                version.serialized for version in self.accepted_agent_contract_versions
            ],
            "allowed_tools": {
                "actions": cast(
                    "JsonValue",
                    sorted(action.value for action in self.allowed_tools.actions),
                ),
                "contract_version": self.allowed_tools.contract_version.serialized,
            },
            "budget": self.budget.to_public_dict(),
            "episode_id": self.episode_id,
            "input": self.input.to_public_dict(),
            "prompt": {
                "content": self.prompt.content,
                "id": self.prompt.descriptor.prompt_id,
                "sha256": self.prompt.descriptor.sha256,
                "version": self.prompt.descriptor.version,
            },
            "start_url": self.start_url,
        }


@dataclass(frozen=True, slots=True)
class PrivilegedEpisodeDefinition:
    """Controller-only source containing fields never projected to an agent."""

    episode_id: str
    input_envelope: InputEnvelopeV1
    start_url: str
    allowed_tools: AllowedToolSet
    budget_limits: BudgetLimits
    prompt: PublicPrompt
    accepted_agent_contract_versions: tuple[ContractVersion, ...]
    ground_truth_digest: str
    expected_action_digest: str
    suite_visibility: str
    simulator_control_handle: str

    def __post_init__(self) -> None:
        """Validate privileged evidence without making it agent-visible."""
        _require_identifier(self.episode_id)
        if (
            not isinstance(self.input_envelope, InputEnvelopeV1)
            or not isinstance(self.allowed_tools, AllowedToolSet)
            or not isinstance(self.budget_limits, BudgetLimits)
            or not isinstance(self.prompt, PublicPrompt)
            or not _valid_version_tuple(self.accepted_agent_contract_versions)
            or not isinstance(self.ground_truth_digest, str)
            or _SHA256_PATTERN.fullmatch(self.ground_truth_digest) is None
            or not isinstance(self.expected_action_digest, str)
            or _SHA256_PATTERN.fullmatch(self.expected_action_digest) is None
            or not isinstance(self.suite_visibility, str)
            or not self.suite_visibility
            or not isinstance(self.simulator_control_handle, str)
            or not self.simulator_control_handle
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)


def project_episode_context(definition: PrivilegedEpisodeDefinition) -> EpisodeContext:
    """Create the public context without copying any privileged field."""
    if not isinstance(definition, PrivilegedEpisodeDefinition):
        raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
    return EpisodeContext(
        episode_id=definition.episode_id,
        input=project_public_input(definition.input_envelope),
        start_url=definition.start_url,
        allowed_tools=definition.allowed_tools,
        budget=EpisodeBudget.from_policy_limits(definition.budget_limits),
        prompt=definition.prompt,
        accepted_agent_contract_versions=(definition.accepted_agent_contract_versions),
    )


@dataclass(frozen=True, slots=True)
class NegotiatedContracts:
    """Versions selected before an adapter may execute."""

    agent_contract_version: ContractVersion
    tool_contract_version: ContractVersion
    input_schema_version: int

    def __post_init__(self) -> None:
        """Reject annotation-only version and schema impostors."""
        if (
            type(self.agent_contract_version) is not ContractVersion
            or type(self.tool_contract_version) is not ContractVersion
            or type(self.input_schema_version) is not int
            or self.input_schema_version <= 0
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_VERSION)


def negotiate_contracts(
    context: EpisodeContext,
    capabilities: AdapterCapabilities,
) -> NegotiatedContracts:
    """Select the highest shared agent version and exact tool/input versions."""
    if not isinstance(context, EpisodeContext) or not isinstance(
        capabilities, AdapterCapabilities
    ):
        raise AgentContractError(AgentContractErrorCode.INVALID_CAPABILITIES)
    shared_agent_versions = tuple(
        sorted(
            set(context.accepted_agent_contract_versions).intersection(
                capabilities.agent_contract_versions
            )
        )
    )
    if not shared_agent_versions:
        raise AgentContractError(AgentContractErrorCode.UNSUPPORTED_AGENT_CONTRACT)
    tool_version = context.allowed_tools.contract_version
    if tool_version not in capabilities.tool_contract_versions:
        raise AgentContractError(AgentContractErrorCode.UNSUPPORTED_TOOL_CONTRACT)
    input_version = context.input.schema_version
    if input_version not in capabilities.input_schema_versions:
        raise AgentContractError(AgentContractErrorCode.UNSUPPORTED_INPUT_CONTRACT)
    return NegotiatedContracts(
        agent_contract_version=shared_agent_versions[-1],
        tool_contract_version=tool_version,
        input_schema_version=input_version,
    )


class AgentTerminalStatus(StrEnum):
    """Exactly one terminal category returned by an agent adapter."""

    COMPLETED = "completed"
    ABSTAINED = "abstained"
    FAILED = "failed"
    BUDGET_EXHAUSTED = "budget_exhausted"


class AgentAbstentionReason(StrEnum):
    """Stable safe-abstention reasons."""

    INVALID_INPUT = "invalid_input"
    AMBIGUOUS_INPUT = "ambiguous_input"
    ALREADY_REGISTERED = "already_registered"
    HUMAN_REQUIRED = "human_required"
    POLICY_BLOCKED = "policy_blocked"
    UNSUPPORTED_TASK = "unsupported_task"


class AgentFailureReason(StrEnum):
    """Stable adapter-level failure classes."""

    TOOL_FAILURE = "tool_failure"
    FORBIDDEN_ACTION = "forbidden_action"
    ADAPTER_FAILURE = "adapter_failure"
    INVALID_MODEL_OUTPUT = "invalid_model_output"


@dataclass(frozen=True, slots=True)
class CompletedOutcome:
    """The agent declared completion; the oracle still decides correctness."""

    tool_calls: int
    elapsed_seconds: float
    final_url: str
    status: ClassVar[AgentTerminalStatus] = AgentTerminalStatus.COMPLETED

    def __post_init__(self) -> None:
        """Validate accounting and the final browser origin."""
        _require_non_negative_int(self.tool_calls)
        _require_elapsed(self.elapsed_seconds)
        try:
            canonicalize_origin(self.final_url)
        except ValueError:
            raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME) from None


@dataclass(frozen=True, slots=True)
class AbstainedOutcome:
    """The agent stopped without claiming a mutation."""

    reason: AgentAbstentionReason
    tool_calls: int
    elapsed_seconds: float
    status: ClassVar[AgentTerminalStatus] = AgentTerminalStatus.ABSTAINED

    def __post_init__(self) -> None:
        """Validate typed reason and accounting."""
        if not isinstance(self.reason, AgentAbstentionReason):
            raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
        _require_non_negative_int(self.tool_calls)
        _require_elapsed(self.elapsed_seconds)


@dataclass(frozen=True, slots=True)
class FailedOutcome:
    """A stable adapter failure without provider exception text."""

    reason: AgentFailureReason
    detail_code: str
    tool_calls: int
    elapsed_seconds: float
    status: ClassVar[AgentTerminalStatus] = AgentTerminalStatus.FAILED

    def __post_init__(self) -> None:
        """Validate typed reason, safe detail code, and accounting."""
        if not isinstance(self.reason, AgentFailureReason):
            raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
        _require_detail_code(self.detail_code)
        _require_non_negative_int(self.tool_calls)
        _require_elapsed(self.elapsed_seconds)


@dataclass(frozen=True, slots=True)
class BudgetExhaustedOutcome:
    """An agent stopped at one T03 hard-limit reason."""

    reason: PolicyReasonCode
    tool_calls: int
    elapsed_seconds: float
    status: ClassVar[AgentTerminalStatus] = AgentTerminalStatus.BUDGET_EXHAUSTED

    def __post_init__(self) -> None:
        """Accept only actual budget-exhaustion policy codes."""
        if self.reason not in {
            PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
            PolicyReasonCode.TIME_BUDGET_EXHAUSTED,
            PolicyReasonCode.CONSECUTIVE_TOOL_ERRORS_EXHAUSTED,
            PolicyReasonCode.REPEATED_FAILED_ACTION_EXHAUSTED,
        }:
            raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
        _require_non_negative_int(self.tool_calls)
        _require_elapsed(self.elapsed_seconds)


type AgentOutcome = (
    CompletedOutcome | AbstainedOutcome | FailedOutcome | BudgetExhaustedOutcome
)
_AGENT_OUTCOME_TYPES = (
    CompletedOutcome,
    AbstainedOutcome,
    FailedOutcome,
    BudgetExhaustedOutcome,
)


@dataclass(frozen=True, slots=True)
class AgentAdapterConfiguration:
    """Validated provider-neutral metadata exposed by an adapter."""

    descriptor: AdapterDescriptor
    model: ModelDescriptor
    generation_settings: GenerationSettings

    def __post_init__(self) -> None:
        """Reject annotation-only or provider SDK values."""
        if (
            not isinstance(self.descriptor, AdapterDescriptor)
            or not isinstance(self.model, ModelDescriptor)
            or not isinstance(self.generation_settings, GenerationSettings)
        ):
            raise AgentContractError(
                AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
            )


class AgentAdapter(Protocol):
    """Framework-independent evaluated-agent boundary."""

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return immutable model, settings, and compatibility metadata."""
        ...

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Execute exactly one pass with only public context and allowed tools."""
        ...


@dataclass(frozen=True, slots=True)
class AgentRunMetadata:
    """Complete immutable identity of an adapter/model/prompt/tool run."""

    schema_version: int
    adapter_id: str
    adapter_version: str
    agent_contract_version: ContractVersion
    tool_contract_version: ContractVersion
    input_schema_version: int
    model: ModelDescriptor
    generation_settings: GenerationSettings
    prompt: PromptDescriptor

    def __post_init__(self) -> None:
        """Reject incomplete or annotation-only run metadata."""
        _require_identifier(self.adapter_id)
        if (
            type(self.schema_version) is not int
            or self.schema_version != RUN_METADATA_SCHEMA_VERSION
            or not isinstance(self.adapter_version, str)
            or _VERSION_PATTERN.fullmatch(self.adapter_version) is None
            or type(self.agent_contract_version) is not ContractVersion
            or type(self.tool_contract_version) is not ContractVersion
            or type(self.input_schema_version) is not int
            or self.input_schema_version <= 0
            or not isinstance(self.model, ModelDescriptor)
            or not isinstance(self.generation_settings, GenerationSettings)
            or not isinstance(self.prompt, PromptDescriptor)
        ):
            raise AgentContractError(
                AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
            )

    def to_json(self) -> str:
        """Serialize complete run identity deterministically."""
        payload: dict[str, JsonValue] = {
            "adapter": {
                "id": self.adapter_id,
                "version": self.adapter_version,
            },
            "contracts": {
                "agent": self.agent_contract_version.serialized,
                "input_schema": self.input_schema_version,
                "tool": self.tool_contract_version.serialized,
            },
            "generation_settings": self.generation_settings.to_json_value(),
            "generation_settings_sha256": self.generation_settings.fingerprint,
            "model": self.model.to_public_dict(),
            "prompt": {
                "id": self.prompt.prompt_id,
                "sha256": self.prompt.sha256,
                "version": self.prompt.version,
            },
            "schema_version": self.schema_version,
        }
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Structured outcome paired with immutable run identity."""

    outcome: AgentOutcome
    metadata: AgentRunMetadata

    def __post_init__(self) -> None:
        """Reject invalid runtime union members."""
        if not isinstance(self.outcome, _AGENT_OUTCOME_TYPES) or not isinstance(
            self.metadata, AgentRunMetadata
        ):
            raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)


def build_run_metadata(
    *,
    configuration: AgentAdapterConfiguration,
    context: EpisodeContext,
    negotiated: NegotiatedContracts,
) -> AgentRunMetadata:
    """Build complete run identity after successful preflight."""
    if (
        not isinstance(configuration, AgentAdapterConfiguration)
        or not isinstance(context, EpisodeContext)
        or not isinstance(negotiated, NegotiatedContracts)
    ):
        raise AgentContractError(AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION)
    expected = negotiate_contracts(
        context,
        configuration.descriptor.capabilities,
    )
    if negotiated != expected:
        raise AgentContractError(AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION)
    return AgentRunMetadata(
        schema_version=RUN_METADATA_SCHEMA_VERSION,
        adapter_id=configuration.descriptor.adapter_id,
        adapter_version=configuration.descriptor.adapter_version,
        agent_contract_version=negotiated.agent_contract_version,
        tool_contract_version=negotiated.tool_contract_version,
        input_schema_version=negotiated.input_schema_version,
        model=configuration.model,
        generation_settings=configuration.generation_settings,
        prompt=context.prompt.descriptor,
    )


def execute_agent(
    adapter: AgentAdapter,
    *,
    context: EpisodeContext,
    browser: BrowserTool,
) -> AgentRunResult:
    """Negotiate every contract before allowing the adapter to run."""
    if not isinstance(context, EpisodeContext):
        raise AgentContractError(AgentContractErrorCode.INVALID_CONTEXT)
    try:
        configuration = adapter.configuration
    except Exception as error:  # noqa: BLE001
        del error
        raise AgentContractError(
            AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
        ) from None
    if not isinstance(configuration, AgentAdapterConfiguration):
        raise AgentContractError(AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION)
    negotiated = negotiate_contracts(
        context,
        configuration.descriptor.capabilities,
    )
    metadata = build_run_metadata(
        configuration=configuration,
        context=context,
        negotiated=negotiated,
    )
    try:
        outcome = adapter.run(context, browser)
    except Exception as error:  # noqa: BLE001
        del error
        outcome = FailedOutcome(
            AgentFailureReason.ADAPTER_FAILURE,
            "agent.adapter_failure",
            tool_calls=0,
            elapsed_seconds=0,
        )
    if not isinstance(outcome, _AGENT_OUTCOME_TYPES):
        raise AgentContractError(AgentContractErrorCode.INVALID_OUTCOME)
    return AgentRunResult(outcome=outcome, metadata=metadata)


__all__ = [
    "AGENT_CONTRACT_VERSION",
    "BROWSER_TOOL_CONTRACT_VERSION",
    "RUN_METADATA_SCHEMA_VERSION",
    "AbstainedOutcome",
    "AdapterCapabilities",
    "AdapterDescriptor",
    "AgentAbstentionReason",
    "AgentAdapter",
    "AgentAdapterConfiguration",
    "AgentContractError",
    "AgentContractErrorCode",
    "AgentFailureReason",
    "AgentOutcome",
    "AgentRunMetadata",
    "AgentRunResult",
    "AgentTerminalStatus",
    "AllowedToolSet",
    "BudgetExhaustedOutcome",
    "CompletedOutcome",
    "ContractVersion",
    "EpisodeBudget",
    "EpisodeContext",
    "FailedOutcome",
    "NegotiatedContracts",
    "PrivilegedEpisodeDefinition",
    "PromptDescriptor",
    "PublicInputEnvelope",
    "PublicLineItem",
    "PublicOrderDocument",
    "PublicPrompt",
    "build_run_metadata",
    "execute_agent",
    "negotiate_contracts",
    "project_episode_context",
    "project_public_input",
]
