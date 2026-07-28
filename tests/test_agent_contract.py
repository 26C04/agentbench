"""Framework-independent context, version, outcome, and metadata tests."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING, cast

import pytest

import agentbench.agent_contract as agent_contract_module
from agentbench.agent_contract import (
    AGENT_CONTRACT_VERSION,
    BROWSER_TOOL_CONTRACT_VERSION,
    AbstainedOutcome,
    AdapterCapabilities,
    AdapterDescriptor,
    AgentAbstentionReason,
    AgentAdapterConfiguration,
    AgentContractError,
    AgentContractErrorCode,
    AgentFailureReason,
    AgentOutcome,
    AgentTerminalStatus,
    AllowedToolSet,
    BudgetExhaustedOutcome,
    CompletedOutcome,
    ContractVersion,
    EpisodeBudget,
    EpisodeContext,
    FailedOutcome,
    NegotiatedContracts,
    PrivilegedEpisodeDefinition,
    PublicPrompt,
    build_run_metadata,
    execute_agent,
    negotiate_contracts,
    project_episode_context,
)
from agentbench.browser_contract import BrowserAction, BrowserTool
from agentbench.input_contract import InputEnvelopeV1
from agentbench.model_contract import (
    DigestUnavailableReason,
    GenerationSettings,
    ModelDescriptor,
)
from agentbench.policy import BudgetLimits, PolicyReasonCode

if TYPE_CHECKING:
    from collections.abc import Callable


LOCAL_URL = "http://localhost:8765/login"
PRIVILEGED_SENTINEL = "privileged-sentinel"
RUNTIME_TRUE: object = True
TRUE_AS_INT = cast("int", RUNTIME_TRUE)


def make_envelope(*, missing_part: bool = False) -> InputEnvelopeV1:
    """Build a strict validated T02 input."""
    return InputEnvelopeV1.model_validate(
        {
            "schema_version": 1,
            "document": {
                "customer_name": "Public Customer",
                "order_no": "PO-123",
                "delivery_date": "2026-08-01",
                "items": [
                    {
                        "part_no": None if missing_part else "P-001",
                        "material": "Steel",
                        "num_pieces": 10,
                    }
                ],
            },
        }
    )


def make_prompt() -> PublicPrompt:
    """Build an immutable public prompt."""
    return PublicPrompt.create(
        prompt_id="common-prompt",
        version="1.2.0",
        content="Use only the allowed browser tools.",
    )


def make_definition(
    *,
    agent_versions: tuple[ContractVersion, ...] = (AGENT_CONTRACT_VERSION,),
    tool_version: ContractVersion = BROWSER_TOOL_CONTRACT_VERSION,
    envelope: InputEnvelopeV1 | None = None,
) -> PrivilegedEpisodeDefinition:
    """Build a controller-only definition with unmistakable private values."""
    return PrivilegedEpisodeDefinition(
        episode_id="episode-001",
        input_envelope=envelope or make_envelope(),
        start_url=LOCAL_URL,
        allowed_tools=AllowedToolSet(
            contract_version=tool_version,
            actions=frozenset(
                {
                    BrowserAction.ACCESSIBILITY_SNAPSHOT,
                    BrowserAction.CLICK,
                    BrowserAction.FILL,
                    BrowserAction.NAVIGATE,
                }
            ),
        ),
        budget_limits=BudgetLimits(
            max_tool_calls=4,
            max_elapsed_seconds=30,
            max_consecutive_tool_errors=2,
            max_failed_action_repeats=2,
        ),
        prompt=make_prompt(),
        accepted_agent_contract_versions=agent_versions,
        ground_truth_digest="a" * 64,
        expected_action_digest="b" * 64,
        suite_visibility=f"hidden-{PRIVILEGED_SENTINEL}",
        simulator_control_handle=f"oracle-{PRIVILEGED_SENTINEL}",
    )


def make_capabilities(
    *,
    agent_versions: tuple[ContractVersion, ...] = (AGENT_CONTRACT_VERSION,),
    tool_versions: tuple[ContractVersion, ...] = (BROWSER_TOOL_CONTRACT_VERSION,),
    input_versions: tuple[int, ...] = (1,),
) -> AdapterCapabilities:
    """Build strict adapter capabilities."""
    return AdapterCapabilities(agent_versions, tool_versions, input_versions)


def make_configuration(
    *,
    capabilities: AdapterCapabilities | None = None,
) -> AgentAdapterConfiguration:
    """Build complete provider-neutral adapter metadata."""
    return AgentAdapterConfiguration(
        descriptor=AdapterDescriptor(
            adapter_id="test-adapter",
            adapter_version="2.3.4",
            capabilities=capabilities or make_capabilities(),
        ),
        model=ModelDescriptor.normalize(
            provider="provider",
            model_id="model-v1",
            digest_unavailable=DigestUnavailableReason.PROVIDER_NOT_EXPOSED,
            extensions={"provider.region": "local"},
        ),
        generation_settings=GenerationSettings.create(
            temperature=0.2,
            seed=42,
            extensions={"provider.option": True},
        ),
    )


class CountingAdapter:
    """Minimal provider-free adapter used to prove execution ordering."""

    def __init__(
        self,
        configuration: AgentAdapterConfiguration,
        outcome: object,
    ) -> None:
        """Store the configured result and initialize call evidence."""
        self._configuration = configuration
        self._outcome = outcome
        self.run_calls = 0
        self.seen_context: EpisodeContext | None = None

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return immutable configuration."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Record invocation without using a framework SDK."""
        del browser
        self.run_calls += 1
        self.seen_context = context
        return cast("AgentOutcome", self._outcome)


def test_public_projection_excludes_every_privileged_field_and_value() -> None:
    """The adapter receives no ground truth, expected action, split, or handle."""
    definition = make_definition()
    context = project_episode_context(definition)
    public_json = json.dumps(context.to_public_dict(), sort_keys=True)

    assert PRIVILEGED_SENTINEL not in public_json
    assert "ground_truth" not in public_json
    assert "expected_action" not in public_json
    assert "suite_visibility" not in public_json
    assert "simulator_control" not in public_json
    assert set(context.__dataclass_fields__) == {
        "episode_id",
        "input",
        "start_url",
        "allowed_tools",
        "budget",
        "prompt",
        "accepted_agent_contract_versions",
    }


def test_projection_is_deeply_immutable_and_detached_from_pydantic_input() -> None:
    """Mutating controller input after projection cannot alter agent context."""
    definition = make_definition()
    context = project_episode_context(definition)
    definition.input_envelope.document.order_no = "MUTATED"

    assert context.input.document.order_no == "PO-123"
    assert isinstance(context.input.document.items, tuple)
    assert isinstance(context.allowed_tools.actions, frozenset)
    with pytest.raises(FrozenInstanceError):
        context.episode_id = "changed"  # type: ignore[misc]
    projected = context.to_public_dict()
    cast("dict[str, object]", projected["input"])["schema_version"] = 999
    assert context.input.schema_version == 1


def test_budget_projection_copies_t03_limits_and_reconstructs_them() -> None:
    """Agent-visible limits retain exact T03 semantics without policy leakage."""
    limits = BudgetLimits(7, 45.5, 2, 2)
    budget = EpisodeBudget.from_policy_limits(limits)

    assert budget.to_policy_limits() == limits
    assert budget.to_public_dict() == {
        "max_consecutive_tool_errors": 2,
        "max_elapsed_seconds": 45.5,
        "max_failed_action_repeats": 2,
        "max_tool_calls": 7,
    }


def test_negotiation_selects_highest_shared_agent_version() -> None:
    """Agent protocols negotiate while tool/input versions remain exact."""
    v11 = ContractVersion(1, 1)
    v12 = ContractVersion(1, 2)
    context = project_episode_context(
        make_definition(
            agent_versions=(AGENT_CONTRACT_VERSION, v11, v12),
        )
    )
    capabilities = make_capabilities(
        agent_versions=(AGENT_CONTRACT_VERSION, v12),
    )

    negotiated = negotiate_contracts(context, capabilities)

    assert negotiated.agent_contract_version == v12
    assert negotiated.tool_contract_version == BROWSER_TOOL_CONTRACT_VERSION
    assert negotiated.input_schema_version == 1


@pytest.mark.parametrize(
    ("context", "capabilities", "reason"),
    [
        (
            project_episode_context(make_definition()),
            make_capabilities(agent_versions=(ContractVersion(2, 0),)),
            AgentContractErrorCode.UNSUPPORTED_AGENT_CONTRACT,
        ),
        (
            project_episode_context(make_definition()),
            make_capabilities(tool_versions=(ContractVersion(2, 0),)),
            AgentContractErrorCode.UNSUPPORTED_TOOL_CONTRACT,
        ),
        (
            project_episode_context(make_definition()),
            make_capabilities(input_versions=(2,)),
            AgentContractErrorCode.UNSUPPORTED_INPUT_CONTRACT,
        ),
    ],
)
def test_unsupported_contracts_fail_with_specific_stable_codes(
    context: EpisodeContext,
    capabilities: AdapterCapabilities,
    reason: AgentContractErrorCode,
) -> None:
    """Each independent compatibility boundary is diagnosable."""
    with pytest.raises(AgentContractError) as raised:
        negotiate_contracts(context, capabilities)
    assert raised.value.reason_code is reason
    assert str(raised.value) == reason.value


def test_execute_agent_negotiates_before_adapter_or_tool_mutation() -> None:
    """Unsupported versions stop before the adapter can perform any action."""
    adapter = CountingAdapter(
        make_configuration(
            capabilities=make_capabilities(agent_versions=(ContractVersion(2, 0),))
        ),
        CompletedOutcome(0, 0, LOCAL_URL),
    )
    browser_sentinel = object()

    with pytest.raises(AgentContractError) as raised:
        execute_agent(
            adapter,
            context=project_episode_context(make_definition()),
            browser=cast("BrowserTool", browser_sentinel),
        )

    assert raised.value.reason_code is AgentContractErrorCode.UNSUPPORTED_AGENT_CONTRACT
    assert adapter.run_calls == 0
    assert adapter.seen_context is None


def test_execute_agent_returns_structured_outcome_and_complete_metadata() -> None:
    """Run identity records adapter, model, settings, prompt, and contracts."""
    context = project_episode_context(make_definition())
    configuration = make_configuration()
    adapter = CountingAdapter(
        configuration,
        CompletedOutcome(2, 1.5, LOCAL_URL),
    )

    result = execute_agent(
        adapter,
        context=context,
        browser=cast("BrowserTool", object()),
    )
    metadata = json.loads(result.metadata.to_json())

    assert result.outcome == CompletedOutcome(2, 1.5, LOCAL_URL)
    assert adapter.run_calls == 1
    assert adapter.seen_context is context
    assert metadata["adapter"] == {"id": "test-adapter", "version": "2.3.4"}
    assert metadata["contracts"] == {
        "agent": "1.0",
        "input_schema": 1,
        "tool": "1.0",
    }
    assert metadata["model"]["model_id"] == "model-v1"
    assert metadata["generation_settings"]["seed"] == 42
    assert metadata["generation_settings_sha256"] == (
        configuration.generation_settings.fingerprint
    )
    assert metadata["prompt"]["version"] == "1.2.0"


def test_build_run_metadata_is_deterministic_and_deeply_immutable() -> None:
    """Metadata contains typed immutable records and canonical JSON."""
    context = project_episode_context(make_definition())
    configuration = make_configuration()
    negotiated = negotiate_contracts(
        context,
        configuration.descriptor.capabilities,
    )
    first = build_run_metadata(
        configuration=configuration,
        context=context,
        negotiated=negotiated,
    )
    second = build_run_metadata(
        configuration=configuration,
        context=context,
        negotiated=negotiated,
    )

    assert first == second
    assert first.to_json() == second.to_json()
    with pytest.raises(FrozenInstanceError):
        first.adapter_id = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "version",
    [
        (0, 0),
        (1, -1),
        (TRUE_AS_INT, 0),
        (1, cast("int", 0.1)),
    ],
)
def test_contract_version_rejects_runtime_impostors(
    version: tuple[int, int],
) -> None:
    """Version ordering never relies on coercive bool or numeric behavior."""
    with pytest.raises(AgentContractError) as raised:
        ContractVersion(*version)
    assert raised.value.reason_code is AgentContractErrorCode.INVALID_VERSION


@pytest.mark.parametrize(
    "capabilities",
    [
        (
            cast("tuple[ContractVersion, ...]", [AGENT_CONTRACT_VERSION]),
            (BROWSER_TOOL_CONTRACT_VERSION,),
            (1,),
        ),
        (
            (ContractVersion(1, 1), AGENT_CONTRACT_VERSION),
            (BROWSER_TOOL_CONTRACT_VERSION,),
            (1,),
        ),
        (
            (AGENT_CONTRACT_VERSION, AGENT_CONTRACT_VERSION),
            (BROWSER_TOOL_CONTRACT_VERSION,),
            (1,),
        ),
        ((AGENT_CONTRACT_VERSION,), (), (1,)),
        ((AGENT_CONTRACT_VERSION,), (BROWSER_TOOL_CONTRACT_VERSION,), ()),
        (
            (AGENT_CONTRACT_VERSION,),
            (BROWSER_TOOL_CONTRACT_VERSION,),
            (TRUE_AS_INT,),
        ),
    ],
)
def test_capabilities_require_sorted_unique_exact_tuples(
    capabilities: tuple[
        tuple[ContractVersion, ...],
        tuple[ContractVersion, ...],
        tuple[int, ...],
    ],
) -> None:
    """Mutable, duplicate, unsorted, empty, and boolean versions fail closed."""
    with pytest.raises(AgentContractError) as raised:
        AdapterCapabilities(*capabilities)
    assert raised.value.reason_code is AgentContractErrorCode.INVALID_CAPABILITIES


def test_prompt_content_is_cryptographically_bound() -> None:
    """Prompt metadata cannot be paired with different content."""
    prompt = make_prompt()
    with pytest.raises(AgentContractError) as raised:
        replace(prompt, content="different")
    assert raised.value.reason_code is AgentContractErrorCode.INVALID_CONTEXT


@pytest.mark.parametrize(
    "outcome",
    [
        CompletedOutcome(1, 0.5, LOCAL_URL),
        AbstainedOutcome(AgentAbstentionReason.HUMAN_REQUIRED, 1, 0.5),
        FailedOutcome(
            AgentFailureReason.TOOL_FAILURE, "browser.adapter_failure", 1, 0.5
        ),
        BudgetExhaustedOutcome(
            PolicyReasonCode.TOOL_CALL_BUDGET_EXHAUSTED,
            4,
            2,
        ),
    ],
)
def test_structured_outcomes_have_one_typed_terminal_status(
    outcome: AgentOutcome,
) -> None:
    """Every valid outcome maps to exactly one terminal category."""
    assert outcome.status in set(AgentTerminalStatus)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CompletedOutcome(TRUE_AS_INT, 0, LOCAL_URL),
        lambda: CompletedOutcome(0, float("nan"), LOCAL_URL),
        lambda: CompletedOutcome(0, 0, "not-a-url"),
        lambda: AbstainedOutcome(cast("AgentAbstentionReason", "unknown"), 0, 0),
        lambda: FailedOutcome(
            AgentFailureReason.TOOL_FAILURE,
            "unsafe detail",
            0,
            0,
        ),
        lambda: BudgetExhaustedOutcome(
            PolicyReasonCode.BUDGET_AVAILABLE,
            0,
            0,
        ),
    ],
)
def test_invalid_outcomes_fail_closed(
    factory: Callable[[], object],
) -> None:
    """Invalid terminal combinations cannot enter runner metadata."""
    with pytest.raises(AgentContractError) as raised:
        factory()
    assert raised.value.reason_code is AgentContractErrorCode.INVALID_OUTCOME


def test_execute_agent_rejects_annotation_only_outcome() -> None:
    """An adapter cannot smuggle an SDK object through the outcome annotation."""
    adapter = CountingAdapter(make_configuration(), object())
    with pytest.raises(AgentContractError) as raised:
        execute_agent(
            adapter,
            context=project_episode_context(make_definition()),
            browser=cast("BrowserTool", object()),
        )
    assert raised.value.reason_code is AgentContractErrorCode.INVALID_OUTCOME


@pytest.mark.parametrize(
    "mutate",
    [
        lambda definition: replace(
            definition,
            ground_truth_digest=cast("str", 1),
        ),
        lambda definition: replace(definition, expected_action_digest="short"),
        lambda definition: replace(
            definition,
            allowed_tools=AllowedToolSet(
                BROWSER_TOOL_CONTRACT_VERSION,
                cast("frozenset[BrowserAction]", set()),
            ),
        ),
        lambda definition: replace(
            definition,
            accepted_agent_contract_versions=cast(
                "tuple[ContractVersion, ...]",
                [AGENT_CONTRACT_VERSION],
            ),
        ),
    ],
)
def test_public_projection_source_runtime_boundaries_are_stable(
    mutate: Callable[[PrivilegedEpisodeDefinition], PrivilegedEpisodeDefinition],
) -> None:
    """Malformed controller inputs never reach public context or raw exceptions."""
    with pytest.raises(AgentContractError):
        mutate(make_definition())


def test_agent_core_has_no_provider_or_framework_imports() -> None:
    """The core contract remains provider/SDK independent by construction."""
    names = set(agent_contract_module.__dict__)
    assert not {
        "ollama",
        "openai",
        "google",
        "langchain",
        "playwright",
        "mcp",
    }.intersection(names)


class ExplodingConfigurationAdapter:
    """Malicious adapter whose metadata accessor raises provider text."""

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Raise provider text at the configuration boundary."""
        message = "provider-secret-configuration"
        raise RuntimeError(message)

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Prove invalid configuration prevents dispatch."""
        del context, browser
        message = "preflight must not dispatch"
        raise AssertionError(message)


class ExplodingRunAdapter:
    """Valid adapter configuration with an unstable provider call."""

    def __init__(self) -> None:
        """Store a valid immutable configuration."""
        self._configuration = make_configuration()

    @property
    def configuration(self) -> AgentAdapterConfiguration:
        """Return valid provider-neutral metadata."""
        return self._configuration

    def run(self, context: EpisodeContext, browser: BrowserTool) -> AgentOutcome:
        """Raise provider text after successful preflight."""
        del context, browser
        message = "provider-secret-run"
        raise RuntimeError(message)


def test_adapter_configuration_exception_is_mapped_without_provider_text() -> None:
    """Metadata access cannot leak provider exceptions or reach mutation."""
    with pytest.raises(AgentContractError) as raised:
        execute_agent(
            ExplodingConfigurationAdapter(),
            context=project_episode_context(make_definition()),
            browser=cast("BrowserTool", object()),
        )

    assert (
        raised.value.reason_code is AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
    )
    assert "provider-secret" not in str(raised.value)


def test_adapter_run_exception_returns_stable_structured_failure() -> None:
    """Provider failures become a portable outcome with complete metadata."""
    result = execute_agent(
        ExplodingRunAdapter(),
        context=project_episode_context(make_definition()),
        browser=cast("BrowserTool", object()),
    )

    assert result.outcome == FailedOutcome(
        AgentFailureReason.ADAPTER_FAILURE,
        "agent.adapter_failure",
        0,
        0,
    )
    assert "provider-secret" not in repr(result)
    assert result.metadata.adapter_id == "test-adapter"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: NegotiatedContracts(
            cast("ContractVersion", "1.0"),
            BROWSER_TOOL_CONTRACT_VERSION,
            1,
        ),
        lambda: NegotiatedContracts(
            AGENT_CONTRACT_VERSION,
            BROWSER_TOOL_CONTRACT_VERSION,
            TRUE_AS_INT,
        ),
        lambda: build_run_metadata(
            configuration=cast("AgentAdapterConfiguration", object()),
            context=project_episode_context(make_definition()),
            negotiated=NegotiatedContracts(
                AGENT_CONTRACT_VERSION,
                BROWSER_TOOL_CONTRACT_VERSION,
                1,
            ),
        ),
        lambda: build_run_metadata(
            configuration=make_configuration(),
            context=project_episode_context(make_definition()),
            negotiated=cast("NegotiatedContracts", object()),
        ),
    ],
)
def test_negotiated_and_metadata_runtime_boundaries_fail_stably(
    factory: Callable[[], object],
) -> None:
    """Annotation-only values never create partial or misleading run metadata."""
    with pytest.raises(AgentContractError) as raised:
        factory()
    assert raised.value.reason_code in {
        AgentContractErrorCode.INVALID_VERSION,
        AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION,
    }


@pytest.mark.parametrize(
    "forged",
    [
        NegotiatedContracts(
            ContractVersion(1, 1),
            BROWSER_TOOL_CONTRACT_VERSION,
            1,
        ),
        NegotiatedContracts(
            AGENT_CONTRACT_VERSION,
            ContractVersion(1, 1),
            1,
        ),
        NegotiatedContracts(
            AGENT_CONTRACT_VERSION,
            BROWSER_TOOL_CONTRACT_VERSION,
            2,
        ),
    ],
)
def test_build_run_metadata_rejects_forged_negotiated_provenance(
    forged: NegotiatedContracts,
) -> None:
    """Metadata versions must equal a fresh negotiation for this exact run."""
    with pytest.raises(AgentContractError) as raised:
        build_run_metadata(
            configuration=make_configuration(),
            context=project_episode_context(make_definition()),
            negotiated=forged,
        )
    assert (
        raised.value.reason_code is AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
    )


def test_run_metadata_schema_version_rejects_boolean_equality_impostor() -> None:
    """True must not pass merely because it compares equal to schema version 1."""
    configuration = make_configuration()
    context = project_episode_context(make_definition())
    metadata = build_run_metadata(
        configuration=configuration,
        context=context,
        negotiated=negotiate_contracts(
            context,
            configuration.descriptor.capabilities,
        ),
    )

    with pytest.raises(AgentContractError) as raised:
        replace(metadata, schema_version=TRUE_AS_INT)
    assert (
        raised.value.reason_code is AgentContractErrorCode.INVALID_ADAPTER_CONFIGURATION
    )
