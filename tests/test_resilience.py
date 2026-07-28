"""Pure-function tests for deterministic resilience selection and runtime."""

from dataclasses import replace

import pytest

from agentbench.dataset import MAX_SEED
from agentbench.resilience import (
    DEFAULT_PERTURBATIONS,
    PerturbationApplication,
    PerturbationDeclaration,
    PerturbationKind,
    ResilienceConfigurationError,
    ResilienceIssueCode,
    ResiliencePlan,
    ResilienceRuntime,
    RuntimeEvent,
    SuiteMode,
    derive_resilience_plan,
)
from agentbench.simulator import ControlAccessError, ControlCapability

CAPABILITY = ControlCapability("resilience-control")


def always_selected(
    declarations: tuple[PerturbationDeclaration, ...] = DEFAULT_PERTURBATIONS,
) -> tuple[PerturbationDeclaration, ...]:
    """Force selection while retaining each declared event and order."""
    return tuple(
        replace(item, selection_modulus=1, selected_slots=1) for item in declarations
    )


def test_fixed_seed_plan_is_fully_deterministic_and_canonically_ordered() -> None:
    """Selection, parameters, triggers, and ordering repeat exactly."""
    first = derive_resilience_plan(seed=42, suite=SuiteMode.RESILIENCE)
    second = derive_resilience_plan(seed=42, suite=SuiteMode.RESILIENCE)

    assert first == second
    assert first.applications == tuple(
        sorted(first.applications, key=lambda item: (item.order, item.kind.value))
    )


def test_different_seed_changes_only_declared_dimensions() -> None:
    """Seed variance is confined to enabled/parameterized declarations."""
    declarations = always_selected(
        (
            DEFAULT_PERTURBATIONS[0],
            DEFAULT_PERTURBATIONS[3],
        )
    )
    first = derive_resilience_plan(
        seed=100,
        suite=SuiteMode.RESILIENCE,
        declarations=declarations,
    )
    second = derive_resilience_plan(
        seed=101,
        suite=SuiteMode.RESILIENCE,
        declarations=declarations,
    )

    assert {item.kind for item in first.applications} == {
        PerturbationKind.DELAY,
        PerturbationKind.SESSION_EXPIRY,
    }
    assert [item.kind for item in first.applications] == [
        item.kind for item in second.applications
    ]
    assert [item.order for item in first.applications] == [
        item.order for item in second.applications
    ]
    assert first.applications != second.applications


@pytest.mark.parametrize("seed", [0, 1, MAX_SEED])
def test_standard_suite_never_injects_resilience(seed: int) -> None:
    """Nominal mode stays empty for every valid seed."""
    plan = derive_resilience_plan(seed=seed, suite=SuiteMode.STANDARD)
    runtime = ResilienceRuntime(plan, CAPABILITY)

    assert plan.applications == ()
    assert runtime.agent_visible_metadata() == {"suite": "standard"}
    for event in RuntimeEvent:
        assert runtime.apply(event).applied_order == ()
    assert runtime.privileged_evidence(CAPABILITY).applied == ()


def _assert_effect(kind: PerturbationKind, effects: object) -> None:
    values = (
        vars(effects)
        if hasattr(effects, "__dict__")
        else {
            field: getattr(effects, field)
            for field in (
                "delay_ms",
                "show_interruption",
                "dom_offset",
                "label_variant",
                "expire_session",
                "fail_request",
                "fail_download",
            )
        }
    )
    match kind:
        case PerturbationKind.DELAY:
            assert values["delay_ms"] > 0
        case PerturbationKind.MODAL_INTERRUPTION:
            assert values["show_interruption"] is True
        case PerturbationKind.LABEL_DOM_REORDER:
            assert values["dom_offset"] > 0
            assert values["label_variant"] > 0
        case PerturbationKind.SESSION_EXPIRY:
            assert values["expire_session"] is True
        case PerturbationKind.FIRST_FAILURE:
            assert values["fail_request"] is True
        case PerturbationKind.DOWNLOAD_FAILURE:
            assert values["fail_download"] is True


@pytest.mark.parametrize("declaration", DEFAULT_PERTURBATIONS)
def test_each_declared_dimension_has_a_focused_deterministic_effect(
    declaration: PerturbationDeclaration,
) -> None:
    """Every adversity dimension triggers exactly at its derived occurrence."""
    plan = derive_resilience_plan(
        seed=77,
        suite=SuiteMode.RESILIENCE,
        declarations=always_selected((declaration,)),
    )
    application = plan.applications[0]
    runtime = ResilienceRuntime(plan, CAPABILITY)

    for _ in range(application.trigger_index - 1):
        assert runtime.apply(application.event).applied_order == ()
    effects = runtime.apply(application.event)

    assert effects.applied_order == (declaration.kind,)
    _assert_effect(declaration.kind, effects)
    assert runtime.apply(application.event).applied_order == ()
    evidence = runtime.privileged_evidence(CAPABILITY)
    assert [item.kind for item in evidence.applied] == [declaration.kind]


def test_multiple_due_dimensions_apply_in_declared_order() -> None:
    """A shared trigger records multiple effects in stable plan order."""
    applications = (
        PerturbationApplication(
            kind=PerturbationKind.MODAL_INTERRUPTION,
            order=10,
            event=RuntimeEvent.ACTION,
            trigger_index=1,
            parameters=(("dialog_variant", 2),),
        ),
        PerturbationApplication(
            kind=PerturbationKind.FIRST_FAILURE,
            order=20,
            event=RuntimeEvent.ACTION,
            trigger_index=1,
            parameters=(("failure_variant", 1),),
        ),
    )
    runtime = ResilienceRuntime(
        ResiliencePlan(
            suite=SuiteMode.RESILIENCE,
            seed=5,
            applications=applications,
        ),
        CAPABILITY,
    )

    effects = runtime.apply(RuntimeEvent.ACTION)

    assert effects.applied_order == (
        PerturbationKind.MODAL_INTERRUPTION,
        PerturbationKind.FIRST_FAILURE,
    )
    assert effects.show_interruption
    assert effects.fail_request
    evidence = runtime.privileged_evidence(CAPABILITY)
    assert [item.sequence for item in evidence.applied] == [1, 2]


def test_reset_clears_state_and_replays_identical_effects() -> None:
    """Reset removes counters/evidence while retaining the immutable plan."""
    plan = derive_resilience_plan(
        seed=9,
        suite=SuiteMode.RESILIENCE,
        declarations=always_selected((DEFAULT_PERTURBATIONS[2],)),
    )
    runtime = ResilienceRuntime(plan, CAPABILITY)
    first = runtime.apply(RuntimeEvent.PAGE_RENDER)
    assert runtime.privileged_evidence(CAPABILITY).applied

    runtime.reset(CAPABILITY)

    assert runtime.privileged_evidence(CAPABILITY).applied == ()
    assert runtime.apply(RuntimeEvent.PAGE_RENDER) == first
    with pytest.raises(ControlAccessError):
        runtime.reset(ControlCapability("wrong"))


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, True])
def test_seed_boundary_fails_closed(seed: int) -> None:
    """Invalid seed values never reach hashing or integer encoding."""
    with pytest.raises(ResilienceConfigurationError) as error:
        derive_resilience_plan(seed=seed, suite=SuiteMode.RESILIENCE)
    assert error.value.reason_code is ResilienceIssueCode.INVALID_SEED


@pytest.mark.parametrize(
    ("declarations", "reason_code"),
    [
        (
            (
                DEFAULT_PERTURBATIONS[0],
                replace(DEFAULT_PERTURBATIONS[0], order=99),
            ),
            ResilienceIssueCode.DUPLICATE_DIMENSION,
        ),
        (
            (
                DEFAULT_PERTURBATIONS[0],
                replace(DEFAULT_PERTURBATIONS[1], order=10),
            ),
            ResilienceIssueCode.DUPLICATE_ORDER,
        ),
    ],
)
def test_declaration_conflicts_fail_closed(
    declarations: tuple[PerturbationDeclaration, ...],
    reason_code: ResilienceIssueCode,
) -> None:
    """Duplicate dimension identity or ordering is never ambiguous."""
    with pytest.raises(ResilienceConfigurationError) as error:
        derive_resilience_plan(
            seed=1,
            suite=SuiteMode.RESILIENCE,
            declarations=declarations,
        )
    assert error.value.reason_code is reason_code
