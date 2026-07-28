"""Composition regressions for simultaneous resilience dimensions."""

from dataclasses import replace

from agentbench.resilience import (
    DEFAULT_PERTURBATIONS,
    PerturbationKind,
    RuntimeEvent,
    SuiteMode,
    derive_resilience_plan,
)


def test_action_failure_and_modal_use_distinct_runtime_events() -> None:
    """A first action failure cannot consume a selected render-time modal."""
    declarations = tuple(
        replace(declaration, selection_modulus=1, selected_slots=1)
        for declaration in DEFAULT_PERTURBATIONS
        if declaration.kind
        in {
            PerturbationKind.MODAL_INTERRUPTION,
            PerturbationKind.FIRST_FAILURE,
        }
    )

    for seed in (0, 1, 99):
        plan = derive_resilience_plan(
            seed=seed,
            suite=SuiteMode.RESILIENCE,
            declarations=declarations,
        )
        applications = {
            application.kind: application for application in plan.applications
        }
        first_failure = applications[PerturbationKind.FIRST_FAILURE]
        modal = applications[PerturbationKind.MODAL_INTERRUPTION]
        assert first_failure.event is RuntimeEvent.ACTION
        assert first_failure.trigger_index == 1
        assert modal.event is RuntimeEvent.PAGE_RENDER
        assert modal.trigger_index == 1
