"""Real derived-plan regression for render-time modal interruption."""

from dataclasses import dataclass, replace

import pytest

from agentbench.profile_packages import (
    AgentPageItem,
    AgentPageModel,
    ProfileRenderDirective,
    RenderedProfilePage,
)
from agentbench.resilience import (
    DEFAULT_PERTURBATIONS,
    PerturbationKind,
    ResilienceRuntime,
    RuntimeEvent,
    SuiteMode,
    derive_resilience_plan,
    render_resilient_page,
)
from agentbench.simulator import ControlCapability

CAPABILITY = ControlCapability("derived-modal-render-control")


@dataclass(frozen=True, slots=True)
class ExternalModalRenderer:
    """Synthetic external renderer with an ordinary interruption dialog."""

    profile_id: str = "private-modal-regression"

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Reflect only the presentation directive and ordinary business data."""
        dialog = (
            '<section role="dialog"><p>Please confirm</p>'
            "<button>Continue</button></section>"
            if directive.show_interruption
            else ""
        )
        snapshot = "main>order"
        if directive.show_interruption:
            snapshot += ">dialog>Continue"
        return RenderedProfilePage(
            html=f"<main><p>{model.order_no}</p>{dialog}</main>",
            snapshot=snapshot,
        )


@pytest.mark.browser
def test_selected_default_modal_reaches_renderer_once_and_replays() -> None:
    """Seeded declaration state reaches the renderer, evidence, and reset replay."""
    declaration = replace(
        DEFAULT_PERTURBATIONS[1],
        selection_modulus=1,
        selected_slots=1,
    )
    plan = derive_resilience_plan(
        seed=42,
        suite=SuiteMode.RESILIENCE,
        declarations=(declaration,),
    )
    assert plan == derive_resilience_plan(
        seed=42,
        suite=SuiteMode.RESILIENCE,
        declarations=(declaration,),
    )
    selected = plan.applications[0]
    runtime = ResilienceRuntime(plan, CAPABILITY)
    renderer = ExternalModalRenderer()
    model = AgentPageModel(
        order_no="PO-1",
        items=(AgentPageItem(part_no="P-1", material="Steel", quantity=2),),
    )

    before = tuple(
        render_resilient_page(renderer, model, runtime)
        for _ in range(selected.trigger_index - 1)
    )
    interrupted = render_resilient_page(renderer, model, runtime)
    after = render_resilient_page(renderer, model, runtime)
    evidence = runtime.privileged_evidence(CAPABILITY)

    assert selected.kind is PerturbationKind.MODAL_INTERRUPTION
    assert selected.event is RuntimeEvent.PAGE_RENDER
    assert all('role="dialog"' not in page.html for page in before)
    assert 'role="dialog"' in interrupted.html
    assert interrupted.snapshot == "main>order>dialog>Continue"
    assert 'role="dialog"' not in after.html
    assert after.snapshot == "main>order"
    assert [item.kind for item in evidence.applied] == [
        PerturbationKind.MODAL_INTERRUPTION
    ]
    assert evidence.applied[0].event is RuntimeEvent.PAGE_RENDER
    assert evidence.applied[0].interaction_index == selected.trigger_index

    runtime.reset(CAPABILITY)
    replay = tuple(
        render_resilient_page(renderer, model, runtime)
        for _ in range(selected.trigger_index)
    )[-1]
    assert replay == interrupted
