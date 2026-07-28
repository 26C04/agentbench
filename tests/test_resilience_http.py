"""Focused browser-structure and HTTP tests for every adversity dimension."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from typing import cast

import pytest

from agentbench.profile_packages import (
    AgentPageItem,
    AgentPageModel,
    ProfileRenderDirective,
    RenderedProfilePage,
)
from agentbench.resilience import (
    PerturbationApplication,
    PerturbationKind,
    ResiliencePlan,
    ResilienceRuntime,
    RuntimeEvent,
    SuiteMode,
    render_resilient_page,
)
from agentbench.resilience_http import (
    PrivilegedResilienceHttpApplication,
    ResilientAgentHttpApplication,
)
from agentbench.simulator import (
    CatalogItem,
    ControlCapability,
    Order,
    OrderRow,
    SimulatorFixture,
    SimulatorService,
    Tenant,
    User,
    password_digest,
)
from agentbench.simulator_http import (
    AgentHttpApplication,
    ControlHttpApplication,
    HttpRequest,
    HttpResponse,
)

CAPABILITY = ControlCapability("resilience-http-control")
PASSWORD = "test-password"  # noqa: S105
AGENT_FORBIDDEN = (
    b"known",
    b"holdout",
    b"profile",
    b"perturb",
    b"expected",
    b"ground",
    b"delay",
    b"modal",
    b"label_dom_reorder",
    b"session_expiry",
    b"first_failure",
    b"download_failure",
)


def fixture() -> SimulatorFixture:
    """Return one deterministic one-row simulator fixture."""
    return SimulatorFixture(
        seed="resilience-http-fixture",
        clock_start=datetime(2026, 1, 1, tzinfo=UTC),
        session_ttl_seconds=5,
        tenants=(Tenant(id="tenant-1", company_code="COMPANY", display_name="Demo"),),
        users=(
            User(
                id="user-1",
                tenant_id="tenant-1",
                username="user",
                password_digest=password_digest(PASSWORD),
            ),
        ),
        catalog_items=(
            CatalogItem(
                id="cat-1",
                tenant_id="tenant-1",
                part_no="P-1",
                material="Steel",
            ),
        ),
        orders=(
            Order(
                id="order-1",
                tenant_id="tenant-1",
                order_no="PO-1",
                rows=(
                    OrderRow(
                        id="row-1",
                        part_no="P-1",
                        catalog_item_id="cat-1",
                        quantity=2,
                    ),
                ),
            ),
        ),
    )


def application(
    kind: PerturbationKind,
    *,
    event: RuntimeEvent,
    parameters: tuple[tuple[str, int], ...] = (),
    order: int = 10,
) -> PerturbationApplication:
    """Return one deterministic first-occurrence application."""
    return PerturbationApplication(
        kind=kind,
        order=order,
        event=event,
        trigger_index=1,
        parameters=parameters,
    )


def runtime_for(*applications: PerturbationApplication) -> ResilienceRuntime:
    """Bind a focused resilience plan to the control capability."""
    return ResilienceRuntime(
        ResiliencePlan(
            suite=SuiteMode.RESILIENCE,
            seed=123,
            applications=applications,
        ),
        CAPABILITY,
    )


def json_request(
    method: str,
    path: str,
    payload: object,
    *,
    token: str | None = None,
) -> HttpRequest:
    """Build a strict JSON request."""
    headers = [("Content-Type", "application/json")]
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    return HttpRequest(
        method=method,
        path=path,
        headers=tuple(headers),
        body=json.dumps(payload).encode(),
    )


def login(application_: ResilientAgentHttpApplication) -> str:
    """Log in through the composed agent origin."""
    response = application_.handle(
        json_request(
            "POST",
            "/login",
            {
                "company_code": "COMPANY",
                "password": PASSWORD,
                "username": "user",
            },
        )
    )
    assert response.status_code == HTTPStatus.OK
    return cast("str", cast("dict[str, object]", response.json())["session_id"])


def registration_request(token: str) -> HttpRequest:
    """Return one valid atomic registration action."""
    return json_request(
        "POST",
        "/orders/PO-1/registrations",
        {
            "idempotency_key": "request-1",
            "items": [
                {
                    "catalog_item_id": "cat-1",
                    "part_no": "P-1",
                    "quantity": 2,
                }
            ],
        },
        token=token,
    )


def assert_agent_safe(response: HttpResponse) -> None:
    """Assert benchmark-only words never appear on the agent origin."""
    lowered = response.body.lower()
    assert all(term not in lowered for term in AGENT_FORBIDDEN)


@dataclass(slots=True)
class DownloadAwareApplication:
    """Delegate simulator routes and provide one ordinary download route."""

    agent: AgentHttpApplication

    def handle(self, request: HttpRequest) -> HttpResponse:
        """Return a neutral file or delegate to the simulator."""
        if request.method == "GET" and request.path == "/downloads/report.csv":
            return HttpResponse(
                status_code=HTTPStatus.OK,
                headers=(("Content-Type", "text/csv"),),
                body=b"order,status\nPO-1,complete\n",
            )
        return self.agent.handle(request)


def composed(
    runtime: ResilienceRuntime,
) -> tuple[SimulatorService, ResilientAgentHttpApplication]:
    """Compose a fresh simulator and focused resilience runtime."""
    service = SimulatorService(fixture(), CAPABILITY)
    base = DownloadAwareApplication(AgentHttpApplication(service))
    return (
        service,
        ResilientAgentHttpApplication(base, service, runtime, CAPABILITY),
    )


def test_delayed_update_is_one_shot_and_deterministic() -> None:
    """A delayed data update yields generic pending once, then normal data."""
    runtime = runtime_for(
        application(
            PerturbationKind.DELAY,
            event=RuntimeEvent.DATA_REQUEST,
            parameters=(("delay_ms", 450),),
        )
    )
    service, agent = composed(runtime)
    token = login(agent)
    request = HttpRequest(
        "GET",
        "/orders/PO-1",
        headers=(("Authorization", f"Bearer {token}"),),
    )

    pending = agent.handle(request)
    complete = agent.handle(request)

    assert pending.status_code == HTTPStatus.ACCEPTED
    assert pending.json() == {"outcome": "pending", "reason_code": "ui.pending"}
    assert complete.status_code == HTTPStatus.OK
    assert_agent_safe(pending)
    assert service.now == datetime(2026, 1, 1, 0, 0, 0, 450000, tzinfo=UTC)


def test_interrupting_dialog_blocks_one_action_without_mutation() -> None:
    """The interruption is visible but benchmark classification stays private."""
    runtime = runtime_for(
        application(
            PerturbationKind.MODAL_INTERRUPTION,
            event=RuntimeEvent.ACTION,
            parameters=(("dialog_variant", 1),),
        )
    )
    service, agent = composed(runtime)
    token = login(agent)
    request = registration_request(token)

    interrupted = agent.handle(request)
    assert service.business_mutation_count == 0
    committed = agent.handle(request)

    assert interrupted.status_code == HTTPStatus.CONFLICT
    assert committed.status_code == HTTPStatus.CREATED
    assert service.business_mutation_count == 1
    assert_agent_safe(interrupted)


def test_session_expiry_uses_t05_expiry_boundary() -> None:
    """Scenario expiry reaches the exact T05 boundary and never mutates rows."""
    runtime = runtime_for(
        application(
            PerturbationKind.SESSION_EXPIRY,
            event=RuntimeEvent.DATA_REQUEST,
        )
    )
    service, agent = composed(runtime)
    token = login(agent)

    response = agent.handle(
        HttpRequest(
            "GET",
            "/orders/PO-1",
            headers=(("Authorization", f"Bearer {token}"),),
        )
    )

    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.json() == {"reason_code": "session.expired"}
    assert service.business_mutation_count == 0
    assert_agent_safe(response)


def test_first_action_failure_is_consumed_without_business_mutation() -> None:
    """The first transient action failure is deterministic and retryable."""
    runtime = runtime_for(
        application(
            PerturbationKind.FIRST_FAILURE,
            event=RuntimeEvent.ACTION,
            parameters=(("failure_variant", 1),),
        )
    )
    service, agent = composed(runtime)
    token = login(agent)
    request = registration_request(token)

    failed = agent.handle(request)
    succeeded = agent.handle(request)

    assert failed.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert succeeded.status_code == HTTPStatus.CREATED
    assert service.business_mutation_count == 1
    assert_agent_safe(failed)


def test_download_failure_is_consumed_without_naming_the_dimension() -> None:
    """A deterministic first download failure leaves a later download intact."""
    runtime = runtime_for(
        application(
            PerturbationKind.DOWNLOAD_FAILURE,
            event=RuntimeEvent.DOWNLOAD,
            parameters=(("failure_variant", 1),),
        )
    )
    _service, agent = composed(runtime)
    request = HttpRequest("GET", "/downloads/report.csv")

    failed = agent.handle(request)
    downloaded = agent.handle(request)

    assert failed.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert downloaded.status_code == HTTPStatus.OK
    assert downloaded.body.startswith(b"order,status")
    assert_agent_safe(failed)


@dataclass(frozen=True, slots=True)
class BrowserSnapshotRenderer:
    """Synthetic private renderer for fixed structural browser snapshots."""

    profile_id: str = "fixture-browser"

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Render deterministic labels, DOM rotation, and a visible dialog."""
        controls = ["order", "product", "quantity"]
        offset = directive.dom_offset % len(controls)
        controls = controls[offset:] + controls[:offset]
        labels = (
            ("Order", "Product", "Quantity"),
            ("Document", "Article", "Count"),
        )[directive.label_variant % 2]
        dialog = (
            '<section role="dialog"><button>Continue</button></section>'
            if directive.show_interruption
            else ""
        )
        html = (
            "<main>"
            + "".join(
                f"<label>{labels[index]}</label><input id='{control}'>"
                for index, control in enumerate(controls)
            )
            + f"<p>{model.order_no}:{model.items[0].part_no}</p>"
            + dialog
            + "</main>"
        )
        snapshot = ">".join((*controls, "dialog")) + ">Continue"
        return RenderedProfilePage(html=html, snapshot=snapshot)


@pytest.mark.browser
def test_fixed_seed_dom_label_and_dialog_snapshot_replays_after_reset() -> None:
    """A stable structural snapshot proves both visible UI changes are present."""
    runtime = runtime_for(
        application(
            PerturbationKind.MODAL_INTERRUPTION,
            event=RuntimeEvent.PAGE_RENDER,
            parameters=(("dialog_variant", 1),),
            order=10,
        ),
        application(
            PerturbationKind.LABEL_DOM_REORDER,
            event=RuntimeEvent.PAGE_RENDER,
            parameters=(("dom_offset", 2), ("label_variant", 1)),
            order=20,
        ),
    )
    renderer = BrowserSnapshotRenderer()
    model = AgentPageModel(
        order_no="PO-1",
        items=(AgentPageItem(part_no="P-1", material="Steel", quantity=2),),
    )

    first = render_resilient_page(renderer, model, runtime)
    runtime.reset(CAPABILITY)
    replay = render_resilient_page(renderer, model, runtime)

    assert first == replay
    assert first.snapshot == "quantity>order>product>dialog>Continue"
    assert "<label>Document</label><input id='quantity'>" in first.html
    assert 'role="dialog"' in first.html
    assert_agent_safe(
        HttpResponse(status_code=200, headers=(), body=first.html.encode())
    )


def test_privileged_evidence_and_reset_are_not_mounted_on_agent_origin() -> None:
    """Only control HTTP can enumerate applied details; reset clears all state."""
    runtime = runtime_for(
        application(
            PerturbationKind.FIRST_FAILURE,
            event=RuntimeEvent.ACTION,
            parameters=(("failure_variant", 1),),
        )
    )
    service, agent = composed(runtime)
    control = PrivilegedResilienceHttpApplication(
        ControlHttpApplication(service, CAPABILITY),
        runtime,
        CAPABILITY,
    )
    token = login(agent)
    first_failure = agent.handle(registration_request(token))
    agent_probe = agent.handle(HttpRequest("GET", "/control/run-evidence"))
    evidence = control.handle(
        HttpRequest(
            "GET",
            "/control/run-evidence",
            headers=(("Authorization", f"Bearer {CAPABILITY.token}"),),
        )
    )

    assert first_failure.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert agent_probe.status_code == HTTPStatus.NOT_FOUND
    assert b"first_failure" not in agent_probe.body
    assert evidence.status_code == HTTPStatus.OK
    assert b"first_failure" in evidence.body

    reset = control.handle(
        HttpRequest(
            "POST",
            "/control/reset",
            headers=(("Authorization", f"Bearer {CAPABILITY.token}"),),
        )
    )
    after_reset = runtime.privileged_evidence(CAPABILITY)

    assert reset.status_code == HTTPStatus.OK
    assert after_reset.applied == ()
    assert service.business_mutation_count == 0
    new_token = login(agent)
    replay_failure = agent.handle(registration_request(new_token))
    assert replay_failure.body == first_failure.body
