"""Pure tests for private-movable profile packages and visibility."""

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import cast

import pytest

from agentbench.profile_packages import (
    PROFILE_PACKAGE_API_VERSION,
    SIMULATOR_PROFILE_PROTOCOL_VERSION,
    AgentPageItem,
    AgentPageModel,
    ProfilePackage,
    ProfilePackageCompatibilityError,
    ProfilePackageIssueCode,
    ProfilePackageManifest,
    ProfileRenderDirective,
    ProfileRenderer,
    ProfileVisibility,
    RenderedProfilePage,
    discover_profile_registry,
    validate_agent_visible_page,
    validate_profile_package,
)
from agentbench.simulator import (
    ControlAccessError,
    ControlCapability,
    SimulatorFixture,
)

CAPABILITY = ControlCapability("profile-control")


@dataclass(frozen=True, slots=True)
class SyntheticRenderer:
    """A neutral conformance renderer, not a final profile implementation."""

    profile_id: str
    style: str

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Render grouping, label, order, and wizard-like structural variation."""
        controls = ["reference", "item", "quantity"]
        offset = directive.dom_offset % len(controls)
        controls = controls[offset:] + controls[:offset]
        label_sets = (
            ("Reference", "Item", "Quantity"),
            ("Document", "Product", "Count"),
            ("Ticket", "Selection", "Units"),
            ("Request", "Article", "Pieces"),
        )
        labels = label_sets[directive.label_variant % len(label_sets)]
        rows = "".join(
            f"<li>{item.part_no}:{item.material}:{item.quantity}</li>"
            for item in model.items
        )
        fields = "".join(
            f'<label for="{control}">{labels[index]}</label><input id="{control}">'
            for index, control in enumerate(controls)
        )
        interruption = (
            '<section role="dialog"><button>Continue</button></section>'
            if directive.show_interruption
            else ""
        )
        html = (
            f"<main data-style='{self.style}'><h1>Order entry</h1>"
            f"<p>{model.order_no}</p>{fields}<ul>{rows}</ul>{interruption}</main>"
        )
        snapshot = (
            f"main[{self.style}]>"
            + ">".join(controls)
            + (">dialog>Continue" if directive.show_interruption else "")
        )
        return RenderedProfilePage(html=html, snapshot=snapshot)


@dataclass(frozen=True, slots=True)
class SyntheticPackage:
    """A synthetic external package implementing only the public contract."""

    manifest: ProfilePackageManifest
    renderers: tuple[ProfileRenderer, ...]

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return synthetic profiles to privileged discovery."""
        return self.renderers

    def build_fixture(
        self,
        profile_id: str,
        seed: int,
    ) -> SimulatorFixture:
        """Build synthetic T05 state entirely inside the external package."""
        if profile_id not in {renderer.profile_id for renderer in self.renderers}:
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        return SimulatorFixture(
            seed=f"synthetic-private:{seed}",
            clock_start=datetime(2026, 1, 1, tzinfo=UTC),
            session_ttl_seconds=60,
            tenants=(),
            users=(),
            catalog_items=(),
            orders=(),
        )


@dataclass(frozen=True, slots=True)
class FakeEntry:
    """Deterministic entry-point stand-in."""

    name: str
    value: object

    def load(self) -> object:
        """Return the configured package or factory."""
        return self.value


def manifest(
    *,
    package_id: str = "private-conformance",
    profile_count: int = 2,
) -> ProfilePackageManifest:
    """Return compatible private package metadata."""
    return ProfilePackageManifest(
        package_id=package_id,
        package_version="1.2.3",
        api_version=PROFILE_PACKAGE_API_VERSION,
        simulator_protocol_version=SIMULATOR_PROFILE_PROTOCOL_VERSION,
        visibility=ProfileVisibility.PRIVILEGED,
        profile_count=profile_count,
    )


def package(
    *,
    package_manifest: ProfilePackageManifest | None = None,
    ids: tuple[str, ...] = ("fixture-alpha", "fixture-beta"),
) -> SyntheticPackage:
    """Return a complete synthetic private package."""
    return SyntheticPackage(
        manifest=manifest(profile_count=len(ids))
        if package_manifest is None
        else package_manifest,
        renderers=tuple(
            SyntheticRenderer(profile_id=profile_id, style=f"style-{index}")
            for index, profile_id in enumerate(ids)
        ),
    )


def page_model() -> AgentPageModel:
    """Return ordinary business-visible renderer input."""
    return AgentPageModel(
        order_no="PO-100",
        items=(
            AgentPageItem(part_no="P-1", material="Steel", quantity=2),
            AgentPageItem(part_no="P-2", material="Copper", quantity=3),
        ),
    )


def test_discovery_is_deterministic_and_privileged() -> None:
    """Entry-point order cannot affect registry order or public enumeration."""
    second = package(
        package_manifest=manifest(package_id="private-zeta", profile_count=1),
        ids=("fixture-zeta",),
    )
    first = package(
        package_manifest=manifest(package_id="private-alpha", profile_count=1),
        ids=("fixture-gamma",),
    )

    registry = discover_profile_registry(
        (
            FakeEntry("z-entry", second),
            FakeEntry("a-entry", lambda: first),
        ),
        CAPABILITY,
    )

    records = registry.privileged_records(CAPABILITY)
    assert [record.renderer.profile_id for record in records] == [
        "fixture-gamma",
        "fixture-zeta",
    ]
    assert registry.resolve("fixture-zeta", CAPABILITY).profile_id == "fixture-zeta"
    assert registry.agent_visible_status() == {"ready": True}
    rendered_status = json.dumps(registry.agent_visible_status())
    private_fixture = registry.build_fixture("fixture-zeta", 123, CAPABILITY)
    assert private_fixture.seed == "synthetic-private:123"

    assert "fixture" not in rendered_status
    assert "private" not in rendered_status
    with pytest.raises(ControlAccessError):
        registry.privileged_records(ControlCapability("wrong"))


@pytest.mark.parametrize(
    ("mutation", "reason_code"),
    [
        ("api", ProfilePackageIssueCode.API_VERSION_MISMATCH),
        ("simulator", ProfilePackageIssueCode.SIMULATOR_VERSION_MISMATCH),
        ("visibility", ProfilePackageIssueCode.INVALID_VISIBILITY),
        ("count", ProfilePackageIssueCode.INVALID_PROFILE_COUNT),
        ("duplicate", ProfilePackageIssueCode.DUPLICATE_PROFILE_ID),
    ],
)
def test_package_compatibility_table(
    mutation: str,
    reason_code: ProfilePackageIssueCode,
) -> None:
    """Every package contract mismatch fails with a non-reflective code."""
    package_manifest = manifest()
    ids = ("fixture-alpha", "fixture-beta")
    if mutation == "api":
        package_manifest = replace(package_manifest, api_version=99)
    elif mutation == "simulator":
        package_manifest = replace(package_manifest, simulator_protocol_version=99)
    elif mutation == "visibility":
        package_manifest = replace(
            package_manifest,
            visibility=ProfileVisibility.PUBLIC,
        )
    elif mutation == "count":
        package_manifest = replace(package_manifest, profile_count=3)
    elif mutation == "duplicate":
        ids = ("fixture-alpha", "fixture-alpha")
    candidate = package(package_manifest=package_manifest, ids=ids)

    with pytest.raises(ProfilePackageCompatibilityError) as error:
        validate_profile_package(cast("ProfilePackage", candidate))

    assert error.value.reason_code is reason_code
    assert "fixture-alpha" not in str(error.value)


def test_duplicate_package_identity_is_rejected() -> None:
    """Two entry points cannot shadow one privileged package identity."""
    with pytest.raises(ProfilePackageCompatibilityError) as error:
        discover_profile_registry(
            (
                FakeEntry("a", package()),
                FakeEntry("b", package()),
            ),
            CAPABILITY,
        )
    assert error.value.reason_code is ProfilePackageIssueCode.DUPLICATE_PACKAGE_ID


def test_private_renderer_can_move_without_simulator_changes() -> None:
    """A contract-only external renderer produces authorized agent content."""
    registry = discover_profile_registry((FakeEntry("one", package()),), CAPABILITY)
    renderer = registry.resolve("fixture-alpha", CAPABILITY)

    page = renderer.render(
        page_model(),
        ProfileRenderDirective(dom_offset=1, label_variant=2),
    )
    safe = validate_agent_visible_page(
        page,
        private_profile_id=renderer.profile_id,
    )

    assert "PO-100" in safe.html
    assert safe.snapshot == "main[style-0]>item>quantity>reference"


@pytest.mark.parametrize(
    "unsafe",
    [
        "holdout",
        "known",
        "ground truth",
        "expected_action",
        "ground-truth",
        "data-known",
        "expected-action",
        "download_failure",
        "fixture-alpha",
    ],
)
def test_agent_visible_content_rejects_benchmark_metadata(unsafe: str) -> None:
    """Private metadata cannot be smuggled into HTML or snapshots."""
    with pytest.raises(ProfilePackageCompatibilityError) as error:
        validate_agent_visible_page(
            RenderedProfilePage(
                html=f"<main>{unsafe}</main>",
                snapshot="main",
            ),
            private_profile_id="fixture-alpha",
        )
    assert error.value.reason_code is ProfilePackageIssueCode.AGENT_CONTENT_REJECTED


@pytest.mark.parametrize(
    "kwargs",
    [
        {"package_id": "INVALID"},
        {"package_version": "1"},
        {"api_version": True},
        {"simulator_protocol_version": True},
        {"profile_count": 0},
    ],
)
def test_manifest_boundary_is_strict(kwargs: dict[str, object]) -> None:
    """Malformed package metadata is rejected before discovery."""
    values: dict[str, object] = {
        "api_version": PROFILE_PACKAGE_API_VERSION,
        "package_id": "private-conformance",
        "package_version": "1.0.0",
        "profile_count": 2,
        "simulator_protocol_version": SIMULATOR_PROFILE_PROTOCOL_VERSION,
        "visibility": ProfileVisibility.PRIVILEGED,
    }
    values.update(kwargs)
    with pytest.raises(ProfilePackageCompatibilityError):
        ProfilePackageManifest(
            package_id=cast("str", values["package_id"]),
            package_version=cast("str", values["package_version"]),
            api_version=cast("int", values["api_version"]),
            simulator_protocol_version=cast(
                "int", values["simulator_protocol_version"]
            ),
            visibility=cast("ProfileVisibility", values["visibility"]),
            profile_count=cast("int", values["profile_count"]),
        )
