"""Fail-closed regressions for untrusted external profile packages."""

from collections.abc import Callable  # noqa: TC003
from datetime import UTC, datetime
from typing import cast

import pytest

from agentbench.dataset import MAX_SEED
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
    ControlCapability,
    SimulatorFixture,
)

CAPABILITY = ControlCapability("profile-boundary-control")


def compatible_manifest() -> ProfilePackageManifest:
    """Build compatible metadata for hostile package stand-ins."""
    return ProfilePackageManifest(
        package_id="private-boundary",
        package_version="1.0.0",
        api_version=PROFILE_PACKAGE_API_VERSION,
        simulator_protocol_version=SIMULATOR_PROFILE_PROTOCOL_VERSION,
        visibility=ProfileVisibility.PRIVILEGED,
        profile_count=1,
    )


def fixture(seed: int) -> SimulatorFixture:
    """Build a minimal valid simulator fixture."""
    return SimulatorFixture(
        seed=f"boundary:{seed}",
        clock_start=datetime(2026, 1, 1, tzinfo=UTC),
        session_ttl_seconds=60,
        tenants=(),
        users=(),
        catalog_items=(),
        orders=(),
    )


class Renderer:
    """A small conforming external renderer."""

    @property
    def profile_id(self) -> str:
        """Return its privileged identity."""
        return "boundary-profile"

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Render only ordinary business data."""
        del directive
        return RenderedProfilePage(
            html=f"<main>{model.order_no}</main>",
            snapshot="main",
        )


class Package:
    """A conforming external package with configurable fixture behavior."""

    manifest = compatible_manifest()

    def __init__(self, fixture_result: object | None = None) -> None:
        """Configure an optional deliberately invalid fixture result."""
        self.fixture_result = fixture_result

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return one conforming renderer."""
        return (Renderer(),)

    def build_fixture(self, profile_id: str, seed: int) -> SimulatorFixture:
        """Return configured data for registry boundary tests."""
        del profile_id
        if self.fixture_result is not None:
            return cast("SimulatorFixture", self.fixture_result)
        return fixture(seed)


class Entry:
    """A minimal entry-point stand-in."""

    name = "boundary-entry"

    def __init__(self, value: object) -> None:
        """Configure the external value returned by this fake entry."""
        self.value = value

    def load(self) -> object:
        """Return the configured external object."""
        return self.value


def assert_invalid(call: object) -> None:
    """Assert stable, non-reflective package rejection."""
    typed_call = cast("Callable[[], object]", call)
    with pytest.raises(ProfilePackageCompatibilityError) as error:
        typed_call()
    assert error.value.reason_code is ProfilePackageIssueCode.INVALID_PACKAGE
    assert str(error.value) == "profile.invalid_package"
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"package_id": 1},
        {"package_id": b"private-boundary"},
        {"package_id": " private-boundary"},
        {"package_version": 1},
        {"package_version": b"1.0.0"},
        {"package_version": " 1.0.0"},
        {"api_version": True},
        {"simulator_protocol_version": True},
        {"visibility": "privileged"},
        {"profile_count": True},
    ],
)
def test_manifest_rejects_coercible_and_untrimmed_values(
    overrides: dict[str, object],
) -> None:
    """Manifest validation accepts exact boundary types only."""
    values: dict[str, object] = {
        "package_id": "private-boundary",
        "package_version": "1.0.0",
        "api_version": PROFILE_PACKAGE_API_VERSION,
        "simulator_protocol_version": SIMULATOR_PROFILE_PROTOCOL_VERSION,
        "visibility": ProfileVisibility.PRIVILEGED,
        "profile_count": 1,
    }
    values.update(overrides)
    assert_invalid(
        lambda: ProfilePackageManifest(
            package_id=cast("str", values["package_id"]),
            package_version=cast("str", values["package_version"]),
            api_version=cast("int", values["api_version"]),
            simulator_protocol_version=cast(
                "int", values["simulator_protocol_version"]
            ),
            visibility=cast("ProfileVisibility", values["visibility"]),
            profile_count=cast("int", values["profile_count"]),
        )
    )


def test_agent_page_item_rejects_wrong_types_and_whitespace() -> None:
    """Renderer input rows cannot carry coercible strings or quantities."""
    invalid = (
        (cast("str", 1), "Steel", 1),
        (cast("str", b"P-1"), "Steel", 1),
        (" P-1", "Steel", 1),
        ("P-1", cast("str", 1), 1),
        ("P-1", "Steel ", 1),
        ("P-1", "Steel", cast("int", True)),  # noqa: FBT003
    )
    for part_no, material, quantity in invalid:
        assert_invalid(
            lambda part_no=part_no, material=material, quantity=quantity: AgentPageItem(
                part_no=part_no,
                material=material,
                quantity=quantity,
            )
        )


def test_page_model_and_rendered_page_are_strict_and_trimmed() -> None:
    """Container and rendered string boundaries reject permissive coercions."""
    item = AgentPageItem("P-1", "Steel", 1)
    invalid_models = (
        (cast("str", 1), (item,)),
        (" PO-1", (item,)),
        ("PO-1", cast("tuple[AgentPageItem, ...]", [item])),
        ("PO-1", cast("tuple[AgentPageItem, ...]", (object(),))),
    )
    for order_no, items in invalid_models:
        assert_invalid(
            lambda order_no=order_no, items=items: AgentPageModel(order_no, items)
        )

    invalid_pages = (
        (cast("str", b"<main/>"), "main"),
        (" <main/>", "main"),
        ("<main/>", cast("str", 1)),
        ("<main/>", " "),
    )
    for html, snapshot in invalid_pages:
        assert_invalid(
            lambda html=html, snapshot=snapshot: RenderedProfilePage(html, snapshot)
        )


class ManifestObjectPackage(Package):
    """Return a duck-typed manifest instead of the required dataclass."""

    manifest = cast("ProfilePackageManifest", object())


class ListProfilesPackage(Package):
    """Return a list rather than the canonical tuple."""

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return an intentionally wrong container type."""
        return cast("tuple[ProfileRenderer, ...]", [Renderer()])


class BadRendererPackage(Package):
    """Return an object that does not satisfy the renderer protocol."""

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return an invalid renderer."""
        return cast("tuple[ProfileRenderer, ...]", (object(),))


class IntegerIdRenderer(Renderer):
    """Return a coercible but non-string private ID."""

    @property
    def profile_id(self) -> str:
        """Return an invalid type through a static cast."""
        return cast("str", 123)


class IntegerIdPackage(Package):
    """Expose the renderer with an invalid identifier."""

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return the hostile renderer."""
        return (IntegerIdRenderer(),)


class RaisingProfilesPackage(Package):
    """Raise private details while profiles are loaded."""

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Simulate an untrusted plugin failure."""
        raise RuntimeError("private-profiles-secret")  # noqa: EM101


@pytest.mark.parametrize(
    "candidate",
    [
        ManifestObjectPackage(),
        ListProfilesPackage(),
        BadRendererPackage(),
        IntegerIdPackage(),
        RaisingProfilesPackage(),
    ],
)
def test_package_shape_and_accessor_failures_are_normalized(candidate: object) -> None:
    """External package shapes cannot trigger raw TypeError or reflection."""
    assert_invalid(lambda: validate_profile_package(cast("ProfilePackage", candidate)))


class RaisingLoadEntry(Entry):
    """Raise a private message while loading an entry point."""

    def load(self) -> object:
        """Simulate a loader failure."""
        raise RuntimeError("private-load-secret")  # noqa: EM101


def raising_factory() -> object:
    """Raise a private message while constructing a package."""
    raise RuntimeError("private-factory-secret")  # noqa: EM101


@pytest.mark.parametrize(
    "entry",
    [
        RaisingLoadEntry(object()),
        Entry(raising_factory),
    ],
)
def test_entry_load_and_factory_errors_are_normalized(entry: object) -> None:
    """Discovery reports one stable public-safe compatibility code."""
    assert_invalid(
        lambda: discover_profile_registry(
            (cast("Entry", entry),),
            CAPABILITY,
        )
    )


class RaisingFixturePackage(Package):
    """Raise private details while constructing simulator state."""

    def build_fixture(self, profile_id: str, seed: int) -> SimulatorFixture:
        """Simulate a private fixture failure."""
        del profile_id, seed
        raise RuntimeError("private-fixture-secret")  # noqa: EM101


def test_fixture_seed_return_and_exceptions_fail_closed() -> None:
    """Private fixture generation enforces the T04 seed and T05 return contract."""
    registry = discover_profile_registry((Entry(Package()),), CAPABILITY)
    for seed in (cast("int", True), -1, MAX_SEED + 1):  # noqa: FBT003
        assert_invalid(
            lambda seed=seed: registry.build_fixture(
                "boundary-profile",
                seed,
                CAPABILITY,
            )
        )

    wrong_return = discover_profile_registry(
        (Entry(Package(fixture_result=object())),),
        CAPABILITY,
    )
    assert_invalid(
        lambda: wrong_return.build_fixture("boundary-profile", 1, CAPABILITY)
    )

    raising = discover_profile_registry(
        (Entry(RaisingFixturePackage()),),
        CAPABILITY,
    )
    assert_invalid(lambda: raising.build_fixture("boundary-profile", 1, CAPABILITY))


def test_agent_output_validator_rejects_wrong_boundary_types() -> None:
    """The sanitizer fails closed before dereferencing hostile objects."""
    assert_invalid(
        lambda: validate_agent_visible_page(
            cast("RenderedProfilePage", object()),
            private_profile_id="boundary-profile",
        )
    )
    assert_invalid(
        lambda: validate_agent_visible_page(
            RenderedProfilePage("<main>safe</main>", "main"),
            private_profile_id=cast("str", 1),
        )
    )
