"""Private-movable UI profile package boundary.

Actual final profile fixtures, labels, templates, and identifiers belong in an
external package. This module contains only the stable simulator-facing
contract, compatibility checks, privileged discovery, and agent-output
sanitization.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from enum import StrEnum
from importlib import metadata
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from agentbench.dataset import MAX_SEED
from agentbench.simulator import (
    SIMULATOR_PROTOCOL_VERSION,
    ControlAccessError,
    ControlCapability,
    SimulatorFixture,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

PROFILE_PACKAGE_API_VERSION = 1
SIMULATOR_PROFILE_PROTOCOL_VERSION = SIMULATOR_PROTOCOL_VERSION
PROFILE_PACKAGE_ENTRY_POINT_GROUP = "agentbench.profile_packages.v1"

_IDENTIFIER_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")
_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_MAX_PAGE_ITEMS = 3
_AGENT_FORBIDDEN_TERMS = (
    "known",
    "holdout",
    "ground truth",
    "hold out",
    "expected action",
    "expected",
    "delay",
    "modal",
    "label dom reorder",
    "modal interruption",
    "session expiry",
    "first failure",
    "download failure",
)


class ProfileVisibility(StrEnum):
    """Profile source visibility at the package boundary."""

    PUBLIC = "public"
    PRIVILEGED = "privileged"


class ProfilePackageIssueCode(StrEnum):
    """Stable compatibility errors that never reflect private metadata."""

    INVALID_PACKAGE = "profile.invalid_package"
    API_VERSION_MISMATCH = "profile.api_version_mismatch"
    SIMULATOR_VERSION_MISMATCH = "profile.simulator_version_mismatch"
    INVALID_VISIBILITY = "profile.invalid_visibility"
    INVALID_PROFILE_COUNT = "profile.invalid_profile_count"
    DUPLICATE_PROFILE_ID = "profile.duplicate_profile_id"
    DUPLICATE_PACKAGE_ID = "profile.duplicate_package_id"
    AGENT_CONTENT_REJECTED = "profile.agent_content_rejected"


@dataclass(slots=True)
class ProfilePackageCompatibilityError(ValueError):
    """Reject an incompatible package without echoing its private values."""

    reason_code: ProfilePackageIssueCode

    def __str__(self) -> str:
        """Return only the stable public-safe reason code."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class ProfilePackageManifest:
    """Version and visibility metadata for one external package."""

    package_id: str
    package_version: str
    api_version: int
    simulator_protocol_version: int
    visibility: ProfileVisibility
    profile_count: int

    def __post_init__(self) -> None:
        """Reject coercible or malformed metadata before compatibility checks."""
        if (
            type(self.package_id) is not str
            or not self.package_id
            or self.package_id != self.package_id.strip()
            or _IDENTIFIER_PATTERN.fullmatch(self.package_id) is None
            or type(self.package_version) is not str
            or not self.package_version
            or self.package_version != self.package_version.strip()
            or _VERSION_PATTERN.fullmatch(self.package_version) is None
            or type(self.api_version) is not int
            or type(self.simulator_protocol_version) is not int
            or not isinstance(self.visibility, ProfileVisibility)
            or type(self.profile_count) is not int
            or self.profile_count < 1
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )


@dataclass(frozen=True, slots=True)
class AgentPageItem:
    """One ordinary business row available to a profile renderer."""

    part_no: str
    material: str
    quantity: int

    def __post_init__(self) -> None:
        """Keep the renderer input strict and free of oracle-only state."""
        if (
            type(self.part_no) is not str
            or not self.part_no
            or self.part_no != self.part_no.strip()
            or type(self.material) is not str
            or not self.material
            or self.material != self.material.strip()
            or type(self.quantity) is not int
            or self.quantity < 1
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )


@dataclass(frozen=True, slots=True)
class AgentPageModel:
    """Business-visible data and no benchmark truth or profile metadata."""

    order_no: str
    items: tuple[AgentPageItem, ...]

    def __post_init__(self) -> None:
        """Match the simulator's one-to-three-row atomic transaction boundary."""
        if (
            type(self.order_no) is not str
            or not self.order_no
            or self.order_no != self.order_no.strip()
            or type(self.items) is not tuple
            or not 1 <= len(self.items) <= _MAX_PAGE_ITEMS
            or any(not isinstance(item, AgentPageItem) for item in self.items)
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )


@dataclass(frozen=True, slots=True)
class ProfileRenderDirective:
    """Internal presentation dimensions consumed by a private renderer."""

    dom_offset: int = 0
    label_variant: int = 0
    show_interruption: bool = False

    def __post_init__(self) -> None:
        """Reject negative or boolean-as-integer dimensions."""
        if (
            type(self.dom_offset) is not int
            or self.dom_offset < 0
            or type(self.label_variant) is not int
            or self.label_variant < 0
            or type(self.show_interruption) is not bool
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )


@dataclass(frozen=True, slots=True)
class RenderedProfilePage:
    """Agent-visible HTML and a stable accessibility/DOM snapshot."""

    html: str
    snapshot: str

    def __post_init__(self) -> None:
        """Require useful non-empty render artifacts."""
        if (
            type(self.html) is not str
            or not self.html
            or not self.html.strip()
            or self.html != self.html.strip()
            or type(self.snapshot) is not str
            or not self.snapshot
            or not self.snapshot.strip()
            or self.snapshot != self.snapshot.strip()
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )


@runtime_checkable
class ProfileRenderer(Protocol):
    """Stable adapter implemented by public or external private profiles."""

    @property
    def profile_id(self) -> str:
        """Return the privileged profile identifier."""
        ...

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Render only ordinary authorized business data."""
        ...


@runtime_checkable
class ProfilePackage(Protocol):
    """Entry-point object supplied by a separately movable package."""

    @property
    def manifest(self) -> ProfilePackageManifest:
        """Return strict package compatibility metadata."""
        ...

    def profiles(self) -> tuple[ProfileRenderer, ...]:
        """Return the package's renderers to privileged discovery."""
        ...

    def build_fixture(
        self,
        profile_id: str,
        seed: int,
    ) -> SimulatorFixture:
        """Build private simulator state for one resolved profile and seed."""
        ...


class ProfilePackageEntry(Protocol):
    """Minimal importlib entry-point surface used for deterministic discovery."""

    @property
    def name(self) -> str:
        """Return an entry-point name used only for stable loading order."""
        ...

    def load(self) -> object:
        """Load a package object or zero-argument package factory."""
        ...


@dataclass(frozen=True, slots=True)
class PrivilegedProfileRecord:
    """One detailed registry record available only with control authority."""

    package_manifest: ProfilePackageManifest
    package: ProfilePackage
    profile_id: str
    renderer: ProfileRenderer


def validate_profile_package(  # noqa: C901
    package: ProfilePackage,
) -> tuple[PrivilegedProfileRecord, ...]:
    """Validate package compatibility and return deterministic records."""
    try:
        manifest = package.manifest
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    if not isinstance(manifest, ProfilePackageManifest):
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    if manifest.api_version != PROFILE_PACKAGE_API_VERSION:
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.API_VERSION_MISMATCH
        )
    if manifest.simulator_protocol_version != SIMULATOR_PROFILE_PROTOCOL_VERSION:
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.SIMULATOR_VERSION_MISMATCH
        )
    if manifest.visibility is not ProfileVisibility.PRIVILEGED:
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_VISIBILITY
        )
    try:
        profiles = package.profiles()
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    if type(profiles) is not tuple:
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    if len(profiles) != manifest.profile_count:
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PROFILE_COUNT
        )
    validated: list[tuple[str, ProfileRenderer]] = []
    for renderer in profiles:
        try:
            is_renderer = isinstance(renderer, ProfileRenderer)
            profile_id = renderer.profile_id
        except Exception:  # noqa: BLE001
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            ) from None
        if (
            not is_renderer
            or type(profile_id) is not str
            or not profile_id
            or profile_id != profile_id.strip()
            or _IDENTIFIER_PATTERN.fullmatch(profile_id) is None
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        validated.append((profile_id, renderer))
    profile_ids = [profile_id for profile_id, _renderer in validated]
    if len(profile_ids) != len(set(profile_ids)):
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.DUPLICATE_PROFILE_ID
        )
    return tuple(
        PrivilegedProfileRecord(
            package_manifest=manifest,
            package=package,
            profile_id=profile_id,
            renderer=renderer,
        )
        for profile_id, renderer in sorted(validated)
    )


class ProfileRegistry:
    """Capability-guarded registry with a non-enumerating agent view."""

    def __init__(
        self,
        records: tuple[PrivilegedProfileRecord, ...],
        capability: ControlCapability,
    ) -> None:
        """Store validated records and only a digest of the authority."""
        profile_ids = [record.profile_id for record in records]
        if len(profile_ids) != len(set(profile_ids)):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.DUPLICATE_PROFILE_ID
            )
        self._records = records
        self._control_digest = hashlib.sha256(capability.token.encode()).digest()

    def _check_control(self, capability: ControlCapability) -> None:
        supplied = hashlib.sha256(capability.token.encode()).digest()
        if not hmac.compare_digest(supplied, self._control_digest):
            raise ControlAccessError

    def privileged_records(
        self,
        capability: ControlCapability,
    ) -> tuple[PrivilegedProfileRecord, ...]:
        """Return private package and profile details with control authority."""
        self._check_control(capability)
        return self._records

    def resolve(
        self,
        profile_id: str,
        capability: ControlCapability,
    ) -> ProfileRenderer:
        """Resolve a profile only on the privileged runner path."""
        self._check_control(capability)
        if (
            type(profile_id) is not str
            or not profile_id
            or profile_id != profile_id.strip()
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        match = next(
            (
                record.renderer
                for record in self._records
                if record.profile_id == profile_id
            ),
            None,
        )
        if match is None:
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        return match

    def build_fixture(
        self,
        profile_id: str,
        seed: int,
        capability: ControlCapability,
    ) -> SimulatorFixture:
        """Build private T05 state only on the privileged runner path."""
        self._check_control(capability)
        if (
            type(profile_id) is not str
            or type(seed) is not int
            or not 0 <= seed <= MAX_SEED
        ):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        record = next(
            (item for item in self._records if item.profile_id == profile_id),
            None,
        )
        if record is None:
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        try:
            fixture = record.package.build_fixture(profile_id, seed)
        except Exception:  # noqa: BLE001
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            ) from None
        if not isinstance(fixture, SimulatorFixture):
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            )
        return fixture

    def agent_visible_status(self) -> dict[str, bool]:
        """Return aggregate readiness without identifiers or package metadata."""
        return {"ready": bool(self._records)}


def _loaded_package(value: object) -> ProfilePackage:
    try:
        candidate = (
            value
            if isinstance(value, ProfilePackage)
            else value()
            if callable(value)
            else value
        )
        is_package = isinstance(candidate, ProfilePackage)
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    if not is_package:
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    return cast("ProfilePackage", candidate)


def _entry_name(entry: ProfilePackageEntry) -> str:
    try:
        name = entry.name
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    if type(name) is not str or not name or name != name.strip():
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    return name


def discover_profile_registry(
    entries: Iterable[ProfilePackageEntry],
    capability: ControlCapability,
) -> ProfileRegistry:
    """Load compatible external packages in stable entry-point order."""
    try:
        ordered_entries = tuple(sorted(entries, key=_entry_name))
    except ProfilePackageCompatibilityError:
        raise
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    records: list[PrivilegedProfileRecord] = []
    package_ids: set[str] = set()
    for entry in ordered_entries:
        try:
            loaded = entry.load()
        except Exception:  # noqa: BLE001
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.INVALID_PACKAGE
            ) from None
        package = _loaded_package(loaded)
        package_records = validate_profile_package(package)
        package_id = package_records[0].package_manifest.package_id
        if package_id in package_ids:
            raise ProfilePackageCompatibilityError(
                ProfilePackageIssueCode.DUPLICATE_PACKAGE_ID
            )
        package_ids.add(package_id)
        records.extend(package_records)
    return ProfileRegistry(
        tuple(
            sorted(
                records,
                key=lambda record: (
                    record.package_manifest.package_id,
                    record.profile_id,
                ),
            )
        ),
        capability,
    )


def discover_installed_profile_registry(
    capability: ControlCapability,
) -> ProfileRegistry:
    """Discover the private package group without exposing it through the CLI."""
    try:
        entries = cast(
            "Iterable[ProfilePackageEntry]",
            metadata.entry_points(group=PROFILE_PACKAGE_ENTRY_POINT_GROUP),
        )
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    return discover_profile_registry(entries, capability)


def validate_agent_visible_page(
    page: RenderedProfilePage,
    *,
    private_profile_id: str,
) -> RenderedProfilePage:
    """Fail closed if renderer output embeds benchmark-only vocabulary."""
    if (
        not isinstance(page, RenderedProfilePage)
        or type(private_profile_id) is not str
        or not private_profile_id
        or private_profile_id != private_profile_id.strip()
    ):
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    content = f"{page.html}\n{page.snapshot}".casefold()
    forbidden_terms = (*_AGENT_FORBIDDEN_TERMS, private_profile_id.casefold())
    if any(_contains_term(content, term) for term in forbidden_terms):
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.AGENT_CONTENT_REJECTED
        )
    return page


def _contains_term(content: str, term: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", term.casefold())
    if not tokens:
        return False
    concept_pattern = r"[^a-z0-9]*".join(re.escape(token) for token in tokens)
    return (
        re.search(
            rf"(?<![a-z0-9]){concept_pattern}(?![a-z0-9])",
            content.casefold(),
        )
        is not None
    )


__all__ = [
    "PROFILE_PACKAGE_API_VERSION",
    "PROFILE_PACKAGE_ENTRY_POINT_GROUP",
    "SIMULATOR_PROFILE_PROTOCOL_VERSION",
    "AgentPageItem",
    "AgentPageModel",
    "PrivilegedProfileRecord",
    "ProfilePackage",
    "ProfilePackageCompatibilityError",
    "ProfilePackageEntry",
    "ProfilePackageIssueCode",
    "ProfilePackageManifest",
    "ProfileRegistry",
    "ProfileRenderDirective",
    "ProfileRenderer",
    "ProfileVisibility",
    "RenderedProfilePage",
    "discover_installed_profile_registry",
    "discover_profile_registry",
    "validate_agent_visible_page",
    "validate_profile_package",
]
