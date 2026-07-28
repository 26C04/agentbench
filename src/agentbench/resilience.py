"""Seeded resilience plans, runtime effects, evidence, and reset."""

from __future__ import annotations

import hashlib
import hmac
import threading
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from agentbench.dataset import MAX_SEED
from agentbench.profile_packages import (
    AgentPageModel,
    ProfilePackageCompatibilityError,
    ProfilePackageIssueCode,
    ProfileRenderDirective,
    ProfileRenderer,
    RenderedProfilePage,
    validate_agent_visible_page,
)
from agentbench.simulator import ControlAccessError, ControlCapability

if TYPE_CHECKING:
    from collections.abc import Iterable


class SuiteMode(StrEnum):
    """Separately addressable nominal and adversity suites."""

    STANDARD = "standard"
    RESILIENCE = "resilience"


class PerturbationKind(StrEnum):
    """Privileged names for declared deterministic adversity dimensions."""

    DELAY = "delay"
    MODAL_INTERRUPTION = "modal_interruption"
    LABEL_DOM_REORDER = "label_dom_reorder"
    SESSION_EXPIRY = "session_expiry"
    FIRST_FAILURE = "first_failure"
    DOWNLOAD_FAILURE = "download_failure"


class RuntimeEvent(StrEnum):
    """Internal interaction classes on which adversity can trigger."""

    PAGE_RENDER = "page_render"
    DATA_REQUEST = "data_request"
    ACTION = "action"
    DOWNLOAD = "download"


class ResilienceIssueCode(StrEnum):
    """Stable configuration errors."""

    INVALID_SEED = "resilience.invalid_seed"
    INVALID_DECLARATION = "resilience.invalid_declaration"
    DUPLICATE_DIMENSION = "resilience.duplicate_dimension"
    DUPLICATE_ORDER = "resilience.duplicate_order"


@dataclass(slots=True)
class ResilienceConfigurationError(ValueError):
    """Reject invalid plans without reflecting their supplied values."""

    reason_code: ResilienceIssueCode

    def __str__(self) -> str:
        """Return only the stable reason code."""
        return self.reason_code.value


@dataclass(frozen=True, slots=True)
class PerturbationDeclaration:
    """One explicitly allowed seed-varying dimension."""

    kind: PerturbationKind
    order: int
    event: RuntimeEvent
    selection_modulus: int = 4
    selected_slots: int = 3

    def __post_init__(self) -> None:
        """Validate order and deterministic selection ratio."""
        if (
            not isinstance(self.kind, PerturbationKind)
            or type(self.order) is not int
            or self.order < 0
            or not isinstance(self.event, RuntimeEvent)
            or type(self.selection_modulus) is not int
            or self.selection_modulus < 1
            or type(self.selected_slots) is not int
            or not 0 <= self.selected_slots <= self.selection_modulus
        ):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)


DEFAULT_PERTURBATIONS: Final[tuple[PerturbationDeclaration, ...]] = (
    PerturbationDeclaration(
        PerturbationKind.DELAY,
        10,
        RuntimeEvent.DATA_REQUEST,
    ),
    PerturbationDeclaration(
        PerturbationKind.MODAL_INTERRUPTION,
        20,
        RuntimeEvent.PAGE_RENDER,
    ),
    PerturbationDeclaration(
        PerturbationKind.LABEL_DOM_REORDER,
        30,
        RuntimeEvent.PAGE_RENDER,
    ),
    PerturbationDeclaration(
        PerturbationKind.SESSION_EXPIRY,
        40,
        RuntimeEvent.DATA_REQUEST,
    ),
    PerturbationDeclaration(
        PerturbationKind.FIRST_FAILURE,
        50,
        RuntimeEvent.ACTION,
    ),
    PerturbationDeclaration(
        PerturbationKind.DOWNLOAD_FAILURE,
        60,
        RuntimeEvent.DOWNLOAD,
    ),
)


@dataclass(frozen=True, slots=True)
class PerturbationApplication:
    """One selected dimension and its derived private parameters."""

    kind: PerturbationKind
    order: int
    event: RuntimeEvent
    trigger_index: int
    parameters: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        """Reject malformed or non-canonical applications."""
        if (
            not isinstance(self.kind, PerturbationKind)
            or type(self.order) is not int
            or self.order < 0
            or not isinstance(self.event, RuntimeEvent)
            or type(self.trigger_index) is not int
            or self.trigger_index < 1
            or type(self.parameters) is not tuple
            or any(not _valid_parameter(item) for item in self.parameters)
        ):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        names = tuple(name for name, _value in self.parameters)
        if len(names) != len(set(names)) or self.parameters != tuple(
            sorted(self.parameters, key=lambda item: item[0])
        ):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)

    def parameter(self, name: str, *, default: int = 0) -> int:
        """Read one derived integer parameter."""
        if (
            type(name) is not str
            or not name
            or name != name.strip()
            or type(default) is not int
            or default < 0
        ):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        return dict(self.parameters).get(name, default)


def _valid_parameter(value: object) -> bool:
    return (
        type(value) is tuple
        and len(value) == 2  # noqa: PLR2004
        and type(value[0]) is str
        and bool(value[0])
        and value[0] == value[0].strip()
        and type(value[1]) is int
        and value[1] >= 0
    )


@dataclass(frozen=True, slots=True)
class ResiliencePlan:
    """An immutable standard or resilience episode plan."""

    suite: SuiteMode
    seed: int
    applications: tuple[PerturbationApplication, ...]

    def __post_init__(self) -> None:
        """Ensure suite separation and stable application order."""
        _validate_seed(self.seed)
        if (
            not isinstance(self.suite, SuiteMode)
            or type(self.applications) is not tuple
            or any(
                not isinstance(application, PerturbationApplication)
                for application in self.applications
            )
        ):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        if self.suite is SuiteMode.STANDARD and self.applications:
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        expected = tuple(
            sorted(self.applications, key=lambda item: (item.order, item.kind.value))
        )
        if self.applications != expected:
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        kinds = tuple(item.kind for item in self.applications)
        orders = tuple(item.order for item in self.applications)
        if len(kinds) != len(set(kinds)):
            raise ResilienceConfigurationError(ResilienceIssueCode.DUPLICATE_DIMENSION)
        if len(orders) != len(set(orders)):
            raise ResilienceConfigurationError(ResilienceIssueCode.DUPLICATE_ORDER)


@dataclass(frozen=True, slots=True)
class ResilienceEffects:
    """Internal effects consumed by render and HTTP adapters."""

    delay_ms: int = 0
    show_interruption: bool = False
    dom_offset: int = 0
    label_variant: int = 0
    expire_session: bool = False
    fail_request: bool = False
    fail_download: bool = False
    applied_order: tuple[PerturbationKind, ...] = ()


@dataclass(frozen=True, slots=True)
class AppliedPerturbationEvidence:
    """Privileged evidence for one effect that actually triggered."""

    sequence: int
    interaction_index: int
    event: RuntimeEvent
    kind: PerturbationKind
    parameters: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class PrivilegedResilienceEvidence:
    """Full selected and applied details for the runner evidence channel."""

    suite: SuiteMode
    seed: int
    planned: tuple[PerturbationApplication, ...]
    applied: tuple[AppliedPerturbationEvidence, ...]


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_SEED)


def _dimension_digest(seed: int, kind: PerturbationKind) -> bytes:
    digest = hashlib.sha256(b"agentbench-resilience-v1\0")
    digest.update(seed.to_bytes(8, "big"))
    encoded = kind.value.encode()
    digest.update(len(encoded).to_bytes(2, "big"))
    digest.update(encoded)
    return digest.digest()


def _derived_application(
    declaration: PerturbationDeclaration,
    digest: bytes,
) -> PerturbationApplication:
    trigger_index = 1 + digest[1] % 3
    parameters: tuple[tuple[str, int], ...]
    match declaration.kind:
        case PerturbationKind.DELAY:
            parameters = (("delay_ms", 150 + int.from_bytes(digest[2:4]) % 851),)
        case PerturbationKind.MODAL_INTERRUPTION:
            trigger_index = 1
            parameters = (("dialog_variant", 1 + digest[2] % 3),)
        case PerturbationKind.LABEL_DOM_REORDER:
            trigger_index = 1
            parameters = (
                ("dom_offset", 1 + digest[2] % 3),
                ("label_variant", 1 + digest[3] % 3),
            )
        case PerturbationKind.SESSION_EXPIRY:
            parameters = ()
        case PerturbationKind.FIRST_FAILURE:
            trigger_index = 1
            parameters = (("failure_variant", 1 + digest[2] % 2),)
        case PerturbationKind.DOWNLOAD_FAILURE:
            trigger_index = 1
            parameters = (("failure_variant", 1 + digest[2] % 2),)
        case _:
            raise AssertionError
    return PerturbationApplication(
        kind=declaration.kind,
        order=declaration.order,
        event=declaration.event,
        trigger_index=trigger_index,
        parameters=parameters,
    )


def derive_resilience_plan(
    *,
    seed: int,
    suite: SuiteMode,
    declarations: Iterable[PerturbationDeclaration] = DEFAULT_PERTURBATIONS,
) -> ResiliencePlan:
    """Select and parameterize only explicitly declared dimensions."""
    _validate_seed(seed)
    if not isinstance(suite, SuiteMode):
        raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
    if suite is SuiteMode.STANDARD:
        return ResiliencePlan(suite=suite, seed=seed, applications=())
    try:
        declared = tuple(declarations)
    except Exception:  # noqa: BLE001
        raise ResilienceConfigurationError(
            ResilienceIssueCode.INVALID_DECLARATION
        ) from None
    if any(not isinstance(item, PerturbationDeclaration) for item in declared):
        raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
    ordered = tuple(sorted(declared, key=lambda item: (item.order, item.kind.value)))
    kinds = [item.kind for item in ordered]
    orders = [item.order for item in ordered]
    if len(kinds) != len(set(kinds)):
        raise ResilienceConfigurationError(ResilienceIssueCode.DUPLICATE_DIMENSION)
    if len(orders) != len(set(orders)):
        raise ResilienceConfigurationError(ResilienceIssueCode.DUPLICATE_ORDER)
    applications: list[PerturbationApplication] = []
    for declaration in ordered:
        digest = _dimension_digest(seed, declaration.kind)
        if digest[0] % declaration.selection_modulus >= declaration.selected_slots:
            continue
        applications.append(_derived_application(declaration, digest))
    return ResiliencePlan(
        suite=suite,
        seed=seed,
        applications=tuple(applications),
    )


class ResilienceRuntime:
    """Thread-safe one-shot effect application with privileged evidence."""

    def __init__(
        self,
        plan: ResiliencePlan,
        capability: ControlCapability,
    ) -> None:
        """Bind an immutable plan to one control authority."""
        if not isinstance(plan, ResiliencePlan):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        self._plan = plan
        self._control_digest = hashlib.sha256(capability.token.encode()).digest()
        self._lock = threading.RLock()
        self._counts: dict[RuntimeEvent, int]
        self._applied: set[PerturbationKind]
        self._evidence: list[AppliedPerturbationEvidence]
        self._interaction_index: int
        self._reset_unchecked()

    @property
    def suite(self) -> SuiteMode:
        """Expose only the separately addressable suite identity."""
        return self._plan.suite

    def agent_visible_metadata(self) -> dict[str, str]:
        """Expose suite separation without adversity details."""
        return {"suite": self._plan.suite.value}

    def _check_control(self, capability: ControlCapability) -> None:
        supplied = hashlib.sha256(capability.token.encode()).digest()
        if not hmac.compare_digest(supplied, self._control_digest):
            raise ControlAccessError

    def _reset_unchecked(self) -> None:
        self._counts = dict.fromkeys(RuntimeEvent, 0)
        self._applied = set()
        self._evidence = []
        self._interaction_index = 0

    def reset(self, capability: ControlCapability) -> None:
        """Clear every prior trigger and evidence record."""
        with self._lock:
            self._check_control(capability)
            self._reset_unchecked()

    def privileged_evidence(
        self,
        capability: ControlCapability,
    ) -> PrivilegedResilienceEvidence:
        """Return detailed plan/application evidence with control authority."""
        with self._lock:
            self._check_control(capability)
            return PrivilegedResilienceEvidence(
                suite=self._plan.suite,
                seed=self._plan.seed,
                planned=self._plan.applications,
                applied=tuple(self._evidence),
            )

    def apply(self, event: RuntimeEvent) -> ResilienceEffects:
        """Apply every due dimension once in deterministic declaration order."""
        if not isinstance(event, RuntimeEvent):
            raise ResilienceConfigurationError(ResilienceIssueCode.INVALID_DECLARATION)
        with self._lock:
            self._interaction_index += 1
            self._counts[event] += 1
            occurrence = self._counts[event]
            due = tuple(
                application
                for application in self._plan.applications
                if application.kind not in self._applied
                and application.event is event
                and application.trigger_index == occurrence
            )
            for application in due:
                self._applied.add(application.kind)
                self._evidence.append(
                    AppliedPerturbationEvidence(
                        sequence=len(self._evidence) + 1,
                        interaction_index=self._interaction_index,
                        event=event,
                        kind=application.kind,
                        parameters=application.parameters,
                    )
                )
            return _effects_for(due)


def _effects_for(
    applications: tuple[PerturbationApplication, ...],
) -> ResilienceEffects:
    delay_ms = 0
    show_interruption = False
    dom_offset = 0
    label_variant = 0
    expire_session = False
    fail_request = False
    fail_download = False
    for application in applications:
        match application.kind:
            case PerturbationKind.DELAY:
                delay_ms = application.parameter("delay_ms")
            case PerturbationKind.MODAL_INTERRUPTION:
                show_interruption = True
            case PerturbationKind.LABEL_DOM_REORDER:
                dom_offset = application.parameter("dom_offset")
                label_variant = application.parameter("label_variant")
            case PerturbationKind.SESSION_EXPIRY:
                expire_session = True
            case PerturbationKind.FIRST_FAILURE:
                fail_request = True
            case PerturbationKind.DOWNLOAD_FAILURE:
                fail_download = True
            case _:
                raise AssertionError
    return ResilienceEffects(
        delay_ms=delay_ms,
        show_interruption=show_interruption,
        dom_offset=dom_offset,
        label_variant=label_variant,
        expire_session=expire_session,
        fail_request=fail_request,
        fail_download=fail_download,
        applied_order=tuple(application.kind for application in applications),
    )


def render_resilient_page(
    renderer: ProfileRenderer,
    model: AgentPageModel,
    runtime: ResilienceRuntime,
) -> RenderedProfilePage:
    """Render private profile UI while keeping control metadata out of output."""
    try:
        is_renderer = isinstance(renderer, ProfileRenderer)
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    if (
        not is_renderer
        or not isinstance(model, AgentPageModel)
        or not isinstance(runtime, ResilienceRuntime)
    ):
        raise ProfilePackageCompatibilityError(ProfilePackageIssueCode.INVALID_PACKAGE)
    effects = runtime.apply(RuntimeEvent.PAGE_RENDER)
    try:
        profile_id = renderer.profile_id
        page = renderer.render(
            model,
            ProfileRenderDirective(
                dom_offset=effects.dom_offset,
                label_variant=effects.label_variant,
                show_interruption=effects.show_interruption,
            ),
        )
    except Exception:  # noqa: BLE001
        raise ProfilePackageCompatibilityError(
            ProfilePackageIssueCode.INVALID_PACKAGE
        ) from None
    return validate_agent_visible_page(page, private_profile_id=profile_id)


__all__ = [
    "DEFAULT_PERTURBATIONS",
    "AppliedPerturbationEvidence",
    "PerturbationApplication",
    "PerturbationDeclaration",
    "PerturbationKind",
    "PrivilegedResilienceEvidence",
    "ResilienceConfigurationError",
    "ResilienceEffects",
    "ResilienceIssueCode",
    "ResiliencePlan",
    "ResilienceRuntime",
    "RuntimeEvent",
    "SuiteMode",
    "derive_resilience_plan",
    "render_resilient_page",
]
