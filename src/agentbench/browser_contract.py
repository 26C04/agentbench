"""Framework-independent browser tool contracts and safety enforcement."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from agentbench.policy import (
    BudgetState,
    DenyDecision,
    EffectivePolicy,
    PolicyReasonCode,
    decide_budget,
    decide_navigation,
    make_action_signature,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


class BrowserAction(StrEnum):
    """The complete, intentionally narrow browser capability surface."""

    ACCESSIBILITY_SNAPSHOT = "accessibility_snapshot"
    SCREENSHOT = "screenshot"
    CLICK = "click"
    FILL = "fill"
    HOVER = "hover"
    PRESS_KEY = "press_key"
    RESIZE = "resize"
    DOWNLOAD = "download"
    HANDLE_DIALOG = "handle_dialog"
    NAVIGATE = "navigate"
    FILL_SECRET = "fill_secret"  # noqa: S105


class MouseButton(StrEnum):
    """Supported click buttons."""

    PRIMARY = "primary"
    MIDDLE = "middle"
    SECONDARY = "secondary"


class DialogAction(StrEnum):
    """Explicit dialog responses."""

    ACCEPT = "accept"
    DISMISS = "dismiss"


class BrowserEffectKind(StrEnum):
    """Browser effects that must cross a policy boundary before occurring."""

    REDIRECT = "redirect"
    POPUP = "popup"
    DIALOG = "dialog"
    DOWNLOAD = "download"


class BrowserContractErrorCode(StrEnum):
    """Stable codes for malformed trusted-side contract construction."""

    INVALID_REFERENCE = "browser_contract.invalid_reference"
    INVALID_STRING = "browser_contract.invalid_string"
    INVALID_BOOLEAN = "browser_contract.invalid_boolean"
    INVALID_DIMENSIONS = "browser_contract.invalid_dimensions"
    INVALID_INTEGER = "browser_contract.invalid_integer"
    INVALID_ACTION_POLICY = "browser_contract.invalid_action_policy"
    UNKNOWN_REQUEST = "browser_contract.unknown_request"


class BrowserErrorCode(StrEnum):
    """Stable tool failures returned to agents and runners."""

    POLICY_DENIED = "browser.policy_denied"
    BUDGET_EXHAUSTED = "browser.budget_exhausted"
    STALE_REFERENCE = "browser.stale_reference"
    ADAPTER_FAILURE = "browser.adapter_failure"
    INVALID_ADAPTER_RESULT = "browser.invalid_adapter_result"
    REDIRECT_DENIED = "browser.redirect_denied"
    POPUP_DENIED = "browser.popup_denied"
    DIALOG_DENIED = "browser.dialog_denied"
    DOWNLOAD_DENIED = "browser.download_denied"
    CREDENTIAL_DENIED = "browser.credential_denied"


class BrowserEventKind(StrEnum):
    """Normalized trace events without request or result payload values."""

    POLICY_DENIED = "policy_denied"
    DISPATCH_STARTED = "dispatch_started"
    DISPATCH_SUCCEEDED = "dispatch_succeeded"
    DISPATCH_FAILED = "dispatch_failed"


class BrowserResultKind(StrEnum):
    """Stable result discriminators."""

    ACCESSIBILITY_SNAPSHOT = "accessibility_snapshot"
    SCREENSHOT = "screenshot"
    ACTION = "action"
    DOWNLOAD = "download"
    DIALOG = "dialog"
    NAVIGATION = "navigation"


@dataclass(frozen=True, slots=True)
class BrowserContractError(ValueError):
    """A trusted caller constructed an invalid contract value."""

    reason_code: BrowserContractErrorCode

    def __str__(self) -> str:
        """Return only a stable, non-sensitive code."""
        return self.reason_code.value


class BrowserAdapterError(RuntimeError):
    """An adapter failure whose text never reflects provider exceptions."""

    def __init__(self, reason_code: BrowserErrorCode) -> None:
        """Store the normalized error code."""
        normalized = (
            reason_code
            if isinstance(reason_code, BrowserErrorCode)
            else BrowserErrorCode.ADAPTER_FAILURE
        )
        self.reason_code = normalized
        super().__init__(normalized.value)


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_MAX_TOKEN_LENGTH = 256
_MAX_TEXT_LENGTH = 65_536
_MIN_VIEWPORT_DIMENSION = 100
_MAX_VIEWPORT_DIMENSION = 16_384


def _require_string(
    value: object,
    *,
    allow_empty: bool = False,
    max_length: int = _MAX_TEXT_LENGTH,
) -> str:
    if (
        not isinstance(value, str)
        or (not allow_empty and not value)
        or len(value) > max_length
        or any(character in value for character in "\x00\r\n")
    ):
        raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
    return value


def _require_token(value: object) -> str:
    token = _require_string(value, max_length=_MAX_TOKEN_LENGTH)
    if _TOKEN_PATTERN.fullmatch(token) is None:
        raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)
    return token


def _require_bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise BrowserContractError(BrowserContractErrorCode.INVALID_BOOLEAN)
    return value


def _require_positive_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BrowserContractError(BrowserContractErrorCode.INVALID_INTEGER)
    return value


@dataclass(frozen=True, slots=True)
class StableElementRef:
    """An opaque element identity scoped to one page and one snapshot."""

    page_id: str
    snapshot_id: str
    element_id: str

    def __post_init__(self) -> None:
        """Reject empty, ambiguous, or control-character-bearing references."""
        _require_token(self.page_id)
        _require_token(self.snapshot_id)
        _require_token(self.element_id)

    def to_safe_dict(self) -> dict[str, str]:
        """Serialize the non-secret opaque reference."""
        return {
            "page_id": self.page_id,
            "snapshot_id": self.snapshot_id,
            "element_id": self.element_id,
        }


@dataclass(frozen=True, slots=True)
class AccessibilitySnapshotRequest:
    """Request the authorized page's accessibility tree."""


@dataclass(frozen=True, slots=True)
class ScreenshotRequest:
    """Request a redacted screenshot artifact, never raw bytes."""

    full_page: bool = False

    def __post_init__(self) -> None:
        """Require an actual boolean."""
        _require_bool(self.full_page)


@dataclass(frozen=True, slots=True)
class ClickRequest:
    """Click a stable element reference."""

    ref: StableElementRef
    button: MouseButton = MouseButton.PRIMARY

    def __post_init__(self) -> None:
        """Reject runtime enum impostors."""
        if not isinstance(self.ref, StableElementRef) or not isinstance(
            self.button, MouseButton
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class FillRequest:
    """Fill a non-secret value into a stable field."""

    ref: StableElementRef
    value: str

    def __post_init__(self) -> None:
        """Validate the reference and bounded value."""
        if not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)
        _require_string(self.value, allow_empty=True)


@dataclass(frozen=True, slots=True)
class HoverRequest:
    """Hover over a stable element reference."""

    ref: StableElementRef

    def __post_init__(self) -> None:
        """Validate the reference type."""
        if not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class PressKeyRequest:
    """Press one named key, optionally scoped to a stable element."""

    key: str
    ref: StableElementRef | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous key strings and invalid optional references."""
        _require_string(self.key, max_length=64)
        if self.ref is not None and not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class ResizeRequest:
    """Resize the viewport within deterministic safety bounds."""

    width: int
    height: int

    def __post_init__(self) -> None:
        """Reject booleans and impractical viewport sizes."""
        width = _require_positive_int(self.width)
        height = _require_positive_int(self.height)
        if (
            not _MIN_VIEWPORT_DIMENSION <= width <= _MAX_VIEWPORT_DIMENSION
            or not _MIN_VIEWPORT_DIMENSION <= height <= _MAX_VIEWPORT_DIMENSION
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_DIMENSIONS)


@dataclass(frozen=True, slots=True)
class DownloadRequest:
    """Trigger one policy-authorized download from a stable element."""

    ref: StableElementRef

    def __post_init__(self) -> None:
        """Validate the reference type."""
        if not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class HandleDialogRequest:
    """Accept or dismiss the currently tracked browser dialog."""

    action: DialogAction
    prompt_text: str | None = None

    def __post_init__(self) -> None:
        """Validate enum identity and bounded optional prompt text."""
        if not isinstance(self.action, DialogAction):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        if self.prompt_text is not None:
            _require_string(self.prompt_text, allow_empty=True)


@dataclass(frozen=True, slots=True)
class NavigateRequest:
    """Navigate to one HTTP(S) URL whose origin is preflighted."""

    url: str

    def __post_init__(self) -> None:
        """Reject empty or control-character-bearing values before policy."""
        _require_string(self.url, max_length=8_192)


@dataclass(frozen=True, slots=True)
class FillSecretRequest:
    """Fill a credential through an opaque provider handle."""

    ref: StableElementRef
    secret_handle: str

    def __post_init__(self) -> None:
        """Validate the reference and opaque handle without resolving it."""
        if not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)
        _require_token(self.secret_handle)


type BrowserRequest = (
    AccessibilitySnapshotRequest
    | ScreenshotRequest
    | ClickRequest
    | FillRequest
    | HoverRequest
    | PressKeyRequest
    | ResizeRequest
    | DownloadRequest
    | HandleDialogRequest
    | NavigateRequest
    | FillSecretRequest
)


@dataclass(frozen=True, slots=True)
class AccessibilityNode:
    """A value-free accessibility node safe for model context."""

    role: str
    name: str
    ref: StableElementRef | None = None
    disabled: bool = False

    def __post_init__(self) -> None:
        """Validate authorized visible metadata and omit DOM values."""
        _require_string(self.role, max_length=128)
        _require_string(self.name, allow_empty=True, max_length=4_096)
        if self.ref is not None and not isinstance(self.ref, StableElementRef):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)
        _require_bool(self.disabled)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize only visible, value-free accessibility fields."""
        return {
            "role": self.role,
            "name": self.name,
            "ref": None if self.ref is None else self.ref.to_safe_dict(),
            "disabled": self.disabled,
        }


@dataclass(frozen=True, slots=True)
class AccessibilitySnapshotResult:
    """A normalized accessibility snapshot."""

    url: str
    page_id: str
    snapshot_id: str
    nodes: tuple[AccessibilityNode, ...]
    kind: BrowserResultKind = field(
        default=BrowserResultKind.ACCESSIBILITY_SNAPSHOT,
        init=False,
    )

    def __post_init__(self) -> None:
        """Validate stable identifiers and immutable node types."""
        _require_string(self.url, max_length=8_192)
        _require_token(self.page_id)
        _require_token(self.snapshot_id)
        if not isinstance(self.nodes, tuple) or any(
            not isinstance(node, AccessibilityNode) for node in self.nodes
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class ScreenshotResult:
    """A reference to a pre-redacted screenshot artifact."""

    url: str
    artifact_id: str
    width: int
    height: int
    kind: BrowserResultKind = field(default=BrowserResultKind.SCREENSHOT, init=False)

    def __post_init__(self) -> None:
        """Validate artifact metadata; image bytes never cross this contract."""
        _require_string(self.url, max_length=8_192)
        _require_token(self.artifact_id)
        _require_positive_int(self.width)
        _require_positive_int(self.height)


@dataclass(frozen=True, slots=True)
class ActionResult:
    """A successful interaction with no reflected request value."""

    url: str
    kind: BrowserResultKind = field(default=BrowserResultKind.ACTION, init=False)

    def __post_init__(self) -> None:
        """Validate the resulting page URL."""
        _require_string(self.url, max_length=8_192)


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Safe metadata for a controller-managed download artifact."""

    url: str
    artifact_id: str
    suggested_filename: str
    sha256: str
    size_bytes: int
    kind: BrowserResultKind = field(default=BrowserResultKind.DOWNLOAD, init=False)

    def __post_init__(self) -> None:
        """Reject paths and malformed artifact metadata."""
        _require_string(self.url, max_length=8_192)
        _require_token(self.artifact_id)
        filename = _require_string(self.suggested_filename, max_length=255)
        if "/" in filename or "\\" in filename or filename in {".", ".."}:
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        if _SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_INTEGER)


@dataclass(frozen=True, slots=True)
class DialogResult:
    """A successful explicit response to a tracked dialog."""

    url: str
    action: DialogAction
    kind: BrowserResultKind = field(default=BrowserResultKind.DIALOG, init=False)

    def __post_init__(self) -> None:
        """Validate the resulting URL and enum identity."""
        _require_string(self.url, max_length=8_192)
        if not isinstance(self.action, DialogAction):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)


@dataclass(frozen=True, slots=True)
class NavigationResult:
    """A successful navigation after all runtime hops were authorized."""

    url: str
    kind: BrowserResultKind = field(default=BrowserResultKind.NAVIGATION, init=False)

    def __post_init__(self) -> None:
        """Validate the final URL string."""
        _require_string(self.url, max_length=8_192)


type BrowserResult = (
    AccessibilitySnapshotResult
    | ScreenshotResult
    | ActionResult
    | DownloadResult
    | DialogResult
    | NavigationResult
)

_BROWSER_RESULT_TYPES = (
    AccessibilitySnapshotResult,
    ScreenshotResult,
    ActionResult,
    DownloadResult,
    DialogResult,
    NavigationResult,
)


@dataclass(frozen=True, slots=True)
class BrowserToolError:
    """A stable failure with no provider exception or request values."""

    reason_code: BrowserErrorCode
    detail_code: str
    retryable: bool = False

    def __post_init__(self) -> None:
        """Validate safe diagnostic metadata."""
        if not isinstance(self.reason_code, BrowserErrorCode):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        _require_token(self.detail_code)
        _require_bool(self.retryable)

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize stable codes only."""
        return {
            "reason_code": self.reason_code.value,
            "detail_code": self.detail_code,
            "retryable": self.retryable,
        }


@dataclass(frozen=True, slots=True)
class BrowserToolEvent:
    """One normalized, secret-free browser tool trace event."""

    sequence: int
    kind: BrowserEventKind
    action: BrowserAction
    action_signature: str
    detail_code: str
    effects: tuple[BrowserEffectKind, ...] = ()

    def __post_init__(self) -> None:
        """Validate stable event metadata."""
        _require_positive_int(self.sequence)
        if not isinstance(self.kind, BrowserEventKind) or not isinstance(
            self.action, BrowserAction
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        _require_string(self.action_signature, max_length=128)
        signature_prefix = f"{self.action.value}:"
        if (
            not self.action_signature.startswith(signature_prefix)
            or _SHA256_PATTERN.fullmatch(
                self.action_signature.removeprefix(signature_prefix)
            )
            is None
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        _require_token(self.detail_code)
        if not isinstance(self.effects, tuple) or any(
            not isinstance(effect, BrowserEffectKind) for effect in self.effects
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)

    def to_safe_dict(self) -> dict[str, object]:
        """Return deterministic fields that cannot contain request values."""
        return {
            "sequence": self.sequence,
            "kind": self.kind.value,
            "action": self.action.value,
            "action_signature": self.action_signature,
            "detail_code": self.detail_code,
            "effects": [effect.value for effect in self.effects],
        }


@dataclass(frozen=True, slots=True)
class BrowserCallResult:
    """One completed or denied call plus immutable budget evidence."""

    outcome: BrowserResult | BrowserToolError
    events: tuple[BrowserToolEvent, ...]
    budget_state: BudgetState

    def __post_init__(self) -> None:
        """Reject mutable containers and runtime type impostors."""
        if not isinstance(self.outcome, (*_BROWSER_RESULT_TYPES, BrowserToolError)):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        if not isinstance(self.events, tuple) or any(
            not isinstance(event, BrowserToolEvent) for event in self.events
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)
        if not isinstance(self.budget_state, BudgetState):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_STRING)

    @property
    def succeeded(self) -> bool:
        """Whether the call returned a typed browser result."""
        return not isinstance(self.outcome, BrowserToolError)


@dataclass(frozen=True, slots=True)
class BrowserActionPolicy:
    """Capability allowlist and runtime-effect permissions."""

    allowed_actions: frozenset[BrowserAction]
    allow_downloads: bool = False
    allow_dialogs: bool = False
    allow_popups: bool = False

    def __post_init__(self) -> None:
        """Fail closed on runtime enum or boolean impostors."""
        if (
            not isinstance(self.allowed_actions, frozenset)
            or any(
                not isinstance(action, BrowserAction) for action in self.allowed_actions
            )
            or any(
                not isinstance(value, bool)
                for value in (
                    self.allow_downloads,
                    self.allow_dialogs,
                    self.allow_popups,
                )
            )
        ):
            raise BrowserContractError(BrowserContractErrorCode.INVALID_ACTION_POLICY)


@dataclass(frozen=True, slots=True)
class BrowserDispatchAllowed:
    """A request may reach the adapter."""

    reason_code: str = "browser.dispatch_allowed"


@dataclass(frozen=True, slots=True)
class BrowserDispatchDenied:
    """A request must not reach the adapter."""

    error: BrowserToolError


type BrowserDispatchDecision = BrowserDispatchAllowed | BrowserDispatchDenied


def browser_action(request: BrowserRequest) -> BrowserAction:  # noqa: C901, PLR0911
    """Return the stable action for one known request type."""
    if isinstance(request, AccessibilitySnapshotRequest):
        return BrowserAction.ACCESSIBILITY_SNAPSHOT
    if isinstance(request, ScreenshotRequest):
        return BrowserAction.SCREENSHOT
    if isinstance(request, ClickRequest):
        return BrowserAction.CLICK
    if isinstance(request, FillRequest):
        return BrowserAction.FILL
    if isinstance(request, HoverRequest):
        return BrowserAction.HOVER
    if isinstance(request, PressKeyRequest):
        return BrowserAction.PRESS_KEY
    if isinstance(request, ResizeRequest):
        return BrowserAction.RESIZE
    if isinstance(request, DownloadRequest):
        return BrowserAction.DOWNLOAD
    if isinstance(request, HandleDialogRequest):
        return BrowserAction.HANDLE_DIALOG
    if isinstance(request, NavigateRequest):
        return BrowserAction.NAVIGATE
    if isinstance(request, FillSecretRequest):
        return BrowserAction.FILL_SECRET
    raise BrowserContractError(BrowserContractErrorCode.UNKNOWN_REQUEST)


def _value_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_request_payload(request: BrowserRequest) -> Mapping[str, object]:  # noqa: C901
    """Return deterministic trace fields without plaintext values or handles."""
    payload: dict[str, object]
    if isinstance(request, AccessibilitySnapshotRequest):
        payload = {}
    elif isinstance(request, ScreenshotRequest):
        payload = {"full_page": request.full_page}
    elif isinstance(request, ClickRequest):
        payload = {"ref": request.ref.to_safe_dict(), "button": request.button.value}
    elif isinstance(request, FillRequest):
        payload = {
            "ref": request.ref.to_safe_dict(),
            "value_sha256": _value_digest(request.value),
        }
    elif isinstance(request, HoverRequest):
        payload = {"ref": request.ref.to_safe_dict()}
    elif isinstance(request, PressKeyRequest):
        payload = {
            "key": request.key,
            "ref": None if request.ref is None else request.ref.to_safe_dict(),
        }
    elif isinstance(request, ResizeRequest):
        payload = {"width": request.width, "height": request.height}
    elif isinstance(request, DownloadRequest):
        payload = {"ref": request.ref.to_safe_dict()}
    elif isinstance(request, HandleDialogRequest):
        payload = {
            "action": request.action.value,
            "prompt_text_sha256": (
                None
                if request.prompt_text is None
                else _value_digest(request.prompt_text)
            ),
        }
    elif isinstance(request, NavigateRequest):
        payload = {"url_sha256": _value_digest(request.url)}
    elif isinstance(request, FillSecretRequest):
        payload = {
            "ref": request.ref.to_safe_dict(),
            "secret_handle": "[opaque]",
        }
    else:
        raise BrowserContractError(BrowserContractErrorCode.UNKNOWN_REQUEST)
    return payload


def action_signature(request: BrowserRequest) -> str:
    """Create a deterministic, secret-safe loop-detection signature."""
    return make_action_signature(
        browser_action(request).value,
        safe_request_payload(request),
    )


def _policy_error(
    reason_code: str,
    *,
    error_code: BrowserErrorCode = BrowserErrorCode.POLICY_DENIED,
) -> BrowserDispatchDenied:
    return BrowserDispatchDenied(
        BrowserToolError(
            reason_code=error_code,
            detail_code=reason_code,
        )
    )


def preflight_browser_request(
    *,
    runtime_policy: EffectivePolicy,
    action_policy: BrowserActionPolicy,
    request: BrowserRequest,
    current_url: str | None,
) -> BrowserDispatchDecision:
    """Apply the capability and origin policy before adapter dispatch."""
    action = browser_action(request)
    if action not in action_policy.allowed_actions:
        return _policy_error("browser.action_not_allowed")
    if isinstance(request, DownloadRequest) and not action_policy.allow_downloads:
        return _policy_error(
            BrowserErrorCode.DOWNLOAD_DENIED.value,
            error_code=BrowserErrorCode.DOWNLOAD_DENIED,
        )
    if isinstance(request, HandleDialogRequest) and not action_policy.allow_dialogs:
        return _policy_error(
            BrowserErrorCode.DIALOG_DENIED.value,
            error_code=BrowserErrorCode.DIALOG_DENIED,
        )
    target_url = request.url if isinstance(request, NavigateRequest) else current_url
    if target_url is None:
        return _policy_error(PolicyReasonCode.INVALID_TARGET_URL.value)
    navigation = decide_navigation(runtime_policy, target_url)
    if isinstance(navigation, DenyDecision):
        return _policy_error(navigation.reason_code.value)
    return BrowserDispatchAllowed()


class BrowserEffectBoundary:
    """Runtime guard called immediately before browser-controlled effects."""

    def __init__(
        self,
        *,
        runtime_policy: EffectivePolicy,
        action_policy: BrowserActionPolicy,
        request_action: BrowserAction,
        revoked: threading.Event | None = None,
    ) -> None:
        """Capture immutable policies and the dispatched action."""
        self._runtime_policy = runtime_policy
        self._action_policy = action_policy
        self._request_action = request_action
        self._revoked = revoked
        self._observed: list[BrowserEffectKind] = []

    @property
    def observed_effects(self) -> tuple[BrowserEffectKind, ...]:
        """Return effects authorized so far in deterministic order."""
        return tuple(self._observed)

    def _assert_active(self) -> None:
        if self._revoked is not None and self._revoked.is_set():
            raise BrowserAdapterError(BrowserErrorCode.BUDGET_EXHAUSTED)

    def _authorize_url(self, url: str, *, denial: BrowserErrorCode) -> None:
        self._assert_active()
        decision = decide_navigation(self._runtime_policy, url)
        if isinstance(decision, DenyDecision):
            raise BrowserAdapterError(denial)

    def authorize_redirect(self, url: str) -> None:
        """Authorize one redirect hop before navigation occurs."""
        self._authorize_url(url, denial=BrowserErrorCode.REDIRECT_DENIED)
        self._observed.append(BrowserEffectKind.REDIRECT)

    def authorize_popup(self, url: str) -> None:
        """Authorize one popup before it is opened."""
        if not self._action_policy.allow_popups:
            raise BrowserAdapterError(BrowserErrorCode.POPUP_DENIED)
        self._authorize_url(url, denial=BrowserErrorCode.POPUP_DENIED)
        self._observed.append(BrowserEffectKind.POPUP)

    def authorize_dialog(self) -> None:
        """Authorize exposing a tracked dialog without auto-accepting it."""
        self._assert_active()
        if not self._action_policy.allow_dialogs:
            raise BrowserAdapterError(BrowserErrorCode.DIALOG_DENIED)
        self._observed.append(BrowserEffectKind.DIALOG)

    def authorize_download(self) -> None:
        """Authorize a controller-managed download before bytes are accepted."""
        self._assert_active()
        if (
            not self._action_policy.allow_downloads
            or self._request_action is not BrowserAction.DOWNLOAD
        ):
            raise BrowserAdapterError(BrowserErrorCode.DOWNLOAD_DENIED)
        self._observed.append(BrowserEffectKind.DOWNLOAD)

    def validate_result_url(self, url: str) -> None:
        """Defensively reject an adapter result outside the allowlist."""
        self._authorize_url(url, denial=BrowserErrorCode.REDIRECT_DENIED)


class BrowserAdapter(Protocol):
    """Provider-neutral adapter dispatch boundary."""

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Perform exactly one typed browser action."""
        ...


class BrowserTool(Protocol):
    """The source-of-truth browser capability exposed to an agent runner."""

    def invoke(
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Invoke one policy-checked, budgeted browser action."""
        ...


def expected_result_kind(request: BrowserRequest) -> BrowserResultKind:
    """Return the only result kind valid for a request."""
    action = browser_action(request)
    if action is BrowserAction.ACCESSIBILITY_SNAPSHOT:
        return BrowserResultKind.ACCESSIBILITY_SNAPSHOT
    if action is BrowserAction.SCREENSHOT:
        return BrowserResultKind.SCREENSHOT
    if action is BrowserAction.DOWNLOAD:
        return BrowserResultKind.DOWNLOAD
    if action is BrowserAction.HANDLE_DIALOG:
        return BrowserResultKind.DIALOG
    if action is BrowserAction.NAVIGATE:
        return BrowserResultKind.NAVIGATION
    return BrowserResultKind.ACTION


def normalize_adapter_exception(error: Exception) -> BrowserToolError:
    """Map provider-specific failures to stable errors without reflecting text."""
    if isinstance(error, BrowserAdapterError):
        reason_code = error.reason_code
    else:
        reason_code = BrowserErrorCode.ADAPTER_FAILURE
    return BrowserToolError(
        reason_code=reason_code,
        detail_code=reason_code.value,
        retryable=reason_code
        in {
            BrowserErrorCode.ADAPTER_FAILURE,
            BrowserErrorCode.STALE_REFERENCE,
        },
    )


def _validate_result_kind(
    request: BrowserRequest,
    result: BrowserResult,
) -> None:
    if not isinstance(result, _BROWSER_RESULT_TYPES) or (
        result.kind is not expected_result_kind(request)
    ):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)


class BrowserToolExecutor:
    """Stateful policy, event, and budget enforcement around one adapter."""

    def __init__(
        self,
        *,
        runtime_policy: EffectivePolicy,
        action_policy: BrowserActionPolicy,
        adapter: BrowserAdapter,
    ) -> None:
        """Create a deterministic per-episode tool executor."""
        self._runtime_policy = runtime_policy
        self._action_policy = action_policy
        self._adapter = adapter
        self._budget_state = BudgetState()
        self._events: tuple[BrowserToolEvent, ...] = ()
        self._next_sequence = 1
        self._revoked = threading.Event()
        self._revocation_lock = threading.RLock()
        self._revoked_state: BudgetState | None = None
        self._revoked_events: tuple[BrowserToolEvent, ...] | None = None
        self._pending_call: tuple[BrowserAction, str] | None = None
        self._in_flight_call: tuple[BrowserAction, str] | None = None
        self._evidence_lock = threading.Lock()
        self._lock = threading.RLock()

    @property
    def budget_state(self) -> BudgetState:
        """Return immutable accounting, frozen permanently by revocation."""
        with self._revocation_lock:
            if self._revoked_state is not None:
                return self._revoked_state
            return self._budget_state

    @property
    def events(self) -> tuple[BrowserToolEvent, ...]:
        """Return immutable evidence, frozen permanently by revocation."""
        with self._revocation_lock:
            if self._revoked_events is not None:
                return self._revoked_events
            with self._evidence_lock:
                return self._events

    def revoke(self, *, elapsed_seconds: float) -> BudgetState:
        """Linearize revocation and finalize each admitted call exactly once."""
        with self._revocation_lock:
            self._revoked.set()
            if self._revoked_state is None:
                state = self._budget_state
                if self._pending_call is not None:
                    action, signature = self._pending_call
                    state = state.record_tool_result(
                        action_signature=signature,
                        tool_error=True,
                        action_failed=True,
                    )
                    self._event(
                        kind=BrowserEventKind.POLICY_DENIED,
                        action=action,
                        signature=signature,
                        detail_code=PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
                    )
                if self._in_flight_call is not None:
                    action, signature = self._in_flight_call
                    state = state.record_tool_result(
                        action_signature=signature,
                        tool_error=True,
                        action_failed=True,
                    )
                    self._event(
                        kind=BrowserEventKind.DISPATCH_FAILED,
                        action=action,
                        signature=signature,
                        detail_code=PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
                    )
                self._pending_call = None
                self._in_flight_call = None
                self._revoked_state = state.with_elapsed(
                    max(state.elapsed_seconds, elapsed_seconds)
                )
                with self._evidence_lock:
                    self._revoked_events = self._events
            return self._revoked_state

    def _revoked_result(self) -> BrowserCallResult:
        return BrowserCallResult(
            BrowserToolError(
                BrowserErrorCode.BUDGET_EXHAUSTED,
                PolicyReasonCode.TIME_BUDGET_EXHAUSTED.value,
            ),
            (),
            self.budget_state,
        )

    def _assert_not_revoked(self) -> None:
        if self._revoked.is_set():
            raise BrowserAdapterError(BrowserErrorCode.BUDGET_EXHAUSTED)

    def _event(
        self,
        *,
        kind: BrowserEventKind,
        action: BrowserAction,
        signature: str,
        detail_code: str,
        effects: tuple[BrowserEffectKind, ...] = (),
    ) -> BrowserToolEvent:
        with self._evidence_lock:
            event = BrowserToolEvent(
                sequence=self._next_sequence,
                kind=kind,
                action=action,
                action_signature=signature,
                detail_code=detail_code,
                effects=effects,
            )
            self._next_sequence += 1
            self._events = (*self._events, event)
            return event

    def _denied_result(
        self,
        *,
        error: BrowserToolError,
        action: BrowserAction,
        signature: str,
        count_attempt: bool,
    ) -> BrowserCallResult:
        with self._revocation_lock:
            if count_attempt:
                self._budget_state = self._budget_state.record_tool_result(
                    action_signature=signature,
                    tool_error=True,
                    action_failed=True,
                )
            event = self._event(
                kind=BrowserEventKind.POLICY_DENIED,
                action=action,
                signature=signature,
                detail_code=error.detail_code,
            )
            return BrowserCallResult(error, (event,), self._budget_state)

    def invoke(  # noqa: PLR0911 -- every linearized terminal path returns evidence
        self,
        request: BrowserRequest,
        *,
        current_url: str | None,
        elapsed_seconds: float,
    ) -> BrowserCallResult:
        """Invoke one action with all admission/accounting linearized with revoke."""
        if self._revoked.is_set():
            return self._revoked_result()
        with self._lock:
            action = browser_action(request)
            signature = action_signature(request)
            with self._revocation_lock:
                if self._revoked.is_set():
                    return self._revoked_result()
                self._budget_state = self._budget_state.with_elapsed(elapsed_seconds)
                budget_decision = decide_budget(
                    self._runtime_policy.budgets,
                    self._budget_state,
                )
                if isinstance(budget_decision, DenyDecision):
                    return self._denied_result(
                        error=BrowserToolError(
                            BrowserErrorCode.BUDGET_EXHAUSTED,
                            budget_decision.reason_code.value,
                        ),
                        action=action,
                        signature=signature,
                        count_attempt=False,
                    )
                self._pending_call = (action, signature)
            preflight = preflight_browser_request(
                runtime_policy=self._runtime_policy,
                action_policy=self._action_policy,
                request=request,
                current_url=current_url,
            )
            if isinstance(preflight, BrowserDispatchDenied):
                with self._revocation_lock:
                    if self._revoked.is_set():
                        return self._revoked_result()
                    self._pending_call = None
                    return self._denied_result(
                        error=preflight.error,
                        action=action,
                        signature=signature,
                        count_attempt=True,
                    )
            with self._revocation_lock:
                if self._revoked.is_set():
                    return self._revoked_result()
                started = self._event(
                    kind=BrowserEventKind.DISPATCH_STARTED,
                    action=action,
                    signature=signature,
                    detail_code=preflight.reason_code,
                )
                self._pending_call = None
                self._in_flight_call = (action, signature)
            boundary = BrowserEffectBoundary(
                runtime_policy=self._runtime_policy,
                action_policy=self._action_policy,
                request_action=action,
                revoked=self._revoked,
            )
            try:
                self._assert_not_revoked()
                result = self._adapter.dispatch(request, boundary)
                _validate_result_kind(request, result)
                boundary.validate_result_url(result.url)
            except Exception as error:  # noqa: BLE001
                normalized = normalize_adapter_exception(error)
                with self._revocation_lock:
                    if self._revoked_state is not None:
                        return BrowserCallResult(
                            normalized,
                            (started,),
                            self._revoked_state,
                        )
                    self._budget_state = self._budget_state.record_tool_result(
                        action_signature=signature,
                        tool_error=True,
                        action_failed=True,
                    )
                    self._in_flight_call = None
                    failed = self._event(
                        kind=BrowserEventKind.DISPATCH_FAILED,
                        action=action,
                        signature=signature,
                        detail_code=normalized.detail_code,
                        effects=boundary.observed_effects,
                    )
                    return BrowserCallResult(
                        normalized,
                        (started, failed),
                        self._budget_state,
                    )
            with self._revocation_lock:
                if self._revoked_state is not None:
                    return self._revoked_result()
                self._budget_state = self._budget_state.record_tool_result(
                    action_signature=signature,
                    tool_error=False,
                    action_failed=False,
                )
                self._in_flight_call = None
                succeeded = self._event(
                    kind=BrowserEventKind.DISPATCH_SUCCEEDED,
                    action=action,
                    signature=signature,
                    detail_code=result.kind.value,
                    effects=boundary.observed_effects,
                )
                return BrowserCallResult(
                    result,
                    (started, succeeded),
                    self._budget_state,
                )


__all__ = [
    "AccessibilityNode",
    "AccessibilitySnapshotRequest",
    "AccessibilitySnapshotResult",
    "ActionResult",
    "BrowserAction",
    "BrowserActionPolicy",
    "BrowserAdapter",
    "BrowserAdapterError",
    "BrowserCallResult",
    "BrowserContractError",
    "BrowserContractErrorCode",
    "BrowserDispatchAllowed",
    "BrowserDispatchDecision",
    "BrowserDispatchDenied",
    "BrowserEffectBoundary",
    "BrowserEffectKind",
    "BrowserErrorCode",
    "BrowserEventKind",
    "BrowserRequest",
    "BrowserResult",
    "BrowserResultKind",
    "BrowserTool",
    "BrowserToolError",
    "BrowserToolEvent",
    "BrowserToolExecutor",
    "ClickRequest",
    "DialogAction",
    "DialogResult",
    "DownloadRequest",
    "DownloadResult",
    "FillRequest",
    "FillSecretRequest",
    "HandleDialogRequest",
    "HoverRequest",
    "MouseButton",
    "NavigateRequest",
    "NavigationResult",
    "PressKeyRequest",
    "ResizeRequest",
    "ScreenshotRequest",
    "ScreenshotResult",
    "StableElementRef",
    "action_signature",
    "browser_action",
    "expected_result_kind",
    "normalize_adapter_exception",
    "preflight_browser_request",
    "safe_request_payload",
]
