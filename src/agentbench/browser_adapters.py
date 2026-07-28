"""Browser adapter mappings without provider implementation imports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from agentbench.browser_contract import (
    AccessibilityNode,
    AccessibilitySnapshotRequest,
    AccessibilitySnapshotResult,
    ActionResult,
    BrowserAction,
    BrowserAdapterError,
    BrowserEffectBoundary,
    BrowserEffectKind,
    BrowserErrorCode,
    BrowserRequest,
    BrowserResult,
    ClickRequest,
    DialogAction,
    DialogResult,
    DownloadRequest,
    DownloadResult,
    FillRequest,
    FillSecretRequest,
    HandleDialogRequest,
    HoverRequest,
    NavigateRequest,
    NavigationResult,
    PressKeyRequest,
    ResizeRequest,
    ScreenshotRequest,
    ScreenshotResult,
    StableElementRef,
    browser_action,
    expected_result_kind,
)


class InProcessBrowserDriver(Protocol):
    """A narrow host-driver seam later implemented using Playwright."""

    def perform(
        self,
        action: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Perform one mapped action and honor the supplied effect boundary."""
        ...


class MCPBrowserEndpoint(Protocol):
    """The only behavior required from an externally supplied MCP capability."""

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Call one allowlisted browser tool and honor runtime effect guards."""
        ...


_MCP_TOOL_NAMES: Final[dict[BrowserAction, str]] = {
    BrowserAction.ACCESSIBILITY_SNAPSHOT: "browser.accessibility_snapshot",
    BrowserAction.SCREENSHOT: "browser.screenshot",
    BrowserAction.CLICK: "browser.click",
    BrowserAction.FILL: "browser.fill",
    BrowserAction.HOVER: "browser.hover",
    BrowserAction.PRESS_KEY: "browser.press_key",
    BrowserAction.RESIZE: "browser.resize",
    BrowserAction.DOWNLOAD: "browser.download",
    BrowserAction.HANDLE_DIALOG: "browser.handle_dialog",
    BrowserAction.NAVIGATE: "browser.navigate",
    BrowserAction.FILL_SECRET: "browser.fill_secret",
}

_BROWSER_RESULT_TYPES = (
    AccessibilitySnapshotResult,
    ScreenshotResult,
    ActionResult,
    DownloadResult,
    DialogResult,
    NavigationResult,
)


def _ref_payload(ref: StableElementRef) -> dict[str, str]:
    return ref.to_safe_dict()


def _request_payload(request: BrowserRequest) -> dict[str, object]:  # noqa: C901, PLR0911
    """Map a typed request to the privileged adapter payload.

    This mapping is intentionally private: unlike trace serialization, it must
    carry fill values and opaque handles to the browser capability.
    """
    if isinstance(request, AccessibilitySnapshotRequest):
        return {}
    if isinstance(request, ScreenshotRequest):
        return {"full_page": request.full_page}
    if isinstance(request, ClickRequest):
        return {"ref": _ref_payload(request.ref), "button": request.button.value}
    if isinstance(request, FillRequest):
        return {"ref": _ref_payload(request.ref), "value": request.value}
    if isinstance(request, HoverRequest):
        return {"ref": _ref_payload(request.ref)}
    if isinstance(request, PressKeyRequest):
        return {
            "key": request.key,
            "ref": None if request.ref is None else _ref_payload(request.ref),
        }
    if isinstance(request, ResizeRequest):
        return {"width": request.width, "height": request.height}
    if isinstance(request, DownloadRequest):
        return {"ref": _ref_payload(request.ref)}
    if isinstance(request, HandleDialogRequest):
        return {
            "action": request.action.value,
            "prompt_text": request.prompt_text,
        }
    if isinstance(request, NavigateRequest):
        return {"url": request.url}
    if isinstance(request, FillSecretRequest):
        return {
            "ref": _ref_payload(request.ref),
            "secret_handle": request.secret_handle,
        }
    raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)


def _required_string(values: Mapping[str, object], key: str) -> str:
    value = values.get(key)
    if not isinstance(value, str):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    return value


def _required_int(values: Mapping[str, object], key: str) -> int:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    return value


def _required_bool(values: Mapping[str, object], key: str) -> bool:
    value = values.get(key)
    if not isinstance(value, bool):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    return value


def _optional_mapping(
    values: Mapping[str, object],
    key: str,
) -> Mapping[str, object] | None:
    value = values.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    return value


def _parse_ref(values: Mapping[str, object]) -> StableElementRef:
    try:
        return StableElementRef(
            page_id=_required_string(values, "page_id"),
            snapshot_id=_required_string(values, "snapshot_id"),
            element_id=_required_string(values, "element_id"),
        )
    except ValueError:
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT) from None


def _parse_nodes(
    raw_nodes: object,
    *,
    page_id: str,
    snapshot_id: str,
) -> tuple[AccessibilityNode, ...]:
    if not isinstance(raw_nodes, Sequence) or isinstance(
        raw_nodes, (str, bytes, bytearray)
    ):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    nodes: list[AccessibilityNode] = []
    for raw_node in raw_nodes:
        if not isinstance(raw_node, Mapping):
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        raw_ref = _optional_mapping(raw_node, "ref")
        ref = None if raw_ref is None else _parse_ref(raw_ref)
        if ref is not None and (
            ref.page_id != page_id or ref.snapshot_id != snapshot_id
        ):
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        try:
            nodes.append(
                AccessibilityNode(
                    role=_required_string(raw_node, "role"),
                    name=_required_string(raw_node, "name"),
                    ref=ref,
                    disabled=_required_bool(raw_node, "disabled"),
                )
            )
        except ValueError:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT) from None
    return tuple(nodes)


def _parse_wire_result(
    request: BrowserRequest,
    response: Mapping[str, object],
    boundary: BrowserEffectBoundary,
) -> BrowserResult:
    expected_kind = expected_result_kind(request)
    if response.get("kind") != expected_kind.value:
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    try:
        url = _required_string(response, "url")
        boundary.validate_result_url(url)
        if isinstance(request, AccessibilitySnapshotRequest):
            page_id = _required_string(response, "page_id")
            snapshot_id = _required_string(response, "snapshot_id")
            return AccessibilitySnapshotResult(
                url=url,
                page_id=page_id,
                snapshot_id=snapshot_id,
                nodes=_parse_nodes(
                    response.get("nodes"),
                    page_id=page_id,
                    snapshot_id=snapshot_id,
                ),
            )
        if isinstance(request, ScreenshotRequest):
            return ScreenshotResult(
                url=url,
                artifact_id=_required_string(response, "artifact_id"),
                width=_required_int(response, "width"),
                height=_required_int(response, "height"),
            )
        if isinstance(request, DownloadRequest):
            return DownloadResult(
                url=url,
                artifact_id=_required_string(response, "artifact_id"),
                suggested_filename=_required_string(response, "suggested_filename"),
                sha256=_required_string(response, "sha256"),
                size_bytes=_required_int(response, "size_bytes"),
            )
        if isinstance(request, HandleDialogRequest):
            raw_action = _required_string(response, "action")
            try:
                action = DialogAction(raw_action)
            except ValueError:
                raise BrowserAdapterError(
                    BrowserErrorCode.INVALID_ADAPTER_RESULT
                ) from None
            return DialogResult(url=url, action=action)
        if isinstance(request, NavigateRequest):
            return NavigationResult(url=url)
        return ActionResult(url=url)
    except ValueError:
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT) from None


def _mapping_dispatch(
    *,
    request: BrowserRequest,
    boundary: BrowserEffectBoundary,
    invoke: object,
) -> BrowserResult:
    if not callable(invoke):
        raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
    try:
        response = invoke(_request_payload(request))
    except BrowserAdapterError:
        raise
    except Exception:  # noqa: BLE001
        raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from None
    if not isinstance(response, Mapping):
        raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
    return _parse_wire_result(request, response, boundary)


@dataclass(frozen=True, slots=True)
class InProcessPlaywrightAdapter:
    """Mapping adapter around an injected in-process browser driver."""

    driver: InProcessBrowserDriver

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Map a typed request without importing Playwright implementation types."""
        action = browser_action(request)

        def invoke(arguments: Mapping[str, object]) -> Mapping[str, object]:
            return self.driver.perform(action.value, arguments, boundary)

        return _mapping_dispatch(
            request=request,
            boundary=boundary,
            invoke=invoke,
        )


@dataclass(frozen=True, slots=True)
class MCPBrowserAdapter:
    """Mapping adapter around an injected external MCP browser endpoint."""

    endpoint: MCPBrowserEndpoint

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Call only the statically allowlisted MCP browser tool name."""
        action = browser_action(request)
        tool_name = _MCP_TOOL_NAMES[action]

        def invoke(arguments: Mapping[str, object]) -> Mapping[str, object]:
            return self.endpoint.call_tool(tool_name, arguments, boundary)

        return _mapping_dispatch(
            request=request,
            boundary=boundary,
            invoke=invoke,
        )


@dataclass(frozen=True, slots=True)
class FakeBrowserEffect:
    """One deterministic effect attempted by the fake adapter."""

    kind: BrowserEffectKind
    url: str | None = None

    def __post_init__(self) -> None:
        """Require URLs only for URL-bearing effects."""
        if not isinstance(self.kind, BrowserEffectKind):
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        url_required = self.kind in {
            BrowserEffectKind.REDIRECT,
            BrowserEffectKind.POPUP,
        }
        if url_required:
            if (
                not isinstance(self.url, str)
                or not self.url
                or self.url != self.url.strip()
                or any(character in self.url for character in "\x00\r\n")
            ):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        elif self.url is not None:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)


@dataclass(frozen=True, slots=True)
class FakeBrowserStep:
    """One scripted adapter outcome."""

    expected_action: BrowserAction
    result: BrowserResult | None = None
    error: BrowserErrorCode | None = None
    effects: tuple[FakeBrowserEffect, ...] = ()

    def __post_init__(self) -> None:
        """Require exactly one typed result or error."""
        if (
            not isinstance(self.expected_action, BrowserAction)
            or (self.result is None) == (self.error is None)
            or (self.error is not None and not isinstance(self.error, BrowserErrorCode))
            or (
                self.result is not None
                and not isinstance(self.result, _BROWSER_RESULT_TYPES)
            )
            or not isinstance(self.effects, tuple)
            or any(not isinstance(effect, FakeBrowserEffect) for effect in self.effects)
        ):
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)


class DeterministicFakeBrowserAdapter:
    """A deterministic scripted fake used by contract tests and CI."""

    def __init__(self, steps: tuple[FakeBrowserStep, ...]) -> None:
        """Copy the immutable script and initialize observable counters."""
        if not isinstance(steps, tuple) or any(
            not isinstance(step, FakeBrowserStep) for step in steps
        ):
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        self._steps = steps
        self._cursor = 0
        self._calls: list[BrowserAction] = []
        self._side_effects: list[FakeBrowserEffect] = []

    @property
    def calls(self) -> tuple[BrowserAction, ...]:
        """Return dispatched actions."""
        return tuple(self._calls)

    @property
    def side_effects(self) -> tuple[FakeBrowserEffect, ...]:
        """Return only effects authorized before being recorded."""
        return tuple(self._side_effects)

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Consume exactly one scripted step."""
        action = browser_action(request)
        if self._cursor >= len(self._steps):
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
        step = self._steps[self._cursor]
        self._cursor += 1
        self._calls.append(action)
        if step.expected_action is not action:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        for effect in step.effects:
            if effect.kind is BrowserEffectKind.REDIRECT:
                boundary.authorize_redirect(effect.url or "")
            elif effect.kind is BrowserEffectKind.POPUP:
                boundary.authorize_popup(effect.url or "")
            elif effect.kind is BrowserEffectKind.DIALOG:
                boundary.authorize_dialog()
            else:
                boundary.authorize_download()
            self._side_effects.append(effect)
        if step.error is not None:
            raise BrowserAdapterError(step.error)
        if step.result is None:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        return step.result


__all__ = [
    "DeterministicFakeBrowserAdapter",
    "FakeBrowserEffect",
    "FakeBrowserStep",
    "InProcessBrowserDriver",
    "InProcessPlaywrightAdapter",
    "MCPBrowserAdapter",
    "MCPBrowserEndpoint",
]
