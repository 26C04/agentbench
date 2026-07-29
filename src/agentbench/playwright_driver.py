"""Real Chromium driver for the narrow T08 in-process browser seam."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urljoin

from agentbench.browser_ci import (
    BrowserFailureEvidenceSink,
    failure_artifact_id,
    forbidden_byte_variants,
    forbidden_text_variants,
    sanitized_browser_trace,
)
from agentbench.browser_contract import (
    BrowserAdapterError,
    BrowserEffectBoundary,
    BrowserErrorCode,
    BrowserToolEvent,
)
from agentbench.ci_artifacts import hash_bounded_file

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from playwright.sync_api import Dialog, Locator, Page, Request, Route

_SAFE_DOM_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_INTERACTIVE_SELECTOR: Final[str] = (
    "a[href],button,input:not([type=hidden]),select,textarea,[role],[tabindex]"
)
_MASK_SELECTOR: Final[str] = (
    "input,select,textarea,[contenteditable=true],[data-sensitive]"
)
_MAX_SUGGESTED_FILENAME_CHARACTERS: Final[int] = 255
_MAX_SUGGESTED_FILENAME_BYTES: Final[int] = 255
_MAX_DOWNLOAD_BYTES: Final[int] = 16 * 1024 * 1024
_REDIRECT_STATUS_MINIMUM: Final[int] = 300
_REDIRECT_STATUS_MAXIMUM: Final[int] = 400
_SAFE_DOWNLOAD_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".csv", ".json", ".pdf", ".txt", ".xml"}
)
_ANIMATION_STYLE: Final[str] = (
    "*,*::before,*::after{animation:none!important;"
    "transition:none!important;caret-color:transparent!important}"
)
type PlaywrightMouseButton = Literal["left", "middle", "right"]

_BUTTONS: Final[dict[str, PlaywrightMouseButton]] = {
    "primary": "left",
    "middle": "middle",
    "secondary": "right",
}


class PlaywrightBrowserDriver:
    """Map T08 wire actions onto one isolated Playwright page."""

    def __init__(
        self,
        page: Page,
        *,
        secret_values: Mapping[str, str],
        evidence_sink: BrowserFailureEvidenceSink,
    ) -> None:
        """Bind an isolated page, opaque secrets, and T15-facing evidence sink."""
        self._page = page
        self._secret_values = dict(secret_values)
        self._evidence_sink = evidence_sink
        self._page_id = "chromium-page-1"
        self._snapshot_counter = 0
        self._snapshot_id: str | None = None
        self._elements: dict[str, Locator] = {}
        self._secret_tainted = False
        self._pending_dialog: Dialog | None = None
        self._dialog_boundary: BrowserEffectBoundary | None = None
        self._active_boundary: BrowserEffectBoundary | None = None
        self._network_boundary: BrowserEffectBoundary | None = None
        self._initial_navigation_url: str | None = None
        self._initial_navigation_pending = False
        self._route_error: BrowserAdapterError | None = None
        self.dispatch_count = 0
        self._page.on("dialog", self._on_dialog)
        self._page.context.route("**/*", self._route_request)

    @property
    def current_url(self) -> str:
        """Return the browser's current main-frame URL."""
        return self._page.url

    def _on_dialog(self, dialog: Dialog) -> None:
        boundary = self._dialog_boundary
        if boundary is None:
            dialog.dismiss()
            return
        try:
            boundary.authorize_dialog()
        except BrowserAdapterError:
            dialog.dismiss()
            raise
        self._pending_dialog = dialog

    def _wire_ref(self, element_id: str) -> dict[str, str]:
        if self._snapshot_id is None:
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        return {
            "page_id": self._page_id,
            "snapshot_id": self._snapshot_id,
            "element_id": element_id,
        }

    def _invalidate_snapshot(self) -> None:
        self._snapshot_id = None
        self._elements.clear()

    def _route_request(self, route: Route, request: Request) -> None:
        boundary = self._active_boundary or self._network_boundary
        if boundary is None:
            route.abort()
            return
        try:
            if not request.is_navigation_request():
                boundary.validate_result_url(request.url)
            elif (
                self._initial_navigation_pending
                and request.url == self._initial_navigation_url
            ):
                self._initial_navigation_pending = False
                response = route.fetch(max_redirects=0)
                try:
                    location = response.headers.get("location")
                    if (
                        _REDIRECT_STATUS_MINIMUM
                        <= response.status
                        < _REDIRECT_STATUS_MAXIMUM
                        and location
                    ):
                        boundary.validate_result_url(urljoin(request.url, location))
                    route.fulfill(response=response)
                finally:
                    response.dispose()
                return
            else:
                try:
                    request_page = request.frame.page
                except Exception:  # noqa: BLE001 - new popup has no frame yet.
                    boundary.authorize_popup(request.url)
                else:
                    if request_page == self._page:
                        boundary.authorize_redirect(request.url)
                    else:
                        boundary.authorize_popup(request.url)
        except BrowserAdapterError as error:
            self._route_error = error
            route.abort()
            return
        except Exception:  # noqa: BLE001 - provider values are never reflected.
            self._route_error = BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
            route.abort()
            return
        route.continue_()

    def _resolve(self, arguments: Mapping[str, object]) -> Locator:
        raw_ref = arguments.get("ref")
        if not isinstance(raw_ref, dict):
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        if (
            raw_ref.get("page_id") != self._page_id
            or raw_ref.get("snapshot_id") != self._snapshot_id
        ):
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        element_id = raw_ref.get("element_id")
        if not isinstance(element_id, str):
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        locator = self._elements.get(element_id)
        if locator is None or locator.count() != 1:
            raise BrowserAdapterError(BrowserErrorCode.STALE_REFERENCE)
        return locator

    def _close_denied_popups(self) -> None:
        for opened_page in tuple(self._page.context.pages):
            if opened_page is not self._page:
                opened_page.close()

    def _take_route_error(self) -> BrowserAdapterError | None:
        error = self._route_error
        self._route_error = None
        return error

    def _drain_and_take_route_error(self) -> BrowserAdapterError | None:
        try:
            self._page.wait_for_timeout(0)
        except Exception as error:
            route_error = self._take_route_error()
            if route_error is not None:
                return route_error
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from error
        return self._take_route_error()

    def _label_text(self, control_id: str) -> str:
        if _SAFE_DOM_ID.fullmatch(control_id) is None:
            return ""
        label = self._page.locator(f'label[for="{control_id}"]')
        return (label.first.text_content() or "").strip() if label.count() else ""

    def _accessible_name(self, locator: Locator) -> str:
        aria_label = (locator.get_attribute("aria-label") or "").strip()
        if aria_label:
            return aria_label
        labelled_by = (locator.get_attribute("aria-labelledby") or "").split()
        labels = []
        for element_id in labelled_by:
            if _SAFE_DOM_ID.fullmatch(element_id) is None:
                continue
            labelled = self._page.locator(f"#{element_id}")
            if labelled.count():
                labels.append((labelled.first.text_content() or "").strip())
        joined = " ".join(item for item in labels if item)
        if joined:
            return joined
        control_id = locator.get_attribute("id") or ""
        explicit_label = self._label_text(control_id)
        if explicit_label:
            return explicit_label
        return (
            (locator.get_attribute("title") or "").strip()
            or (locator.get_attribute("placeholder") or "").strip()
            or (locator.text_content() or "").strip()
        )

    @staticmethod
    def _role(locator: Locator) -> str:
        explicit = (locator.get_attribute("role") or "").strip()
        if explicit:
            return explicit
        tag = next(
            (
                candidate
                for candidate in ("a", "button", "select", "textarea", "input")
                if locator.locator(f"xpath=self::{candidate}").count()
            ),
            "",
        )
        mapped_role = {
            "a": "link",
            "button": "button",
            "select": "combobox",
            "textarea": "textbox",
        }.get(tag)
        if mapped_role is not None:
            return mapped_role
        if tag == "input":
            input_type = (locator.get_attribute("type") or "text").lower()
            return {
                "button": "button",
                "checkbox": "checkbox",
                "radio": "radio",
                "submit": "button",
            }.get(input_type, "textbox")
        return "generic"

    def _snapshot(self) -> dict[str, object]:
        self._snapshot_counter += 1
        self._snapshot_id = f"snapshot-{self._snapshot_counter}"
        self._elements.clear()
        nodes: list[dict[str, object]] = []
        candidates = self._page.locator(_INTERACTIVE_SELECTOR)
        visible_index = 0
        for index in range(candidates.count()):
            locator = candidates.nth(index)
            if not locator.is_visible():
                continue
            visible_index += 1
            element_id = f"element-{visible_index}"
            self._elements[element_id] = locator
            nodes.append(
                {
                    "role": self._role(locator),
                    "name": self._accessible_name(locator),
                    "disabled": locator.is_disabled(),
                    "ref": self._wire_ref(element_id),
                }
            )
        return {
            "kind": "accessibility_snapshot",
            "url": self.current_url,
            "page_id": self._page_id,
            "snapshot_id": self._snapshot_id,
            "nodes": nodes,
        }

    def _masked_screenshot(self, *, full_page: bool) -> bytes:
        return self._page.screenshot(
            full_page=full_page,
            animations="disabled",
            caret="hide",
            mask=[self._page.locator(_MASK_SELECTOR)],
        )

    def _page_surfaces(self) -> tuple[str, ...]:
        surfaces = [
            self.current_url,
            self._page.content(),
            self._page.locator("body").inner_text(),
        ]
        controls = self._page.locator(_MASK_SELECTOR)
        for index in range(controls.count()):
            control = controls.nth(index)
            surfaces.extend(
                control.get_attribute(attribute) or ""
                for attribute in ("aria-label", "placeholder", "title", "value")
            )
            if control.locator("xpath=self::input|self::textarea|self::select").count():
                surfaces.append(control.input_value())
            else:
                surfaces.append(control.text_content() or "")
        return tuple(surfaces)

    def _safe_page_digest(
        self,
        forbidden_sentinels: Sequence[str],
    ) -> str | None:
        variants = forbidden_text_variants(forbidden_sentinels)
        surfaces = self._page_surfaces()
        if any(variant in surface for variant in variants for surface in surfaces):
            return None
        digest = hashlib.sha256()
        for surface in surfaces:
            encoded = surface.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        return digest.hexdigest()

    def _safe_masked_screenshot(
        self,
        *,
        full_page: bool,
        forbidden_sentinels: Sequence[str],
    ) -> bytes | None:
        before = self._safe_page_digest(forbidden_sentinels)
        if before is None:
            return None
        screenshot = self._masked_screenshot(full_page=full_page)
        after = self._safe_page_digest(forbidden_sentinels)
        if after != before or any(
            variant in screenshot
            for variant in forbidden_byte_variants(forbidden_sentinels)
        ):
            return None
        return screenshot

    def capture_failure(
        self,
        *,
        node_id: str,
        events: Sequence[BrowserToolEvent],
        forbidden_sentinels: Sequence[str],
    ) -> str:
        """Persist a safe trace and, only for a safe page, a masked screenshot."""
        pending_route_error = self._take_route_error()
        if pending_route_error is not None:
            raise pending_route_error
        artifact_id = failure_artifact_id(node_id)
        trace = sanitized_browser_trace(
            events,
            forbidden_sentinels=forbidden_sentinels,
        )
        if self._secret_tainted:
            route_error = self._drain_and_take_route_error()
            if route_error is not None:
                raise route_error
            self._evidence_sink.write_sanitized_trace(artifact_id, trace)
            return artifact_id
        screenshot = self._safe_masked_screenshot(
            full_page=True,
            forbidden_sentinels=forbidden_sentinels,
        )
        route_error = self._take_route_error()
        if route_error is not None:
            raise route_error
        self._evidence_sink.write_sanitized_trace(artifact_id, trace)
        if screenshot is None:
            return artifact_id
        self._evidence_sink.write_masked_screenshot(artifact_id, screenshot)
        return artifact_id

    def _click(
        self,
        locator: Locator,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> None:
        raw_button = arguments.get("button")
        button = _BUTTONS.get(raw_button) if isinstance(raw_button, str) else None
        if button is None:
            raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
        before = self.current_url
        self._active_boundary = boundary
        self._network_boundary = boundary
        self._initial_navigation_url = None
        self._initial_navigation_pending = False
        self._route_error = None
        self._dialog_boundary = boundary
        try:
            locator.click(button=button)
            self._page.wait_for_load_state("domcontentloaded")
        except Exception as error:
            route_error = self._take_route_error()
            if route_error is not None:
                self._close_denied_popups()
                raise route_error from None
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from error
        finally:
            self._dialog_boundary = None
            self._active_boundary = None
            self._initial_navigation_url = None
            self._initial_navigation_pending = False
        route_error = self._take_route_error()
        if route_error is not None:
            self._close_denied_popups()
            raise route_error
        if self.current_url != before:
            self._invalidate_snapshot()

    @staticmethod
    def _safe_download_filename(value: object) -> str:
        if not isinstance(value, str):
            return "download.bin"
        try:
            encoded_length = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            return "download.bin"
        if (
            len(value) > _MAX_SUGGESTED_FILENAME_CHARACTERS
            or encoded_length > _MAX_SUGGESTED_FILENAME_BYTES
            or "/" in value
            or "\\" in value
        ):
            return "download.bin"
        suffix = Path(value).suffix.lower()
        return (
            f"download{suffix}"
            if suffix in _SAFE_DOWNLOAD_EXTENSIONS
            else "download.bin"
        )

    def _download(
        self,
        locator: Locator,
        boundary: BrowserEffectBoundary,
    ) -> dict[str, object]:
        boundary.authorize_download()
        try:
            with self._page.expect_download() as download_info:
                locator.click()
            download = download_info.value
            evidence = hash_bounded_file(
                download.path(),
                max_bytes=_MAX_DOWNLOAD_BYTES,
            )
        except Exception as error:
            route_error = self._take_route_error()
            if route_error is not None:
                raise route_error from None
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from error
        route_error = self._take_route_error()
        if route_error is not None:
            raise route_error
        return {
            "kind": "download",
            "url": self.current_url,
            "artifact_id": f"download-{evidence.sha256[:20]}",
            "suggested_filename": self._safe_download_filename(
                download.suggested_filename
            ),
            "sha256": evidence.sha256,
            "size_bytes": evidence.size_bytes,
        }

    def perform(  # noqa: C901, PLR0911, PLR0912, PLR0915
        self,
        action: str,
        arguments: Mapping[str, object],
        boundary: BrowserEffectBoundary,
    ) -> Mapping[str, object]:
        """Perform one T08 action through a real Playwright page."""
        self.dispatch_count += 1
        pending_route_error = self._take_route_error()
        if pending_route_error is not None:
            raise pending_route_error
        if action == "navigate":
            target = arguments.get("url")
            if not isinstance(target, str):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            self._active_boundary = boundary
            self._network_boundary = boundary
            self._initial_navigation_url = target
            self._initial_navigation_pending = True
            self._route_error = None
            try:
                self._page.goto(target, wait_until="domcontentloaded")
                self._page.add_style_tag(content=_ANIMATION_STYLE)
            except Exception as error:
                if self._route_error is not None:
                    raise self._route_error from None
                raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE) from error
            finally:
                self._active_boundary = None
                self._initial_navigation_url = None
                self._initial_navigation_pending = False
            if self._route_error is not None:
                raise self._route_error
            self._invalidate_snapshot()
            return {"kind": "navigation", "url": self.current_url}
        if action == "accessibility_snapshot":
            return self._snapshot()
        if action == "screenshot":
            full_page = arguments.get("full_page")
            if not isinstance(full_page, bool):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            if self._secret_tainted:
                raise BrowserAdapterError(BrowserErrorCode.CREDENTIAL_DENIED)
            secret_values = tuple(
                value for value in self._secret_values.values() if value
            )
            content = self._safe_masked_screenshot(
                full_page=full_page,
                forbidden_sentinels=secret_values,
            )
            route_error = self._take_route_error()
            if route_error is not None:
                raise route_error
            if content is None:
                raise BrowserAdapterError(BrowserErrorCode.CREDENTIAL_DENIED)
            digest = hashlib.sha256(content).hexdigest()
            artifact_id = f"screenshot-{digest[:20]}"
            self._evidence_sink.write_masked_screenshot(artifact_id, content)
            viewport = self._page.viewport_size
            if viewport is None:
                raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
            return {
                "kind": "screenshot",
                "url": self.current_url,
                "artifact_id": artifact_id,
                "width": viewport["width"],
                "height": viewport["height"],
            }
        if action == "resize":
            width = arguments.get("width")
            height = arguments.get("height")
            if (
                isinstance(width, bool)
                or not isinstance(width, int)
                or isinstance(height, bool)
                or not isinstance(height, int)
            ):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            self._page.set_viewport_size({"width": width, "height": height})
            return {"kind": "action", "url": self.current_url}
        if action == "press_key":
            key = arguments.get("key")
            if not isinstance(key, str):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            if arguments.get("ref") is None:
                self._page.keyboard.press(key)
            else:
                self._resolve(arguments).press(key)
            return {"kind": "action", "url": self.current_url}
        if action == "handle_dialog":
            dialog = self._pending_dialog
            raw_dialog_action = arguments.get("action")
            prompt_text = arguments.get("prompt_text")
            if (
                dialog is None
                or raw_dialog_action not in {"accept", "dismiss"}
                or (prompt_text is not None and not isinstance(prompt_text, str))
            ):
                raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
            if raw_dialog_action == "accept":
                dialog.accept(prompt_text=prompt_text)
            else:
                dialog.dismiss()
            self._pending_dialog = None
            return {
                "kind": "dialog",
                "url": self.current_url,
                "action": raw_dialog_action,
            }
        locator = self._resolve(arguments)
        if action == "click":
            self._click(locator, arguments, boundary)
        elif action == "fill":
            value = arguments.get("value")
            if not isinstance(value, str):
                raise BrowserAdapterError(BrowserErrorCode.INVALID_ADAPTER_RESULT)
            locator.fill(value)
        elif action == "fill_secret":
            handle = arguments.get("secret_handle")
            value = self._secret_values.get(handle) if isinstance(handle, str) else None
            if value is None:
                raise BrowserAdapterError(BrowserErrorCode.CREDENTIAL_DENIED)
            self._secret_tainted = True
            locator.fill(value)
        elif action == "hover":
            locator.hover()
        elif action == "download":
            return self._download(locator, boundary)
        else:
            raise BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)
        return {"kind": "action", "url": self.current_url}


__all__ = ["PlaywrightBrowserDriver"]
