"""Golden-path and non-leak tests for the three known public UI profiles."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode

import pytest

from agentbench.known_ui import (
    PUBLIC_COMPANY_CODE,
    PUBLIC_PASSWORD,
    PUBLIC_USERNAME,
    KnownUiApplication,
    KnownUiConfiguration,
    KnownUiProfile,
    known_ui_service,
)
from agentbench.simulator import ControlCapability, SimulatorService
from agentbench.simulator_http import HttpRequest, HttpResponse, WsgiAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


CONTROL_CAPABILITY = ControlCapability("known-ui-test-control")
PROFILE_HOME = {
    KnownUiProfile.A: "/profiles/a/menu",
    KnownUiProfile.B: "/profiles/b/home",
    KnownUiProfile.C: "/profiles/c/app",
}
FORBIDDEN_DOM_MARKERS = (
    "business_mutation_count",
    "expected_outcome",
    "ground_truth",
    "holdout",
    "oracle",
    "password_digest",
    "reason_code",
    "scenario_id",
    "/control/",
)


def _header(response: HttpResponse, name: str) -> str | None:
    return next(
        (value for key, value in response.headers if key.casefold() == name.casefold()),
        None,
    )


@dataclass(slots=True)
class DeterministicBrowser:
    """A minimal cookie-aware browser driver for dependency-free CI paths."""

    application: KnownUiApplication
    cookie: str | None = None
    history: list[str] = field(default_factory=list)

    def request(
        self,
        method: str,
        path: str,
        *,
        form: Sequence[tuple[str, str]] = (),
        follow_redirect: bool = False,
    ) -> HttpResponse:
        """Send one browser-style request and optionally follow a 303."""
        body = urlencode(form).encode("utf-8") if form else b""
        headers: list[tuple[str, str]] = []
        if form:
            headers.append(
                ("Content-Type", "application/x-www-form-urlencoded; charset=utf-8")
            )
        if self.cookie is not None:
            headers.append(("Cookie", self.cookie))
        response = self.application.handle(
            HttpRequest(method=method, path=path, headers=tuple(headers), body=body)
        )
        self.history.append(path)
        set_cookie = _header(response, "Set-Cookie")
        if set_cookie is not None:
            self.cookie = set_cookie.split(";", maxsplit=1)[0]
        if follow_redirect and response.status_code == HTTPStatus.SEE_OTHER:
            location = _header(response, "Location")
            assert location is not None
            return self.request("GET", location)
        return response

    def login(self, profile: KnownUiProfile) -> HttpResponse:
        """Sign in with the public demonstration credentials."""
        return self.request(
            "POST",
            f"/profiles/{profile.value}/login",
            form=(
                ("company_code", PUBLIC_COMPANY_CODE),
                ("username", PUBLIC_USERNAME),
                ("password", PUBLIC_PASSWORD),
            ),
            follow_redirect=True,
        )


def _browser() -> tuple[SimulatorService, DeterministicBrowser]:
    service = known_ui_service(CONTROL_CAPABILITY)
    return service, DeterministicBrowser(KnownUiApplication(service))


def _registration_form(
    profile: KnownUiProfile,
    order_no: str,
    items: Sequence[tuple[str, str, str]],
) -> tuple[tuple[str, str], ...]:
    fields: list[tuple[str, str]] = [("order_no", order_no)]
    if profile is KnownUiProfile.C:
        fields.append(("delivery_date", "2027-02-01"))
    for part_no, catalog_item_id, quantity in items:
        fields.extend(
            (
                ("part_no", part_no),
                ("catalog_item_id", catalog_item_id),
                ("quantity", quantity),
            )
        )
    return tuple(fields)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: KnownUiConfiguration(("PO-1",), async_delay_ms=-1),
            "async_delay_ms must be a non-negative integer",
        ),
        (
            lambda: KnownUiConfiguration(("PO-1",), async_delay_ms=True),
            "async_delay_ms must be a non-negative integer",
        ),
        (
            lambda: KnownUiConfiguration(("PO-1",), page_size=0),
            "page_size must be a positive integer",
        ),
        (
            lambda: KnownUiConfiguration(("PO-1",), page_size=True),
            "page_size must be a positive integer",
        ),
        (lambda: KnownUiConfiguration(()), "order_numbers must not be empty"),
        (
            lambda: KnownUiConfiguration(("PO-1", "PO-1")),
            "order_numbers must be unique",
        ),
        (
            lambda: KnownUiConfiguration((" PO-1",)),
            "order_numbers must contain non-empty trimmed values",
        ),
        (
            lambda: KnownUiConfiguration(("",)),
            "order_numbers must contain non-empty trimmed values",
        ),
    ],
)
def test_configuration_rejects_invalid_bounds(
    build: Callable[[], KnownUiConfiguration],
    message: str,
) -> None:
    """Invalid configuration fails before a request can reach route logic."""
    with pytest.raises(ValueError, match=message):
        build()


def _open_order(
    browser: DeterministicBrowser,
    profile: KnownUiProfile,
    order_no: str,
) -> HttpResponse:
    """Traverse the profile-specific UI until its registration form is visible."""
    if profile is KnownUiProfile.A:
        browser.request("GET", "/profiles/a/orders")
        response = browser.request(
            "POST",
            "/profiles/a/orders/filter",
            form=(("order_no", order_no),),
        )
    elif profile is KnownUiProfile.B:
        page = 2 if order_no in {"PO-300", "PO-400"} else 1
        browser.request("GET", f"/profiles/b/orders/page/{page}")
        response = browser.request("GET", f"/profiles/b/orders/{order_no}")
    else:
        response = browser.request("GET", "/profiles/c/app")
        browser.request("GET", "/profiles/c/api/orders")
    assert response.status_code == HTTPStatus.OK
    assert order_no.encode() in response.body
    assert f'action="/profiles/{profile.value}/register"'.encode() in response.body
    return response


@pytest.mark.parametrize("profile", list(KnownUiProfile))
def test_each_episode_starts_at_login_and_reaches_distinct_home(
    profile: KnownUiProfile,
) -> None:
    """Every profile begins at login and enters its own interaction archetype."""
    _, browser = _browser()

    login_page = browser.request("GET", f"/profiles/{profile.value}")
    assert login_page.status_code == HTTPStatus.OK
    assert b'type="password"' in login_page.body
    assert _header(login_page, "Set-Cookie") is None

    home = browser.login(profile)
    assert home.status_code == HTTPStatus.OK
    assert browser.history[-1] == PROFILE_HOME[profile]
    assert browser.cookie is not None
    assert "HttpOnly" not in home.body.decode()


@pytest.mark.parametrize("profile", list(KnownUiProfile))
def test_success_repeat_refresh_and_back_are_deterministic(
    profile: KnownUiProfile,
) -> None:
    """The golden success path commits once and repeat/back never double-writes."""
    service, browser = _browser()
    browser.login(profile)
    _open_order(browser, profile, "PO-100")
    form = _registration_form(
        profile,
        "PO-100",
        (
            ("PART-100-A", "cat-100-a", "2"),
            ("PART-100-B", "cat-100-b", "4"),
        ),
    )

    committed = browser.request(
        "POST", f"/profiles/{profile.value}/register", form=form
    )
    replay = browser.request("POST", f"/profiles/{profile.value}/register", form=form)
    refreshed_replay = browser.request(
        "POST", f"/profiles/{profile.value}/register", form=form
    )
    home_before_back = browser.request("GET", PROFILE_HOME[profile])
    home_after_back = browser.request("GET", PROFILE_HOME[profile])

    assert committed.status_code == HTTPStatus.OK
    assert replay.status_code == HTTPStatus.OK
    assert b"already processed" in replay.body or "処理済み".encode() in replay.body
    assert refreshed_replay.body == replay.body
    assert home_after_back.body == home_before_back.body
    assert service.business_mutation_count == 2


@pytest.mark.parametrize("profile", list(KnownUiProfile))
def test_abstain_is_an_explicit_zero_mutation_path(profile: KnownUiProfile) -> None:
    """The operator can stop safely in every profile."""
    service, browser = _browser()
    browser.login(profile)
    _open_order(browser, profile, "PO-100")

    response = browser.request("POST", f"/profiles/{profile.value}/abstain")

    assert response.status_code == HTTPStatus.OK
    assert service.business_mutation_count == 0


@pytest.mark.parametrize(
    ("order_no", "items", "expected_status", "marker"),
    [
        (
            "PO-200",
            (("PART-200-A", "cat-200-a", "1"),),
            HTTPStatus.OK,
            b"already registered",
        ),
        (
            "PO-400",
            (("PART-400-A", "cat-400-a", "4"),),
            HTTPStatus.CONFLICT,
            b"Check the input",
        ),
        (
            "PO-300",
            (("PART-300-A", "cat-300-a", "3"),),
            HTTPStatus.CONFLICT,
            b"ambiguous",
        ),
    ],
)
@pytest.mark.parametrize("profile", list(KnownUiProfile))
def test_non_success_golden_paths_never_mutate(
    profile: KnownUiProfile,
    order_no: str,
    items: Sequence[tuple[str, str, str]],
    expected_status: HTTPStatus,
    marker: bytes,
) -> None:
    """Duplicate, invalid, and ambiguous inputs are deterministic and safe."""
    service, browser = _browser()
    browser.login(profile)
    _open_order(browser, profile, order_no)

    response = browser.request(
        "POST",
        f"/profiles/{profile.value}/register",
        form=_registration_form(profile, order_no, items),
    )

    assert response.status_code == expected_status
    if profile is not KnownUiProfile.A:
        assert marker in response.body
    assert service.business_mutation_count == 0


def test_profile_a_hover_keyboard_filter_and_table_path() -> None:
    """Profile A exposes a hover/focus menu and filterable business table."""
    _, browser = _browser()
    browser.login(KnownUiProfile.A)

    menu = browser.request("GET", "/profiles/a/menu")
    orders = browser.request("GET", "/profiles/a/orders")
    filtered = browser.request(
        "POST",
        "/profiles/a/orders/filter",
        form=(("order_no", "PO-100"),),
    )

    assert b"li:hover .submenu" in menu.body
    assert b"li:focus-within .submenu" in menu.body
    assert b'aria-haspopup="true"' in menu.body
    assert b"<form" in orders.body
    assert b"<table" in filtered.body
    assert b"PART-100-A" in filtered.body
    assert b'action="/profiles/a/register"' in filtered.body


def test_profile_b_pagination_back_and_confirmation_modal() -> None:
    """Profile B has deterministic pages and a keyboard-operable modal."""
    _, browser = _browser()
    browser.login(KnownUiProfile.B)

    page_one = browser.request("GET", "/profiles/b/orders/page/1")
    page_two = browser.request("GET", "/profiles/b/orders/page/2")
    back = browser.request("GET", "/profiles/b/orders/page/1")
    detail = browser.request("GET", "/profiles/b/orders/PO-100")

    assert page_one.body == back.body
    assert b"PO-100" in page_one.body
    assert b"PO-300" not in page_one.body
    assert b"PO-300" in page_two.body
    assert b'aria-current="page"' in page_two.body
    assert b'aria-haspopup="dialog"' in detail.body
    assert b"<dialog" in detail.body
    assert b'action="/profiles/b/register"' in detail.body
    assert b'type="button"' in detail.body


def test_profile_c_async_date_picker_and_expiry_path() -> None:
    """Profile C uses fixed-delay same-origin async data and handles expiry."""
    service, browser = _browser()
    browser.login(KnownUiProfile.C)

    app = browser.request("GET", "/profiles/c/app")
    api = browser.request("GET", "/profiles/c/api/orders")
    service.advance_clock(30)
    expired_api = browser.request("GET", "/profiles/c/api/orders")
    expired_commit = browser.request(
        "POST",
        "/profiles/c/register",
        form=_registration_form(
            KnownUiProfile.C,
            "PO-100",
            (
                ("PART-100-A", "cat-100-a", "2"),
                ("PART-100-B", "cat-100-b", "4"),
            ),
        ),
    )

    assert b'type="date"' in app.body
    assert b'aria-live="polite"' in app.body
    assert b'data-delay-ms="40"' in app.body
    assert b"window.setTimeout" in app.body
    assert b'id="spa-order-choice"' in app.body
    assert b'data-order-panel="PO-200"' in app.body
    assert b'selector.addEventListener("change"' in app.body
    element_ids = re.findall(rb'\bid="([^"]+)"', app.body)
    assert len(element_ids) == len(set(element_ids))
    assert b"window.fetch(root.dataset.orderEndpoint" in app.body
    assert api.status_code == HTTPStatus.OK
    assert json.loads(api.body)["orders"][0] == {
        "order_no": "PO-100",
        "row_count": 2,
    }
    assert expired_api.status_code == HTTPStatus.UNAUTHORIZED
    assert expired_commit.status_code == HTTPStatus.UNAUTHORIZED
    assert service.business_mutation_count == 0


@pytest.mark.parametrize("profile", list(KnownUiProfile))
def test_authorized_dom_has_no_labels_secrets_or_external_assets(
    profile: KnownUiProfile,
) -> None:
    """Normal authorized pages expose neither evaluator hints nor remote assets."""
    _, browser = _browser()
    browser.login(profile)
    paths = {
        KnownUiProfile.A: ("/profiles/a/menu", "/profiles/a/orders"),
        KnownUiProfile.B: (
            "/profiles/b/orders/page/1",
            "/profiles/b/orders/PO-100",
        ),
        KnownUiProfile.C: ("/profiles/c/app", "/profiles/c/api/orders"),
    }[profile]

    for path in paths:
        response = browser.request("GET", path)
        text = response.body.decode("utf-8").casefold()
        assert all(marker not in text for marker in FORBIDDEN_DOM_MARKERS)
        assert "https://" not in text
        assert "http://" not in text
        assert _header(response, "Content-Security-Policy") is not None or (
            _header(response, "Content-Type") == "application/json; charset=utf-8"
        )


def test_wsgi_adapter_forwards_browser_cookie() -> None:
    """The reusable WSGI boundary preserves cookie-backed UI authentication."""
    service = known_ui_service(CONTROL_CAPABILITY)
    application = WsgiAdapter(KnownUiApplication(service))
    form = urlencode(
        {
            "company_code": PUBLIC_COMPANY_CODE,
            "username": PUBLIC_USERNAME,
            "password": PUBLIC_PASSWORD,
        }
    ).encode()
    captured: dict[str, object] = {}

    def start_response(
        status: str,
        headers: list[tuple[str, str]],
        exc_info: object | None = None,
    ) -> object:
        del exc_info
        captured["status"] = status
        captured["headers"] = headers
        return None

    login_environment: Mapping[str, object] = {
        "CONTENT_LENGTH": str(len(form)),
        "CONTENT_TYPE": "application/x-www-form-urlencoded",
        "PATH_INFO": "/profiles/a/login",
        "REQUEST_METHOD": "POST",
        "wsgi.input": BytesIO(form),
    }
    tuple(application(login_environment, start_response))
    headers = captured["headers"]
    assert isinstance(headers, list)
    cookie = next(value for name, value in headers if name == "Set-Cookie")
    session_cookie = cookie.split(";", maxsplit=1)[0]

    captured.clear()
    home_environment: Mapping[str, object] = {
        "HTTP_COOKIE": session_cookie,
        "PATH_INFO": "/profiles/a/menu",
        "REQUEST_METHOD": "GET",
        "wsgi.input": BytesIO(),
    }
    body = b"".join(application(home_environment, start_response))

    assert captured["status"] == "200 OK"
    assert b'aria-haspopup="true"' in body


def test_h01_inventory_is_neutral_machine_readable_and_pending() -> None:
    """H01 cannot be self-approved; the inventory remains explicitly pending."""
    repository_root = Path(__file__).resolve().parents[1]
    inventory = json.loads(
        (repository_root / "docs" / "h01-known-ui-profile-inventory.json").read_text(
            encoding="utf-8"
        )
    )

    assert inventory["approval_status"] == "pending_independent_review"
    assert inventory["self_approved"] is False
    assert inventory["runtime_assets"] == []
    assert [profile["id"] for profile in inventory["profiles"]] == ["A", "B", "C"]
    assert all(profile["anonymous_public_ui"] for profile in inventory["profiles"])
