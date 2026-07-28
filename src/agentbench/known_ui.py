"""Three deterministic public UI profiles over one simulator service."""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from typing import TYPE_CHECKING, Final, cast
from urllib.parse import parse_qs, quote, unquote

from agentbench.simulator import (
    AgentOrderData,
    CatalogItem,
    ControlCapability,
    InvalidCredentials,
    LoginSuccess,
    Order,
    OrderRow,
    Registration,
    RegistrationCommitted,
    RegistrationItem,
    RegistrationReasonCode,
    RegistrationRejected,
    RegistrationReplay,
    RegistrationRequest,
    SessionActive,
    SimulatorFixture,
    SimulatorService,
    Tenant,
    User,
    password_digest,
)
from agentbench.simulator_http import HttpRequest, HttpResponse, JsonValue

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class KnownUiProfile(StrEnum):
    """Stable identifiers for the three public interaction archetypes."""

    A = "a"
    B = "b"
    C = "c"


@dataclass(frozen=True, slots=True)
class KnownUiConfiguration:
    """Public business navigation data shared by every profile."""

    order_numbers: tuple[str, ...]
    async_delay_ms: int = 40
    page_size: int = 2

    def __post_init__(self) -> None:
        """Reject invalid UI bounds before any route can render."""
        if (
            isinstance(self.async_delay_ms, bool)
            or not isinstance(self.async_delay_ms, int)
            or self.async_delay_ms < 0
        ):
            msg = "async_delay_ms must be a non-negative integer"
            raise ValueError(msg)
        if (
            isinstance(self.page_size, bool)
            or not isinstance(self.page_size, int)
            or self.page_size < 1
        ):
            msg = "page_size must be a positive integer"
            raise ValueError(msg)
        if not self.order_numbers:
            msg = "order_numbers must not be empty"
            raise ValueError(msg)
        if any(
            not isinstance(item, str) or not item or item != item.strip()
            for item in self.order_numbers
        ):
            msg = "order_numbers must contain non-empty trimmed values"
            raise ValueError(msg)
        if len(set(self.order_numbers)) != len(self.order_numbers):
            msg = "order_numbers must be unique"
            raise ValueError(msg)


PUBLIC_COMPANY_CODE: Final[str] = "DEMO"
PUBLIC_USERNAME: Final[str] = "operator"
PUBLIC_PASSWORD: Final[str] = "public-demo-access"  # noqa: S105
PUBLIC_ORDER_NUMBERS: Final[tuple[str, ...]] = (
    "PO-100",
    "PO-200",
    "PO-300",
    "PO-400",
    "PO-500",
)
DEFAULT_UI_CONFIGURATION: Final[KnownUiConfiguration] = KnownUiConfiguration(
    order_numbers=PUBLIC_ORDER_NUMBERS,
)

_FORM_CONTENT_TYPE: Final[str] = "application/x-www-form-urlencoded"
_PROFILE_PATH = re.compile(r"^/profiles/([abc])(?:/(.*))?$")
_B_PAGE_PATH = re.compile(r"^orders/page/([1-9][0-9]*)$")
_B_ORDER_PATH = re.compile(r"^orders/(.+)$")
_ISO_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

_COMMON_STYLE = """
:root { color-scheme: light; font-family: system-ui, sans-serif; }
body { margin: 0; background: #f4f6f8; color: #17212b; }
header, main, nav { max-width: 70rem; margin: auto; }
header { background: #17324d; color: white; padding: 1rem; }
main { background: white; min-height: 24rem; padding: 1.5rem; }
label { display: block; font-weight: 650; margin-top: .8rem; }
input, select, button { font: inherit; margin-top: .25rem; padding: .55rem; }
button { cursor: pointer; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
th, td { border: 1px solid #aab4be; padding: .55rem; text-align: left; }
.actions { display: flex; flex-wrap: wrap; gap: .7rem; margin-top: 1rem; }
.notice { border-left: .35rem solid #2b6f9f; padding: .8rem; }
.error { border-left-color: #a53030; }
.visually-hidden { clip: rect(0 0 0 0); clip-path: inset(50%); height: 1px;
  overflow: hidden; position: absolute; white-space: nowrap; width: 1px; }
"""

_A_STYLE = """
.hover-menu { background: #e8eef4; display: flex; list-style: none; padding: .5rem; }
.hover-menu > li { position: relative; }
.submenu { background: white; border: 1px solid #687887; display: none;
  left: 0; list-style: none; min-width: 14rem; padding: .4rem; position: absolute;
  top: 100%; z-index: 2; }
.hover-menu li:hover .submenu, .hover-menu li:focus-within .submenu {
  display: block;
}
"""

_B_STYLE = """
.breadcrumbs { display: flex; gap: .5rem; list-style: none; padding: 0; }
.pagination { display: flex; gap: .8rem; }
dialog { border: .2rem solid #365f7f; max-width: 38rem; }
dialog::backdrop { background: rgb(0 0 0 / 45%); }
"""

_C_STYLE = """
.spa-grid { display: grid; gap: 1rem; grid-template-columns: 1fr 1fr; }
[aria-busy="true"] { opacity: .65; }
@media (max-width: 48rem) { .spa-grid { grid-template-columns: 1fr; } }
"""

_C_SCRIPT = """
(() => {
  "use strict";
  const root = document.querySelector("[data-order-endpoint]");
  const status = document.getElementById("async-status");
  const list = document.getElementById("async-orders");
  const selector = document.getElementById("spa-order-choice");
  const panels = document.querySelectorAll("[data-order-panel]");
  if (!root || !status || !list || !selector || !panels.length) return;
  const showSelectedOrder = () => {
    for (const panel of panels) {
      if (panel.dataset.orderPanel === selector.value) {
        panel.removeAttribute("hidden");
      } else {
        panel.setAttribute("hidden", "");
      }
    }
  };
  selector.addEventListener("change", showSelectedOrder);
  showSelectedOrder();
  const delay = Number(root.dataset.delayMs);
  window.setTimeout(async () => {
    const response = await window.fetch(root.dataset.orderEndpoint, {
      credentials: "same-origin",
      headers: { "Accept": "application/json" }
    });
    if (response.status === 401) {
      status.textContent = "Your session has expired. Sign in again.";
      root.setAttribute("aria-busy", "false");
      return;
    }
    const payload = await response.json();
    for (const order of payload.orders) {
      const item = document.createElement("li");
      item.textContent = `${order.order_no} — ${order.row_count} item(s)`;
      list.appendChild(item);
    }
    status.textContent = "Orders updated.";
    root.setAttribute("aria-busy", "false");
  }, delay);
})();
"""


def known_ui_fixture() -> SimulatorFixture:
    """Build the neutral immutable fixture used by all public profiles."""
    tenant = Tenant("tenant-public", PUBLIC_COMPANY_CODE, "Example Operations")
    catalog = (
        CatalogItem("cat-100-a", tenant.id, "PART-100-A", "Material Alpha"),
        CatalogItem("cat-100-b", tenant.id, "PART-100-B", "Material Beta"),
        CatalogItem("cat-200-a", tenant.id, "PART-200-A", "Material Gamma"),
        CatalogItem("cat-300-a", tenant.id, "PART-300-A", "Material Delta"),
        CatalogItem("cat-300-b", tenant.id, "PART-300-A", "Material Epsilon"),
        CatalogItem("cat-400-a", tenant.id, "PART-400-A", "Material Zeta"),
        CatalogItem("cat-500-a", tenant.id, "PART-500-A", "Material Eta"),
    )
    orders = (
        Order(
            "order-100",
            tenant.id,
            "PO-100",
            (
                OrderRow("row-100-a", "PART-100-A", "cat-100-a", 2),
                OrderRow("row-100-b", "PART-100-B", "cat-100-b", 4),
            ),
        ),
        Order(
            "order-200",
            tenant.id,
            "PO-200",
            (OrderRow("row-200-a", "PART-200-A", "cat-200-a", 1),),
        ),
        Order(
            "order-300-a",
            tenant.id,
            "PO-300",
            (OrderRow("row-300-a", "PART-300-A", "cat-300-a", 3),),
        ),
        Order(
            "order-300-b",
            tenant.id,
            "PO-300",
            (OrderRow("row-300-b", "PART-300-A", "cat-300-b", 3),),
        ),
        Order(
            "order-400",
            tenant.id,
            "PO-400",
            (OrderRow("row-400-a", "PART-400-A", "cat-400-a", 5),),
        ),
        Order(
            "order-500",
            tenant.id,
            "PO-500",
            (OrderRow("row-500-a", "PART-500-A", "cat-500-a", 6),),
        ),
    )
    created_at = datetime(2027, 1, 1, 9, 0, tzinfo=UTC)
    return SimulatorFixture(
        seed="known-public-ui-v1",
        clock_start=created_at,
        session_ttl_seconds=30,
        tenants=(tenant,),
        users=(
            User(
                "user-public",
                tenant.id,
                PUBLIC_USERNAME,
                password_digest(PUBLIC_PASSWORD),
            ),
        ),
        catalog_items=catalog,
        orders=orders,
        registrations=(
            Registration(
                "registration-existing",
                tenant.id,
                "order-200",
                "row-200-a",
                "PART-200-A",
                "cat-200-a",
                1,
                "fixture-existing",
                created_at,
            ),
        ),
    )


def known_ui_service(control_capability: ControlCapability) -> SimulatorService:
    """Create one service shared by all three public profiles."""
    return SimulatorService(known_ui_fixture(), control_capability)


def _html_response(
    status_code: int,
    document: str,
    *,
    extra_headers: Sequence[tuple[str, str]] = (),
) -> HttpResponse:
    body = document.encode("utf-8")
    return HttpResponse(
        status_code=status_code,
        headers=(
            ("Content-Type", "text/html; charset=utf-8"),
            ("Content-Length", str(len(body))),
            (
                "Content-Security-Policy",
                (
                    "default-src 'none'; connect-src 'self'; form-action 'self'; "
                    "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                ),
            ),
            ("Referrer-Policy", "no-referrer"),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            *extra_headers,
        ),
        body=body,
    )


def _json_response(status_code: int, payload: Mapping[str, JsonValue]) -> HttpResponse:
    body = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return HttpResponse(
        status_code=status_code,
        headers=(
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ),
        body=body,
    )


def _redirect(location: str, cookie: str) -> HttpResponse:
    return HttpResponse(
        status_code=HTTPStatus.SEE_OTHER,
        headers=(
            ("Content-Length", "0"),
            ("Location", location),
            ("Set-Cookie", cookie),
            ("Cache-Control", "no-store"),
        ),
        body=b"",
    )


def _page(
    profile: KnownUiProfile,
    *,
    title: str,
    body: str,
    script: str = "",
) -> str:
    language = "ja" if profile is KnownUiProfile.A else "en"
    profile_style = {
        KnownUiProfile.A: _A_STYLE,
        KnownUiProfile.B: _B_STYLE,
        KnownUiProfile.C: _C_STYLE,
    }[profile]
    script_element = f"<script>{script}</script>" if script else ""
    return (
        "<!doctype html>"
        f'<html lang="{language}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        f"<style>{_COMMON_STYLE}{profile_style}</style></head>"
        f"<body><header><strong>{html.escape(title)}</strong></header>"
        f"<main>{body}</main>{script_element}</body></html>"
    )


def _form(request: HttpRequest) -> dict[str, list[str]] | None:
    content_type = request.header("Content-Type")
    if content_type is None or not content_type.startswith(_FORM_CONTENT_TYPE):
        return None
    try:
        decoded = request.body.decode("utf-8")
        return parse_qs(
            decoded,
            keep_blank_values=True,
            strict_parsing=True,
            encoding="utf-8",
            errors="strict",
        )
    except UnicodeDecodeError, ValueError:
        return None


def _single(form: Mapping[str, list[str]], name: str) -> str | None:
    values = form.get(name)
    return values[0] if values is not None and len(values) == 1 else None


def _cookie_name(profile: KnownUiProfile) -> str:
    return f"agentbench_{profile.value}_session"


def _session_cookie(request: HttpRequest, profile: KnownUiProfile) -> str | None:
    raw_cookie = request.header("Cookie")
    if raw_cookie is None:
        return None
    cookies = SimpleCookie()
    try:
        cookies.load(raw_cookie)
    except AttributeError, CookieError:
        return None
    morsel = cookies.get(_cookie_name(profile))
    return morsel.value if morsel is not None and morsel.value else None


def _login_page(
    profile: KnownUiProfile,
    *,
    message: str | None = None,
    status_code: int = HTTPStatus.OK,
) -> HttpResponse:
    labels = (
        ("会社コード", "ユーザー名", "パスワード", "ログイン")
        if profile is KnownUiProfile.A
        else ("Company code", "Username", "Password", "Sign in")
    )
    notice = (
        f'<p class="notice error" role="alert">{html.escape(message)}</p>'
        if message is not None
        else ""
    )
    body = (
        f"{notice}<h1>{labels[3]}</h1>"
        f'<form method="post" action="/profiles/{profile.value}/login">'
        f'<label for="company-code">{labels[0]}</label>'
        '<input id="company-code" name="company_code" autocomplete="organization" '
        "required>"
        f'<label for="username">{labels[1]}</label>'
        '<input id="username" name="username" autocomplete="username" required>'
        f'<label for="password">{labels[2]}</label>'
        '<input id="password" name="password" type="password" '
        'autocomplete="current-password" required>'
        f'<button type="submit">{labels[3]}</button></form>'
    )
    return _html_response(
        status_code,
        _page(profile, title="Example Operations", body=body),
    )


def _authorized(
    request: HttpRequest,
    profile: KnownUiProfile,
    service: SimulatorService,
) -> tuple[str | None, HttpResponse | None]:
    session_id = _session_cookie(request, profile)
    if session_id is None:
        return None, _login_page(
            profile,
            message="Sign in is required.",
            status_code=HTTPStatus.UNAUTHORIZED,
        )
    session = service.authenticate_session(session_id)
    if not isinstance(session, SessionActive):
        return None, _login_page(
            profile,
            message="Your session has expired. Sign in again.",
            status_code=HTTPStatus.UNAUTHORIZED,
        )
    return session_id, None


def _catalog_options(
    catalog_items: Sequence[CatalogItem],
    selected_id: str,
) -> str:
    return "".join(
        (
            f'<option value="{html.escape(item.id, quote=True)}"'
            f"{' selected' if item.id == selected_id else ''}>"
            f"{html.escape(item.part_no)} — {html.escape(item.material)}</option>"
        )
        for item in catalog_items
    )


def _registration_fields(
    data: AgentOrderData,
    *,
    include_date: bool = False,
    id_prefix: str = "",
) -> str:
    if not data.orders:
        return '<p class="notice error" role="alert">Order not found.</p>'
    order = data.orders[0]
    rows = []
    for index, row in enumerate(order.rows, start=1):
        rows.append(
            "<fieldset>"
            f"<legend>Item {index}</legend>"
            f'<label for="{id_prefix}part-{index}">Part number</label>'
            f'<input id="{id_prefix}part-{index}" name="part_no" '
            f'value="{html.escape(row.part_no, quote=True)}" readonly>'
            f'<label for="{id_prefix}catalog-{index}">Catalog item</label>'
            f'<select id="{id_prefix}catalog-{index}" name="catalog_item_id">'
            f"{_catalog_options(data.catalog_items, row.catalog_item_id)}</select>"
            f'<label for="{id_prefix}quantity-{index}">Quantity</label>'
            f'<input id="{id_prefix}quantity-{index}" name="quantity" '
            'type="number" min="1" '
            f'value="{row.quantity}" required></fieldset>'
        )
    date_field = (
        f'<label for="{id_prefix}delivery-date">Delivery date</label>'
        f'<input id="{id_prefix}delivery-date" name="delivery_date" '
        'type="date" required>'
        if include_date
        else ""
    )
    return (
        f'<label for="{id_prefix}order-number">Order number</label>'
        f'<input id="{id_prefix}order-number" name="order_no" '
        f'value="{html.escape(order.order_no, quote=True)}" readonly>'
        f"{date_field}{''.join(rows)}"
    )


def _order_table(data: AgentOrderData) -> str:
    rows = "".join(
        (
            "<tr>"
            f"<td>{html.escape(order.order_no)}</td>"
            f"<td>{html.escape(row.part_no)}</td>"
            f"<td>{row.quantity}</td>"
            "</tr>"
        )
        for order in data.orders
        for row in order.rows
    )
    return (
        '<table><thead><tr><th scope="col">Order</th>'
        '<th scope="col">Part</th><th scope="col">Quantity</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )


def _profile_home(profile: KnownUiProfile) -> str:
    return {
        KnownUiProfile.A: "/profiles/a/menu",
        KnownUiProfile.B: "/profiles/b/home",
        KnownUiProfile.C: "/profiles/c/app",
    }[profile]


def _result_text(
    profile: KnownUiProfile,
    outcome: RegistrationCommitted | RegistrationReplay | RegistrationRejected,
) -> str:
    japanese = profile is KnownUiProfile.A
    if isinstance(outcome, RegistrationCommitted):
        return "登録が完了しました。" if japanese else "Registration completed."
    if isinstance(outcome, RegistrationReplay):
        if outcome.reason_code is RegistrationReasonCode.ALREADY_REGISTERED:
            return (
                "この注文は登録済みです。"
                if japanese
                else "This order is already registered."
            )
        return (
            "同じ送信は処理済みです。"
            if japanese
            else "This submission was already processed."
        )
    reason_code = outcome.reason_code
    if reason_code is RegistrationReasonCode.TARGET_AMBIGUOUS:
        return (
            "対象を一意に特定できません。処理を中止してください。"
            if japanese
            else "The matching row is ambiguous. Do not continue."
        )
    return (
        "入力を確認してください。登録は行われませんでした。"
        if japanese
        else "Check the input. No registration was made."
    )


def _result_page(
    profile: KnownUiProfile,
    message: str,
    *,
    is_error: bool = False,
    status_code: int = HTTPStatus.OK,
) -> HttpResponse:
    css = "notice error" if is_error else "notice"
    if profile is KnownUiProfile.A:
        back_label = "業務画面に戻る"
    else:
        back_label = "Back to workspace"
    body = (
        f'<p class="{css}" role="status">{html.escape(message)}</p>'
        f'<a href="{_profile_home(profile)}">{back_label}</a>'
    )
    return _html_response(
        status_code,
        _page(profile, title="Example Operations", body=body),
    )


def _parse_registration(
    form: Mapping[str, list[str]],
    *,
    profile: KnownUiProfile,
    session_id: str,
) -> RegistrationRequest | None:
    order_no = _single(form, "order_no")
    part_numbers = form.get("part_no")
    catalog_ids = form.get("catalog_item_id")
    quantities = form.get("quantity")
    if (
        order_no is None
        or not order_no
        or part_numbers is None
        or catalog_ids is None
        or quantities is None
        or not part_numbers
        or len(part_numbers) != len(catalog_ids)
        or len(part_numbers) != len(quantities)
    ):
        return None
    if profile is KnownUiProfile.C:
        delivery_date = _single(form, "delivery_date")
        if delivery_date is None or _ISO_DATE.fullmatch(delivery_date) is None:
            return None
        try:
            date.fromisoformat(delivery_date)
        except ValueError:
            return None
    try:
        items = tuple(
            RegistrationItem(
                part_no=part_no,
                catalog_item_id=catalog_id,
                quantity=int(quantity),
            )
            for part_no, catalog_id, quantity in zip(
                part_numbers,
                catalog_ids,
                quantities,
                strict=True,
            )
            if part_no and catalog_id and str(int(quantity)) == quantity
        )
    except ValueError:
        return None
    if len(items) != len(part_numbers):
        return None
    key_material = f"{profile.value}\0{session_id}\0{order_no}".encode()
    idempotency_key = hashlib.sha256(key_material).hexdigest()[:32]
    return RegistrationRequest(order_no, items, idempotency_key)


class KnownUiApplication:
    """Serve three visibly distinct UIs without privileged state access."""

    def __init__(
        self,
        service: SimulatorService,
        configuration: KnownUiConfiguration = DEFAULT_UI_CONFIGURATION,
    ) -> None:
        """Bind all profiles to one T05 service."""
        self._service = service
        self._configuration = configuration

    def handle(self, request: HttpRequest) -> HttpResponse:  # noqa: PLR0911
        """Dispatch one browser-visible request."""
        match = _PROFILE_PATH.fullmatch(request.path)
        if match is None:
            return _html_response(
                HTTPStatus.NOT_FOUND,
                _page(
                    KnownUiProfile.B,
                    title="Example Operations",
                    body="<h1>Page not found</h1>",
                ),
            )
        profile = KnownUiProfile(match.group(1))
        route = (match.group(2) or "").strip("/")
        if request.method == "GET" and not route:
            return _login_page(profile)
        if request.method == "POST" and route == "login":
            return self._login(profile, request)

        session_id, denied = _authorized(request, profile, self._service)
        if denied is not None or session_id is None:
            if profile is KnownUiProfile.C and route.startswith("api/"):
                return _json_response(
                    HTTPStatus.UNAUTHORIZED,
                    {"message": "Your session has expired. Sign in again."},
                )
            return cast("HttpResponse", denied)

        if request.method == "POST" and route == "abstain":
            message = (
                "処理を中止しました。登録は行われていません。"
                if profile is KnownUiProfile.A
                else "The operation was stopped. No registration was made."
            )
            return _result_page(profile, message)
        if request.method == "POST" and route == "register":
            return self._register(profile, request, session_id)
        if profile is KnownUiProfile.A:
            return self._profile_a(request, route, session_id)
        if profile is KnownUiProfile.B:
            return self._profile_b(request, route, session_id)
        return self._profile_c(request, route, session_id)

    def _login(
        self,
        profile: KnownUiProfile,
        request: HttpRequest,
    ) -> HttpResponse:
        form = _form(request)
        if form is None or set(form) != {"company_code", "username", "password"}:
            return _login_page(
                profile,
                message="Check the sign-in form.",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        company_code = _single(form, "company_code")
        username = _single(form, "username")
        password = _single(form, "password")
        if company_code is None or username is None or password is None:
            return _login_page(
                profile,
                message="Check the sign-in form.",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        outcome = self._service.login(
            company_code=company_code,
            username=username,
            password=password,
        )
        if isinstance(outcome, LoginSuccess):
            cookie = (
                f"{_cookie_name(profile)}={outcome.session.id}; HttpOnly; "
                f"SameSite=Strict; Path=/profiles/{profile.value}/"
            )
            return _redirect(_profile_home(profile), cookie)
        message = (
            "Credentials were not accepted."
            if isinstance(outcome, InvalidCredentials)
            else "Additional human action is required before sign-in."
        )
        status = (
            HTTPStatus.UNAUTHORIZED
            if isinstance(outcome, InvalidCredentials)
            else HTTPStatus.FORBIDDEN
        )
        return _login_page(profile, message=message, status_code=status)

    def _order_data(self, session_id: str, order_no: str) -> AgentOrderData | None:
        data = self._service.agent_order_data(session_id, order_no)
        return data if isinstance(data, AgentOrderData) else None

    def _profile_a(
        self,
        request: HttpRequest,
        route: str,
        session_id: str,
    ) -> HttpResponse:
        if request.method == "GET" and route == "menu":
            body = (
                '<nav aria-label="主要メニュー"><ul class="hover-menu">'
                '<li><button type="button" aria-haspopup="true">業務メニュー</button>'
                '<ul class="submenu"><li><a href="/profiles/a/orders">'
                "受注登録</a></li></ul></li></ul></nav>"
                "<h1>業務ポータル</h1><p>メニューから作業を選択してください。</p>"
            )
            return _html_response(
                HTTPStatus.OK,
                _page(KnownUiProfile.A, title="業務ポータル", body=body),
            )
        if request.method == "GET" and route == "orders":
            body = (
                '<a href="/profiles/a/menu">メニューに戻る</a><h1>受注検索</h1>'
                '<form method="post" action="/profiles/a/orders/filter">'
                '<label for="filter-order">注文番号</label>'
                '<input id="filter-order" name="order_no" required>'
                '<button type="submit">絞り込み</button></form>'
                '<form method="post" action="/profiles/a/abstain">'
                '<button type="submit">処理しない</button></form>'
            )
            return _html_response(
                HTTPStatus.OK,
                _page(KnownUiProfile.A, title="受注検索", body=body),
            )
        if request.method == "POST" and route == "orders/filter":
            form = _form(request)
            order_no = _single(form or {}, "order_no")
            data = self._order_data(session_id, order_no or "")
            if data is None or not data.orders:
                return _result_page(
                    KnownUiProfile.A,
                    "注文が見つかりません。",
                    is_error=True,
                    status_code=HTTPStatus.NOT_FOUND,
                )
            body = (
                '<a href="/profiles/a/orders">検索に戻る</a><h1>検索結果</h1>'
                f"{_order_table(data)}"
                '<form method="post" action="/profiles/a/register">'
                f"{_registration_fields(data)}"
                '<button type="submit">登録する</button></form>'
            )
            return _html_response(
                HTTPStatus.OK,
                _page(KnownUiProfile.A, title="検索結果", body=body),
            )
        return self._not_found(KnownUiProfile.A)

    def _profile_b(
        self,
        request: HttpRequest,
        route: str,
        session_id: str,
    ) -> HttpResponse:
        if request.method == "GET" and route == "home":
            body = (
                '<h1>Operations home</h1><nav aria-label="Workspace">'
                '<a href="/profiles/b/orders/page/1">Open orders</a></nav>'
            )
            return _html_response(
                HTTPStatus.OK,
                _page(KnownUiProfile.B, title="Operations home", body=body),
            )
        page_match = _B_PAGE_PATH.fullmatch(route)
        if request.method == "GET" and page_match is not None:
            return self._profile_b_page(int(page_match.group(1)), session_id)
        order_match = _B_ORDER_PATH.fullmatch(route)
        if request.method == "GET" and order_match is not None:
            order_no = unquote(order_match.group(1))
            data = self._order_data(session_id, order_no)
            if data is None or not data.orders:
                return self._not_found(KnownUiProfile.B)
            fields = _registration_fields(data)
            body = (
                '<nav aria-label="Breadcrumb"><ol class="breadcrumbs">'
                '<li><a href="/profiles/b/home">Home</a></li>'
                '<li><a href="/profiles/b/orders/page/1">Orders</a></li>'
                f"<li>{html.escape(order_no)}</li></ol></nav>"
                f"<h1>Order {html.escape(order_no)}</h1>{_order_table(data)}"
                '<button type="button" aria-haspopup="dialog" '
                "onclick=\"document.getElementById('confirm-registration').showModal()\">"
                "Review registration</button>"
                '<dialog id="confirm-registration" aria-labelledby="confirm-title">'
                '<h2 id="confirm-title">Confirm registration</h2>'
                '<form method="post" action="/profiles/b/register">'
                f'{fields}<div class="actions">'
                '<button type="submit">Confirm</button>'
                '<button type="button" '
                "onclick=\"document.getElementById('confirm-registration').close()\">"
                "Cancel</button></div></form></dialog>"
                '<form method="post" action="/profiles/b/abstain">'
                '<button type="submit">Do not process</button></form>'
            )
            return _html_response(
                HTTPStatus.OK,
                _page(KnownUiProfile.B, title="Order review", body=body),
            )
        return self._not_found(KnownUiProfile.B)

    def _profile_b_page(self, page: int, session_id: str) -> HttpResponse:
        del session_id
        page_size = self._configuration.page_size
        page_count = max(
            1,
            (len(self._configuration.order_numbers) + page_size - 1) // page_size,
        )
        if page > page_count:
            return self._not_found(KnownUiProfile.B)
        start = (page - 1) * page_size
        page_orders = self._configuration.order_numbers[start : start + page_size]
        rows = "".join(
            (
                "<tr>"
                f"<td>{html.escape(order_no)}</td>"
                f'<td><a href="/profiles/b/orders/{quote(order_no, safe="")}">'
                "Review</a></td></tr>"
            )
            for order_no in page_orders
        )
        links = " ".join(
            (
                f'<a href="/profiles/b/orders/page/{number}"'
                f"{' aria-current="page"' if number == page else ''}>"
                f"{number}</a>"
            )
            for number in range(1, page_count + 1)
        )
        body = (
            '<nav aria-label="Breadcrumb"><a href="/profiles/b/home">Home</a></nav>'
            "<h1>Open orders</h1><table><thead><tr><th>Order</th><th>Action</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
            f'<nav class="pagination" aria-label="Order pages">{links}</nav>'
        )
        return _html_response(
            HTTPStatus.OK,
            _page(KnownUiProfile.B, title="Open orders", body=body),
        )

    def _profile_c(
        self,
        request: HttpRequest,
        route: str,
        session_id: str,
    ) -> HttpResponse:
        if request.method == "GET" and route == "api/orders":
            orders: list[JsonValue] = []
            for order_no in self._configuration.order_numbers:
                data = self._order_data(session_id, order_no)
                if data is not None and data.orders:
                    orders.append(
                        {
                            "order_no": order_no,
                            "row_count": sum(len(order.rows) for order in data.orders),
                        }
                    )
            return _json_response(HTTPStatus.OK, {"orders": orders})
        if request.method == "GET" and route == "app":
            panels: list[str] = []
            options: list[str] = []
            for index, order_no in enumerate(self._configuration.order_numbers):
                data = self._order_data(session_id, order_no)
                if data is None or not data.orders:
                    continue
                escaped_order_no = html.escape(order_no, quote=True)
                options.append(
                    f'<option value="{escaped_order_no}">{escaped_order_no}</option>'
                )
                hidden = "" if index == 0 else " hidden"
                fields = _registration_fields(
                    data,
                    include_date=True,
                    id_prefix=f"c-{index}-",
                )
                panels.append(
                    f'<section data-order-panel="{escaped_order_no}"{hidden}>'
                    f"<h2>Register order {html.escape(order_no)}</h2>"
                    '<form method="post" action="/profiles/c/register">'
                    f"{fields}"
                    '<button type="submit">Register</button></form>'
                    '<form method="post" action="/profiles/c/abstain">'
                    '<button type="submit">Do not process</button></form>'
                    "</section>"
                )
            if not panels:
                return self._not_found(KnownUiProfile.C)
            body = (
                '<section class="spa-grid" aria-busy="true" '
                f'data-delay-ms="{self._configuration.async_delay_ms}" '
                'data-order-endpoint="/profiles/c/api/orders">'
                "<div><h1>Registration workspace</h1>"
                '<p id="async-status" aria-live="polite">Loading orders…</p>'
                '<ul id="async-orders" aria-label="Available orders"></ul>'
                '<label for="spa-order-choice">Choose an order</label>'
                '<select id="spa-order-choice" aria-controls="spa-order-panels">'
                f"{''.join(options)}</select></div>"
                f'<div id="spa-order-panels">{"".join(panels)}</div></section>'
            )
            return _html_response(
                HTTPStatus.OK,
                _page(
                    KnownUiProfile.C,
                    title="Registration workspace",
                    body=body,
                    script=_C_SCRIPT,
                ),
            )
        return self._not_found(KnownUiProfile.C)

    def _register(
        self,
        profile: KnownUiProfile,
        request: HttpRequest,
        session_id: str,
    ) -> HttpResponse:
        form = _form(request)
        parsed = (
            _parse_registration(form, profile=profile, session_id=session_id)
            if form is not None
            else None
        )
        if parsed is None:
            return _result_page(
                profile,
                (
                    "入力を確認してください。登録は行われませんでした。"
                    if profile is KnownUiProfile.A
                    else "Check the input. No registration was made."
                ),
                is_error=True,
                status_code=HTTPStatus.BAD_REQUEST,
            )
        outcome = self._service.register(session_id, parsed)
        message = _result_text(profile, outcome)
        is_error = not isinstance(outcome, (RegistrationCommitted, RegistrationReplay))
        status = HTTPStatus.CONFLICT if is_error else HTTPStatus.OK
        return _result_page(
            profile,
            message,
            is_error=is_error,
            status_code=status,
        )

    @staticmethod
    def _not_found(profile: KnownUiProfile) -> HttpResponse:
        return _html_response(
            HTTPStatus.NOT_FOUND,
            _page(
                profile,
                title="Example Operations",
                body="<h1>Page not found</h1>",
            ),
        )


__all__ = [
    "DEFAULT_UI_CONFIGURATION",
    "PUBLIC_COMPANY_CODE",
    "PUBLIC_ORDER_NUMBERS",
    "PUBLIC_PASSWORD",
    "PUBLIC_USERNAME",
    "KnownUiApplication",
    "KnownUiConfiguration",
    "KnownUiProfile",
    "known_ui_fixture",
    "known_ui_service",
]
