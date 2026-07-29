"""Protected real-browser conformance for the external holdout package."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from agentbench.profile_packages import (
    AgentPageItem,
    AgentPageModel,
    ProfileRenderDirective,
    ProfileVisibility,
    discover_installed_profile_registry,
    validate_agent_visible_page,
)
from agentbench.simulator import ControlCapability

if TYPE_CHECKING:
    from playwright.sync_api import Page

_CAPABILITY = ControlCapability("t18-protected-holdout-conformance")
_EXPECTED_EXTERNAL_PROFILES = 2


def _run_external_conformance(
    browser_page: Page,
) -> None:
    """Validate private renderers while keeping all values inside this boundary."""
    registry = discover_installed_profile_registry(_CAPABILITY)
    records = registry.privileged_records(_CAPABILITY)
    assert len(records) == _EXPECTED_EXTERNAL_PROFILES
    assert len({record.profile_id for record in records}) == len(records)
    model = AgentPageModel(
        order_no="PO-CONFORMANCE",
        items=(AgentPageItem(part_no="P-1", material="Steel", quantity=1),),
    )

    for record in records:
        assert record.package_manifest.visibility is ProfileVisibility.PRIVILEGED
        rendered = record.renderer.render(model, ProfileRenderDirective())
        safe = validate_agent_visible_page(
            rendered,
            private_profile_id=record.profile_id,
        )
        browser_page.set_content(safe.html, wait_until="domcontentloaded")
        assert browser_page.locator("body").inner_text().strip()
        assert browser_page.locator("body").count() == 1


@pytest.mark.browser
@pytest.mark.holdout
def test_external_profiles_render_through_real_chromium(
    browser_page: Page,
) -> None:
    """Require two private-compatible renderers without publishing their content."""
    try:
        _run_external_conformance(browser_page)
    except Exception:  # noqa: BLE001 - protected values must not enter CI output.
        pytest.fail("protected profile conformance failed", pytrace=False)
