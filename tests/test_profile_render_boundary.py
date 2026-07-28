"""External renderer failures stay behind the private package boundary."""

from typing import cast

import pytest

from agentbench.profile_packages import (
    AgentPageItem,
    AgentPageModel,
    ProfilePackageCompatibilityError,
    ProfilePackageIssueCode,
    ProfileRenderDirective,
    RenderedProfilePage,
)
from agentbench.resilience import (
    ResiliencePlan,
    ResilienceRuntime,
    SuiteMode,
    render_resilient_page,
)
from agentbench.simulator import ControlCapability

CAPABILITY = ControlCapability("profile-render-boundary-control")
MODEL = AgentPageModel(
    "PO-1",
    (AgentPageItem("P-1", "Steel", 1),),
)


def runtime() -> ResilienceRuntime:
    """Return a nominally empty resilience runtime."""
    return ResilienceRuntime(
        ResiliencePlan(SuiteMode.RESILIENCE, 1, ()),
        CAPABILITY,
    )


class RaisingRenderer:
    """A structurally valid renderer that raises private details."""

    @property
    def profile_id(self) -> str:
        """Return a valid private identity."""
        return "boundary-renderer"

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Raise as an untrusted external implementation might."""
        del model, directive
        raise RuntimeError("private-render-secret")  # noqa: EM101


class WrongPageRenderer(RaisingRenderer):
    """A renderer that violates its declared return contract."""

    def render(
        self,
        model: AgentPageModel,
        directive: ProfileRenderDirective,
    ) -> RenderedProfilePage:
        """Return a non-page value through a static cast."""
        del model, directive
        return cast("RenderedProfilePage", object())


@pytest.mark.parametrize("renderer", [RaisingRenderer(), WrongPageRenderer()])
def test_renderer_exceptions_and_wrong_results_are_normalized(renderer: object) -> None:
    """External code cannot leak messages or cause raw attribute errors."""
    with pytest.raises(ProfilePackageCompatibilityError) as error:
        render_resilient_page(
            cast("RaisingRenderer", renderer),
            MODEL,
            runtime(),
        )

    assert error.value.reason_code is ProfilePackageIssueCode.INVALID_PACKAGE
    assert str(error.value) == "profile.invalid_package"
    assert "secret" not in str(error.value)


def test_render_boundary_rejects_wrong_model_and_runtime_types() -> None:
    """Cast-based invalid boundary objects receive the stable package error."""
    with pytest.raises(ProfilePackageCompatibilityError) as bad_model:
        render_resilient_page(
            RaisingRenderer(),
            cast("AgentPageModel", object()),
            runtime(),
        )
    assert bad_model.value.reason_code is ProfilePackageIssueCode.INVALID_PACKAGE

    with pytest.raises(ProfilePackageCompatibilityError) as bad_runtime:
        render_resilient_page(
            RaisingRenderer(),
            MODEL,
            cast("ResilienceRuntime", object()),
        )
    assert bad_runtime.value.reason_code is ProfilePackageIssueCode.INVALID_PACKAGE
