"""Separator and compact-form regressions for agent-output sanitization."""

import pytest

from agentbench.profile_packages import (
    ProfilePackageCompatibilityError,
    ProfilePackageIssueCode,
    RenderedProfilePage,
    validate_agent_visible_page,
)

_FORBIDDEN_CONCEPTS = (
    ("hold", "out"),
    ("ground", "truth"),
    ("expected", "action"),
    ("modal", "interruption"),
    ("label", "dom", "reorder"),
    ("session", "expiry"),
    ("first", "failure"),
    ("download", "failure"),
)


def _variants(tokens: tuple[str, ...]) -> tuple[str, ...]:
    """Return spaced, punctuated, compact, and camel-style spellings."""
    return (
        " ".join(tokens),
        "-".join(tokens),
        "_".join(tokens),
        "".join(tokens),
        tokens[0] + "".join(token.title() for token in tokens[1:]),
    )


_FORBIDDEN_VARIANTS = tuple(
    variant for concept in _FORBIDDEN_CONCEPTS for variant in _variants(concept)
)


@pytest.mark.parametrize("location", ["attribute", "body", "snapshot"])
@pytest.mark.parametrize("variant", _FORBIDDEN_VARIANTS)
def test_forbidden_concept_variants_fail_closed_in_every_render_surface(
    location: str,
    variant: str,
) -> None:
    """HTML attributes, body text, and snapshots share one strict boundary."""
    html = "<main>safe</main>"
    snapshot = "main>safe"
    if location == "attribute":
        html = f"<main data-benchmark='{variant}'>safe</main>"
    elif location == "body":
        html = f"<main>{variant}</main>"
    else:
        snapshot = f"main>{variant}"

    with pytest.raises(ProfilePackageCompatibilityError) as error:
        validate_agent_visible_page(
            RenderedProfilePage(html=html, snapshot=snapshot),
            private_profile_id="fixture-alpha",
        )

    assert error.value.reason_code is ProfilePackageIssueCode.AGENT_CONTENT_REJECTED


def test_single_word_boundaries_do_not_reject_unknown_or_inflections() -> None:
    """The forbidden `known` token is not a substring test."""
    page = RenderedProfilePage(
        html=(
            "<main data-state='unknown'>unknown unexpected modality delayedness</main>"
        ),
        snapshot="main>unknown>unexpected>modality>delayedness",
    )

    assert (
        validate_agent_visible_page(
            page,
            private_profile_id="fixture-alpha",
        )
        is page
    )
