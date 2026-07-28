"""Tests for the repository's pytest safety configuration."""

import pytest

REQUIRED_MARKERS = frozenset({"browser", "local_model", "staging", "isolation"})


def test_required_markers_are_registered(pytestconfig: pytest.Config) -> None:
    """All opt-in execution classes are registered and strict markers are active."""
    configured_markers = {
        marker.partition(":")[0].strip() for marker in pytestconfig.getini("markers")
    }

    assert configured_markers >= REQUIRED_MARKERS
    assert pytestconfig.getoption("strict_markers") is True


def test_unknown_marker_fails_collection(pytester: pytest.Pytester) -> None:
    """A misspelled or unregistered marker is a collection error."""
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.not_registered
        def test_with_unknown_marker():
            pass
        """,
    )

    result = pytester.runpytest("--strict-markers", "--collect-only", "-q")

    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(
        ["*'not_registered' not found in `markers` configuration option*"],
    )
