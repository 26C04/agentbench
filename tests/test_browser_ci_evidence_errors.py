"""Best-effort failure evidence exception policy tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from agentbench.browser_ci import capture_failure_evidence_best_effort

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agentbench.browser_contract import BrowserToolEvent


@dataclass(slots=True)
class RaisingCapture:
    """Evidence capture that raises the caller-selected base exception."""

    error: BaseException

    def capture_failure(
        self,
        *,
        node_id: str,
        events: Sequence[BrowserToolEvent],
        forbidden_sentinels: Sequence[str],
    ) -> str:
        """Raise without incorporating any supplied evidence values."""
        del node_id, events, forbidden_sentinels
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("provider-internal-value"),
        OSError("filesystem-internal-value"),
        ValueError("adapter-internal-value"),
    ],
)
def test_all_ordinary_evidence_exceptions_are_value_safely_suppressed(
    error: Exception,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No ordinary evidence error can replace or annotate the original failure."""
    capture_failure_evidence_best_effort(
        RaisingCapture(error),
        node_id="original-test",
        events=(),
        forbidden_sentinels=("credential-value",),
    )

    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "signal",
    [KeyboardInterrupt(), SystemExit(2)],
)
def test_process_control_base_exceptions_are_not_suppressed(
    signal: BaseException,
) -> None:
    """KeyboardInterrupt and SystemExit retain normal process-control semantics."""
    with pytest.raises(type(signal)):
        capture_failure_evidence_best_effort(
            RaisingCapture(signal),
            node_id="interrupted-test",
            events=(),
            forbidden_sentinels=("credential-value",),
        )
