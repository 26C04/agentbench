"""Fail-closed boundary regressions for resilience configuration."""

from collections.abc import Callable, Iterator  # noqa: TC003
from typing import cast

import pytest

from agentbench.resilience import (
    PerturbationApplication,
    PerturbationDeclaration,
    PerturbationKind,
    ResilienceConfigurationError,
    ResilienceIssueCode,
    ResiliencePlan,
    ResilienceRuntime,
    RuntimeEvent,
    SuiteMode,
    derive_resilience_plan,
)
from agentbench.simulator import ControlCapability

CAPABILITY = ControlCapability("resilience-boundary-control")


def application(
    kind: PerturbationKind = PerturbationKind.DELAY,
    *,
    order: int = 10,
    event: RuntimeEvent = RuntimeEvent.DATA_REQUEST,
    trigger_index: int = 1,
    parameters: tuple[tuple[str, int], ...] = (("delay_ms", 1),),
) -> PerturbationApplication:
    """Build one valid application for direct plan-boundary tests."""
    return PerturbationApplication(
        kind=kind,
        order=order,
        event=event,
        trigger_index=trigger_index,
        parameters=parameters,
    )


def assert_invalid(call: object) -> None:
    """Run a zero-argument callable and assert the stable rejection code."""
    typed_call = cast("Callable[[], object]", call)
    with pytest.raises(ResilienceConfigurationError) as error:
        typed_call()
    assert error.value.reason_code is ResilienceIssueCode.INVALID_DECLARATION
    assert str(error.value) == "resilience.invalid_declaration"


@pytest.mark.parametrize("value", ["standard", "resilience", b"standard", 1])
def test_suite_mode_requires_the_enum_instance(value: object) -> None:
    """Cast strings cannot bypass nominal/adversity suite separation."""
    assert_invalid(
        lambda: derive_resilience_plan(
            seed=1,
            suite=cast("SuiteMode", value),
        )
    )
    assert_invalid(
        lambda: ResiliencePlan(
            suite=cast("SuiteMode", value),
            seed=1,
            applications=(),
        )
    )


def test_standard_suite_cannot_receive_hand_built_applications() -> None:
    """The nominal suite stays empty even with a valid hand-built effect."""
    assert_invalid(
        lambda: ResiliencePlan(
            suite=SuiteMode.STANDARD,
            seed=1,
            applications=(application(),),
        )
    )


def test_application_rejects_coercible_scalar_types() -> None:
    """Enum strings, booleans, negative orders, and zero triggers fail closed."""
    assert_invalid(
        lambda: PerturbationApplication(
            kind=cast("PerturbationKind", "delay"),
            order=10,
            event=RuntimeEvent.DATA_REQUEST,
            trigger_index=1,
            parameters=(),
        )
    )
    assert_invalid(
        lambda: PerturbationApplication(
            kind=PerturbationKind.DELAY,
            order=cast("int", True),  # noqa: FBT003
            event=RuntimeEvent.DATA_REQUEST,
            trigger_index=1,
            parameters=(),
        )
    )
    assert_invalid(
        lambda: PerturbationApplication(
            kind=PerturbationKind.DELAY,
            order=-1,
            event=RuntimeEvent.DATA_REQUEST,
            trigger_index=1,
            parameters=(),
        )
    )
    assert_invalid(
        lambda: PerturbationApplication(
            kind=PerturbationKind.DELAY,
            order=10,
            event=cast("RuntimeEvent", "data_request"),
            trigger_index=1,
            parameters=(),
        )
    )
    assert_invalid(
        lambda: PerturbationApplication(
            kind=PerturbationKind.DELAY,
            order=10,
            event=RuntimeEvent.DATA_REQUEST,
            trigger_index=cast("int", True),  # noqa: FBT003
            parameters=(),
        )
    )
    assert_invalid(
        lambda: PerturbationApplication(
            kind=PerturbationKind.DELAY,
            order=10,
            event=RuntimeEvent.DATA_REQUEST,
            trigger_index=0,
            parameters=(),
        )
    )


def test_application_parameters_must_be_canonical_unique_integer_pairs() -> None:
    """Lists, malformed pairs, duplicates, unsorted names, and coercions fail."""
    invalid_parameters = (
        cast("tuple[tuple[str, int], ...]", [("delay_ms", 1)]),
        cast("tuple[tuple[str, int], ...]", (("delay_ms",),)),
        (("delay_ms", 1), ("delay_ms", 2)),
        (("z", 1), ("a", 2)),
        (("delay_ms", -1),),
        cast("tuple[tuple[str, int], ...]", (("delay_ms", "1"),)),
        cast("tuple[tuple[str, int], ...]", ((b"delay_ms", 1),)),
    )
    for parameters in invalid_parameters:
        assert_invalid(
            lambda parameters=parameters: PerturbationApplication(
                kind=PerturbationKind.DELAY,
                order=10,
                event=RuntimeEvent.DATA_REQUEST,
                trigger_index=1,
                parameters=parameters,
            )
        )


def test_plan_rejects_wrong_container_items_order_and_duplicates() -> None:
    """Every hand-built plan receives the same validation as derived plans."""
    first = application()
    second = application(
        PerturbationKind.FIRST_FAILURE,
        order=20,
        event=RuntimeEvent.ACTION,
        parameters=(("failure_variant", 1),),
    )
    duplicate_kind = application(order=20)
    duplicate_order = application(
        PerturbationKind.FIRST_FAILURE,
        order=10,
        event=RuntimeEvent.ACTION,
        parameters=(("failure_variant", 1),),
    )
    invalid_applications = (
        cast("tuple[PerturbationApplication, ...]", [first]),
        cast("tuple[PerturbationApplication, ...]", (object(),)),
        (second, first),
    )
    for applications in invalid_applications:
        assert_invalid(
            lambda applications=applications: ResiliencePlan(
                suite=SuiteMode.RESILIENCE,
                seed=1,
                applications=applications,
            )
        )

    with pytest.raises(ResilienceConfigurationError) as duplicate_dimension:
        ResiliencePlan(
            suite=SuiteMode.RESILIENCE,
            seed=1,
            applications=(first, duplicate_kind),
        )
    assert (
        duplicate_dimension.value.reason_code is ResilienceIssueCode.DUPLICATE_DIMENSION
    )

    with pytest.raises(ResilienceConfigurationError) as duplicate_order_error:
        ResiliencePlan(
            suite=SuiteMode.RESILIENCE,
            seed=1,
            applications=(first, duplicate_order),
        )
    assert (
        duplicate_order_error.value.reason_code is ResilienceIssueCode.DUPLICATE_ORDER
    )


class BrokenDeclarations:
    """An untrusted iterable that raises private implementation details."""

    def __iter__(self) -> Iterator[PerturbationDeclaration]:
        """Raise an untrusted exception while declarations are enumerated."""
        raise RuntimeError("private-declaration-secret")  # noqa: EM101


def test_declaration_iteration_and_item_types_are_normalized() -> None:
    """External iterable failures never leak their exception text or raw items."""
    for declarations in (
        cast("tuple[PerturbationDeclaration, ...]", (object(),)),
        cast("tuple[PerturbationDeclaration, ...]", BrokenDeclarations()),
    ):
        with pytest.raises(ResilienceConfigurationError) as error:
            derive_resilience_plan(
                seed=1,
                suite=SuiteMode.RESILIENCE,
                declarations=declarations,
            )
        assert error.value.reason_code is ResilienceIssueCode.INVALID_DECLARATION
        assert "secret" not in str(error.value)


def test_runtime_accepts_only_valid_plan_and_event_instances() -> None:
    """Malformed runtime inputs are stable errors, not KeyError or AttributeError."""
    assert_invalid(
        lambda: ResilienceRuntime(
            cast("ResiliencePlan", object()),
            CAPABILITY,
        )
    )
    runtime = ResilienceRuntime(
        ResiliencePlan(SuiteMode.RESILIENCE, 1, ()),
        CAPABILITY,
    )
    assert_invalid(lambda: runtime.apply(cast("RuntimeEvent", "action")))


@pytest.mark.parametrize(
    ("kind", "event"),
    [
        (PerturbationKind.FIRST_FAILURE, RuntimeEvent.ACTION),
        (PerturbationKind.DOWNLOAD_FAILURE, RuntimeEvent.DOWNLOAD),
    ],
)
def test_first_failure_dimensions_always_target_first_occurrence(
    kind: PerturbationKind,
    event: RuntimeEvent,
) -> None:
    """The declared first-failure semantics cannot drift with the seed."""
    declaration = PerturbationDeclaration(
        kind=kind,
        order=10,
        event=event,
        selection_modulus=1,
        selected_slots=1,
    )
    for seed in (0, 1, 99):
        plan = derive_resilience_plan(
            seed=seed,
            suite=SuiteMode.RESILIENCE,
            declarations=(declaration,),
        )
        assert plan.applications[0].trigger_index == 1
