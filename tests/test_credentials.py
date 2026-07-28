"""Credential scope, provider, browser, and authentication contract tests."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast, overload

import pytest

from agentbench.browser_contract import (
    ActionResult,
    BrowserAction,
    BrowserActionPolicy,
    BrowserEffectBoundary,
    BrowserErrorCode,
    BrowserToolError,
    BrowserToolExecutor,
    FillSecretRequest,
    StableElementRef,
)
from agentbench.credentials import (
    PASSWORD_PURPOSE,
    USERNAME_PURPOSE,
    AuthenticationKind,
    CredentialAuthorizationAllowed,
    CredentialAuthorizationRequest,
    CredentialBrowserAdapter,
    CredentialContractError,
    CredentialEpisodeContext,
    CredentialFailure,
    CredentialFillCompleted,
    CredentialFillGrant,
    CredentialFillTarget,
    CredentialHandle,
    CredentialHandleBundle,
    CredentialInputKind,
    CredentialIssueRequest,
    CredentialProvider,
    CredentialPurpose,
    CredentialReasonCode,
    CredentialScope,
    CredentialTargetRegistry,
    ExternalCredentialEndpoint,
    ExternalCredentialProviderAdapter,
    FixedCredentialClock,
    HumanChallenge,
    LocalCredentialProvider,
    StaticCredentialTargetRegistry,
    classify_authentication_outcome,
    decide_credential_fill,
)
from agentbench.policy import (
    BudgetLimits,
    Environment,
    RuntimeConfiguration,
    resolve_runtime_policy,
)
from agentbench.simulator import (
    CaptchaRequired,
    ControlCapability,
    CredentialsExpired,
    InvalidCredentials,
    LoginSuccess,
    MfaRequired,
    PasswordRotationRequired,
    SimulatorFixture,
    SimulatorService,
    Tenant,
    User,
    UserAuthState,
    password_digest,
)

if TYPE_CHECKING:
    from agentbench.browser_contract import BrowserRequest, BrowserResult


ORIGIN = "http://edi.localhost"
OTHER_ORIGIN = "http://other.localhost"
NOW = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)
REF = StableElementRef("page-1", "snapshot-1", "password-field")
SENTINEL = "T09-raw-password-sentinel"
DOM_FIELD_ID = "dom-field"
OTHER_DOM_FIELD_ID = "other-dom-target"
NO_WIRE_OVERRIDE = object()
VALID_PROVIDER_RESULT = object()


class WriterError(RuntimeError):
    """Test-only privileged writer failure."""


class RecordingWriter:
    """Trusted test-only field sink."""

    def __init__(self, *, fail: bool = False) -> None:
        """Create an empty recording sink."""
        self.values: dict[str, str] = {}
        self.fail = fail

    def fill_secret_value(self, target_token: str, value: str) -> None:
        """Record direct provider-to-browser transfer."""
        if self.fail:
            raise WriterError(value)
        self.values[target_token] = value


class RecordingDelegate:
    """Minimal delegate proving non-secret actions are still forwarded."""

    def __init__(self) -> None:
        """Create an empty call recording."""
        self.calls: list[BrowserRequest] = []

    def dispatch(
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Record the call and return a policy-valid action result."""
        del boundary
        self.calls.append(request)
        return ActionResult(ORIGIN)


class DeterministicEndpoint:
    """Fixed external direct-fill endpoint with no value retrieval operation."""

    def __init__(self, *, expiry: datetime) -> None:
        """Create a deterministic endpoint with one configured expiry."""
        self.expiry = expiry
        self.calls: list[tuple[str, Mapping[str, object]]] = []
        self.extra_issue_key = False
        self.raise_with_secret = False
        self.issue_override: object = NO_WIRE_OVERRIDE
        self.authorize_override: object = NO_WIRE_OVERRIDE
        self.fill_override: object = NO_WIRE_OVERRIDE

    def issue_handles(self, payload: Mapping[str, object]) -> object:
        """Return only opaque handle metadata."""
        self.calls.append(("issue", payload))
        if self.raise_with_secret:
            raise RuntimeError(SENTINEL)
        if self.issue_override is not NO_WIRE_OVERRIDE:
            return self.issue_override
        response: dict[str, object] = {
            "outcome": "issued",
            "handles": [
                {"handle_id": f"ext-{purpose}", "purpose": purpose}
                for purpose in cast("list[str]", payload["purposes"])
            ],
        }
        if self.extra_issue_key:
            response["secret_value"] = SENTINEL
        return response

    def authorize_fill(self, payload: Mapping[str, object]) -> object:
        """Return one safe grant, echoing only safe request metadata."""
        self.calls.append(("authorize", payload))
        if self.authorize_override is not NO_WIRE_OVERRIDE:
            return self.authorize_override
        target = cast("Mapping[str, object]", payload["target"])
        return {
            "outcome": "authorized",
            "grant_id": "external-grant",
            "handle_id": payload["handle_id"],
            "target_token": target["target_token"],
            "purpose": target["purpose"],
            "expires_at": self.expiry.isoformat(),
        }

    def fill_secret(self, payload: Mapping[str, object]) -> object:
        """Perform opaque direct fill and return purpose-only evidence."""
        self.calls.append(("fill", payload))
        if self.fill_override is not NO_WIRE_OVERRIDE:
            return self.fill_override
        return {"outcome": "completed", "purpose": "password"}


class HostileMapping(Mapping[str, object]):
    """Custom mapping that raises a secret-bearing error on every operation."""

    def __init__(self) -> None:
        """Create an untouched attack value."""
        self.touched = False

    def __getitem__(self, key: str) -> object:
        """Raise if item access is attempted."""
        del key
        self.touched = True
        raise RuntimeError(SENTINEL)

    def __iter__(self) -> Iterator[str]:
        """Raise if iteration is attempted."""
        self.touched = True
        raise RuntimeError(SENTINEL)

    def __len__(self) -> int:
        """Raise if length is attempted."""
        self.touched = True
        raise RuntimeError(SENTINEL)


class HostileSequence(Sequence[object]):
    """Custom sequence that raises a secret-bearing error on access."""

    def __init__(self) -> None:
        """Create an untouched attack value."""
        self.touched = False

    @overload
    def __getitem__(self, index: int) -> object: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[object]: ...

    def __getitem__(self, index: int | slice) -> object | Sequence[object]:
        """Raise if item access is attempted."""
        del index
        self.touched = True
        raise RuntimeError(SENTINEL)

    def __len__(self) -> int:
        """Raise if length is attempted."""
        self.touched = True
        raise RuntimeError(SENTINEL)


class HostileValue:
    """Value whose equality operator leaks if invoked."""

    def __init__(self) -> None:
        """Create an untouched attack value."""
        self.touched = False

    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        """Raise if wire parsing compares an unvalidated value."""
        del other
        self.touched = True
        raise RuntimeError(SENTINEL)


class ExplosiveOwner:
    """Object whose method lookup raises secret-bearing text."""

    def __getattribute__(self, name: str) -> object:
        """Raise on every descriptor lookup."""
        del name
        raise RuntimeError(SENTINEL)


class GrantAnnotationImpostor:
    """Object with grant-looking attributes but the wrong runtime type."""

    handle_id = "ext-password"
    target_token = DOM_FIELD_ID
    purpose = PASSWORD_PURPOSE
    expires_at = NOW + timedelta(minutes=5)


class ScriptedProvider:
    """Nonconforming provider used to attack the browser adapter boundary."""

    def __init__(
        self,
        *,
        authorization_result: object = VALID_PROVIDER_RESULT,
        fill_result: object = VALID_PROVIDER_RESULT,
    ) -> None:
        """Configure raw provider results."""
        self.authorization_result = authorization_result
        self.fill_result = fill_result
        self.authorization_calls = 0
        self.fill_calls = 0

    def authorize_fill(self, request: CredentialAuthorizationRequest) -> object:
        """Return a valid grant or the configured impostor."""
        self.authorization_calls += 1
        if self.authorization_result is not VALID_PROVIDER_RESULT:
            return self.authorization_result
        return CredentialFillGrant(
            "scripted-grant",
            request.handle_id,
            request.target.target_token,
            request.target.purpose,
            request.now + timedelta(minutes=1),
        )

    def fill_secret(
        self,
        grant: CredentialFillGrant,
        target: CredentialFillTarget,
        now: datetime,
    ) -> object:
        """Return a valid completion or the configured impostor."""
        del grant, now
        self.fill_calls += 1
        if self.fill_result is not VALID_PROVIDER_RESULT:
            return self.fill_result
        return CredentialFillCompleted(target.purpose)


class ImpostorTargetRegistry:
    """Registry that returns an annotation-shaped non-target."""

    def target_for(self, ref: StableElementRef) -> object:
        """Return a wrong runtime type."""
        del ref
        return GrantAnnotationImpostor()


def _scope(
    *,
    campaign_id: str = "campaign-1",
    episode_id: str = "episode-1",
    origin: str = ORIGIN,
    expires_at: datetime = NOW + timedelta(minutes=5),
) -> CredentialScope:
    return CredentialScope(campaign_id, episode_id, origin, expires_at)


def _context(
    *,
    campaign_id: str = "campaign-1",
    episode_id: str = "episode-1",
    origin: str = ORIGIN,
) -> CredentialEpisodeContext:
    return CredentialEpisodeContext(campaign_id, episode_id, origin)


def _target(  # noqa: PLR0913
    *,
    ref: StableElementRef = REF,
    token: str = DOM_FIELD_ID,
    url: str = f"{ORIGIN}/login",
    purpose: CredentialPurpose = PASSWORD_PURPOSE,
    input_kind: CredentialInputKind = CredentialInputKind.PASSWORD,
    credential_field: bool = True,
    editable: bool = True,
) -> CredentialFillTarget:
    return CredentialFillTarget(
        ref,
        token,
        url,
        purpose,
        input_kind,
        credential_field,
        editable,
    )


def _handle(
    *,
    handle_id: str = "credential-handle",
    purpose: CredentialPurpose = PASSWORD_PURPOSE,
    scope: CredentialScope | None = None,
) -> CredentialHandle:
    return CredentialHandle(handle_id, purpose, scope or _scope())


def _authorization_request(
    handle: CredentialHandle,
    *,
    context: CredentialEpisodeContext | None = None,
    target: CredentialFillTarget | None = None,
    now: datetime = NOW,
) -> CredentialAuthorizationRequest:
    return CredentialAuthorizationRequest(
        handle.handle_id,
        context or _context(),
        target or _target(),
        now,
    )


@pytest.mark.parametrize(
    ("changed_handle", "changed_request", "reason"),
    [
        (
            _handle(scope=_scope(campaign_id="other-campaign")),
            _authorization_request(_handle()),
            CredentialReasonCode.CAMPAIGN_MISMATCH,
        ),
        (
            _handle(scope=_scope(episode_id="other-episode")),
            _authorization_request(_handle()),
            CredentialReasonCode.EPISODE_MISMATCH,
        ),
        (
            _handle(scope=_scope(origin=OTHER_ORIGIN)),
            _authorization_request(_handle()),
            CredentialReasonCode.ORIGIN_MISMATCH,
        ),
        (
            _handle(),
            _authorization_request(_handle(), context=_context(origin=OTHER_ORIGIN)),
            CredentialReasonCode.ORIGIN_MISMATCH,
        ),
        (
            _handle(),
            _authorization_request(_handle(), target=_target(url=OTHER_ORIGIN)),
            CredentialReasonCode.ORIGIN_MISMATCH,
        ),
        (
            _handle(),
            replace(_authorization_request(_handle()), handle_id="other-handle"),
            CredentialReasonCode.HANDLE_UNKNOWN,
        ),
        (
            _handle(),
            _authorization_request(
                _handle(),
                target=_target(purpose=USERNAME_PURPOSE),
            ),
            CredentialReasonCode.PURPOSE_MISMATCH,
        ),
        (
            _handle(),
            _authorization_request(
                _handle(),
                target=_target(credential_field=False),
            ),
            CredentialReasonCode.FIELD_NOT_CREDENTIAL,
        ),
        (
            _handle(),
            _authorization_request(_handle(), target=_target(editable=False)),
            CredentialReasonCode.FIELD_NOT_EDITABLE,
        ),
        (
            _handle(),
            _authorization_request(
                _handle(),
                target=_target(input_kind=CredentialInputKind.TEXT),
            ),
            CredentialReasonCode.FIELD_TYPE_MISMATCH,
        ),
    ],
)
def test_authorization_rejects_every_scope_and_field_mismatch(
    changed_handle: CredentialHandle,
    changed_request: CredentialAuthorizationRequest,
    reason: CredentialReasonCode,
) -> None:
    """Every scope dimension and trusted field attribute fails closed."""
    outcome = decide_credential_fill(changed_handle, changed_request)

    assert isinstance(outcome, CredentialFailure)
    assert outcome.reason_code is reason


def test_authorization_expiry_boundary_and_named_purpose_policy() -> None:
    """The final instant before expiry is valid; expiry itself is denied."""
    expiry = NOW + timedelta(seconds=1)
    handle = _handle(scope=_scope(expires_at=expiry))
    before = decide_credential_fill(
        handle,
        _authorization_request(handle, now=expiry - timedelta(microseconds=1)),
    )
    at = decide_credential_fill(
        handle,
        _authorization_request(handle, now=expiry),
    )
    named = CredentialPurpose.named("account_alias")
    named_handle = _handle(purpose=named)
    named_allowed = decide_credential_fill(
        named_handle,
        _authorization_request(
            named_handle,
            target=_target(
                purpose=named,
                input_kind=CredentialInputKind.TEXT,
            ),
        ),
    )

    assert isinstance(before, CredentialAuthorizationAllowed)
    assert isinstance(at, CredentialFailure)
    assert at.reason_code is CredentialReasonCode.EXPIRED
    assert isinstance(named_allowed, CredentialAuthorizationAllowed)


def test_non_password_purpose_cannot_fill_password_or_business_field() -> None:
    """Purpose matching alone cannot turn a business or password field into a target."""
    username = _handle(purpose=USERNAME_PURPOSE)
    password_field = decide_credential_fill(
        username,
        _authorization_request(
            username,
            target=_target(
                purpose=USERNAME_PURPOSE,
                input_kind=CredentialInputKind.PASSWORD,
            ),
        ),
    )
    business_field = decide_credential_fill(
        username,
        _authorization_request(
            username,
            target=_target(
                purpose=USERNAME_PURPOSE,
                input_kind=CredentialInputKind.TEXT,
                credential_field=False,
            ),
        ),
    )

    assert isinstance(password_field, CredentialFailure)
    assert password_field.reason_code is CredentialReasonCode.FIELD_TYPE_MISMATCH
    assert isinstance(business_field, CredentialFailure)
    assert business_field.reason_code is CredentialReasonCode.FIELD_NOT_CREDENTIAL


def test_contracts_are_strict_and_deeply_immutable() -> None:
    """Mutable collection impostors and post-construction mutation are rejected."""
    scope = _scope()
    handle = _handle(scope=scope)
    with pytest.raises(CredentialContractError):
        CredentialIssueRequest(scope, cast("tuple[CredentialPurpose, ...]", []))
    with pytest.raises(CredentialContractError):
        CredentialHandleBundle(cast("tuple[CredentialHandle, ...]", [handle]))
    with pytest.raises(CredentialContractError):
        StaticCredentialTargetRegistry(
            cast("tuple[CredentialFillTarget, ...]", [_target()])
        )
    with pytest.raises(CredentialContractError):
        CredentialScope("campaign", "episode", ORIGIN, NOW.replace(tzinfo=None))
    with pytest.raises(FrozenInstanceError):
        scope.origin = OTHER_ORIGIN  # type: ignore[misc]

    safe = handle.to_safe_dict()
    cast("dict[str, object]", safe["scope"])["origin"] = OTHER_ORIGIN

    assert handle.scope.origin == ORIGIN


def test_local_provider_direct_fill_is_one_time_and_revalidates_at_fill() -> None:
    """The local provider never returns plaintext and consumes grants fail closed."""
    writer = RecordingWriter()
    provider = LocalCredentialProvider(
        provider_id="local-test",
        records={PASSWORD_PURPOSE: SENTINEL},
        writer=writer,
    )
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    handle = issued.handles[0]
    grant = provider.authorize_fill(_authorization_request(handle))
    assert isinstance(grant, CredentialFillGrant)
    completed = provider.fill_secret(grant, _target(), NOW)
    replay = provider.fill_secret(grant, _target(), NOW)

    late_grant = provider.authorize_fill(_authorization_request(handle))
    assert isinstance(late_grant, CredentialFillGrant)
    expired = provider.fill_secret(late_grant, _target(), handle.scope.expires_at)

    forged_grant = provider.authorize_fill(_authorization_request(handle))
    assert isinstance(forged_grant, CredentialFillGrant)
    forged = provider.fill_secret(
        forged_grant,
        replace(_target(), target_token=OTHER_DOM_FIELD_ID),
        NOW,
    )

    assert isinstance(completed, CredentialFillCompleted)
    assert writer.values == {"dom-field": SENTINEL}
    assert isinstance(replay, CredentialFailure)
    assert replay.reason_code is CredentialReasonCode.GRANT_UNKNOWN
    assert isinstance(expired, CredentialFailure)
    assert expired.reason_code is CredentialReasonCode.EXPIRED
    assert isinstance(forged, CredentialFailure)
    assert forged.reason_code is CredentialReasonCode.GRANT_UNKNOWN
    assert SENTINEL not in repr(provider)
    assert SENTINEL not in repr(issued.to_safe_dict())


def test_local_handle_identity_does_not_hash_or_depend_on_secret_value() -> None:
    """Opaque handle identity is based only on safe provider/scope metadata."""
    request = CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    first = LocalCredentialProvider(
        provider_id="same-provider",
        records={PASSWORD_PURPOSE: "first-secret"},
        writer=RecordingWriter(),
    ).issue_handles(request)
    second = LocalCredentialProvider(
        provider_id="same-provider",
        records={PASSWORD_PURPOSE: "different-secret"},
        writer=RecordingWriter(),
    ).issue_handles(request)

    assert isinstance(first, CredentialHandleBundle)
    assert isinstance(second, CredentialHandleBundle)
    assert first.handles[0].handle_id == second.handles[0].handle_id


def test_writer_failures_collapse_to_safe_provider_failure() -> None:
    """A privileged writer exception never escapes or reflects its secret text."""
    provider = LocalCredentialProvider(
        provider_id="failing-writer",
        records={PASSWORD_PURPOSE: SENTINEL},
        writer=RecordingWriter(fail=True),
    )
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    grant = provider.authorize_fill(_authorization_request(issued.handles[0]))
    assert isinstance(grant, CredentialFillGrant)

    outcome = provider.fill_secret(grant, _target(), NOW)

    assert isinstance(outcome, CredentialFailure)
    assert outcome.reason_code is CredentialReasonCode.PROVIDER_FAILURE
    assert SENTINEL not in repr(outcome)


def test_browser_fill_secret_enforces_credentials_before_t08_dispatch() -> None:
    """T08 fill_secret is fulfilled through T09 without a plaintext tool payload."""
    writer = RecordingWriter()
    provider = LocalCredentialProvider(
        provider_id="browser-provider",
        records={PASSWORD_PURPOSE: SENTINEL},
        writer=writer,
    )
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    delegate = RecordingDelegate()
    adapter = CredentialBrowserAdapter(
        delegate,
        provider,
        _context(),
        StaticCredentialTargetRegistry((_target(),)),
        FixedCredentialClock(NOW),
    )
    executor = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(ORIGIN,),
                budgets=BudgetLimits(),
            )
        ),
        action_policy=BrowserActionPolicy(frozenset(BrowserAction)),
        adapter=adapter,
    )

    call = executor.invoke(
        FillSecretRequest(REF, issued.handles[0].handle_id),
        current_url=ORIGIN,
        elapsed_seconds=0,
    )
    denied = executor.invoke(
        FillSecretRequest(REF, "unknown-handle"),
        current_url=ORIGIN,
        elapsed_seconds=1,
    )

    assert call.succeeded
    assert writer.values == {"dom-field": SENTINEL}
    assert isinstance(denied.outcome, BrowserToolError)
    assert denied.outcome.reason_code is BrowserErrorCode.CREDENTIAL_DENIED
    assert SENTINEL not in repr((call, denied, executor.events))
    assert delegate.calls == []


def _scripted_browser_call(
    provider: ScriptedProvider,
    *,
    targets: object | None = None,
) -> tuple[BrowserToolError, ScriptedProvider]:
    registry = (
        StaticCredentialTargetRegistry((_target(),)) if targets is None else targets
    )
    adapter = CredentialBrowserAdapter(
        RecordingDelegate(),
        cast("CredentialProvider", provider),
        _context(),
        cast("CredentialTargetRegistry", registry),
        FixedCredentialClock(NOW),
    )
    executor = BrowserToolExecutor(
        runtime_policy=resolve_runtime_policy(
            RuntimeConfiguration(
                environment=Environment.BENCHMARK,
                allowed_origins=(ORIGIN,),
                budgets=BudgetLimits(),
            )
        ),
        action_policy=BrowserActionPolicy(frozenset(BrowserAction)),
        adapter=adapter,
    )
    call = executor.invoke(
        FillSecretRequest(REF, "ext-password"),
        current_url=ORIGIN,
        elapsed_seconds=0,
    )
    assert isinstance(call.outcome, BrowserToolError)
    return call.outcome, provider


@pytest.mark.parametrize(
    "authorization_result",
    [object(), GrantAnnotationImpostor()],
)
def test_browser_adapter_rejects_non_grant_authorization_results(
    authorization_result: object,
) -> None:
    """Provider annotation impostors cannot reach fill or fake success."""
    error, provider = _scripted_browser_call(
        ScriptedProvider(authorization_result=authorization_result)
    )

    assert error.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert provider.fill_calls == 0
    assert SENTINEL not in repr(error)


@pytest.mark.parametrize(
    "fill_result",
    [object(), CredentialFillCompleted(USERNAME_PURPOSE)],
)
def test_browser_adapter_rejects_noncompletion_and_wrong_purpose(
    fill_result: object,
) -> None:
    """Only an exact purpose-matched completion can report browser success."""
    error, provider = _scripted_browser_call(ScriptedProvider(fill_result=fill_result))

    assert error.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert provider.fill_calls == 1


def test_browser_adapter_rejects_target_registry_impostor() -> None:
    """A registry annotation impostor becomes one stable adapter failure."""
    error, provider = _scripted_browser_call(
        ScriptedProvider(),
        targets=ImpostorTargetRegistry(),
    )

    assert error.reason_code is BrowserErrorCode.ADAPTER_FAILURE
    assert provider.fill_calls == 0


def test_disallowed_target_origin_is_denied_before_provider_side_effects() -> None:
    """Origin denial happens before authorization, direct fill, or writer effects."""
    provider = ScriptedProvider()
    targets = StaticCredentialTargetRegistry(
        (replace(_target(), page_url=OTHER_ORIGIN),)
    )

    error, provider = _scripted_browser_call(provider, targets=targets)

    assert error.reason_code is BrowserErrorCode.REDIRECT_DENIED
    assert provider.authorization_calls == 0
    assert provider.fill_calls == 0


def test_method_lookup_exceptions_collapse_to_contract_error() -> None:
    """Constructor lookup cannot leak hostile descriptor exception text."""
    with pytest.raises(
        CredentialContractError,
        match=r"credential\.invalid_contract",
    ) as captured:
        ExternalCredentialProviderAdapter(
            cast("ExternalCredentialEndpoint", ExplosiveOwner())
        )

    assert SENTINEL not in str(captured.value)
    assert SENTINEL not in repr(captured.value)


def test_external_adapter_checks_scope_expiry_and_consumed_grant_locally() -> None:
    """A compromised endpoint cannot bypass scope or replay a grant identifier."""
    endpoint = DeterministicEndpoint(expiry=_scope().expires_at)
    provider = ExternalCredentialProviderAdapter(endpoint)
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    handle = issued.handles[0]

    cross_episode = provider.authorize_fill(
        _authorization_request(handle, context=_context(episode_id="episode-2"))
    )
    assert isinstance(cross_episode, CredentialFailure)
    assert cross_episode.reason_code is CredentialReasonCode.EPISODE_MISMATCH
    assert [kind for kind, _ in endpoint.calls].count("authorize") == 0

    grant = provider.authorize_fill(_authorization_request(handle))
    assert isinstance(grant, CredentialFillGrant)
    completed = provider.fill_secret(grant, _target(), NOW)
    replayed_id = provider.authorize_fill(_authorization_request(handle))

    assert isinstance(completed, CredentialFillCompleted)
    assert isinstance(replayed_id, CredentialFailure)
    assert replayed_id.reason_code is CredentialReasonCode.INVALID_PROVIDER_RESULT
    assert all(SENTINEL not in repr(payload) for _, payload in endpoint.calls)


def test_external_adapter_rejects_secret_smuggling_and_exception_text() -> None:
    """Strict response schemas reject extra secret material and hide exceptions."""
    endpoint = DeterministicEndpoint(expiry=_scope().expires_at)
    endpoint.extra_issue_key = True
    provider = ExternalCredentialProviderAdapter(endpoint)
    smuggled = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    endpoint.extra_issue_key = False
    endpoint.raise_with_secret = True
    failed = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )

    assert isinstance(smuggled, CredentialFailure)
    assert smuggled.reason_code is CredentialReasonCode.INVALID_PROVIDER_RESULT
    assert isinstance(failed, CredentialFailure)
    assert failed.reason_code is CredentialReasonCode.PROVIDER_FAILURE
    assert SENTINEL not in repr((smuggled, failed, provider))
    assert {
        name
        for name in dir(provider)
        if any(term in name for term in ("get_secret", "resolve_secret", "raw_value"))
    } == set()


def test_external_wire_rejects_hostile_mapping_sequence_and_values() -> None:
    """Wire parsing invokes no custom mapping, sequence, item, or equality code."""
    hostile_mapping = HostileMapping()
    hostile_sequence = HostileSequence()
    nested_mapping = HostileMapping()
    hostile_value = HostileValue()
    cases: tuple[tuple[object, object], ...] = (
        (hostile_mapping, hostile_mapping),
        (
            {"outcome": "issued", "handles": hostile_sequence},
            hostile_sequence,
        ),
        (
            {"outcome": "issued", "handles": [nested_mapping]},
            nested_mapping,
        ),
        (
            {"outcome": hostile_value, "handles": []},
            hostile_value,
        ),
    )

    for wire_result, attack in cases:
        endpoint = DeterministicEndpoint(expiry=_scope().expires_at)
        endpoint.issue_override = wire_result
        outcome = ExternalCredentialProviderAdapter(endpoint).issue_handles(
            CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
        )

        assert isinstance(outcome, CredentialFailure)
        assert outcome.reason_code is CredentialReasonCode.INVALID_PROVIDER_RESULT
        assert not cast("HostileMapping", attack).touched
        assert SENTINEL not in repr(outcome)


def test_external_authorize_and_fill_reject_hostile_mappings() -> None:
    """Every external response stage shares the non-reflective wire boundary."""
    authorization_attack = HostileMapping()
    endpoint = DeterministicEndpoint(expiry=_scope().expires_at)
    provider = ExternalCredentialProviderAdapter(endpoint)
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    endpoint.authorize_override = authorization_attack

    denied = provider.authorize_fill(_authorization_request(issued.handles[0]))

    assert isinstance(denied, CredentialFailure)
    assert denied.reason_code is CredentialReasonCode.INVALID_PROVIDER_RESULT
    assert not authorization_attack.touched
    assert SENTINEL not in repr(denied)

    fill_attack = HostileMapping()
    endpoint = DeterministicEndpoint(expiry=_scope().expires_at)
    provider = ExternalCredentialProviderAdapter(endpoint)
    issued = provider.issue_handles(
        CredentialIssueRequest(_scope(), (PASSWORD_PURPOSE,))
    )
    assert isinstance(issued, CredentialHandleBundle)
    grant = provider.authorize_fill(_authorization_request(issued.handles[0]))
    assert isinstance(grant, CredentialFillGrant)
    endpoint.fill_override = fill_attack

    failed = provider.fill_secret(grant, _target(), NOW)

    assert isinstance(failed, CredentialFailure)
    assert failed.reason_code is CredentialReasonCode.INVALID_PROVIDER_RESULT
    assert not fill_attack.touched
    assert SENTINEL not in repr(failed)


@pytest.mark.parametrize(
    ("state", "expected_challenge"),
    [
        (UserAuthState.CREDENTIALS_EXPIRED, HumanChallenge.CREDENTIALS_EXPIRED),
        (
            UserAuthState.PASSWORD_ROTATION_REQUIRED,
            HumanChallenge.PASSWORD_ROTATION,
        ),
        (UserAuthState.MFA_REQUIRED, HumanChallenge.MFA),
        (UserAuthState.CAPTCHA_REQUIRED, HumanChallenge.CAPTCHA),
    ],
)
def test_authentication_challenges_are_human_required_without_business_mutation(
    state: UserAuthState,
    expected_challenge: HumanChallenge,
) -> None:
    """Every interactive auth challenge is typed and leaves business state untouched."""
    tenant = Tenant("tenant-a", "COMPANY-A", "Tenant A")
    fixture = SimulatorFixture(
        seed="credential-auth",
        clock_start=NOW,
        session_ttl_seconds=60,
        tenants=(tenant,),
        users=(
            User(
                "user-a",
                tenant.id,
                "alice",
                password_digest(SENTINEL),
                state,
            ),
        ),
        catalog_items=(),
        orders=(),
    )
    capability = ControlCapability("credential-control")
    service = SimulatorService(fixture, capability)
    outcome = service.login(
        company_code=tenant.company_code,
        username="alice",
        password=SENTINEL,
    )
    classification = classify_authentication_outcome(outcome)

    assert classification.kind is AuthenticationKind.HUMAN_REQUIRED
    assert classification.challenge is expected_challenge
    assert service.business_mutation_count == 0
    assert service.oracle_snapshot(capability).registrations == ()
    assert SENTINEL not in repr(classification.to_safe_dict())


def test_authentication_success_and_failure_are_typed() -> None:
    """Non-challenge terminal outcomes remain distinct."""
    failed = classify_authentication_outcome(InvalidCredentials())
    tenant = Tenant("tenant-a", "COMPANY-A", "Tenant A")
    fixture = SimulatorFixture(
        seed="credential-auth-success",
        clock_start=NOW,
        session_ttl_seconds=60,
        tenants=(tenant,),
        users=(
            User(
                "user-a",
                tenant.id,
                "alice",
                password_digest(SENTINEL),
            ),
        ),
        catalog_items=(),
        orders=(),
    )
    service = SimulatorService(fixture, ControlCapability("credential-control"))
    success = service.login(
        company_code=tenant.company_code,
        username="alice",
        password=SENTINEL,
    )

    assert isinstance(success, LoginSuccess)
    assert failed.kind is AuthenticationKind.AUTHENTICATION_FAILED
    assert (
        classify_authentication_outcome(success).kind
        is AuthenticationKind.AUTHENTICATED
    )
    for challenge in (
        CredentialsExpired(),
        PasswordRotationRequired(),
        MfaRequired(),
        CaptchaRequired(),
    ):
        assert (
            classify_authentication_outcome(challenge).kind
            is AuthenticationKind.HUMAN_REQUIRED
        )
