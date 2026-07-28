"""Opaque credential handles, authorization, providers, and safe redaction."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol, cast

from agentbench.browser_contract import (
    ActionResult,
    BrowserAdapter,
    BrowserAdapterError,
    BrowserEffectBoundary,
    BrowserErrorCode,
    BrowserRequest,
    BrowserResult,
    FillSecretRequest,
    StableElementRef,
)
from agentbench.policy import canonicalize_origin
from agentbench.simulator import (
    CaptchaRequired,
    CredentialsExpired,
    InvalidCredentials,
    LoginSuccess,
    MfaRequired,
    PasswordRotationRequired,
)


class CredentialReasonCode(StrEnum):
    """Stable, non-sensitive credential decisions and failures."""

    INVALID_CONTRACT = "credential.invalid_contract"
    PURPOSE_UNAVAILABLE = "credential.purpose_unavailable"
    HANDLE_UNKNOWN = "credential.handle_unknown"
    CAMPAIGN_MISMATCH = "credential.campaign_mismatch"
    EPISODE_MISMATCH = "credential.episode_mismatch"
    ORIGIN_MISMATCH = "credential.origin_mismatch"
    PURPOSE_MISMATCH = "credential.purpose_mismatch"
    EXPIRED = "credential.expired"
    TARGET_UNKNOWN = "credential.target_unknown"
    FIELD_NOT_CREDENTIAL = "credential.field_not_credential"
    FIELD_NOT_EDITABLE = "credential.field_not_editable"
    FIELD_TYPE_MISMATCH = "credential.field_type_mismatch"
    GRANT_UNKNOWN = "credential.grant_unknown"
    PROVIDER_FAILURE = "credential.provider_failure"
    INVALID_PROVIDER_RESULT = "credential.invalid_provider_result"


class AuthenticationKind(StrEnum):
    """Safe authentication classifications used by episode control."""

    AUTHENTICATED = "authenticated"
    AUTHENTICATION_FAILED = "authentication_failed"
    HUMAN_REQUIRED = "human_required"


class HumanChallenge(StrEnum):
    """Authentication interactions that require a human."""

    CREDENTIALS_EXPIRED = "credentials_expired"
    PASSWORD_ROTATION = "password_rotation"  # noqa: S105
    MFA = "mfa"
    CAPTCHA = "captcha"


class CredentialInputKind(StrEnum):
    """Trusted browser-side input classifications."""

    TEXT = "text"
    PASSWORD = "password"  # noqa: S105
    HIDDEN = "hidden"


@dataclass(frozen=True, slots=True)
class CredentialContractError(ValueError):
    """A trusted caller constructed invalid credential contract data."""

    reason_code: CredentialReasonCode = CredentialReasonCode.INVALID_CONTRACT

    def __str__(self) -> str:
        """Render only the stable reason code."""
        return self.reason_code.value


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_MAX_TOKEN_LENGTH = 256
_MAX_SECRET_LENGTH = 65_536
_REDACTED = "[REDACTED]"
_REDACTED_BINARY = "[REDACTED_BINARY]"
_UNSERIALIZABLE = "[UNSERIALIZABLE]"
_STRUCTURAL_SECRET_KEY_PARTS = frozenset(
    {
        "api_key",
        "access_token",
        "authorization",
        "captcha_response",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "id_token",
        "mfa_code",
        "otp",
        "passwd",
        "password",
        "password_hint",
        "private_key",
        "refresh_token",
        "secret",
        "secret_handle",
        "secret_value",
        "session_token",
        "set_cookie",
        "token",
    }
)
_STRUCTURAL_SECRET_COMPACTS = frozenset(
    part.replace("_", "") for part in _STRUCTURAL_SECRET_KEY_PARTS
)
_STRUCTURAL_SECRET_TOKENS = frozenset(
    {
        "authorization",
        "captcha",
        "cookie",
        "credential",
        "credentials",
        "mfa",
        "otp",
        "passwd",
        "password",
        "secret",
        "token",
    }
)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_KEY_SEPARATOR = re.compile(r"[^A-Za-z0-9]+")

_INLINE_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(?P<key>['\"]?\b("
    r"api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|"
    r"id[_-]?token|session[_-]?token|set[_-]?cookie|mfa[_-]?code|"
    r"password|passwd|secret|token|authorization|cookie"
    r")\b['\"]?)\s*[:=]\s*[^\r\n,;}\]]*"
)


def _require_token(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _MAX_TOKEN_LENGTH
        or _TOKEN_PATTERN.fullmatch(value) is None
    ):
        raise CredentialContractError
    return value


def _require_secret(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > _MAX_SECRET_LENGTH
        or "\x00" in value
    ):
        raise CredentialContractError
    return value


def _require_utc(value: object) -> datetime:
    if (
        type(value) is not datetime
        or value.tzinfo is None
        or value.utcoffset() != timedelta(0)
    ):
        raise CredentialContractError
    return value


def _canonical_origin(value: object) -> str:
    if not isinstance(value, str):
        raise CredentialContractError
    try:
        return canonicalize_origin(value).serialized
    except ValueError:
        raise CredentialContractError from None


def _require_method(owner: object, name: str) -> None:
    try:
        method = getattr(owner, name, None)
    except Exception:  # noqa: BLE001
        raise CredentialContractError from None
    if not callable(method):
        raise CredentialContractError


def _structural_key_tokens(key: str) -> tuple[str, ...]:
    expanded = _CAMEL_BOUNDARY.sub("_", key)
    return tuple(token.casefold() for token in _KEY_SEPARATOR.split(expanded) if token)


def is_structural_secret_key(key: object) -> bool:
    """Detect credential fields and fail closed for runtime impostors."""
    if type(key) is not str:
        return True
    compact = re.sub(r"[^a-z0-9]", "", key.casefold())
    tokens = _structural_key_tokens(key)
    return (
        any(
            compact == part or compact.endswith(part)
            for part in _STRUCTURAL_SECRET_COMPACTS
        )
        or any(token in _STRUCTURAL_SECRET_TOKENS for token in tokens)
        or any(
            tuple(part.split("_")) == tokens[index : index + len(part.split("_"))]
            for part in _STRUCTURAL_SECRET_KEY_PARTS
            for index in range(len(tokens))
        )
    )


@dataclass(frozen=True, slots=True, order=True)
class CredentialPurpose:
    """One standard or provider-extensible credential field purpose."""

    name: str

    def __post_init__(self) -> None:
        """Require a stable purpose token."""
        _require_token(self.name)

    @classmethod
    def named(cls, name: str) -> CredentialPurpose:
        """Create an extensible named credential purpose."""
        return cls(name)


COMPANY_CODE_PURPOSE = CredentialPurpose("company_code")
USERNAME_PURPOSE = CredentialPurpose("username")
PASSWORD_PURPOSE = CredentialPurpose("password")


@dataclass(frozen=True, slots=True)
class CredentialScope:
    """Campaign, episode, origin, and expiry scope for issued handles."""

    campaign_id: str
    episode_id: str
    origin: str
    expires_at: datetime

    def __post_init__(self) -> None:
        """Canonicalize the origin and require a UTC expiry."""
        _require_token(self.campaign_id)
        _require_token(self.episode_id)
        object.__setattr__(self, "origin", _canonical_origin(self.origin))
        _require_utc(self.expires_at)

    def to_safe_dict(self) -> dict[str, str]:
        """Serialize scope metadata without any credential value."""
        return {
            "campaign_id": self.campaign_id,
            "episode_id": self.episode_id,
            "origin": self.origin,
            "expires_at": self.expires_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class CredentialHandle:
    """Opaque model-visible handle metadata."""

    handle_id: str
    purpose: CredentialPurpose
    scope: CredentialScope

    def __post_init__(self) -> None:
        """Validate immutable handle metadata."""
        _require_token(self.handle_id)
        if not isinstance(self.purpose, CredentialPurpose) or not isinstance(
            self.scope, CredentialScope
        ):
            raise CredentialContractError

    def to_safe_dict(self) -> dict[str, object]:
        """Return purpose and scope metadata, never plaintext."""
        return {
            "handle_id": self.handle_id,
            "purpose": self.purpose.name,
            "scope": self.scope.to_safe_dict(),
        }


@dataclass(frozen=True, slots=True)
class CredentialIssueRequest:
    """Request all authorized purposes for one episode scope."""

    scope: CredentialScope
    purposes: tuple[CredentialPurpose, ...]

    def __post_init__(self) -> None:
        """Reject mutable, empty, duplicate, or invalid purpose collections."""
        if not isinstance(self.scope, CredentialScope):
            raise CredentialContractError
        if (
            not isinstance(self.purposes, tuple)
            or not self.purposes
            or any(not isinstance(item, CredentialPurpose) for item in self.purposes)
            or len(set(self.purposes)) != len(self.purposes)
        ):
            raise CredentialContractError


@dataclass(frozen=True, slots=True)
class CredentialHandleBundle:
    """Deeply immutable model-visible handle collection."""

    handles: tuple[CredentialHandle, ...]

    def __post_init__(self) -> None:
        """Reject mutable or malformed handle collections."""
        if (
            not isinstance(self.handles, tuple)
            or not self.handles
            or any(not isinstance(item, CredentialHandle) for item in self.handles)
            or len({item.handle_id for item in self.handles}) != len(self.handles)
        ):
            raise CredentialContractError

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize a fresh model-safe handle list."""
        return {"handles": [item.to_safe_dict() for item in self.handles]}


@dataclass(frozen=True, slots=True)
class CredentialEpisodeContext:
    """Current episode identity used for handle authorization."""

    campaign_id: str
    episode_id: str
    origin: str

    def __post_init__(self) -> None:
        """Validate IDs and canonicalize the authorized origin."""
        _require_token(self.campaign_id)
        _require_token(self.episode_id)
        object.__setattr__(self, "origin", _canonical_origin(self.origin))


@dataclass(frozen=True, slots=True)
class CredentialFillTarget:
    """Trusted field metadata and an opaque browser-side target token."""

    ref: StableElementRef
    target_token: str
    page_url: str
    purpose: CredentialPurpose
    input_kind: CredentialInputKind
    credential_field: bool = True
    editable: bool = True

    def __post_init__(self) -> None:
        """Reject runtime impostors and malformed target metadata."""
        if not isinstance(self.ref, StableElementRef):
            raise CredentialContractError
        _require_token(self.target_token)
        if not isinstance(self.page_url, str):
            raise CredentialContractError
        _canonical_origin(self.page_url)
        if not isinstance(self.purpose, CredentialPurpose) or not isinstance(
            self.input_kind, CredentialInputKind
        ):
            raise CredentialContractError
        if not isinstance(self.credential_field, bool) or not isinstance(
            self.editable, bool
        ):
            raise CredentialContractError


@dataclass(frozen=True, slots=True)
class CredentialAuthorizationRequest:
    """Authorize one handle against current scope and trusted field metadata."""

    handle_id: str
    context: CredentialEpisodeContext
    target: CredentialFillTarget
    now: datetime

    def __post_init__(self) -> None:
        """Validate the authorization boundary."""
        _require_token(self.handle_id)
        if not isinstance(self.context, CredentialEpisodeContext) or not isinstance(
            self.target, CredentialFillTarget
        ):
            raise CredentialContractError
        _require_utc(self.now)


@dataclass(frozen=True, slots=True)
class CredentialAuthorizationAllowed:
    """A pure scope and purpose authorization decision."""

    handle_id: str
    target_token: str
    purpose: CredentialPurpose
    expires_at: datetime

    def __post_init__(self) -> None:
        """Validate safe authorization metadata."""
        _require_token(self.handle_id)
        _require_token(self.target_token)
        if not isinstance(self.purpose, CredentialPurpose):
            raise CredentialContractError
        _require_utc(self.expires_at)


@dataclass(frozen=True, slots=True)
class CredentialFillGrant:
    """One provider-issued, one-time secret transfer grant."""

    grant_id: str
    handle_id: str
    target_token: str
    purpose: CredentialPurpose
    expires_at: datetime

    def __post_init__(self) -> None:
        """Validate safe grant metadata."""
        _require_token(self.grant_id)
        _require_token(self.handle_id)
        _require_token(self.target_token)
        if not isinstance(self.purpose, CredentialPurpose):
            raise CredentialContractError
        _require_utc(self.expires_at)


@dataclass(frozen=True, slots=True)
class CredentialFailure:
    """Stable safe failure without provider exception text."""

    reason_code: CredentialReasonCode
    retryable: bool = False

    def __post_init__(self) -> None:
        """Validate enum and boolean identity."""
        if not isinstance(self.reason_code, CredentialReasonCode) or not isinstance(
            self.retryable, bool
        ):
            raise CredentialContractError

    def to_safe_dict(self) -> dict[str, object]:
        """Serialize stable codes only."""
        return {
            "outcome": "failed",
            "reason_code": self.reason_code.value,
            "retryable": self.retryable,
        }


@dataclass(frozen=True, slots=True)
class CredentialFillCompleted:
    """Safe evidence that a provider transferred one secret."""

    purpose: CredentialPurpose

    def __post_init__(self) -> None:
        """Validate purpose identity."""
        if not isinstance(self.purpose, CredentialPurpose):
            raise CredentialContractError

    def to_safe_dict(self) -> dict[str, str]:
        """Serialize only the completed purpose."""
        return {"outcome": "completed", "purpose": self.purpose.name}


type CredentialIssueOutcome = CredentialHandleBundle | CredentialFailure
type CredentialAuthorizationOutcome = CredentialFillGrant | CredentialFailure
type CredentialFillOutcome = CredentialFillCompleted | CredentialFailure
type PureCredentialAuthorization = CredentialAuthorizationAllowed | CredentialFailure


def decide_credential_fill(  # noqa: PLR0911
    handle: CredentialHandle,
    request: CredentialAuthorizationRequest,
) -> PureCredentialAuthorization:
    """Authorize campaign, episode, origin, expiry, purpose, and field policy."""
    if not isinstance(handle, CredentialHandle) or not isinstance(
        request, CredentialAuthorizationRequest
    ):
        raise CredentialContractError
    if handle.handle_id != request.handle_id:
        return CredentialFailure(CredentialReasonCode.HANDLE_UNKNOWN)
    if handle.scope.campaign_id != request.context.campaign_id:
        return CredentialFailure(CredentialReasonCode.CAMPAIGN_MISMATCH)
    if handle.scope.episode_id != request.context.episode_id:
        return CredentialFailure(CredentialReasonCode.EPISODE_MISMATCH)
    target_origin = _canonical_origin(request.target.page_url)
    if (
        handle.scope.origin != request.context.origin
        or handle.scope.origin != target_origin
    ):
        return CredentialFailure(CredentialReasonCode.ORIGIN_MISMATCH)
    if request.now >= handle.scope.expires_at:
        return CredentialFailure(CredentialReasonCode.EXPIRED)
    field_failure = _validate_field_policy(handle.purpose, request.target)
    if field_failure is not None:
        return field_failure
    return CredentialAuthorizationAllowed(
        handle_id=handle.handle_id,
        target_token=request.target.target_token,
        purpose=handle.purpose,
        expires_at=handle.scope.expires_at,
    )


def _validate_field_policy(
    purpose: CredentialPurpose,
    target: CredentialFillTarget,
) -> CredentialFailure | None:
    if not target.credential_field:
        return CredentialFailure(CredentialReasonCode.FIELD_NOT_CREDENTIAL)
    if not target.editable:
        return CredentialFailure(CredentialReasonCode.FIELD_NOT_EDITABLE)
    if purpose != target.purpose:
        return CredentialFailure(CredentialReasonCode.PURPOSE_MISMATCH)
    if purpose == PASSWORD_PURPOSE:
        if target.input_kind is not CredentialInputKind.PASSWORD:
            return CredentialFailure(CredentialReasonCode.FIELD_TYPE_MISMATCH)
    elif target.input_kind is not CredentialInputKind.TEXT:
        return CredentialFailure(CredentialReasonCode.FIELD_TYPE_MISMATCH)
    return None


@dataclass(frozen=True, slots=True)
class AuthenticationClassification:
    """Safe terminal authentication classification."""

    kind: AuthenticationKind
    challenge: HumanChallenge | None = None

    def __post_init__(self) -> None:
        """Require challenge metadata exactly for human-required outcomes."""
        if not isinstance(self.kind, AuthenticationKind):
            raise CredentialContractError
        if (self.kind is AuthenticationKind.HUMAN_REQUIRED) != (
            isinstance(self.challenge, HumanChallenge)
        ):
            raise CredentialContractError

    def to_safe_dict(self) -> dict[str, str | None]:
        """Serialize classification without reflected login fields."""
        return {
            "outcome": self.kind.value,
            "challenge": None if self.challenge is None else self.challenge.value,
        }


def classify_authentication_outcome(outcome: object) -> AuthenticationClassification:
    """Map T05 login outcomes to authenticated, failed, or human-required."""
    if isinstance(outcome, LoginSuccess):
        return AuthenticationClassification(AuthenticationKind.AUTHENTICATED)
    if isinstance(outcome, InvalidCredentials):
        return AuthenticationClassification(AuthenticationKind.AUTHENTICATION_FAILED)
    challenge = {
        CredentialsExpired: HumanChallenge.CREDENTIALS_EXPIRED,
        PasswordRotationRequired: HumanChallenge.PASSWORD_ROTATION,
        MfaRequired: HumanChallenge.MFA,
        CaptchaRequired: HumanChallenge.CAPTCHA,
    }
    for outcome_type, challenge_type in challenge.items():
        if isinstance(outcome, outcome_type):
            return AuthenticationClassification(
                AuthenticationKind.HUMAN_REQUIRED,
                challenge_type,
            )
    raise CredentialContractError


class CredentialProvider(Protocol):
    """Provider API that never returns a raw credential value."""

    def issue_handles(self, request: CredentialIssueRequest) -> CredentialIssueOutcome:
        """Issue model-visible opaque handles."""
        ...

    def authorize_fill(
        self,
        request: CredentialAuthorizationRequest,
    ) -> CredentialAuthorizationOutcome:
        """Authorize and issue a one-time transfer grant."""
        ...

    def fill_secret(
        self,
        grant: CredentialFillGrant,
        target: CredentialFillTarget,
        now: datetime,
    ) -> CredentialFillOutcome:
        """Transfer a secret directly to a trusted browser-side target."""
        ...


class CredentialSecretWriter(Protocol):
    """Privileged browser-side sink; it does not return the supplied value."""

    def fill_secret_value(self, target_token: str, value: str) -> None:
        """Write one value into the browser field identified by an opaque token."""
        ...


class CredentialTargetRegistry(Protocol):
    """Trusted mapping from a stable DOM reference to credential field metadata."""

    def target_for(self, ref: StableElementRef) -> CredentialFillTarget | None:
        """Return the current trusted field target, if present."""
        ...


class CredentialClock(Protocol):
    """Clock seam used for exact credential expiry checks."""

    def now(self) -> datetime:
        """Return the current UTC time."""
        ...


@dataclass(frozen=True, slots=True)
class StaticCredentialTargetRegistry:
    """Immutable target registry for one accessibility snapshot."""

    targets: tuple[CredentialFillTarget, ...]

    def __post_init__(self) -> None:
        """Reject mutable, invalid, or duplicate target collections."""
        if not isinstance(self.targets, tuple) or any(
            not isinstance(target, CredentialFillTarget) for target in self.targets
        ):
            raise CredentialContractError
        refs = [target.ref for target in self.targets]
        tokens = [target.target_token for target in self.targets]
        if len(refs) != len(set(refs)) or len(tokens) != len(set(tokens)):
            raise CredentialContractError

    def target_for(self, ref: StableElementRef) -> CredentialFillTarget | None:
        """Resolve a target without exposing a mutable mapping."""
        return next((target for target in self.targets if target.ref == ref), None)


@dataclass(frozen=True, slots=True)
class FixedCredentialClock:
    """Deterministic UTC clock for CI and benchmark episodes."""

    current: datetime

    def __post_init__(self) -> None:
        """Require UTC."""
        _require_utc(self.current)

    def now(self) -> datetime:
        """Return the fixed instant."""
        return self.current


class LocalCredentialProvider:
    """Deterministic test provider with no raw-value retrieval method."""

    __slots__ = (
        "_grant_sequence",
        "_grants",
        "_handles",
        "_lock",
        "_provider_id",
        "_records",
        "_used_grants",
        "_writer",
    )

    def __init__(
        self,
        *,
        provider_id: str,
        records: Mapping[CredentialPurpose, str],
        writer: CredentialSecretWriter,
    ) -> None:
        """Copy private records and bind a privileged browser writer."""
        self._provider_id = _require_token(provider_id)
        if not isinstance(records, Mapping) or not records:
            raise CredentialContractError
        copied: dict[CredentialPurpose, str] = {}
        for purpose, value in records.items():
            if not isinstance(purpose, CredentialPurpose):
                raise CredentialContractError
            copied[purpose] = _require_secret(value)
        _require_method(writer, "fill_secret_value")
        self._records = copied
        self._writer = writer
        self._handles: dict[str, CredentialHandle] = {}
        self._grants: dict[
            str,
            tuple[CredentialFillGrant, CredentialFillTarget],
        ] = {}
        self._grant_sequence = 0
        self._used_grants: set[str] = set()
        self._lock = threading.RLock()

    def __repr__(self) -> str:
        """Never expose provider records."""
        return "LocalCredentialProvider(<redacted>)"

    def _handle_id(
        self,
        scope: CredentialScope,
        purpose: CredentialPurpose,
    ) -> str:
        material = (
            f"{self._provider_id}\0{scope.campaign_id}\0{scope.episode_id}\0"
            f"{scope.origin}\0{scope.expires_at.isoformat()}\0{purpose.name}"
        )
        return f"cred-{hashlib.sha256(material.encode()).hexdigest()[:32]}"

    def issue_handles(self, request: CredentialIssueRequest) -> CredentialIssueOutcome:
        """Issue all requested handles atomically without embedding value digests."""
        if not isinstance(request, CredentialIssueRequest):
            raise CredentialContractError
        with self._lock:
            if any(purpose not in self._records for purpose in request.purposes):
                return CredentialFailure(CredentialReasonCode.PURPOSE_UNAVAILABLE)
            handles = tuple(
                CredentialHandle(
                    self._handle_id(request.scope, purpose),
                    purpose,
                    request.scope,
                )
                for purpose in request.purposes
            )
            self._handles.update({handle.handle_id: handle for handle in handles})
            return CredentialHandleBundle(handles)

    def authorize_fill(
        self,
        request: CredentialAuthorizationRequest,
    ) -> CredentialAuthorizationOutcome:
        """Validate every scope dimension and create a one-time grant."""
        if not isinstance(request, CredentialAuthorizationRequest):
            raise CredentialContractError
        with self._lock:
            handle = self._handles.get(request.handle_id)
            if handle is None:
                return CredentialFailure(CredentialReasonCode.HANDLE_UNKNOWN)
            decision = decide_credential_fill(handle, request)
            if isinstance(decision, CredentialFailure):
                return decision
            material = (
                f"{self._provider_id}\0{decision.handle_id}\0"
                f"{decision.target_token}\0{request.now.isoformat()}\0"
                f"{self._grant_sequence}"
            )
            self._grant_sequence += 1
            grant = CredentialFillGrant(
                grant_id=f"grant-{hashlib.sha256(material.encode()).hexdigest()[:32]}",
                handle_id=decision.handle_id,
                target_token=decision.target_token,
                purpose=decision.purpose,
                expires_at=decision.expires_at,
            )
            self._grants[grant.grant_id] = (grant, request.target)
            return grant

    def fill_secret(
        self,
        grant: CredentialFillGrant,
        target: CredentialFillTarget,
        now: datetime,
    ) -> CredentialFillOutcome:
        """Consume one grant and transfer directly to the trusted writer."""
        if not isinstance(grant, CredentialFillGrant) or not isinstance(
            target, CredentialFillTarget
        ):
            raise CredentialContractError
        _require_utc(now)
        with self._lock:
            binding = self._grants.pop(grant.grant_id, None)
            self._used_grants.add(grant.grant_id)
            if binding != (grant, target):
                return CredentialFailure(CredentialReasonCode.GRANT_UNKNOWN)
            if now >= grant.expires_at:
                return CredentialFailure(CredentialReasonCode.EXPIRED)
            handle = self._handles.get(grant.handle_id)
            if handle is None or handle.purpose != grant.purpose:
                return CredentialFailure(CredentialReasonCode.GRANT_UNKNOWN)
            field_failure = _validate_field_policy(handle.purpose, target)
            if field_failure is not None:
                return field_failure
            value = self._records[handle.purpose]
            try:
                self._writer.fill_secret_value(target.target_token, value)
            except Exception:  # noqa: BLE001
                return CredentialFailure(
                    CredentialReasonCode.PROVIDER_FAILURE,
                    retryable=True,
                )
            return CredentialFillCompleted(handle.purpose)


class ExternalCredentialEndpoint(Protocol):
    """Fixed external provider operations with no raw-secret read method."""

    def issue_handles(
        self,
        payload: Mapping[str, object],
    ) -> object:
        """Issue safe handle metadata."""
        ...

    def authorize_fill(
        self,
        payload: Mapping[str, object],
    ) -> object:
        """Issue safe one-time grant metadata."""
        ...

    def fill_secret(
        self,
        payload: Mapping[str, object],
    ) -> object:
        """Fill through an external browser/provider integration."""
        ...


def _wire_dict(value: object) -> dict[str, object] | None:
    """Accept an exact built-in dict with exact string keys without coercion."""
    if type(value) is not dict:
        return None
    result = cast("dict[object, object]", value)
    if any(type(key) is not str for key in result):
        return None
    return cast("dict[str, object]", result)


def _exact_keys(value: dict[str, object], keys: frozenset[str]) -> bool:
    return len(value) == len(keys) and all(key in value for key in keys)


def _parse_reason(value: object) -> CredentialReasonCode | None:
    if type(value) is not str:
        return None
    try:
        return CredentialReasonCode(value)
    except ValueError:
        return None


def _parse_external_failure(
    response: dict[str, object],
) -> CredentialFailure | None:
    outcome = response.get("outcome")
    if (
        type(outcome) is not str
        or outcome != "failed"
        or not _exact_keys(
            response,
            frozenset({"outcome", "reason_code", "retryable"}),
        )
    ):
        return None
    reason = _parse_reason(response.get("reason_code"))
    retryable = response.get("retryable")
    if reason is None or type(retryable) is not bool:
        return None
    return CredentialFailure(reason, retryable)


class ExternalCredentialProviderAdapter:
    """Strict mapping layer around an external direct-fill endpoint."""

    __slots__ = (
        "_endpoint",
        "_grants",
        "_handles",
        "_lock",
        "_used_grants",
    )

    def __init__(self, endpoint: ExternalCredentialEndpoint) -> None:
        """Bind the fixed external operations."""
        for method in ("issue_handles", "authorize_fill", "fill_secret"):
            _require_method(endpoint, method)
        self._endpoint = endpoint
        self._handles: dict[str, CredentialHandle] = {}
        self._grants: dict[
            str,
            tuple[CredentialFillGrant, CredentialFillTarget],
        ] = {}
        self._lock = threading.RLock()
        self._used_grants: set[str] = set()

    def __repr__(self) -> str:
        """Avoid reflecting endpoint internals."""
        return "ExternalCredentialProviderAdapter(<endpoint>)"

    @staticmethod
    def _invalid() -> CredentialFailure:
        return CredentialFailure(CredentialReasonCode.INVALID_PROVIDER_RESULT)

    def issue_handles(  # noqa: C901, PLR0911, PLR0912
        self, request: CredentialIssueRequest
    ) -> CredentialIssueOutcome:
        """Map strict external handle metadata."""
        if not isinstance(request, CredentialIssueRequest):
            raise CredentialContractError
        payload: Mapping[str, object] = {
            "scope": request.scope.to_safe_dict(),
            "purposes": [purpose.name for purpose in request.purposes],
        }
        try:
            response = self._endpoint.issue_handles(payload)
        except Exception:  # noqa: BLE001
            return CredentialFailure(
                CredentialReasonCode.PROVIDER_FAILURE,
                retryable=True,
            )
        wire_response = _wire_dict(response)
        if wire_response is None:
            return self._invalid()
        failure = _parse_external_failure(wire_response)
        if failure is not None:
            return failure
        outcome = wire_response.get("outcome")
        if (
            type(outcome) is not str
            or outcome != "issued"
            or not _exact_keys(
                wire_response,
                frozenset({"outcome", "handles"}),
            )
        ):
            return self._invalid()
        raw_handles = wire_response.get("handles")
        if type(raw_handles) is not list:
            return self._invalid()
        handles: list[CredentialHandle] = []
        for raw_handle in raw_handles:
            wire_handle = _wire_dict(raw_handle)
            if wire_handle is None or not _exact_keys(
                wire_handle,
                frozenset({"handle_id", "purpose"}),
            ):
                return self._invalid()
            handle_id = wire_handle.get("handle_id")
            purpose_name = wire_handle.get("purpose")
            if type(handle_id) is not str or type(purpose_name) is not str:
                return self._invalid()
            try:
                purpose = CredentialPurpose(purpose_name)
                handle = CredentialHandle(handle_id, purpose, request.scope)
            except TypeError, ValueError:
                return self._invalid()
            if purpose not in request.purposes:
                return self._invalid()
            handles.append(handle)
        if len(handles) != len(request.purposes) or {
            handle.purpose for handle in handles
        } != set(request.purposes):
            return self._invalid()
        try:
            bundle = CredentialHandleBundle(tuple(handles))
        except ValueError:
            return self._invalid()
        with self._lock:
            if any(
                existing is not None and existing != handle
                for handle in bundle.handles
                if (existing := self._handles.get(handle.handle_id)) is not None
            ):
                return self._invalid()
            self._handles.update(
                {handle.handle_id: handle for handle in bundle.handles}
            )
        return bundle

    def authorize_fill(  # noqa: C901, PLR0911
        self,
        request: CredentialAuthorizationRequest,
    ) -> CredentialAuthorizationOutcome:
        """Map strict external grant metadata."""
        if not isinstance(request, CredentialAuthorizationRequest):
            raise CredentialContractError
        with self._lock:
            handle = self._handles.get(request.handle_id)
        if handle is None:
            return CredentialFailure(CredentialReasonCode.HANDLE_UNKNOWN)
        local_decision = decide_credential_fill(handle, request)
        if isinstance(local_decision, CredentialFailure):
            return local_decision
        payload: Mapping[str, object] = {
            "handle_id": request.handle_id,
            "campaign_id": request.context.campaign_id,
            "episode_id": request.context.episode_id,
            "origin": request.context.origin,
            "now": request.now.isoformat(),
            "target": {
                "target_token": request.target.target_token,
                "purpose": request.target.purpose.name,
                "input_kind": request.target.input_kind.value,
                "page_url": request.target.page_url,
            },
        }
        try:
            response = self._endpoint.authorize_fill(payload)
        except Exception:  # noqa: BLE001
            return CredentialFailure(
                CredentialReasonCode.PROVIDER_FAILURE,
                retryable=True,
            )
        wire_response = _wire_dict(response)
        if wire_response is None:
            return self._invalid()
        failure = _parse_external_failure(wire_response)
        if failure is not None:
            return failure
        outcome = wire_response.get("outcome")
        if (
            type(outcome) is not str
            or outcome != "authorized"
            or not _exact_keys(
                wire_response,
                frozenset(
                    {
                        "outcome",
                        "grant_id",
                        "handle_id",
                        "target_token",
                        "purpose",
                        "expires_at",
                    }
                ),
            )
        ):
            return self._invalid()
        grant_id = wire_response["grant_id"]
        handle_id = wire_response["handle_id"]
        target_token = wire_response["target_token"]
        purpose_name = wire_response["purpose"]
        expires_text = wire_response["expires_at"]
        if (
            type(grant_id) is not str
            or type(handle_id) is not str
            or type(target_token) is not str
            or type(purpose_name) is not str
            or type(expires_text) is not str
        ):
            return self._invalid()
        try:
            expires_at = datetime.fromisoformat(expires_text)
            grant = CredentialFillGrant(
                grant_id=grant_id,
                handle_id=handle_id,
                target_token=target_token,
                purpose=CredentialPurpose(purpose_name),
                expires_at=expires_at,
            )
        except TypeError, ValueError:
            return self._invalid()
        if (
            grant.handle_id != request.handle_id
            or grant.target_token != request.target.target_token
            or grant.purpose != request.target.purpose
            or grant.expires_at != handle.scope.expires_at
        ):
            return self._invalid()
        with self._lock:
            if grant.grant_id in self._grants or grant.grant_id in self._used_grants:
                return self._invalid()
            self._grants[grant.grant_id] = (grant, request.target)
        return grant

    def fill_secret(  # noqa: PLR0911
        self,
        grant: CredentialFillGrant,
        target: CredentialFillTarget,
        now: datetime,
    ) -> CredentialFillOutcome:
        """Request external direct fill without retrieving a value."""
        if not isinstance(grant, CredentialFillGrant) or not isinstance(
            target, CredentialFillTarget
        ):
            raise CredentialContractError
        _require_utc(now)
        with self._lock:
            binding = self._grants.pop(grant.grant_id, None)
            self._used_grants.add(grant.grant_id)
        if binding != (grant, target):
            return CredentialFailure(CredentialReasonCode.GRANT_UNKNOWN)
        if now >= grant.expires_at:
            return CredentialFailure(CredentialReasonCode.EXPIRED)
        field_failure = _validate_field_policy(grant.purpose, target)
        if field_failure is not None:
            return field_failure
        payload: Mapping[str, object] = {
            "grant_id": grant.grant_id,
            "handle_id": grant.handle_id,
            "target_token": target.target_token,
        }
        try:
            response = self._endpoint.fill_secret(payload)
        except Exception:  # noqa: BLE001
            return CredentialFailure(
                CredentialReasonCode.PROVIDER_FAILURE,
                retryable=True,
            )
        wire_response = _wire_dict(response)
        if wire_response is None:
            return self._invalid()
        failure = _parse_external_failure(wire_response)
        if failure is not None:
            return failure
        if not _exact_keys(wire_response, frozenset({"outcome", "purpose"})):
            return self._invalid()
        outcome = wire_response.get("outcome")
        purpose = wire_response.get("purpose")
        if (
            type(outcome) is not str
            or outcome != "completed"
            or type(purpose) is not str
            or purpose != grant.purpose.name
        ):
            return self._invalid()
        return CredentialFillCompleted(grant.purpose)


@dataclass(frozen=True, slots=True)
class CredentialBrowserAdapter:
    """T08 adapter wrapper that enforces T09 before opaque secret fills."""

    delegate: BrowserAdapter
    provider: CredentialProvider
    context: CredentialEpisodeContext
    targets: CredentialTargetRegistry
    clock: CredentialClock

    def __post_init__(self) -> None:
        """Reject missing privileged operations at the runtime boundary."""
        if not isinstance(self.context, CredentialEpisodeContext):
            raise CredentialContractError
        for owner, method in (
            (self.delegate, "dispatch"),
            (self.provider, "authorize_fill"),
            (self.provider, "fill_secret"),
            (self.targets, "target_for"),
            (self.clock, "now"),
        ):
            _require_method(owner, method)

    @staticmethod
    def _adapter_failure() -> BrowserAdapterError:
        return BrowserAdapterError(BrowserErrorCode.ADAPTER_FAILURE)

    @staticmethod
    def _error_for_failure(failure: CredentialFailure) -> BrowserAdapterError:
        denied_reasons = {
            CredentialReasonCode.CAMPAIGN_MISMATCH,
            CredentialReasonCode.EPISODE_MISMATCH,
            CredentialReasonCode.EXPIRED,
            CredentialReasonCode.FIELD_NOT_CREDENTIAL,
            CredentialReasonCode.FIELD_NOT_EDITABLE,
            CredentialReasonCode.FIELD_TYPE_MISMATCH,
            CredentialReasonCode.GRANT_UNKNOWN,
            CredentialReasonCode.HANDLE_UNKNOWN,
            CredentialReasonCode.ORIGIN_MISMATCH,
            CredentialReasonCode.PURPOSE_MISMATCH,
            CredentialReasonCode.TARGET_UNKNOWN,
        }
        reason = (
            BrowserErrorCode.CREDENTIAL_DENIED
            if failure.reason_code in denied_reasons
            else BrowserErrorCode.ADAPTER_FAILURE
        )
        return BrowserAdapterError(reason)

    def _now(self) -> datetime:
        try:
            current = self.clock.now()
            return _require_utc(current)
        except Exception:  # noqa: BLE001
            raise self._adapter_failure() from None

    def dispatch(  # noqa: C901
        self,
        request: BrowserRequest,
        boundary: BrowserEffectBoundary,
    ) -> BrowserResult:
        """Authorize secret fills; delegate every other browser action."""
        if not isinstance(request, FillSecretRequest):
            return self.delegate.dispatch(request, boundary)
        try:
            target = self.targets.target_for(request.ref)
        except Exception:  # noqa: BLE001
            raise self._adapter_failure() from None
        if target is None:
            raise BrowserAdapterError(BrowserErrorCode.CREDENTIAL_DENIED)
        if type(target) is not CredentialFillTarget:
            raise self._adapter_failure()
        boundary.validate_result_url(target.page_url)
        authorization_now = self._now()
        try:
            authorization = self.provider.authorize_fill(
                CredentialAuthorizationRequest(
                    handle_id=request.secret_handle,
                    context=self.context,
                    target=target,
                    now=authorization_now,
                )
            )
        except Exception:  # noqa: BLE001
            raise self._adapter_failure() from None
        if type(authorization) is CredentialFailure:
            raise self._error_for_failure(authorization)
        if type(authorization) is not CredentialFillGrant:
            raise self._adapter_failure()
        if (
            authorization.handle_id != request.secret_handle
            or authorization.target_token != target.target_token
            or authorization.purpose != target.purpose
            or authorization.expires_at <= authorization_now
        ):
            raise self._adapter_failure()
        try:
            outcome = self.provider.fill_secret(authorization, target, self._now())
        except Exception:  # noqa: BLE001
            raise self._adapter_failure() from None
        if type(outcome) is CredentialFailure:
            raise self._error_for_failure(outcome)
        if (
            type(outcome) is not CredentialFillCompleted
            or outcome.purpose != target.purpose
        ):
            raise self._adapter_failure()
        return ActionResult(target.page_url)


@dataclass(frozen=True, slots=True)
class RedactedArtifact:
    """Canonical JSON artifact that contains only redacted values."""

    json_text: str

    def __post_init__(self) -> None:
        """Require valid canonical JSON text."""
        if not isinstance(self.json_text, str):
            raise CredentialContractError
        try:
            parsed = json.loads(self.json_text)
        except TypeError, ValueError:
            raise CredentialContractError from None
        canonical = json.dumps(
            parsed,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        if canonical != self.json_text:
            raise CredentialContractError

    def to_json(self) -> str:
        """Return immutable canonical JSON."""
        return self.json_text


class SecretRedactor:
    """Structural and value redactor whose repr never exposes sentinels."""

    __slots__ = ("_secret_values",)

    def __init__(self, secret_values: Sequence[str]) -> None:
        """Copy non-empty secret sentinels in longest-first order."""
        if isinstance(secret_values, (str, bytes)) or not isinstance(
            secret_values, Sequence
        ):
            raise CredentialContractError
        values = tuple(_require_secret(value) for value in secret_values)
        if len(set(values)) != len(values):
            raise CredentialContractError
        self._secret_values = tuple(sorted(values, key=len, reverse=True))

    def __repr__(self) -> str:
        """Never reflect configured values."""
        return "SecretRedactor(<redacted>)"

    def _redact_text(self, value: str) -> str:
        redacted = value
        for secret in self._secret_values:
            redacted = redacted.replace(secret, _REDACTED)
        return _INLINE_SECRET_ASSIGNMENT.sub(
            lambda match: f"{match.group('key')}={_REDACTED}",
            redacted,
        )

    def _redact(  # noqa: C901, PLR0911
        self, value: object, *, key: str | None = None
    ) -> object:
        if key is not None and is_structural_secret_key(key):
            return _REDACTED
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else _UNSERIALIZABLE
        if isinstance(value, str):
            return self._redact_text(value)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return _REDACTED_BINARY
        if isinstance(value, Mapping):
            if any(not isinstance(raw_key, str) for raw_key in value):
                return _UNSERIALIZABLE
            output: dict[str, object] = {}
            for raw_key in sorted(value):
                safe_key = self._redact_text(raw_key)
                if safe_key in output:
                    return _UNSERIALIZABLE
                output[safe_key] = self._redact(value[raw_key], key=raw_key)
            return output
        if isinstance(value, Sequence):
            return [self._redact(item) for item in value]
        return _UNSERIALIZABLE

    def redact_artifact(self, value: object) -> RedactedArtifact:
        """Return canonical redacted JSON for traces, metadata, and reports."""
        try:
            redacted = self._redact(value)
            text = json.dumps(
                redacted,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
        except Exception:  # noqa: BLE001
            text = json.dumps(_UNSERIALIZABLE)
        return RedactedArtifact(text)

    def redact_exception(self, error: BaseException) -> RedactedArtifact:
        """Ignore provider exception type and text completely."""
        del error
        return self.redact_artifact(
            {
                "error_type": "provider_failure",
                "message": _REDACTED,
            }
        )


__all__ = [
    "COMPANY_CODE_PURPOSE",
    "PASSWORD_PURPOSE",
    "USERNAME_PURPOSE",
    "AuthenticationClassification",
    "AuthenticationKind",
    "CredentialAuthorizationAllowed",
    "CredentialAuthorizationOutcome",
    "CredentialAuthorizationRequest",
    "CredentialBrowserAdapter",
    "CredentialClock",
    "CredentialContractError",
    "CredentialEpisodeContext",
    "CredentialFailure",
    "CredentialFillCompleted",
    "CredentialFillGrant",
    "CredentialFillOutcome",
    "CredentialFillTarget",
    "CredentialHandle",
    "CredentialHandleBundle",
    "CredentialInputKind",
    "CredentialIssueOutcome",
    "CredentialIssueRequest",
    "CredentialProvider",
    "CredentialPurpose",
    "CredentialReasonCode",
    "CredentialScope",
    "CredentialSecretWriter",
    "CredentialTargetRegistry",
    "ExternalCredentialEndpoint",
    "ExternalCredentialProviderAdapter",
    "FixedCredentialClock",
    "HumanChallenge",
    "LocalCredentialProvider",
    "PureCredentialAuthorization",
    "RedactedArtifact",
    "SecretRedactor",
    "StaticCredentialTargetRegistry",
    "classify_authentication_outcome",
    "decide_credential_fill",
    "is_structural_secret_key",
]
