"""Environment privacy decisions, structural redaction, and anonymous IDs."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    SanitizationProfile,
    SanitizedPayload,
    canonical_json_text,
    require_hash,
    require_identifier,
)
from agentbench.browser_contract import BrowserToolEvent, ScreenshotResult
from agentbench.credentials import (
    CredentialHandle,
    CredentialHandleBundle,
    is_structural_secret_key,
)
from agentbench.policy import Environment

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue


class ArtifactKind(StrEnum):
    """Artifact classes used by the privacy decision table."""

    RUN = "run"
    EPISODE = "episode"
    TOOL_EVENT = "tool_event"
    ARTIFACT = "artifact"
    SCREENSHOT = "screenshot"
    CHECKPOINT = "checkpoint"
    AGGREGATE = "aggregate"
    MANIFEST = "manifest"


class OutcomeClass(StrEnum):
    """Safe terminal state used for screenshot retention decisions."""

    SUCCESS = "success"
    FAILURE = "failure"
    INCOMPLETE = "incomplete"


class PrivacyDecision(StrEnum):
    """Whether an artifact is retained, redacted, or omitted."""

    RETAIN = "retain"
    REDACT = "redact"
    OMIT = "omit"


def privacy_decision(
    environment: Environment,
    outcome: OutcomeClass,
    artifact_kind: ArtifactKind,
    *,
    debug: bool = False,
) -> PrivacyDecision:
    """Return the complete fail-closed environment privacy decision."""
    if (
        not isinstance(environment, Environment)
        or not isinstance(outcome, OutcomeClass)
        or not isinstance(artifact_kind, ArtifactKind)
        or type(debug) is not bool
    ):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    if environment is Environment.PRODUCTION:
        # Debug is deliberately unrelated to, and cannot relax, production privacy.
        return (
            PrivacyDecision.REDACT
            if artifact_kind in {ArtifactKind.AGGREGATE, ArtifactKind.MANIFEST}
            else PrivacyDecision.OMIT
        )
    if environment is Environment.STAGING:
        if artifact_kind is ArtifactKind.SCREENSHOT:
            return (
                PrivacyDecision.REDACT
                if outcome is OutcomeClass.FAILURE
                else PrivacyDecision.OMIT
            )
        return PrivacyDecision.REDACT
    return PrivacyDecision.RETAIN


_REDACTED = "[REDACTED]"
_REDACTED_BINARY = "[REDACTED_BINARY]"
_UNSERIALIZABLE = "[UNSERIALIZABLE]"
_MAX_SENTINEL_LENGTH = 65_536
_MAX_REDACTION_DEPTH = 64
_MIN_CAMPAIGN_KEY_BYTES = 32
_ANONYMIZATION_NAMESPACES = frozenset(
    {
        "adapter",
        "campaign",
        "candidate",
        "dataset_manifest",
        "model",
        "prompt",
        "report",
    }
)
_BUSINESS_SINGLE_TOKENS = frozenset({"customer", "material", "quantity", "tenant"})
_BUSINESS_TOKEN_SEQUENCES = frozenset(
    {
        ("business", "value"),
        ("company", "code"),
        ("customer", "name"),
        ("delivery", "date"),
        ("num", "pieces"),
        ("order", "no"),
        ("order", "number"),
        ("part", "no"),
        ("part", "number"),
    }
)
_BUSINESS_COMPACTS = frozenset("".join(parts) for parts in _BUSINESS_TOKEN_SEQUENCES)
_CAMEL_KEY_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_KEY_SEPARATOR = re.compile(r"[^A-Za-z0-9]+")

_INLINE_CREDENTIAL = re.compile(
    r"(?i)(?P<key>['\"]?\b("
    r"api[_-]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|"
    r"id[_-]?token|session[_-]?token|set[_-]?cookie|mfa[_-]?code|"
    r"password|passwd|secret|token|authorization|cookie"
    r")\b['\"]?)\s*[:=]\s*[^\r\n,;}\]]*"
)
_INLINE_BUSINESS = re.compile(
    r"(?i)(?P<key>['\"]?\b("
    r"delivery[_-]?date|company[_-]?code|customer[_-]?name|"
    r"part[_-]?(?:no|number)|order[_-]?(?:no|number)|num[_-]?pieces|"
    r"material|quantity|customer|tenant"
    r")\b['\"]?)\s*[:=]\s*[^\r\n,;}\]]*"
)


def _key_tokens(value: str) -> tuple[str, ...]:
    expanded = _CAMEL_KEY_BOUNDARY.sub("_", value)
    return tuple(token.casefold() for token in _KEY_SEPARATOR.split(expanded) if token)


def _contains_sequence(tokens: tuple[str, ...], expected: tuple[str, ...]) -> bool:
    return any(
        tokens[index : index + len(expected)] == expected
        for index in range(len(tokens))
    )


def _sensitive_key(key: str, *, redact_business: bool) -> bool:
    if is_structural_secret_key(key):
        return True
    if not redact_business:
        return False
    tokens = _key_tokens(key)
    compact = re.sub(r"[^a-z0-9]", "", key.casefold())
    return (
        compact in _BUSINESS_COMPACTS
        or any(token in _BUSINESS_SINGLE_TOKENS for token in tokens)
        or any(
            _contains_sequence(tokens, expected)
            for expected in _BUSINESS_TOKEN_SEQUENCES
        )
    )


def _validated_sentinels(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    sentinels = tuple(values)
    if any(
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or len(value) > _MAX_SENTINEL_LENGTH
        or value in {_REDACTED, _REDACTED_BINARY, _UNSERIALIZABLE}
        for value in sentinels
    ) or len(sentinels) != len(set(sentinels)):
        raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
    return tuple(sorted(sentinels, key=len, reverse=True))


def _replace_sentinels(value: str, sentinels: tuple[str, ...]) -> str:
    output = value
    for sentinel in sentinels:
        output = output.replace(sentinel, _REDACTED)
    return output


class ArtifactSanitizer:
    """Sanitize structure before serialization and reject residual sentinels."""

    __slots__ = ("_business_sentinels", "_credential_sentinels")

    def __init__(
        self,
        *,
        credential_sentinels: Sequence[str],
        business_sentinels: Sequence[str] = (),
    ) -> None:
        """Validate and copy sentinels without retaining caller containers."""
        self._credential_sentinels = _validated_sentinels(credential_sentinels)
        self._business_sentinels = _validated_sentinels(business_sentinels)
        if set(self._credential_sentinels) & set(self._business_sentinels):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)

    def __repr__(self) -> str:
        """Never expose configured credential or business sentinels."""
        return "ArtifactSanitizer(<redacted>)"

    def _redact_text(self, value: str, *, redact_business: bool) -> str:
        sentinels = self._credential_sentinels
        if redact_business:
            sentinels = tuple(
                sorted(
                    (*sentinels, *self._business_sentinels),
                    key=len,
                    reverse=True,
                )
            )
        output = _replace_sentinels(value, sentinels)
        output = _INLINE_CREDENTIAL.sub(
            lambda match: f"{match.group('key')}={_REDACTED}",
            output,
        )
        if redact_business:
            output = _INLINE_BUSINESS.sub(
                lambda match: f"{match.group('key')}={_REDACTED}",
                output,
            )
        return output

    def _redact(  # noqa: C901, PLR0911, PLR0912
        self,
        value: object,
        *,
        redact_business: bool,
        key: str | None = None,
        depth: int = 0,
    ) -> JsonValue:
        if depth > _MAX_REDACTION_DEPTH:
            return _UNSERIALIZABLE
        if key is not None and _sensitive_key(key, redact_business=redact_business):
            return _REDACTED
        if value is None or type(value) in (bool, int):
            return cast("JsonValue", value)
        if type(value) is float:
            return value if math.isfinite(value) else _UNSERIALIZABLE
        if type(value) is str:
            return self._redact_text(value, redact_business=redact_business)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return _REDACTED_BINARY
        if isinstance(value, CredentialHandle):
            return self._redact(
                value.to_safe_dict(),
                redact_business=redact_business,
                depth=depth + 1,
            )
        if isinstance(value, CredentialHandleBundle):
            return self._redact(
                value.to_safe_dict(),
                redact_business=redact_business,
                depth=depth + 1,
            )
        if isinstance(value, BrowserToolEvent):
            return self._redact(
                value.to_safe_dict(),
                redact_business=redact_business,
                depth=depth + 1,
            )
        if isinstance(value, ScreenshotResult):
            return self._redact(
                {
                    "artifact_id": value.artifact_id,
                    "height": value.height,
                    "url": value.url,
                    "width": value.width,
                },
                redact_business=redact_business,
                depth=depth + 1,
            )
        if isinstance(value, Mapping):
            try:
                keys = tuple(value)
                if any(type(raw_key) is not str for raw_key in keys):
                    return _UNSERIALIZABLE
                output: dict[str, JsonValue] = {}
                for raw_key in sorted(cast("tuple[str, ...]", keys)):
                    safe_key = self._redact_text(
                        raw_key,
                        redact_business=redact_business,
                    )
                    if safe_key in output:
                        return _UNSERIALIZABLE
                    output[safe_key] = self._redact(
                        value[raw_key],
                        redact_business=redact_business,
                        key=raw_key,
                        depth=depth + 1,
                    )
                return output  # noqa: TRY300
            except Exception:  # noqa: BLE001
                return _UNSERIALIZABLE
        if isinstance(value, Sequence):
            try:
                return [
                    self._redact(
                        item,
                        redact_business=redact_business,
                        depth=depth + 1,
                    )
                    for item in value
                ]
            except Exception:  # noqa: BLE001
                return _UNSERIALIZABLE
        return _UNSERIALIZABLE

    def _assert_no_encoded_sentinel(
        self,
        text: str,
        *,
        redact_business: bool,
    ) -> None:
        encoded = text.encode()
        sentinels = self._credential_sentinels
        if redact_business:
            sentinels += self._business_sentinels
        for sentinel in sentinels:
            escaped = json.dumps(sentinel, ensure_ascii=True)[1:-1].encode()
            if escaped and escaped in encoded:
                raise ArtifactError(ArtifactErrorCode.SENTINEL_DETECTED)

    def assert_safe_bytes(
        self,
        content: bytes,
        *,
        redact_business: bool,
    ) -> None:
        """Reject any configured sentinel remaining at the final write boundary."""
        if not isinstance(content, bytes) or type(redact_business) is not bool:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        sentinels = self._credential_sentinels
        if redact_business:
            sentinels += self._business_sentinels
        for sentinel in sentinels:
            try:
                raw = sentinel.encode()
                escaped = json.dumps(sentinel, ensure_ascii=True)[1:-1].encode()
            except UnicodeError:
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT) from None
            if (raw and raw in content) or (escaped and escaped in content):
                raise ArtifactError(ArtifactErrorCode.SENTINEL_DETECTED)

    def sanitize(
        self,
        value: object,
        *,
        redact_business: bool,
    ) -> SanitizedPayload:
        """Return a typed canonical payload after structural redaction."""
        if type(redact_business) is not bool:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        redacted = self._redact(value, redact_business=redact_business)
        text = canonical_json_text(redacted)
        self._assert_no_encoded_sentinel(
            text,
            redact_business=redact_business,
        )
        return SanitizedPayload._from_value(  # noqa: SLF001
            redacted,
            profile=(
                SanitizationProfile.BUSINESS_REDACTED
                if redact_business
                else SanitizationProfile.CREDENTIAL_SAFE
            ),
        )

    def sanitize_for(
        self,
        value: object,
        *,
        environment: Environment,
        outcome: OutcomeClass,
        artifact_kind: ArtifactKind,
        debug: bool = False,
    ) -> SanitizedPayload:
        """Apply the exact decision-table redaction before record construction."""
        decision = privacy_decision(
            environment,
            outcome,
            artifact_kind,
            debug=debug,
        )
        if decision is PrivacyDecision.OMIT:
            raise ArtifactError(ArtifactErrorCode.POLICY_DENIED)
        return self.sanitize(
            value,
            redact_business=decision is PrivacyDecision.REDACT,
        )

    def sanitize_exception(
        self,
        error: BaseException,
        *,
        redact_business: bool,
    ) -> SanitizedPayload:
        """Discard exception type and text before creating safe failure data."""
        if not isinstance(error, BaseException):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        del error
        return self.sanitize(
            {
                "error_code": "artifact.external_failure",
                "message": _REDACTED,
            },
            redact_business=redact_business,
        )


_ANONYMOUS_ID_MARKER = object()


class AnonymousIdPair:
    """Opaque paired IDs constructible only by anonymization or strict parsing."""

    __slots__ = ("_profile_id", "_scenario_id")

    _profile_id: str
    _scenario_id: str

    def __init__(
        self,
        *,
        profile_id: str,
        scenario_id: str,
        _marker: object,
    ) -> None:
        """Validate the private construction boundary."""
        if _marker is not _ANONYMOUS_ID_MARKER:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        for value, prefix in (
            (profile_id, "profile_"),
            (scenario_id, "scenario_"),
        ):
            if (
                not isinstance(value, str)
                or not value.startswith(prefix)
                or len(value) != len(prefix) + 64
                or not all(
                    character in "0123456789abcdef"
                    for character in value[len(prefix) :]
                )
            ):
                raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        object.__setattr__(self, "_profile_id", profile_id)
        object.__setattr__(self, "_scenario_id", scenario_id)

    def __setattr__(self, name: str, value: object) -> None:
        """Reject mutation of campaign-keyed join identities."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def __eq__(self, other: object) -> bool:
        """Compare the immutable anonymous pair values."""
        return (
            isinstance(other, AnonymousIdPair)
            and self._profile_id == other._profile_id
            and self._scenario_id == other._scenario_id
        )

    def __hash__(self) -> int:
        """Hash the immutable anonymous pair values."""
        return hash((self._profile_id, self._scenario_id))

    def __repr__(self) -> str:
        """Do not render even anonymous join identifiers in diagnostics."""
        return "AnonymousIdPair(<redacted>)"

    @property
    def profile_id(self) -> str:
        """Return the campaign-keyed anonymous profile identifier."""
        return self._profile_id

    @property
    def scenario_id(self) -> str:
        """Return the campaign-keyed anonymous scenario identifier."""
        return self._scenario_id

    @classmethod
    def _from_values(cls, *, profile_id: str, scenario_id: str) -> AnonymousIdPair:
        return cls(
            profile_id=profile_id,
            scenario_id=scenario_id,
            _marker=_ANONYMOUS_ID_MARKER,
        )


_CONFIGURATION_FINGERPRINT_MARKER = object()


class CampaignConfigurationFingerprint:
    """Campaign-keyed opaque identity for a public-safe configuration."""

    __slots__ = ("_value",)

    _value: str

    def __init__(self, value: str, *, _marker: object) -> None:
        """Construct only through a campaign anonymizer."""
        if _marker is not _CONFIGURATION_FINGERPRINT_MARKER:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        object.__setattr__(self, "_value", require_hash(value))

    def __setattr__(self, name: str, value: object) -> None:
        """Reject mutation of the campaign-keyed identity."""
        del name, value
        raise ArtifactError(ArtifactErrorCode.IMMUTABLE_CONFLICT)

    def __eq__(self, other: object) -> bool:
        """Compare opaque fingerprint values."""
        return (
            isinstance(other, CampaignConfigurationFingerprint)
            and self._value == other._value
        )

    def __hash__(self) -> int:
        """Hash the immutable opaque value."""
        return hash(self._value)

    def __repr__(self) -> str:
        """Do not render campaign-specific link material."""
        return "CampaignConfigurationFingerprint(<redacted>)"

    @property
    def value(self) -> str:
        """Return the opaque fingerprint for aggregate record binding."""
        return self._value

    @classmethod
    def _from_value(cls, value: str) -> CampaignConfigurationFingerprint:
        return cls(value, _marker=_CONFIGURATION_FINGERPRINT_MARKER)


class CampaignAnonymizer:
    """Derive stable paired IDs without exporting private join fields."""

    __slots__ = ("_key",)

    def __init__(self, campaign_key: bytes) -> None:
        """Copy a strong campaign key without exporting key metadata."""
        if (
            not isinstance(campaign_key, bytes)
            or len(campaign_key) < _MIN_CAMPAIGN_KEY_BYTES
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        self._key = bytes(campaign_key)

    def __repr__(self) -> str:
        """Never expose the campaign key."""
        return "CampaignAnonymizer(<redacted>)"

    def _digest(self, domain: bytes, *parts: str) -> str:
        message = b"agentbench-anonymous-v1\0" + domain
        for part in parts:
            message += b"\0" + require_identifier(part).encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()

    def anonymize(self, *, namespace: str, identifier: str) -> str:
        """Return one namespaced campaign-specific adapter-safe identifier."""
        if not isinstance(namespace, str) or namespace not in _ANONYMIZATION_NAMESPACES:
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        domain = b"generic/" + namespace.encode("ascii")
        return f"anon-{self._digest(domain, identifier)}"

    def configuration_fingerprint(
        self, public_configuration: SanitizedPayload
    ) -> CampaignConfigurationFingerprint:
        """Key a canonical business-redacted configuration to this campaign."""
        if (
            not isinstance(public_configuration, SanitizedPayload)
            or public_configuration.profile is not SanitizationProfile.BUSINESS_REDACTED
        ):
            raise ArtifactError(ArtifactErrorCode.INVALID_CONTRACT)
        canonical = canonical_json_text(public_configuration.to_json_value()).encode()
        message = b"agentbench-anonymous-v1\0configuration\0" + canonical
        return CampaignConfigurationFingerprint._from_value(  # noqa: SLF001
            hmac.new(self._key, message, hashlib.sha256).hexdigest()
        )

    def derive(
        self, *, private_profile_id: str, private_scenario_id: str
    ) -> AnonymousIdPair:
        """Return a stable campaign-specific pair with no raw join material."""
        profile_digest = self._digest(b"profile", private_profile_id)
        scenario_digest = self._digest(
            b"scenario",
            private_profile_id,
            private_scenario_id,
        )
        return AnonymousIdPair._from_values(  # noqa: SLF001
            profile_id=f"profile_{profile_digest}",
            scenario_id=f"scenario_{scenario_digest}",
        )


__all__ = [
    "AnonymousIdPair",
    "ArtifactKind",
    "ArtifactSanitizer",
    "CampaignAnonymizer",
    "CampaignConfigurationFingerprint",
    "OutcomeClass",
    "PrivacyDecision",
    "privacy_decision",
]
