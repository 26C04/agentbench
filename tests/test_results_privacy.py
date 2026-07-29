"""Privacy, canonicalization, and anonymous identity coverage for T15."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, cast

import pytest

from agentbench.artifact_core import (
    ArtifactError,
    ArtifactErrorCode,
    SanitizationProfile,
    canonical_json_text,
    canonical_record_bytes,
    parse_canonical_record,
    parse_json_text,
    require_positive_version,
)
from agentbench.artifact_privacy import (
    AnonymousIdPair,
    ArtifactKind,
    ArtifactSanitizer,
    CampaignAnonymizer,
    OutcomeClass,
    PrivacyDecision,
    privacy_decision,
)
from agentbench.credentials import is_structural_secret_key
from agentbench.policy import Environment

if TYPE_CHECKING:
    from agentbench.input_contract import JsonValue

CREDENTIAL = "credential-secret-\u03b1"
BUSINESS = "ACME-ORDER-123"


class HostileMapping(Mapping[str, object]):
    """Mapping that raises if traversal reflects attacker-controlled failures."""

    def __getitem__(self, key: str) -> object:
        """Raise without reflecting the requested key."""
        raise RuntimeError(CREDENTIAL)

    def __iter__(self) -> Iterator[str]:
        """Raise before yielding hostile keys."""
        raise RuntimeError(CREDENTIAL)

    def __len__(self) -> int:
        """Return a nominal hostile mapping length."""
        return 1


@pytest.mark.parametrize("debug", [False, True])
def test_complete_privacy_table_and_debug_non_relaxation(
    debug: bool,  # noqa: FBT001
) -> None:
    """All environments, outcomes, and kinds have an explicit decision."""
    for outcome in OutcomeClass:
        for kind in ArtifactKind:
            assert (
                privacy_decision(Environment.BENCHMARK, outcome, kind, debug=debug)
                is PrivacyDecision.RETAIN
            )
            production = privacy_decision(
                Environment.PRODUCTION, outcome, kind, debug=debug
            )
            assert production is (
                PrivacyDecision.REDACT
                if kind in {ArtifactKind.AGGREGATE, ArtifactKind.MANIFEST}
                else PrivacyDecision.OMIT
            )
            staging = privacy_decision(Environment.STAGING, outcome, kind, debug=debug)
            expected = (
                PrivacyDecision.OMIT
                if kind is ArtifactKind.SCREENSHOT
                and outcome is not OutcomeClass.FAILURE
                else PrivacyDecision.REDACT
            )
            assert staging is expected


def test_structural_business_and_credential_keys_are_tokenized_fail_closed() -> None:
    """T02 keys, adapter extensions, and credential suffixes redact structurally."""
    sanitizer = ArtifactSanitizer(credential_sentinels=(), business_sentinels=())
    source = {
        "customer_name": "Customer",
        "adapterDeliveryDateValue": "2026-01-01",
        "nested": {
            "prefix_part_number_suffix": "P-1",
            "num_pieces": 2,
            "company-code-field": "C1",
            "material": "Steel",
            "quantity": 4,
            "password_confirmation": "pw",
            "token_value": "tok",
            "authorization_header": "auth",
            "cookie_header": "cookie",
            "captcharesponse": "captcha",
            "password_hint": "hint",
            "handle_id": "opaque-safe",
        },
    }
    business = cast(
        "dict[str, object]",
        sanitizer.sanitize(source, redact_business=True).to_json_value(),
    )
    assert business["customer_name"] == "[REDACTED]"
    assert business["adapterDeliveryDateValue"] == "[REDACTED]"
    nested = cast("dict[str, object]", business["nested"])
    for key in source["nested"]:
        if key != "handle_id":
            assert nested[key] == "[REDACTED]"
    assert nested["handle_id"] == "opaque-safe"
    credential_only = cast(
        "dict[str, object]",
        sanitizer.sanitize(source, redact_business=False).to_json_value(),
    )
    assert credential_only["customer_name"] == "Customer"
    assert (
        cast("dict[str, object]", credential_only["nested"])["token_value"]
        == "[REDACTED]"  # noqa: S105
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("password_confirmation", True),
        ("passwordConfirmation", True),
        ("myapikey", True),
        ("fooaccesstoken", True),
        ("token_value", True),
        ("authorization_header", True),
        ("cookie_header", True),
        ("handle_id", False),
        (42, True),
        (b"password", True),
    ],
)
def test_shared_credential_key_helper_handles_runtime_boundaries(
    key: object,
    expected: bool,  # noqa: FBT001
) -> None:
    """The shared helper catches variants and fails closed on runtime impostors."""
    assert is_structural_secret_key(key) is expected


def test_merged_longest_first_sentinels_prevent_prefix_partial_leakage() -> None:
    """Credential/business overlaps redact the full longest value in both directions."""
    sanitizer = ArtifactSanitizer(
        credential_sentinels=("ACME",), business_sentinels=(BUSINESS,)
    )
    value = sanitizer.sanitize({"note": BUSINESS}, redact_business=True)
    rendered = canonical_json_text(value.to_json_value())
    assert "ORDER-123" not in rendered
    assert BUSINESS not in rendered
    reverse = ArtifactSanitizer(
        credential_sentinels=(BUSINESS,), business_sentinels=("ACME",)
    )
    assert "ORDER-123" not in canonical_json_text(
        reverse.sanitize({"note": BUSINESS}, redact_business=True).to_json_value()
    )


def test_sanitizer_handles_hostile_binary_nonfinite_tuple_and_exception() -> None:
    """Unsafe runtime values collapse to constants without exception reflection."""
    sanitizer = ArtifactSanitizer(credential_sentinels=(CREDENTIAL,))
    payload = sanitizer.sanitize(
        {
            "binary": CREDENTIAL.encode(),
            "nan": float("nan"),
            "tuple": (1, CREDENTIAL),
            "hostile": HostileMapping(),
        },
        redact_business=False,
    )
    rendered = canonical_json_text(payload.to_json_value())
    assert CREDENTIAL not in rendered
    assert "[REDACTED_BINARY]" in rendered
    failure = sanitizer.sanitize_exception(
        RuntimeError(CREDENTIAL), redact_business=True
    )
    assert CREDENTIAL not in canonical_json_text(failure.to_json_value())
    assert failure.profile is SanitizationProfile.BUSINESS_REDACTED


def test_final_boundary_scans_raw_and_json_escaped_sentinels() -> None:
    """Final write checks reject plain and ensure_ascii-escaped residue."""
    sanitizer = ArtifactSanitizer(credential_sentinels=(CREDENTIAL,))
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.SENTINEL_DETECTED.value):
        sanitizer.assert_safe_bytes(CREDENTIAL.encode(), redact_business=False)
    escaped = json.dumps(CREDENTIAL, ensure_ascii=True).encode()
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.SENTINEL_DETECTED.value):
        sanitizer.assert_safe_bytes(escaped, redact_business=False)


def test_empty_sentinels_and_inline_empty_assignments_fail_closed() -> None:
    """Empty sentinels are invalid and empty assigned values still redact by key."""
    for credential_sentinels, business_sentinels in (
        (("",), ()),
        ((), ("",)),
    ):
        with pytest.raises(
            ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value
        ):
            ArtifactSanitizer(
                credential_sentinels=credential_sentinels,
                business_sentinels=business_sentinels,
            )
    sanitizer = ArtifactSanitizer(credential_sentinels=(), business_sentinels=())
    rendered = canonical_json_text(
        sanitizer.sanitize(
            {"note": "password=; token=''; customer_name=; quantity=none"},
            redact_business=True,
        ).to_json_value()
    )
    assert rendered.count("[REDACTED]") == 4


def test_sanitize_for_profiles_and_omit_are_policy_derived() -> None:
    """Typed payload profiles cannot be selected independently of policy."""
    sanitizer = ArtifactSanitizer(credential_sentinels=())
    benchmark = sanitizer.sanitize_for(
        {},
        environment=Environment.BENCHMARK,
        outcome=OutcomeClass.SUCCESS,
        artifact_kind=ArtifactKind.RUN,
    )
    staging = sanitizer.sanitize_for(
        {},
        environment=Environment.STAGING,
        outcome=OutcomeClass.SUCCESS,
        artifact_kind=ArtifactKind.RUN,
    )
    assert benchmark.profile is SanitizationProfile.CREDENTIAL_SAFE
    assert staging.profile is SanitizationProfile.BUSINESS_REDACTED
    assert benchmark.sha256 != sanitizer.sanitize({}, redact_business=True).sha256
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.POLICY_DENIED.value):
        sanitizer.sanitize_for(
            {},
            environment=Environment.PRODUCTION,
            outcome=OutcomeClass.SUCCESS,
            artifact_kind=ArtifactKind.RUN,
        )


def test_campaign_anonymizer_is_keyed_domain_separated_and_unforgeable() -> None:
    """Only the keyed factory constructs pairs and profile/scenario domains differ."""
    first = CampaignAnonymizer(b"a" * 32).derive(
        private_profile_id="same", private_scenario_id="same"
    )
    repeated = CampaignAnonymizer(b"a" * 32).derive(
        private_profile_id="same", private_scenario_id="same"
    )
    other = CampaignAnonymizer(b"b" * 32).derive(
        private_profile_id="same", private_scenario_id="same"
    )
    assert first.profile_id == repeated.profile_id
    assert first.scenario_id == repeated.scenario_id
    assert first.profile_id.removeprefix("profile_") != first.scenario_id.removeprefix(
        "scenario_"
    )
    assert first.profile_id != other.profile_id
    with pytest.raises(TypeError):
        AnonymousIdPair(
            profile_id="profile_" + "0" * 64, scenario_id="scenario_" + "0" * 64
        )  # type: ignore[call-arg]
    with pytest.raises(ArtifactError):
        AnonymousIdPair(
            profile_id="profile_" + "0" * 64,
            scenario_id="scenario_" + "0" * 64,
            _marker=object(),
        )


def test_campaign_fingerprint_and_generic_anonymization_are_unlinkable() -> None:
    """Campaign keys and namespaces domain-separate every public export identity."""
    public_configuration = ArtifactSanitizer(
        credential_sentinels=(), business_sentinels=()
    ).sanitize({"mode": "public-safe"}, redact_business=True)
    first = CampaignAnonymizer(b"a" * 32)
    repeated = CampaignAnonymizer(b"a" * 32)
    other_campaign = CampaignAnonymizer(b"b" * 32)
    first_fingerprint = first.configuration_fingerprint(public_configuration)
    assert first_fingerprint == repeated.configuration_fingerprint(public_configuration)
    assert first_fingerprint != other_campaign.configuration_fingerprint(
        public_configuration
    )
    assert first_fingerprint.value not in repr(first_fingerprint)

    identifiers = {
        namespace: first.anonymize(namespace=namespace, identifier="private-source")
        for namespace in (
            "adapter",
            "campaign",
            "candidate",
            "dataset_manifest",
            "model",
            "prompt",
            "report",
        )
    }
    assert len(set(identifiers.values())) == len(identifiers)
    assert all(
        re.fullmatch(r"anon-[a-z0-9]{16,64}", value) for value in identifiers.values()
    )
    assert identifiers["model"] == repeated.anonymize(
        namespace="model", identifier="private-source"
    )
    assert identifiers["model"] != other_campaign.anonymize(
        namespace="model", identifier="private-source"
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        first.anonymize(namespace="unsupported", identifier="private-source")
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        first.anonymize(namespace="model", identifier="")
    credential_only = ArtifactSanitizer(credential_sentinels=()).sanitize(
        {}, redact_business=False
    )
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        first.configuration_fingerprint(credential_only)


def test_canonical_json_rejects_duplicate_nonfinite_deep_tuple_lone_surrogate() -> None:
    """Strict canonical primitives reject parser and serializer ambiguities."""
    for raw in ('{"x":1,"x":2}', '{"x":NaN}', '"\\ud800"'):
        with pytest.raises(ArtifactError):
            parse_json_text(raw)
    deep: object = None
    for _ in range(66):
        deep = [deep]
    with pytest.raises(ArtifactError):
        canonical_json_text(cast("JsonValue", deep))
    with pytest.raises(ArtifactError):
        canonical_json_text(cast("JsonValue", (1, 2)))
    with pytest.raises(ArtifactError):
        canonical_json_text(cast("JsonValue", "\ud800"))


def test_canonical_record_and_version_are_exact() -> None:
    """Require canonical bytes and reject bool as an integer version."""
    raw = canonical_record_bytes(cast("JsonValue", {"b": 2, "a": 1}))
    assert parse_canonical_record(raw) == {"a": 1, "b": 2}
    for invalid in (b'{"a":1}', b'{ "a":1}\n', b'{"a":1}\r\n'):
        with pytest.raises(
            ArtifactError, match=ArtifactErrorCode.NONCANONICAL_RECORD.value
        ):
            parse_canonical_record(invalid)
    with pytest.raises(ArtifactError, match=ArtifactErrorCode.INVALID_CONTRACT.value):
        require_positive_version(cast("int", True))  # noqa: FBT003
