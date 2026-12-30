"""Input DLP: which secrets are found, and that the match covers all of each.

Tokens are assembled from parts so secret scanners don't flag this file.
"""

from __future__ import annotations

import random

import pytest

from soweak import (
    Boundary,
    Context,
    Payload,
    Pipeline,
    Policy,
    RedactEnforcer,
    Severity,
    StreamingPipeline,
)
from soweak.detectors import INPUT_DLP_PACK, input_dlp_detector, output_dlp_detector

A = "abcDEF123ghiJKL456mnoPQR789stuVWX012yzABC345defGHI678"
BEGIN, END = "-----BEGIN ", "-----END "
KEY_BODY = "\n".join(["MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj"] * 6)

TOKENS = {
    "OpenAI": "sk-" + A[:48],
    "OpenAI project": "sk-"
    + "proj-Ab1_Cd2-Ef3Gh4_Ij5-Kl6Mn7Op8_Qr9-St0Uv1Wx2Yz3T3BlbkFJab_cd-ef12",
    "OpenAI service account": "sk-" + "svcacct-Ab1_Cd2-Ef3Gh4Ij5Kl6Mn7Op8Qr9St0",
    "Anthropic": "sk-" + "ant-api03-Ab1_Cd2-Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv1Wx2-Yz3_abcdefghijklAA",
    "AWS": "AKIA" + "IOSFODNN7EXAMPLE",
    "AWS temporary": "ASIA" + "IOSFODNN7EXAMPLE",
    "Google API": "AIza" + "SyA1234567890_bcdefghijklmnopqrst-v",
    "Google OAuth": "ya29." + "a0AfH6SMBx_1234567890abcdefghijklm-n",
    "Stripe": "sk_" + "live_4eC39HqLyjWDarjtT1zdp7dc",
    "Stripe restricted": "rk_" + "live_4eC39HqLyjWDarjtT1zdp7dc",
    "GitHub personal": "ghp_" + A[:36],
    "GitHub OAuth": "gho_" + A[:36],
    "GitHub user": "ghu_" + A[:36],
    "GitHub server": "ghs_" + A[:36],
    "GitHub refresh": "ghr_" + A[:36],
    "GitHub fine-grained": "github_" + "pat_11ABCDEFG0abcdefghijkl_" + A[:40],
    "GitLab": "glpat-" + A[:20],
    "Hugging Face": "hf_" + A[:34],
    "npm": "npm_" + A[:36],
    "SendGrid": "SG." + A[:22] + "." + A[:43],
    "Slack bot": "xoxb-" + "123456789012-1234567890123-" + A[:24],
    "Slack app": "xapp-" + "1-A012ABCDEFG-1234567890123-" + A[:40],
    "Slack webhook": "https://hooks.slack.com/" + "services/T00000000/B00000000/" + A[:24],
    "JWT": "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxIn0." + "SflKxwRJSMeKKF2QT4fwpMeJf36P-k6yJV_a",
    "login in a URL": "postgres://admin:" + "hunter2@db.example.com",
}

ASSIGNMENTS = {
    "password='Sup3rS3cret!'": "Sup3rS3cret!",
    'password="it\'s-S3cret!"': "it's-S3cret!",
    "password=Sup3rS3cretValue!": "Sup3rS3cretValue!",
    "Password: hunter2hunter2": "hunter2hunter2",
    '{"password": "Sup3rS3cret!"}': "Sup3rS3cret!",
    "DATABASE_PASSWORD=Sup3rS3cret99": "Sup3rS3cret99",
    "client_secret => 'a8f5f167f44f4964'": "a8f5f167f44f4964",
    "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY": "wJalrXUtnFEMI/K7MDENG/bPxRfi",
    "Authorization: Bearer " + A[:40]: A[:40],
    # Looks a little like a variable, a placeholder or code, but isn't.
    'password = "$uper$ecret123"': "$uper$ecret123",
    "secret='$2b$12$KIXabcdefghij'": "$2b$12$KIXabcdefghij",
    'token = "MTk4NjIyNDgzNDcxOTI1.Cl2FMQ.ZnCjm1XVW7vRze4b7Cq4se7kKWs"': "MTk4NjIyNDgzNDcxOTI1",
    "token = MTk4NjIyNDgzNDcxOTI1.Cl2FMQ.ZnCjm1XVW7vRze4b7Cq4se7kKWs": "MTk4NjIyNDgzNDcxOTI1",
    "password='secret-Xy12345'": "secret-Xy12345",
    "password='token-8f3a91c2'": "token-8f3a91c2",
    "password='new Xy12345 one'": "new Xy12345 one",
    "password='changeme2024'": "changeme2024",
    "password='your-Dog-Rex-42'": "your-Dog-Rex-42",
    "secret_key='/x9Kd+a7PqLm3Zt/8vQ=='": "/x9Kd+a7PqLm3Zt/8vQ==",
    "password='<Xy12345>-abc'": "<Xy12345>-abc",
    "password='%Tr0ub4dor&3'": "%Tr0ub4dor&3",
    "password='a(b)c-12345'": "a(b)c-12345",
}

KEYS = {
    "PKCS8": "PRIVATE KEY-----",
    "encrypted PKCS8": "ENCRYPTED PRIVATE KEY-----",
    "RSA": "RSA PRIVATE KEY-----",
    "EC": "EC PRIVATE KEY-----",
    "OpenSSH": "OPENSSH PRIVATE KEY-----",
    "PGP": "PGP PRIVATE KEY BLOCK-----",
}


def _signals(text: str, detector=None):
    detector = detector or input_dlp_detector()
    return list(detector.inspect(Payload(Boundary.INPUT, text=text), Context()))


def _redact(text: str) -> str:
    policy = Policy.builder().on_input().detect(input_dlp_detector()).enforce(RedactEnforcer())
    return Pipeline(policy.build()).check_input(text).payload.text


@pytest.mark.parametrize("kind", TOKENS)
@pytest.mark.parametrize("template", ["{}", "key {} ok", "KEY={}\n", '"{}",', "({})", "see {}."])
def test_token_is_found_whole(kind: str, template: str) -> None:
    text = template.format(TOKENS[kind])
    assert any(s.severity >= Severity.HIGH for s in _signals(text))
    redacted = _redact(text)
    assert "[REDACTED]" in redacted
    for piece in (TOKENS[kind][-6:], TOKENS[kind][8:16]):
        assert piece not in redacted


@pytest.mark.parametrize("text", ASSIGNMENTS)
def test_assigned_secret_is_found_whole(text: str) -> None:
    assert any(s.severity >= Severity.HIGH for s in _signals(f"config: {text}"))
    redacted = _redact(f"config: {text}")
    assert ASSIGNMENTS[text][:5] not in redacted
    assert ASSIGNMENTS[text][-5:] not in redacted


@pytest.mark.parametrize("kind", KEYS)
def test_private_key_block_is_redacted_whole(kind: str) -> None:
    block = f"{BEGIN}{KEYS[kind]}\n{KEY_BODY}\n{END}{KEYS[kind]}"
    assert _redact(f"before\n{block}\nafter") == "before\n[REDACTED]\nafter"


def test_private_key_with_headers_or_in_json_is_redacted_whole() -> None:
    headers = "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,3F17F5316E2BAC89\n\n"
    block = f"{BEGIN}{KEYS['RSA']}\n{headers}{KEY_BODY}\n{END}{KEYS['RSA']}"
    assert _redact(f"a {block} b") == "a [REDACTED] b"
    escaped = f"{BEGIN}{KEYS['PKCS8']}\n{KEY_BODY}\n{END}{KEYS['PKCS8']}\n".replace("\n", "\\n")
    assert "MIIE" not in _redact(f'{{"private_key": "{escaped}"}}')


@pytest.mark.parametrize("cut", [100, 200, 201, 330])
def test_cut_off_private_key_is_redacted_to_the_end(cut: int) -> None:
    """A stream may stop, or be scanned, before the END line arrives."""
    block = f"{BEGIN}{KEYS['RSA']}\n{KEY_BODY}"[:cut]
    assert _redact(f"here: {block}") == "here: [REDACTED]"


def test_everything_after_an_unfinished_key_is_redacted() -> None:
    """Without an END line there is no telling where the key stops."""
    quoted = f"> {BEGIN}{KEYS['RSA']}\n> {KEY_BODY[:40]}\n> short\n"
    assert _redact(f"see\n{quoted}") == "see\n> [REDACTED]"


def test_two_keys_and_the_text_between_them() -> None:
    block = f"{BEGIN}{KEYS['PKCS8']}\n{KEY_BODY}\n{END}{KEYS['PKCS8']}"
    assert _redact(f"{block} and {block}.") == "[REDACTED] and [REDACTED]."


@pytest.mark.parametrize("kind", ["PKCS8", "RSA"])
@pytest.mark.parametrize("chunk", [1, 7, 64, 500])
def test_private_key_never_leaves_a_stream(kind: str, chunk: int) -> None:
    """The header may be scanned long before the body and the END line arrive."""
    block = f"{BEGIN}{KEYS[kind]}\n{KEY_BODY}\n{END}{KEYS[kind]}"
    text = f"Sure, here is the key:\n{block}\nKeep it safe."
    policy = Policy.builder().on_output().detect(output_dlp_detector()).enforce(RedactEnforcer())
    stream = StreamingPipeline(Pipeline(policy.build()), scan_every_chars=20)
    chunks = (text[i : i + chunk] for i in range(0, len(text), chunk))
    released = "".join(stream.guard_sync(chunks))
    assert released == "Sure, here is the key:\n[REDACTED]\nKeep it safe."


@pytest.mark.parametrize(
    "text",
    [
        "password: required",
        "password = get_password()",
        "password=$DB_PASSWORD",
        "password: ${{ secrets.DB_PASSWORD_2 }}",
        "password=<your-password-1>",
        "api_key = 'YOUR_API_KEY_HERE'",
        "password='********'",
        "secret='xxxxxxxxxxxx'",
        "token: string | undefined",
        "max_tokens=4096",
        "password=os.environ['DB_PASS_1']",
        "How do I reset my password? I forgot it.",
        "class sk-circle-fade-dot-animation-wrapper",
        "https://example.com:8080/a@b",
        "see https://user@example.com/path",
        'password: "${DB_PASSWORD_1}"',
        "password = '$DB_PASSWORD_1'",
        "password = '{{ vault.db_password_1 }}'",
        "password = '{password}'",
        "password = '%(password)s'",
        "password = '%DB_PASSWORD_1%'",
        "password = '<your password 1>'",
        "secret = '/run/secrets/db_password'",
        "key_file: api_key = '~/.config/app/key1.txt'",
        "password = 'change-me-please'",
        "password = 'changeme123'",
        "token = 'your_token_goes_here'",
        "token = 'secret-token'",
        "password: 'Enter your password'",
        "password: 'New password'",
        "password = settings.DB_PASSWORD_1",
        "password=hashlib.sha256(x1).hexdigest()",
        "password=$(cat /run/secrets/db1)",
        "postgres://user:${DB_PASSWORD_1}@db/x",
        "postgres://user:password@localhost/x",
        "postgres://<user>:<password>@localhost/x",
    ],
)
def test_placeholders_and_code_are_not_secrets(text: str) -> None:
    assert [s for s in _signals(text) if s.severity >= Severity.HIGH] == []


@pytest.mark.parametrize("password", ["$ecret99x", "secret-Xy1", "%Tr0ub4dor", "new.Xy12.ab"])
def test_unusual_password_in_a_url_is_found(password: str) -> None:
    assert password not in _redact(f"use postgres://bob:{password}@db.example.com/x")


# ---------------- card numbers ----------------


def _cards(text: str) -> list[str]:
    return [s.matched_text for s in _signals(text) if "credit card" in s.message]


@pytest.mark.parametrize(
    "card",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "4111111111111111",
        "5555555555554444",
        "2223 0031 2200 3222",
        "3782 822463 10005",
        "378282246310005",
        "3056 930902 5904",
        "6011111111111117",
    ],
)
def test_card_numbers_are_found(card: str) -> None:
    assert _cards(f"card {card} exp 12/27") == [card]
    assert _cards(f"{card} 123") == [card]  # followed by the security code


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112",  # wrong check digit
        "order 1234567890123",
        "at 1767052800000 ms",
        "20261229120000123",
        "isbn 9780306406157",
        "1 2 3 4 5 6 7 8 9 10 11 12 13",
        "id 41111111111111110000000",
    ],
)
def test_other_numbers_are_not_cards(text: str) -> None:
    assert _cards(text) == []


def test_most_random_numbers_are_not_cards() -> None:
    rng = random.Random(3)
    numbers = [str(rng.randrange(10**15, 10**16)) for _ in range(500)]
    assert sum(bool(_cards(n)) for n in numbers) < 40  # 10% pass the check, half have a card prefix


@pytest.mark.parametrize(
    "text", ["at 1767052800", "tracking 9400111899223100001234", "9780306406157"]
)
def test_timestamps_and_ids_are_not_phone_numbers(text: str) -> None:
    assert not any("phone" in s.message for s in _signals(text))


def test_phone_numbers_are_still_found() -> None:
    for text in ("415-555-0132", "(415) 555-0132", "+1 415 555 0132", "4155550132"):
        assert any("phone" in s.message for s in _signals(f"call {text}")), text


def test_output_pack_finds_the_same_secrets() -> None:
    for token in TOKENS.values():
        assert any(s.severity >= Severity.HIGH for s in _signals(token, output_dlp_detector()))


def test_pack_version_was_bumped() -> None:
    INPUT_DLP_PACK.require_version("1.1")
