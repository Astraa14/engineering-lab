"""Unit tests for appsec.ssrf_guard."""

import pytest

from appsec.ssrf_guard import is_public_routable_ip, validate_ip


@pytest.mark.parametrize(
    "ip",
    [
        "1.1.1.1",
        "8.8.8.8",
        "93.184.216.34",
        "2606:4700:4700::1111",
        "[2606:4700:4700::1111]",
        "::ffff:8.8.8.8",
    ],
)
def test_allows_public_routable_addresses(ip: str) -> None:
    result = validate_ip(ip)
    assert result.allowed is True
    assert result.normalized is not None
    assert is_public_routable_ip(ip) is True


@pytest.mark.parametrize(
    "ip",
    [
        "0.0.0.0",
        "10.0.0.1",
        "100.64.0.1",
        "127.0.0.1",
        "169.254.169.254",
        "172.16.5.4",
        "192.0.2.10",
        "192.168.1.1",
        "198.18.0.1",
        "224.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.5",
        "64:ff9b::127.0.0.1",
        "fc00::1",
        "fd12:3456::1",
        "fe80::1",
        "ff02::1",
        "2001:db8::1",
    ],
)
def test_blocks_internal_reserved_and_metadata_addresses(ip: str) -> None:
    result = validate_ip(ip)
    assert result.allowed is False
    assert result.reason
    assert is_public_routable_ip(ip) is False


@pytest.mark.parametrize("raw", ["", "   ", "not-an-ip", "999.999.999.999", "http://8.8.8.8"])
def test_rejects_invalid_syntax(raw: str) -> None:
    result = validate_ip(raw)
    assert result.allowed is False
    assert result.normalized is None
