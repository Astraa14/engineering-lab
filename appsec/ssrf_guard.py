"""Pure-Python IPv4/IPv6 SSRF address validator.

Blocks non-routable, internal, reserved, and cloud-metadata IP ranges
(including IPv4-mapped IPv6 addresses) before outbound HTTP requests.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),       # "This" network (RFC 1122)
    ipaddress.IPv4Network("10.0.0.0/8"),      # Private RFC 1918
    ipaddress.IPv4Network("100.64.0.0/10"),   # Shared CGNAT (RFC 6598)
    ipaddress.IPv4Network("127.0.0.0/8"),     # Loopback
    ipaddress.IPv4Network("169.254.0.0/16"),  # Link-local / cloud IMDS (169.254.169.254)
    ipaddress.IPv4Network("172.16.0.0/12"),   # Private RFC 1918
    ipaddress.IPv4Network("192.0.0.0/24"),    # IETF Protocol Assignments
    ipaddress.IPv4Network("192.0.2.0/24"),    # TEST-NET-1
    ipaddress.IPv4Network("192.168.0.0/16"),  # Private RFC 1918
    ipaddress.IPv4Network("198.18.0.0/15"),   # Benchmarking
    ipaddress.IPv4Network("198.51.100.0/24"), # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.IPv4Network("224.0.0.0/4"),     # Multicast
    ipaddress.IPv4Network("240.0.0.0/4"),     # Reserved / broadcast
)

BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),          # Unspecified
    ipaddress.IPv6Network("::1/128"),         # Loopback
    ipaddress.IPv6Network("64:ff9b::/96"),    # NAT64 well-known prefix
    ipaddress.IPv6Network("100::/64"),        # Discard-only
    ipaddress.IPv6Network("2001:db8::/32"),   # Documentation
    ipaddress.IPv6Network("fc00::/7"),        # Unique local (ULA)
    ipaddress.IPv6Network("fe80::/10"),       # Link-local
    ipaddress.IPv6Network("ff00::/8"),        # Multicast
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of checking a candidate IP address for SSRF safety."""

    allowed: bool
    normalized: str | None
    reason: str


def _check_ipv4(addr: ipaddress.IPv4Address) -> ValidationResult:
    for net in BLOCKED_IPV4_NETWORKS:
        if addr in net:
            return ValidationResult(
                allowed=False,
                normalized=str(addr),
                reason=f"blocked IPv4 range {net}",
            )
    if not addr.is_global:
        return ValidationResult(
            allowed=False,
            normalized=str(addr),
            reason="non-global IPv4 address",
        )
    return ValidationResult(allowed=True, normalized=str(addr), reason="public IPv4 address")


def validate_ip(raw_ip: str) -> ValidationResult:
    """Validate that ``raw_ip`` is a publicly routable IPv4 or IPv6 address.

    Unwraps IPv4-mapped IPv6 addresses (e.g. ``::ffff:127.0.0.1``) and checks
    them against the IPv4 deny-list so mapped forms cannot bypass filtering.
    """
    if not isinstance(raw_ip, str) or not raw_ip.strip():
        return ValidationResult(allowed=False, normalized=None, reason="empty IP string")

    candidate = raw_ip.strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]

    try:
        addr: IPAddress = ipaddress.ip_address(candidate)
    except ValueError:
        return ValidationResult(allowed=False, normalized=None, reason="invalid IP syntax")

    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            mapped_result = _check_ipv4(addr.ipv4_mapped)
            if not mapped_result.allowed:
                return ValidationResult(
                    allowed=False,
                    normalized=str(addr),
                    reason=f"IPv4-mapped {mapped_result.reason}",
                )
            return ValidationResult(
                allowed=True,
                normalized=str(addr.ipv4_mapped),
                reason="public IPv4-mapped IPv6 address",
            )

        for net in BLOCKED_IPV6_NETWORKS:
            if addr in net:
                return ValidationResult(
                    allowed=False,
                    normalized=str(addr),
                    reason=f"blocked IPv6 range {net}",
                )

        if not addr.is_global:
            return ValidationResult(
                allowed=False,
                normalized=str(addr),
                reason="non-global IPv6 address",
            )
        return ValidationResult(allowed=True, normalized=str(addr), reason="public IPv6 address")

    return _check_ipv4(addr)


def is_public_routable_ip(raw_ip: str) -> bool:
    """Convenience boolean wrapper around :func:`validate_ip`."""
    return validate_ip(raw_ip).allowed
