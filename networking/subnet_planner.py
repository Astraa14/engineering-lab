"""Pure-Python VLSM (Variable-Length Subnet Mask) IPv4 subnet planner.

Allocates contiguous, properly aligned, non-overlapping IPv4 subnets from a
parent CIDR block using largest-first ordering (standard Cisco CCNA VLSM).
"""

from __future__ import annotations

import ipaddress
import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SubnetRequest:
    """Requested subnet size identified by a unique human-readable name."""

    name: str
    required_hosts: int


@dataclass(frozen=True)
class SubnetAllocation:
    """Allocated IPv4 subnet block with addressing and mask metadata."""

    name: str
    cidr: str
    network_address: str
    broadcast_address: str
    netmask: str
    wildcard_mask: str
    first_usable: str
    last_usable: str
    usable_hosts: int
    requested_hosts: int


def _prefix_for_hosts(required_hosts: int) -> int:
    """Return the smallest IPv4 subnet size (longest prefix) for ``required_hosts``.

    Accounts for the network and broadcast addresses (standard classless allocation,
    so 1-2 hosts receive a /30 block with 2 usable addresses).
    """
    if required_hosts < 1:
        raise ValueError(f"required_hosts must be >= 1, got {required_hosts}")
    total_needed = required_hosts + 2
    host_bits = max(2, math.ceil(math.log2(total_needed)))
    if host_bits > 32:
        raise ValueError(f"required_hosts {required_hosts} exceeds IPv4 address space")
    return 32 - host_bits


def allocate_vlsm(
    parent_cidr: str,
    requests: Sequence[SubnetRequest],
) -> list[SubnetAllocation]:
    """Allocate non-overlapping IPv4 subnets from ``parent_cidr`` using VLSM.

    Subnets are allocated largest-first (preserving original order for ties) to
    prevent fragmentation and align each block on its natural power-of-two boundary.
    """
    try:
        parent = ipaddress.IPv4Network(parent_cidr, strict=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid strict IPv4 parent CIDR: {parent_cidr!r}") from exc

    if not requests:
        raise ValueError("requests must contain at least one SubnetRequest")

    seen_names: set[str] = set()
    for req in requests:
        if not req.name or not req.name.strip():
            raise ValueError("subnet request name must be non-empty")
        normalized_name = req.name.strip()
        if normalized_name in seen_names:
            raise ValueError(f"duplicate subnet request name: {normalized_name!r}")
        seen_names.add(normalized_name)
        if req.required_hosts < 1:
            raise ValueError(
                f"subnet {normalized_name!r} required_hosts must be >= 1, got {req.required_hosts}"
            )

    # Stable sort: largest required_hosts first; ties preserve input order.
    ordered = sorted(requests, key=lambda r: r.required_hosts, reverse=True)

    cursor = int(parent.network_address)
    parent_end = int(parent.broadcast_address)
    allocations: list[SubnetAllocation] = []

    for req in ordered:
        prefix = _prefix_for_hosts(req.required_hosts)
        block_size = 1 << (32 - prefix)

        # Align cursor upward to the next natural boundary for this block size.
        if cursor % block_size != 0:
            cursor += block_size - (cursor % block_size)

        block_end = cursor + block_size - 1
        if block_end > parent_end:
            raise ValueError(
                f"insufficient space in {parent} to allocate {req.name!r} "
                f"({req.required_hosts} hosts, needs /{prefix})"
            )

        subnet = ipaddress.IPv4Network((cursor, prefix), strict=True)
        allocations.append(
            SubnetAllocation(
                name=req.name.strip(),
                cidr=str(subnet),
                network_address=str(subnet.network_address),
                broadcast_address=str(subnet.broadcast_address),
                netmask=str(subnet.netmask),
                wildcard_mask=str(subnet.hostmask),
                first_usable=str(subnet.network_address + 1),
                last_usable=str(subnet.broadcast_address - 1),
                usable_hosts=block_size - 2,
                requested_hosts=req.required_hosts,
            )
        )
        cursor = block_end + 1

    return allocations


def summarize_utilization(
    parent_cidr: str,
    allocations: Sequence[SubnetAllocation],
) -> dict[str, int | float]:
    """Return address utilization metrics for ``allocations`` inside ``parent_cidr``."""
    try:
        parent = ipaddress.IPv4Network(parent_cidr, strict=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid strict IPv4 parent CIDR: {parent_cidr!r}") from exc

    total_addresses = parent.num_addresses
    allocated_addresses = sum(
        ipaddress.IPv4Network(a.cidr, strict=True).num_addresses for a in allocations
    )
    if allocated_addresses > total_addresses:
        raise ValueError("allocated addresses exceed parent CIDR capacity")

    remaining_addresses = total_addresses - allocated_addresses
    utilization_percent = round((allocated_addresses / total_addresses) * 100.0, 2)

    return {
        "total_addresses": total_addresses,
        "allocated_addresses": allocated_addresses,
        "remaining_addresses": remaining_addresses,
        "utilization_percent": utilization_percent,
    }
