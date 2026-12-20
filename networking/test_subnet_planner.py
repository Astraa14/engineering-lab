"""Unit tests for networking.subnet_planner."""

import ipaddress

import pytest

from networking.subnet_planner import (
    SubnetRequest,
    allocate_vlsm,
    summarize_utilization,
)


def test_standard_ccna_multi_lan_vlsm_allocation() -> None:
    requests = [
        SubnetRequest(name="WAN-Link", required_hosts=2),
        SubnetRequest(name="HQ-LAN", required_hosts=60),
        SubnetRequest(name="Branch-A", required_hosts=28),
        SubnetRequest(name="Branch-B", required_hosts=12),
    ]
    allocations = allocate_vlsm("192.168.10.0/24", requests)

    assert [a.name for a in allocations] == ["HQ-LAN", "Branch-A", "Branch-B", "WAN-Link"]
    assert [a.cidr for a in allocations] == [
        "192.168.10.0/26",
        "192.168.10.64/27",
        "192.168.10.96/28",
        "192.168.10.112/30",
    ]

    hq = allocations[0]
    assert hq.network_address == "192.168.10.0"
    assert hq.first_usable == "192.168.10.1"
    assert hq.last_usable == "192.168.10.62"
    assert hq.broadcast_address == "192.168.10.63"
    assert hq.netmask == "255.255.255.192"
    assert hq.wildcard_mask == "0.0.0.63"
    assert hq.usable_hosts == 62

    wan = allocations[3]
    assert wan.netmask == "255.255.255.252"
    assert wan.wildcard_mask == "0.0.0.3"
    assert wan.first_usable == "192.168.10.113"
    assert wan.last_usable == "192.168.10.114"
    assert wan.usable_hosts == 2

    # Verify zero overlap across all allocated subnets.
    nets = [ipaddress.IPv4Network(a.cidr, strict=True) for a in allocations]
    for i, net_a in enumerate(nets):
        for net_b in nets[i + 1 :]:
            assert not net_a.overlaps(net_b)


@pytest.mark.parametrize(
    ("hosts", "expected_cidr", "expected_usable"),
    [
        (1, "10.0.0.0/30", 2),
        (2, "10.0.0.0/30", 2),
        (62, "10.0.0.0/26", 62),
        (63, "10.0.0.0/25", 126),
    ],
)
def test_boundary_host_counts(hosts: int, expected_cidr: str, expected_usable: int) -> None:
    allocations = allocate_vlsm("10.0.0.0/24", [SubnetRequest("LAN", hosts)])
    assert len(allocations) == 1
    assert allocations[0].cidr == expected_cidr
    assert allocations[0].usable_hosts == expected_usable


def test_utilization_summary() -> None:
    allocations = allocate_vlsm(
        "192.168.10.0/24",
        [
            SubnetRequest("HQ", 60),    # /26 = 64
            SubnetRequest("Branch", 28), # /27 = 32
            SubnetRequest("IoT", 12),    # /28 = 16
            SubnetRequest("WAN", 2),     # /30 = 4  -> total 116 / 256 = 45.31%
        ],
    )
    summary = summarize_utilization("192.168.10.0/24", allocations)
    assert summary == {
        "total_addresses": 256,
        "allocated_addresses": 116,
        "remaining_addresses": 140,
        "utilization_percent": 45.31,
    }


def test_rejects_invalid_inputs_and_exhaustion() -> None:
    with pytest.raises(ValueError, match="parent CIDR"):
        allocate_vlsm("192.168.10.1/24", [SubnetRequest("A", 10)])

    with pytest.raises(ValueError, match="parent CIDR"):
        allocate_vlsm("not-a-cidr", [SubnetRequest("A", 10)])

    with pytest.raises(ValueError, match="at least one"):
        allocate_vlsm("192.168.10.0/24", [])

    with pytest.raises(ValueError, match="duplicate"):
        allocate_vlsm("192.168.10.0/24", [SubnetRequest("LAN", 10), SubnetRequest("LAN", 5)])

    with pytest.raises(ValueError, match="required_hosts"):
        allocate_vlsm("192.168.10.0/24", [SubnetRequest("LAN", 0)])

    with pytest.raises(ValueError, match="non-empty"):
        allocate_vlsm("192.168.10.0/24", [SubnetRequest("   ", 10)])

    with pytest.raises(ValueError, match="insufficient space"):
        allocate_vlsm("192.168.10.0/26", [SubnetRequest("A", 50), SubnetRequest("B", 10)])
