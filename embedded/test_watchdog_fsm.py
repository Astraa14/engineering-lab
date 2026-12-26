"""Unit tests for embedded.watchdog_fsm."""

import pytest

from embedded.watchdog_fsm import (
    Esp32WatchdogFSM,
    WatchdogConfig,
    WatchdogState,
)


def test_healthy_heartbeats_keep_watchdog_armed() -> None:
    cfg = WatchdogConfig(heartbeat_timeout_ms=1000, reset_pulse_ms=200, base_backoff_ms=500)
    fsm = Esp32WatchdogFSM(cfg)

    assert fsm.tick(900) == []
    assert fsm.heartbeat() is True
    assert fsm.tick(900) == []
    assert fsm.heartbeat() is True
    assert fsm.tick(999) == []

    snap = fsm.snapshot()
    assert snap.state is WatchdogState.ARMED
    assert snap.relay_active is True
    assert snap.now_ms == 2799
    assert snap.time_since_heartbeat_ms == 999
    assert snap.heartbeat_count == 2
    assert snap.reset_count == 0
    assert snap.consecutive_timeouts == 0


def test_timeout_triggers_relay_reset_pulse_and_backoff() -> None:
    cfg = WatchdogConfig(
        heartbeat_timeout_ms=1000,
        reset_pulse_ms=250,
        base_backoff_ms=500,
        backoff_multiplier=2.0,
        max_backoff_ms=2000,
        max_consecutive_resets=3,
    )
    fsm = Esp32WatchdogFSM(cfg)

    # Just before timeout -> still armed.
    assert fsm.tick(999) == []
    assert fsm.state is WatchdogState.ARMED

    # Crossing timeout boundary -> relay drops into RESETTING.
    events = fsm.tick(1)
    assert len(events) == 1
    assert events[0].event_type == "timeout_reset"
    assert events[0].timestamp_ms == 1000
    assert events[0].to_state is WatchdogState.RESETTING
    assert fsm.relay_active is False
    assert fsm.heartbeat() is False  # Ignored while power/relay is held off.

    # Halfway through reset pulse -> still resetting.
    assert fsm.tick(100) == []
    assert fsm.state is WatchdogState.RESETTING
    assert fsm.relay_active is False

    # Reset pulse finishes at t=1250 -> relay restored, enters 500ms BACKOFF.
    events = fsm.tick(150)
    assert len(events) == 1
    assert events[0].event_type == "reset_complete"
    assert events[0].timestamp_ms == 1250
    assert events[0].to_state is WatchdogState.BACKOFF
    assert fsm.relay_active is True
    assert fsm.snapshot().active_backoff_ms == 500

    # Backoff finishes at t=1750 -> re-armed with fresh heartbeat window.
    events = fsm.tick(500)
    assert len(events) == 1
    assert events[0].event_type == "backoff_complete"
    assert events[0].timestamp_ms == 1750
    assert events[0].to_state is WatchdogState.ARMED

    snap = fsm.snapshot()
    assert snap.relay_active is True
    assert snap.time_since_heartbeat_ms == 0
    assert snap.reset_count == 1
    assert snap.consecutive_timeouts == 1


def test_coarse_tick_is_deterministic_with_fine_stepping() -> None:
    cfg = WatchdogConfig(
        heartbeat_timeout_ms=1000,
        reset_pulse_ms=200,
        base_backoff_ms=400,
        backoff_multiplier=2.0,
        max_backoff_ms=1000,
        max_consecutive_resets=3,
    )
    coarse = Esp32WatchdogFSM(cfg)
    fine = Esp32WatchdogFSM(cfg)

    coarse.tick(3500)
    for _ in range(70):
        fine.tick(50)

    assert coarse.snapshot() == fine.snapshot()
    assert coarse.history == fine.history


def test_exponential_backoff_cap_and_lockout_latch() -> None:
    cfg = WatchdogConfig(
        heartbeat_timeout_ms=1000,
        reset_pulse_ms=100,
        base_backoff_ms=500,
        backoff_multiplier=2.0,
        max_backoff_ms=1200,
        max_consecutive_resets=3,
    )
    fsm = Esp32WatchdogFSM(cfg)

    # Timeout 1: 1000ms -> reset 100ms -> backoff 500ms
    fsm.tick(1000 + 100 + 500)
    assert fsm.state is WatchdogState.ARMED
    assert fsm.snapshot().reset_count == 1

    # Timeout 2: 1000ms -> reset 100ms -> backoff 1000ms
    fsm.tick(1000 + 100)
    assert fsm.state is WatchdogState.BACKOFF
    assert fsm.snapshot().active_backoff_ms == 1000
    fsm.tick(1000)
    assert fsm.state is WatchdogState.ARMED
    assert fsm.snapshot().reset_count == 2

    # Timeout 3: 1000ms -> reset 100ms -> backoff capped at 1200ms (not 2000ms)
    fsm.tick(1000 + 100)
    assert fsm.state is WatchdogState.BACKOFF
    assert fsm.snapshot().active_backoff_ms == 1200
    fsm.tick(1200)
    assert fsm.state is WatchdogState.ARMED
    assert fsm.snapshot().reset_count == 3

    # Timeout 4 exhausts max_consecutive_resets -> LOCKOUT with relay off.
    events = fsm.tick(1000)
    assert events[-1].event_type == "lockout"
    assert fsm.state is WatchdogState.LOCKOUT
    assert fsm.relay_active is False
    assert fsm.heartbeat() is False

    # Time advances inside lockout without further resets.
    assert fsm.tick(10000) == []
    assert fsm.state is WatchdogState.LOCKOUT
    assert fsm.snapshot().reset_count == 3
    assert fsm.snapshot().lockout_count == 1

    # Clearing lockout restores relay and re-arms cleanly.
    clear_event = fsm.clear_lockout()
    assert clear_event.event_type == "lockout_cleared"
    assert fsm.state is WatchdogState.ARMED
    assert fsm.relay_active is True
    assert fsm.snapshot().consecutive_timeouts == 0


def test_heartbeat_during_backoff_recovers_immediately() -> None:
    cfg = WatchdogConfig(
        heartbeat_timeout_ms=1000,
        reset_pulse_ms=100,
        base_backoff_ms=2000,
        max_consecutive_resets=3,
    )
    fsm = Esp32WatchdogFSM(cfg)

    fsm.tick(1100)
    assert fsm.state is WatchdogState.BACKOFF

    assert fsm.heartbeat() is True
    snap = fsm.snapshot()
    assert snap.state is WatchdogState.ARMED
    assert snap.active_backoff_ms == 0
    assert snap.consecutive_timeouts == 0
    assert snap.time_since_heartbeat_ms == 0
    assert fsm.history[-1].event_type == "heartbeat_recovered"


def test_zero_backoff_rearms_directly_after_reset_pulse() -> None:
    cfg = WatchdogConfig(
        heartbeat_timeout_ms=500,
        reset_pulse_ms=100,
        base_backoff_ms=0,
        max_backoff_ms=0,
    )
    fsm = Esp32WatchdogFSM(cfg)
    events = fsm.tick(600)

    assert [e.event_type for e in events] == ["timeout_reset", "reset_complete"]
    assert events[-1].to_state is WatchdogState.ARMED
    assert fsm.relay_active is True


def test_manual_override_holds_relay_and_pauses_timeouts() -> None:
    cfg = WatchdogConfig(heartbeat_timeout_ms=1000, reset_pulse_ms=100, base_backoff_ms=500)
    fsm = Esp32WatchdogFSM(cfg)

    fsm.tick(1000)  # Enter RESETTING
    assert fsm.state is WatchdogState.RESETTING

    override_event = fsm.enable_manual_override(relay_active=False, reason="bench flashing")
    assert override_event.event_type == "manual_override_enabled"
    assert fsm.state is WatchdogState.MANUAL_OVERRIDE
    assert fsm.relay_active is False
    assert fsm.snapshot().override_reason == "bench flashing"

    # Watchdog does not trigger timeouts or resets while in manual override.
    assert fsm.tick(60000) == []
    assert fsm.heartbeat() is False
    assert fsm.snapshot().reset_count == 1

    toggle_event = fsm.set_manual_relay(True)
    assert toggle_event.relay_active is True
    assert fsm.relay_active is True

    release_event = fsm.release_manual_override()
    assert release_event.event_type == "manual_override_released"
    assert fsm.state is WatchdogState.ARMED
    assert fsm.relay_active is True
    assert fsm.snapshot().override_reason is None
    assert fsm.snapshot().consecutive_timeouts == 0


def test_validation_and_invalid_state_guards() -> None:
    with pytest.raises(ValueError, match="heartbeat_timeout_ms"):
        WatchdogConfig(heartbeat_timeout_ms=0)
    with pytest.raises(ValueError, match="reset_pulse_ms"):
        WatchdogConfig(reset_pulse_ms=0)
    with pytest.raises(ValueError, match="base_backoff_ms"):
        WatchdogConfig(base_backoff_ms=-1)
    with pytest.raises(ValueError, match="backoff_multiplier"):
        WatchdogConfig(backoff_multiplier=0.5)
    with pytest.raises(ValueError, match="max_backoff_ms"):
        WatchdogConfig(base_backoff_ms=1000, max_backoff_ms=500)
    with pytest.raises(ValueError, match="max_consecutive_resets"):
        WatchdogConfig(max_consecutive_resets=0)
    with pytest.raises(TypeError, match="int"):
        WatchdogConfig(heartbeat_timeout_ms=True)  # type: ignore[arg-type]

    fsm = Esp32WatchdogFSM()
    with pytest.raises(ValueError, match="elapsed_ms"):
        fsm.tick(-10)
    with pytest.raises(TypeError, match="elapsed_ms"):
        fsm.tick(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        fsm.enable_manual_override(reason="   ")
    with pytest.raises(RuntimeError, match="MANUAL_OVERRIDE"):
        fsm.set_manual_relay(False)
    with pytest.raises(RuntimeError, match="MANUAL_OVERRIDE"):
        fsm.release_manual_override()
    with pytest.raises(RuntimeError, match="LOCKOUT"):
        fsm.clear_lockout()
