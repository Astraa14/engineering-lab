"""Deterministic ESP32 hardware watchdog finite-state machine simulator.

Models an external supervisor / relay-reset watchdog for an ESP32 node with
configurable heartbeat timeouts, active-low relay reset pulses, exponential
post-reset backoff, fault lockout latching, and operator manual override.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class WatchdogState(str, Enum):
    """Operating states of the ESP32 hardware watchdog supervisor."""

    ARMED = "armed"
    RESETTING = "resetting"
    BACKOFF = "backoff"
    LOCKOUT = "lockout"
    MANUAL_OVERRIDE = "manual_override"


def _require_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class WatchdogConfig:
    """Timing and fault-threshold parameters for :class:`Esp32WatchdogFSM`."""

    heartbeat_timeout_ms: int = 5000
    reset_pulse_ms: int = 250
    base_backoff_ms: int = 1000
    backoff_multiplier: float = 2.0
    max_backoff_ms: int = 30000
    max_consecutive_resets: int = 3

    def __post_init__(self) -> None:
        if _require_int(self.heartbeat_timeout_ms, "heartbeat_timeout_ms") < 1:
            raise ValueError("heartbeat_timeout_ms must be >= 1")
        if _require_int(self.reset_pulse_ms, "reset_pulse_ms") < 1:
            raise ValueError("reset_pulse_ms must be >= 1")
        if _require_int(self.base_backoff_ms, "base_backoff_ms") < 0:
            raise ValueError("base_backoff_ms must be >= 0")
        if isinstance(self.backoff_multiplier, bool) or not isinstance(
            self.backoff_multiplier, (int, float)
        ):
            raise TypeError(
                f"backoff_multiplier must be numeric, got {type(self.backoff_multiplier).__name__}"
            )
        if not math.isfinite(self.backoff_multiplier) or self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be finite and >= 1.0")
        if _require_int(self.max_backoff_ms, "max_backoff_ms") < self.base_backoff_ms:
            raise ValueError("max_backoff_ms must be >= base_backoff_ms")
        if _require_int(self.max_consecutive_resets, "max_consecutive_resets") < 1:
            raise ValueError("max_consecutive_resets must be >= 1")


@dataclass(frozen=True)
class WatchdogEvent:
    """Immutable state-transition or control event recorded by the FSM."""

    timestamp_ms: int
    event_type: str
    from_state: WatchdogState
    to_state: WatchdogState
    relay_active: bool
    detail: str


@dataclass(frozen=True)
class WatchdogSnapshot:
    """Point-in-time view of all watchdog FSM state and counters."""

    state: WatchdogState
    now_ms: int
    relay_active: bool
    time_since_heartbeat_ms: int
    state_elapsed_ms: int
    active_backoff_ms: int
    consecutive_timeouts: int
    reset_count: int
    heartbeat_count: int
    lockout_count: int
    override_reason: str | None


class Esp32WatchdogFSM:
    """Deterministic millisecond-stepped ESP32 hardware watchdog simulator."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self._config = config or WatchdogConfig()
        self._state = WatchdogState.ARMED
        self._now_ms = 0
        self._relay_active = True
        self._time_since_heartbeat_ms = 0
        self._state_elapsed_ms = 0
        self._active_backoff_ms = 0
        self._consecutive_timeouts = 0
        self._reset_count = 0
        self._heartbeat_count = 0
        self._lockout_count = 0
        self._override_reason: str | None = None
        self._history: list[WatchdogEvent] = []

    @property
    def config(self) -> WatchdogConfig:
        return self._config

    @property
    def state(self) -> WatchdogState:
        return self._state

    @property
    def relay_active(self) -> bool:
        return self._relay_active

    @property
    def now_ms(self) -> int:
        return self._now_ms

    @property
    def history(self) -> tuple[WatchdogEvent, ...]:
        return tuple(self._history)

    def next_backoff_ms(self, consecutive_timeouts: int | None = None) -> int:
        """Compute the capped exponential backoff duration in milliseconds."""
        attempt = (
            self._consecutive_timeouts
            if consecutive_timeouts is None
            else _require_int(consecutive_timeouts, "consecutive_timeouts")
        )
        if attempt <= 0 or self._config.base_backoff_ms == 0:
            return 0
        scaled = self._config.base_backoff_ms * (
            self._config.backoff_multiplier ** (attempt - 1)
        )
        return min(self._config.max_backoff_ms, int(scaled))

    def _record(
        self,
        event_type: str,
        from_state: WatchdogState,
        to_state: WatchdogState,
        detail: str,
    ) -> WatchdogEvent:
        event = WatchdogEvent(
            timestamp_ms=self._now_ms,
            event_type=event_type,
            from_state=from_state,
            to_state=to_state,
            relay_active=self._relay_active,
            detail=detail,
        )
        self._history.append(event)
        return event

    def tick(self, elapsed_ms: int) -> list[WatchdogEvent]:
        """Advance simulated time by ``elapsed_ms`` and return emitted events.

        Processes exact state-boundary transitions in a loop so multi-stage
        advances (e.g. a single large tick spanning timeout, reset pulse, and
        backoff) produce identical results to fine-grained stepping.
        """
        remaining = _require_int(elapsed_ms, "elapsed_ms")
        if remaining < 0:
            raise ValueError(f"elapsed_ms must be >= 0, got {elapsed_ms}")
        if remaining == 0:
            return []

        emitted: list[WatchdogEvent] = []
        while remaining > 0:
            if self._state in (WatchdogState.LOCKOUT, WatchdogState.MANUAL_OVERRIDE):
                self._now_ms += remaining
                self._state_elapsed_ms += remaining
                remaining = 0
            elif self._state is WatchdogState.ARMED:
                until_timeout = (
                    self._config.heartbeat_timeout_ms - self._time_since_heartbeat_ms
                )
                if remaining < until_timeout:
                    self._now_ms += remaining
                    self._time_since_heartbeat_ms += remaining
                    self._state_elapsed_ms += remaining
                    remaining = 0
                else:
                    step = max(0, until_timeout)
                    self._now_ms += step
                    self._time_since_heartbeat_ms += step
                    self._state_elapsed_ms += step
                    remaining -= step
                    emitted.append(self._handle_timeout())
            elif self._state is WatchdogState.RESETTING:
                until_done = self._config.reset_pulse_ms - self._state_elapsed_ms
                if remaining < until_done:
                    self._now_ms += remaining
                    self._state_elapsed_ms += remaining
                    remaining = 0
                else:
                    step = max(0, until_done)
                    self._now_ms += step
                    self._state_elapsed_ms += step
                    remaining -= step
                    emitted.append(self._finish_reset_pulse())
            elif self._state is WatchdogState.BACKOFF:
                until_done = self._active_backoff_ms - self._state_elapsed_ms
                if remaining < until_done:
                    self._now_ms += remaining
                    self._state_elapsed_ms += remaining
                    remaining = 0
                else:
                    step = max(0, until_done)
                    self._now_ms += step
                    self._state_elapsed_ms += step
                    remaining -= step
                    emitted.append(self._finish_backoff())

        return emitted

    def _handle_timeout(self) -> WatchdogEvent:
        prev = self._state
        if self._consecutive_timeouts < self._config.max_consecutive_resets:
            self._consecutive_timeouts += 1
            self._reset_count += 1
            self._relay_active = False
            self._state = WatchdogState.RESETTING
            self._state_elapsed_ms = 0
            return self._record(
                "timeout_reset",
                prev,
                self._state,
                f"heartbeat timeout after {self._time_since_heartbeat_ms}ms "
                f"(reset {self._consecutive_timeouts}/{self._config.max_consecutive_resets})",
            )

        self._relay_active = False
        self._lockout_count += 1
        self._state = WatchdogState.LOCKOUT
        self._state_elapsed_ms = 0
        return self._record(
            "lockout",
            prev,
            self._state,
            f"max consecutive resets ({self._config.max_consecutive_resets}) exhausted; relay latched off",
        )

    def _finish_reset_pulse(self) -> WatchdogEvent:
        prev = self._state
        self._relay_active = True
        self._state_elapsed_ms = 0
        backoff_ms = self.next_backoff_ms()
        if backoff_ms > 0:
            self._active_backoff_ms = backoff_ms
            self._state = WatchdogState.BACKOFF
            return self._record(
                "reset_complete",
                prev,
                self._state,
                f"relay restored; entering {backoff_ms}ms backoff",
            )

        self._active_backoff_ms = 0
        self._time_since_heartbeat_ms = 0
        self._state = WatchdogState.ARMED
        return self._record(
            "reset_complete",
            prev,
            self._state,
            "relay restored; re-armed immediately (0ms backoff)",
        )

    def _finish_backoff(self) -> WatchdogEvent:
        prev = self._state
        self._active_backoff_ms = 0
        self._time_since_heartbeat_ms = 0
        self._state_elapsed_ms = 0
        self._state = WatchdogState.ARMED
        return self._record(
            "backoff_complete",
            prev,
            self._state,
            "backoff elapsed; watchdog re-armed",
        )

    def heartbeat(self) -> bool:
        """Register an ESP32 heartbeat pulse.

        Returns ``True`` when accepted in ``ARMED`` or ``BACKOFF`` (clearing the
        consecutive-timeout streak), or ``False`` when ignored in ``RESETTING``,
        ``LOCKOUT``, or ``MANUAL_OVERRIDE``.
        """
        if self._state is WatchdogState.ARMED:
            self._time_since_heartbeat_ms = 0
            self._consecutive_timeouts = 0
            self._heartbeat_count += 1
            self._record(
                "heartbeat",
                WatchdogState.ARMED,
                WatchdogState.ARMED,
                "heartbeat accepted; timer reset",
            )
            return True

        if self._state is WatchdogState.BACKOFF:
            self._time_since_heartbeat_ms = 0
            self._active_backoff_ms = 0
            self._consecutive_timeouts = 0
            self._state_elapsed_ms = 0
            self._heartbeat_count += 1
            self._state = WatchdogState.ARMED
            self._record(
                "heartbeat_recovered",
                WatchdogState.BACKOFF,
                WatchdogState.ARMED,
                "heartbeat received during backoff; node recovered and re-armed",
            )
            return True

        return False

    def enable_manual_override(
        self,
        *,
        relay_active: bool = True,
        reason: str = "operator override",
    ) -> WatchdogEvent:
        """Enter ``MANUAL_OVERRIDE`` and force the relay to ``relay_active``."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("override reason must be a non-empty string")
        prev = self._state
        self._state = WatchdogState.MANUAL_OVERRIDE
        self._relay_active = bool(relay_active)
        self._active_backoff_ms = 0
        self._state_elapsed_ms = 0
        self._override_reason = reason.strip()
        return self._record(
            "manual_override_enabled",
            prev,
            self._state,
            f"manual override enabled ({self._override_reason}); relay_active={self._relay_active}",
        )

    def set_manual_relay(self, relay_active: bool) -> WatchdogEvent:
        """Toggle the relay while ``MANUAL_OVERRIDE`` is active."""
        if self._state is not WatchdogState.MANUAL_OVERRIDE:
            raise RuntimeError("set_manual_relay requires MANUAL_OVERRIDE state")
        self._relay_active = bool(relay_active)
        return self._record(
            "manual_relay_set",
            WatchdogState.MANUAL_OVERRIDE,
            WatchdogState.MANUAL_OVERRIDE,
            f"manual relay set to relay_active={self._relay_active}",
        )

    def release_manual_override(self, *, reset_counters: bool = True) -> WatchdogEvent:
        """Exit ``MANUAL_OVERRIDE`` and return to ``ARMED`` with relay enabled."""
        if self._state is not WatchdogState.MANUAL_OVERRIDE:
            raise RuntimeError("release_manual_override requires MANUAL_OVERRIDE state")
        self._state = WatchdogState.ARMED
        self._relay_active = True
        self._time_since_heartbeat_ms = 0
        self._state_elapsed_ms = 0
        self._active_backoff_ms = 0
        self._override_reason = None
        if reset_counters:
            self._consecutive_timeouts = 0
        return self._record(
            "manual_override_released",
            WatchdogState.MANUAL_OVERRIDE,
            WatchdogState.ARMED,
            "manual override released; watchdog armed",
        )

    def clear_lockout(self) -> WatchdogEvent:
        """Clear a ``LOCKOUT`` fault latch and re-arm the watchdog."""
        if self._state is not WatchdogState.LOCKOUT:
            raise RuntimeError("clear_lockout requires LOCKOUT state")
        self._state = WatchdogState.ARMED
        self._relay_active = True
        self._time_since_heartbeat_ms = 0
        self._state_elapsed_ms = 0
        self._active_backoff_ms = 0
        self._consecutive_timeouts = 0
        return self._record(
            "lockout_cleared",
            WatchdogState.LOCKOUT,
            WatchdogState.ARMED,
            "fault lockout cleared; relay restored and watchdog armed",
        )

    def snapshot(self) -> WatchdogSnapshot:
        """Return an immutable snapshot of current FSM state and counters."""
        return WatchdogSnapshot(
            state=self._state,
            now_ms=self._now_ms,
            relay_active=self._relay_active,
            time_since_heartbeat_ms=self._time_since_heartbeat_ms,
            state_elapsed_ms=self._state_elapsed_ms,
            active_backoff_ms=self._active_backoff_ms,
            consecutive_timeouts=self._consecutive_timeouts,
            reset_count=self._reset_count,
            heartbeat_count=self._heartbeat_count,
            lockout_count=self._lockout_count,
            override_reason=self._override_reason,
        )
