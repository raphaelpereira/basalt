"""The GPU energy of each request, from the power history each card's driver keeps.

NVML buffers a card's draw as timestamped samples, much closer together than the single power reading is refreshed, so
a short request is charged what the cards drew while it ran and not a reading from before it. At every start, every
stop and every TICK_S between them, the joules since the last look are split evenly across the requests the engine
works on. A request that waits for a slot is charged nothing, and time in which none is at work belongs to no request.

The figure holds the idle part of the cards' draw while the request ran, and what any other process did on them
meanwhile. The CPU, the board and the power supply's losses are not in it.
"""
from __future__ import annotations

import ctypes
import threading
import time

TICK_S = 0.1                # a request admitted between two looks is charged from the earlier one
HOLD_S = 1.0                # how long one sample stands for the draw around it; time further from any is not charged

_TOTAL_POWER_SAMPLES = 0    # nvmlSamplingType_t
_UNSIGNED_INT = 1           # nvmlValueType_t
_NOT_FOUND = 6              # nvmlReturn_t: no sample since the last one seen


class _Value(ctypes.Union):
    _fields_ = [("ui", ctypes.c_uint), ("ull", ctypes.c_ulonglong), ("d", ctypes.c_double)]


class _Sample(ctypes.Structure):
    _fields_ = [("timestamp", ctypes.c_ulonglong), ("value", _Value)]


class PowerHistory:
    """One card's buffered power samples (`nv`: telemetry's _Nvml)."""

    def __init__(self, nv):
        self.nv, self.size = nv, 0
        self.seen_us, self.watts = 0, None      # the newest sample so far
        if nv.ok():
            rc, n = self._get(None, 0)
            self.size = n if rc == 0 else 0

    def _get(self, buf, size):
        kind, n = ctypes.c_int(_UNSIGNED_INT), ctypes.c_uint(size)
        try:
            rc = self.nv.lib.nvmlDeviceGetSamples(self.nv.dev, _TOTAL_POWER_SAMPLES, ctypes.c_ulonglong(self.seen_us),
                                                  ctypes.byref(kind), ctypes.byref(n), buf)
        except (AttributeError, OSError):
            return None, 0
        return (rc, n.value) if kind.value == _UNSIGNED_INT else (None, 0)

    def samples(self) -> list[tuple[float, float]] | None:
        """The (time, watts) taken since the last call, oldest first; None when the driver does not say."""
        buf = (_Sample * self.size)()
        rc, n = self._get(buf, self.size)
        if rc == _NOT_FOUND:
            return []
        return [(s.timestamp / 1e6, s.value.ui / 1000) for s in buf[:n]] if rc == 0 else None

    def joules(self, since: float, until: float) -> float | None:
        """What the card drew between two times, the second one now; None when the driver does not say."""
        new = self.samples()
        if new is None:
            return None
        total, before = 0.0, self.seen_us / 1e6
        for at, watts in new:                                       # a sample stands for the time since the one before
            total += watts * max(0.0, min(at, until) - max(before, at - HOLD_S, since))
            self.watts, before = watts, at
        self.seen_us = round(before * 1e6)
        if self.watts is None:
            return None
        return total + self.watts * max(0.0, min(until, before + HOLD_S) - max(before, since))      # and the last, on


def card_histories(indices) -> list[PowerHistory]:
    """These cards' histories; empty when one of them keeps none, as a part of the draw is not the draw."""
    from serve.util.telemetry import _Nvml
    cards = [PowerHistory(_Nvml(int(i))) for i in dict.fromkeys(indices)]
    return cards if all(c.size for c in cards) else []


def energy_usage(done: dict) -> dict:
    """The part of a reply's `usage` that holds its energy; empty when it was not measured."""
    return {} if done.get("energy_j") is None else {"energy_j": done["energy_j"]}


class Charge:
    """One request's joules so far. `stamps` is the request's own: it holds `admitted` once the engine works on it."""
    __slots__ = ("stamps", "joules")

    def __init__(self, stamps: dict):
        self.stamps, self.joules = stamps, None


class EnergyMeter:
    """Splits the cards' draw across the requests at work. Its thread lives only while there is one."""

    def __init__(self, cards, clock=time.time):
        self.cards, self.clock = cards, clock
        self.cv = threading.Condition()
        self.running: list[Charge] = []
        self.thread = None
        self.at = 0.0

    def start(self, stamps: dict) -> Charge | None:
        if not self.cards:
            return None
        charge = Charge(stamps)
        with self.cv:
            self.advance()
            self.running.append(charge)
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, name="energy", daemon=True)
                self.thread.start()
        return charge

    def stop(self, charge: Charge | None) -> float | None:
        """End a request; its joules, or None when none were measured."""
        if charge is None:
            return None
        with self.cv:
            self.advance()
            self.running.remove(charge)
        return None if charge.joules is None else round(charge.joules, 2)

    def advance(self) -> None:
        """Charge the time since the last call. Call with cv held."""
        since, self.at = self.at, self.clock()
        at_work = [c for c in self.running if "admitted" in c.stamps]
        if not at_work:
            return
        drawn = [card.joules(since, self.at) for card in self.cards]
        if None in drawn:
            return
        for c in at_work:
            c.joules = (c.joules or 0.0) + sum(drawn) / len(at_work)

    def _loop(self) -> None:
        with self.cv:
            while self.running:
                self.advance()
                self.cv.wait(TICK_S)
            self.thread = None
