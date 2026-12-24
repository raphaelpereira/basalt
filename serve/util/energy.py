"""The GPU energy of each request, from the cards' own power reading.

While any request runs, a thread reads the instantaneous draw of the engine's cards every SAMPLE_S and gives that
slice's joules to the requests the engine works on, split evenly. A request that waits for a slot is charged nothing,
and a slice in which none is admitted belongs to no request. Idle, the thread sleeps and reads nothing.

NVML's cumulative counter (nvmlDeviceGetTotalEnergyConsumption) would be the obvious source and is not used: read more
often than about every 200 ms it falls behind the power it should add up (RTX 5060 Ti, driver 620.85: a third of it at
one read per 4 ms, 65-80% at 50-100 ms), and many requests are shorter than that.

The figure is what the cards drew while the request ran, the draw they would have had idle included, and so is anything
another process did on them meanwhile. The CPU, the board and the power supply's losses are not in it.
"""
from __future__ import annotations

import ctypes
import threading
import time

SAMPLE_S = 0.05             # one slice; a request's edges are exact, the power inside a slice is the last one read
MAX_SLICE_S = 1.0           # a stalled reader's time is lost, not invented

_FI_POWER_INSTANT = 186     # NVML_FI_DEV_POWER_INSTANT, mW; nvmlDeviceGetPowerUsage is a 1 s average on newer cards


class _FieldValue(ctypes.Structure):
    _fields_ = [("field", ctypes.c_uint), ("scope", ctypes.c_uint), ("timestamp", ctypes.c_longlong),
                ("latency_us", ctypes.c_longlong), ("value_type", ctypes.c_int), ("ret", ctypes.c_int),
                ("value", ctypes.c_ulonglong)]


def card_watts(nv) -> float | None:
    """The draw of one card now (`nv`: telemetry's _Nvml); None when it does not say."""
    try:
        v = (_FieldValue * 1)()
        v[0].field = _FI_POWER_INSTANT
        if nv.lib.nvmlDeviceGetFieldValues(nv.dev, 1, v) == 0 and v[0].ret == 0:
            return (v[0].value & 0xffffffff) / 1000
    except (AttributeError, OSError):
        pass
    mw = nv._uint("nvmlDeviceGetPowerUsage")
    return mw / 1000 if mw is not None else None


def cards_reader(indices):
    """A function giving the summed draw of these cards in watts, or None when one of them does not say."""
    from serve.util.telemetry import _Nvml
    cards = [_Nvml(int(i)) for i in dict.fromkeys(indices)]

    def read() -> float | None:
        watts = [card_watts(c) if c.ok() else None for c in cards]
        return None if not watts or None in watts else sum(watts)
    return read


class Charge:
    """One request's joules so far. `stamps` is the request's own: it holds `admitted` once the engine works on it."""
    __slots__ = ("stamps", "joules", "measured_s")

    def __init__(self, stamps: dict):
        self.stamps, self.joules, self.measured_s = stamps, 0.0, 0.0


class EnergyMeter:
    """Splits the cards' draw across the requests at work. `read()` gives watts or None; `clock` is monotonic."""

    def __init__(self, read, clock=time.monotonic, thread=True):
        self.read, self.clock = read, clock
        self.cv = threading.Condition()
        self.running: list[Charge] = []
        self.watts: float | None = None
        self.at = clock()
        if thread:
            threading.Thread(target=self._loop, name="energy", daemon=True).start()

    def _advance(self) -> None:
        """Charge the time since the last call at the last power read. Call with cv held."""
        now = self.clock()
        slice_s, self.at = now - self.at, now
        if self.watts is None or not 0 < slice_s <= MAX_SLICE_S:
            return
        at_work = [c for c in self.running if "admitted" in c.stamps]
        for c in at_work:
            c.joules += self.watts * slice_s / len(at_work)
            c.measured_s += slice_s

    def start(self, stamps: dict) -> Charge:
        c = Charge(stamps)
        with self.cv:
            self._advance()
            if not self.running:
                self.watts = None           # the last reading is from before the idle time
            self.running.append(c)
            self.cv.notify_all()
        return c

    def stop(self, c: Charge) -> float | None:
        """End a request; its joules, or None when no power was read while it ran."""
        with self.cv:
            self._advance()
            if c in self.running:
                self.running.remove(c)
        return round(c.joules, 2) if c.measured_s else None

    def sample(self) -> None:
        watts = self.read()                 # outside the lock: NVML takes a few ms
        with self.cv:
            self._advance()
            self.watts = watts

    def _loop(self) -> None:
        while True:
            with self.cv:
                while not self.running:
                    self.cv.wait()
            self.sample()
            time.sleep(SAMPLE_S)
