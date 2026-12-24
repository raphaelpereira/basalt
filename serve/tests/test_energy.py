"""Per-request GPU energy: the card's samples, how the draw is split, and where the figure is reported.

    python -m unittest serve.tests.test_energy -v
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.energy import EnergyMeter, PowerHistory  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class FakeNvml:
    """NVML's sample call over a list of (seconds, watts), of which it keeps the newest `keep`."""

    def __init__(self, samples=(), keep=100, kind=1):
        self.taken, self.keep, self.kind, self.fails = list(samples), keep, kind, False
        self.dev, self.lib = None, SimpleNamespace(nvmlDeviceGetSamples=self.get)

    def ok(self):
        return True

    def get(self, dev, sampling, seen, kind, count, buf):
        if self.fails:
            return 15
        kind._obj.value = self.kind
        if buf is None:
            count._obj.value = self.keep
            return 0
        new = [s for s in self.taken[-self.keep:] if round(s[0] * 1e6) > seen.value]
        for slot, (at, watts) in zip(buf, new):
            slot.timestamp, slot.value.ui = round(at * 1e6), round(watts * 1000)
        count._obj.value = len(new)
        return 0 if new else 6


class History(unittest.TestCase):
    def test_a_step_in_the_draw_is_placed_by_its_time(self):
        h = PowerHistory(FakeNvml([(10 + i / 50, 30.0 if i <= 50 else 100.0) for i in range(101)]))     # up at 11 s
        self.assertAlmostEqual(h.joules(10.5, 11.5), 15.0 + 50.0, places=3)

    def test_looks_in_between_change_nothing(self):
        nv = FakeNvml()
        h, total = PowerHistory(nv), 0.0
        for i in range(1, 101):
            nv.taken.append((10 + i / 50, float(i)))
            if i % 7 == 0 or i == 100:
                total += h.joules(10 + (i - (i % 7 or 7)) / 50, 10 + i / 50)
        self.assertAlmostEqual(total, sum(range(1, 101)) / 50, places=3)

    def test_the_newest_sample_stands_until_now_but_not_for_ever(self):
        h = PowerHistory(FakeNvml([(10.0, 100.0)]))
        self.assertAlmostEqual(h.joules(10.0, 10.5), 50.0, places=3)
        self.assertAlmostEqual(h.joules(10.5, 13.0), 50.0, places=3)

    def test_time_the_driver_no_longer_holds_is_lost_not_invented(self):
        nv = FakeNvml([(10.0, 100.0)], keep=50)
        h = PowerHistory(nv)
        h.joules(10.0, 10.0)
        nv.taken += [(10 + i / 50, 100.0) for i in range(1, 251)]           # 5 s, of which it keeps the last one
        self.assertAlmostEqual(h.joules(10.0, 15.0), (1.0 - 0.02 + 1.0) * 100, places=3)

    def test_a_card_that_does_not_say(self):
        nv = FakeNvml([(10.0, 100.0)])
        h = PowerHistory(nv)
        nv.fails = True
        self.assertIsNone(h.joules(9.0, 10.0))
        self.assertIsNone(PowerHistory(FakeNvml()).joules(9.0, 10.0))       # nothing sampled yet
        self.assertEqual(PowerHistory(FakeNvml(kind=0)).size, 0)            # not the integer milliwatts expected
        self.assertEqual(PowerHistory(SimpleNamespace(ok=lambda: False)).size, 0)
        self.assertEqual(PowerHistory(SimpleNamespace(ok=lambda: True, dev=None, lib=object())).size, 0)


class Steady:
    """A card at a constant draw; None: it does not say."""

    def __init__(self, watts):
        self.watts = watts

    def joules(self, since, until):
        return None if self.watts is None else self.watts * (until - since)


class Split(unittest.TestCase):
    def setUp(self):
        self.now, self.cards = 100.0, [Steady(60.0), Steady(40.0)]
        self.m = EnergyMeter(self.cards, clock=lambda: self.now)
        self.m.thread = threading.current_thread()                          # looks are taken by hand

    def run_for(self, s):
        for _ in range(round(s / 0.1)):
            self.now += 0.1
            with self.m.cv:
                self.m.advance()

    def start(self, admitted=True):
        return self.m.start({"admitted": 1.0} if admitted else {})

    def test_one_request_pays_for_every_card(self):
        c = self.start()
        self.now += 0.03                                                    # ends between two looks
        self.assertAlmostEqual(self.m.stop(c), 3.0, places=2)

    def test_two_requests_share_and_add_up_to_the_cards(self):
        a = self.start()
        self.run_for(1.0)
        b = self.start()
        self.run_for(1.0)
        ja = self.m.stop(a)
        self.run_for(1.0)
        self.assertAlmostEqual(ja, 150.0, places=2)
        self.assertAlmostEqual(self.m.stop(b), 150.0, places=2)

    def test_a_request_waiting_for_a_slot_is_charged_nothing(self):
        a, b = self.start(), self.start(admitted=False)
        self.run_for(1.0)
        b.stamps["admitted"] = 1.0
        self.run_for(1.0)
        self.assertAlmostEqual(self.m.stop(a), 150.0, places=2)
        self.assertAlmostEqual(self.m.stop(b), 50.0, places=2)

    def test_idle_time_is_nobodys(self):
        self.m.stop(self.start())
        self.now += 5.0
        c = self.start()
        self.run_for(0.1)
        self.assertAlmostEqual(self.m.stop(c), 10.0, places=2)

    def test_no_figure_is_none_not_zero(self):
        self.cards[1].watts = None                                          # one silent card: the sum is unknown
        c = self.start()
        self.run_for(1.0)
        self.assertIsNone(self.m.stop(c))
        self.assertIsNone(self.m.stop(self.start(admitted=False)))

    def test_no_cards_no_meter(self):
        m = EnergyMeter([])
        self.assertIsNone(m.stop(m.start({"admitted": 1.0})))
        self.assertIsNone(m.thread)


class Reported(unittest.TestCase):
    """The figure in each API's reply and in GET /metrics, over HTTP."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "x" * 40, delay_s=0.01, batch=2), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.svc.energy = EnergyMeter([Steady(100.0)])
        cls.httpd = serve(cls.svc, "127.0.0.1", 0)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def open(self, path, body):
        r = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(r, timeout=20)

    def rows(self):
        return json.loads(urllib.request.urlopen(self.base + "/metrics", timeout=5).read())["requests"]

    def usages(self, body):
        """Every `usage` with a figure in a reply, streamed or not."""
        docs = [json.loads(x[6:]) for x in body.splitlines() if x.startswith("data: {")] or [json.loads(body)]
        found = [d.get("usage") or (d.get("response") or {}).get("usage") for d in docs]
        return [u for u in found if u and "energy_j" in u]

    def test_every_api_streamed_and_not(self):
        chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 60}
        for path, body in (("/v1/responses", {"input": "hi"}), ("/v1/chat/completions", chat), ("/v1/messages", chat),
                           ("/v1/completions", {"prompt": "hi", "max_tokens": 60})):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    t = time.time()
                    usage = self.usages(self.open(path, {**body, "stream": stream}).read().decode())
                    self.assertEqual(len(usage), 1)
                    self.assertGreater(usage[0]["energy_j"], 15.0)          # 41 tokens at 10 ms and 100 W: about 41 J
                    self.assertLessEqual(usage[0]["energy_j"], 100.0 * (time.time() - t) + 1)
                    self.assertEqual(self.rows()[0]["energy_j"], usage[0]["energy_j"])

    def test_two_at_once_split_the_draw(self):
        out, gate = [], threading.Barrier(2)

        def ask():
            gate.wait()
            out.append(self.usages(self.open("/v1/responses", {"input": "hi"}).read().decode())[0]["energy_j"])
        t = time.time()
        ts = [threading.Thread(target=ask) for _ in range(2)]
        [x.start() for x in ts]
        [x.join() for x in ts]
        took = time.time() - t
        self.assertLessEqual(sum(out), 100.0 * took + 1)
        self.assertLess(max(out), 80.0 * took)                              # alone, each would have paid for all of it

    def test_a_client_that_leaves_settles_its_charge(self):
        n = len(self.rows())
        r = self.open("/v1/responses", {"input": "hi", "stream": True})
        r.readline()
        r.close()
        until = time.time() + 10
        while time.time() < until and (len(self.rows()) == n or self.svc.energy.running or self.svc.energy.thread):
            time.sleep(0.05)
        self.assertEqual(self.svc.energy.running, [])
        self.assertIsNone(self.svc.energy.thread)                           # it ends with the last request
        self.assertIsNotNone(self.rows()[0]["energy_j"])


if __name__ == "__main__":
    unittest.main()
