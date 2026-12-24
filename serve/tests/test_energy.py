"""Per-request GPU energy: how a slice is split, what is charged to nobody, and where the figure is reported.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.energy import MAX_SLICE_S, EnergyMeter  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Split(unittest.TestCase):
    def setUp(self):
        self.now, self.w = 100.0, 100.0
        self.m = EnergyMeter(lambda: self.w, clock=lambda: self.now, thread=False)

    def run_for(self, s, step=0.05):
        for _ in range(round(s / step)):
            self.now += step
            self.m.sample()

    def start(self, admitted=True):
        stamps = {"admitted": 1.0} if admitted else {}
        c = self.m.start(stamps)
        self.m.sample()
        return c

    def test_one_request_is_charged_power_times_time(self):
        c = self.start()
        self.run_for(2.0)
        self.assertAlmostEqual(self.m.stop(c), 200.0, places=3)

    def test_the_edge_between_two_samples_counts(self):
        c = self.start()
        self.run_for(0.1)
        self.now += 0.03                                    # ends 30 ms into a slice
        self.assertAlmostEqual(self.m.stop(c), 13.0, places=3)

    def test_two_requests_share_and_add_up_to_the_cards(self):
        a = self.start()
        self.run_for(1.0)
        b = self.start()
        self.run_for(1.0)
        ja = self.m.stop(a)
        self.run_for(1.0)
        jb = self.m.stop(b)
        self.assertAlmostEqual(ja, 150.0, places=3)
        self.assertAlmostEqual(jb, 150.0, places=3)

    def test_a_request_waiting_for_a_slot_is_charged_nothing(self):
        a, b = self.start(), self.start(admitted=False)
        self.run_for(1.0)
        b.stamps["admitted"] = 1.0
        self.run_for(1.0)
        self.assertAlmostEqual(self.m.stop(a), 150.0, places=3)
        self.assertAlmostEqual(self.m.stop(b), 50.0, places=3)

    def test_idle_time_and_its_old_reading_are_nobodys(self):
        self.m.stop(self.start())
        self.now += 0.9                                     # idle, short enough to pass the slice bound
        c = self.start()
        self.run_for(0.1)
        self.assertAlmostEqual(self.m.stop(c), 10.0, places=3)

    def test_no_reading_is_no_figure_not_zero(self):
        self.w = None
        c = self.start()
        self.run_for(1.0)
        self.assertIsNone(self.m.stop(c))

    def test_a_stalled_reader_loses_the_time(self):
        c = self.start()
        self.now += MAX_SLICE_S + 1
        self.m.sample()
        self.run_for(0.1)
        self.assertAlmostEqual(self.m.stop(c), 10.0, places=3)


class TimedMock(MockEngine):
    """The mock with a DONE line's clock, so requests report timings."""

    def generate(self, ids, *a, **kw):
        n, t0 = 0, time.time()
        for tok in super().generate(ids, *a, **kw):
            n += 1
            self.last = {"prompt_ms": 1.0, "decode_ms": (time.time() - t0) * 1000, "generated": n, "reused": 0}
            yield tok


class Reported(unittest.TestCase):
    """The figure in each API's reply and in GET /metrics, over HTTP."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(TimedMock(tok, "x" * 40, delay_s=0.01, batch=2), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.svc._energy = EnergyMeter(lambda: 100.0)
        cls.httpd = serve(cls.svc, "127.0.0.1", 0)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(r, timeout=20).read().decode()

    def near(self, joules, t):
        self.assertGreater(joules, 15.0)                    # 41 tokens at 10 ms and 100 W: about 41 J
        self.assertLessEqual(joules, 100.0 * t + 1)

    def test_responses_usage(self):
        t = time.time()
        r = json.loads(self.post("/v1/responses", {"input": "hi"}))
        self.near(r["usage"]["energy_j"], time.time() - t)

    def test_responses_stream(self):
        t = time.time()
        out = self.post("/v1/responses", {"input": "hi", "stream": True})
        last = [json.loads(x[6:]) for x in out.splitlines() if x.startswith("data: {")][-1]
        self.assertEqual(last["type"], "response.completed")
        self.near(last["response"]["usage"]["energy_j"], time.time() - t)

    def test_chat_and_raw_timings_and_metrics(self):
        t = time.time()
        chat = json.loads(self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}))
        self.near(chat["timings"]["energy_j"], time.time() - t)
        t = time.time()
        self.post("/v1/completions", {"prompt": "hi", "max_tokens": 40})        # its reply has no timings: the row has it
        t = time.time() - t
        m = json.loads(urllib.request.urlopen(self.base + "/metrics", timeout=5).read())
        self.near(m["requests"][0]["energy_j"], t)
        self.assertEqual(m["requests"][1]["energy_j"], chat["timings"]["energy_j"])
        self.assertEqual(self.svc._charges, {})

    def test_two_at_once_split_the_draw(self):
        out, t = [], time.time()
        ts = [threading.Thread(target=lambda: out.append(json.loads(self.post("/v1/responses", {"input": "hi"}))))
              for _ in range(2)]
        [x.start() for x in ts]
        [x.join() for x in ts]
        self.assertLessEqual(sum(r["usage"]["energy_j"] for r in out), 100.0 * (time.time() - t) + 1)


if __name__ == "__main__":
    unittest.main()
