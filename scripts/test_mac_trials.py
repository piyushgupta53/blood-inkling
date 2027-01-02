"""Run with python3 -m unittest discover -s scripts -p 'test_mac_trials.py'."""

import sys
import unittest
from unittest.mock import patch

import mac_trials as m

BLOOD = """--- Generation ---
abc
--- End Generation ---
[Timing] load=15.0 ms | tok_load=20.0 ms | tokenize=0.01 ms | prefill=128 tok (100.0 ms, 1280.0 tok/s)
[TTFT]   warm_ttft=100.1 ms | cold_ttft=140.0 ms | decode=32 tok (31 post-first in 310.0 ms -> 10.00 ms/tok, 100.00 tok/s)
[SSD-LRU] peak=22.0/8192 MiB | hits=50/100 (50.0%) | disk read=1.23 GB
"""
LLAMA = """prompt eval time = 200.0 ms / 128 tokens ( 1.56 ms per token, 640.00 tokens per second)
       eval time = 620.0 ms / 31 runs ( 20.00 ms per token, 50.00 tokens per second)
"""


def trial(config="blood_12g", rnd=0, wall=900):
    llama = config == "llama_cpu"
    return dict(shape_index=1, config=config, round=rnd, cache_mib=0 if llama else 8192,
                command=[config], threads=4, ids_sha256="matched", ctx=1024,
                prompt_tokens=128, max_tokens=32, first_output_ms=140, wall_ms=wall,
                exit_code=0, stdout="abc\n" if llama else BLOOD, stderr=LLAMA if llama else "",
                peak_rss_bytes=m.LIMIT, host_swapout_pages=None)


class MacTrials(unittest.TestCase):
    def test_counts_and_units(self):
        a, b = trial(), trial("llama_cpu")
        m.validate(a)
        m.validate(b)
        self.assertEqual((a["decode_tps"], b["decode_tps"]), (100, 50))
        self.assertEqual((a["prefill_tps"], b["prefill_tps"]), (1280, 640))
        self.assertTrue(a["rss_within_12gb"])
        b["peak_rss_bytes"] += 1
        m.validate(b)
        self.assertFalse(b["rss_within_12gb"])

    def test_reject_incomplete_or_wrong_work(self):
        for row in [
            dict(trial(), stdout=BLOOD.replace("32 tok", "31 tok")),
            dict(trial(), stdout=BLOOD.replace("31 post", "30 post")),
            dict(trial(), cache_mib=6656), dict(trial(), prompt_tokens=127),
            dict(trial(), exit_code=1), dict(trial(), first_output_ms=None),
            dict(trial("llama_cpu"), stderr=LLAMA.replace("31 runs", "30 runs")),
            dict(trial("llama_cpu"), stdout="abc [end of text]\n"),
        ]:
            with self.assertRaises(ValueError):
                m.validate(row)

    def test_paired_median_excludes_prime_but_peak_includes_it(self):
        rows = [trial(cfg, i, wall) for cfg, times in [
            ("llama_cpu", [12345, 2000, 3000, 4000]),
            ("blood_12g", [55555, 1000, 6000, 2000]),
        ] for i, wall in enumerate(times)]
        rows[4]["peak_rss_bytes"] += 1
        for row in rows:
            m.validate(row)
        result = m.summary(rows, 3)
        self.assertIn("2.000× (2/3 wins)", result)
        self.assertIn("12,000,000,001 | no | unknown", result)
        for invalid in [rows[:-1], rows + [rows[0]], [rows[0]]]:
            with self.assertRaises(ValueError):
                m.summary(invalid, 3)
        rows[-1]["ids_sha256"] = "different"
        with self.assertRaises(ValueError):
            m.summary(rows, 3)

    @patch("mac_trials.swapouts", side_effect=[12, 14])
    def test_direct_child(self, _):
        cmd = [sys.executable, "-c", "import sys; print('log', file=sys.stderr); print(" + repr(BLOOD) + ")"]
        row = m.measure(cmd, False)
        self.assertEqual(row["host_swapout_pages"], 2)
        self.assertEqual(row["exit_code"], 0)
        self.assertEqual(row["stderr"], "log\n")
        self.assertGreater(row["peak_rss_bytes"], 0)
        self.assertLessEqual(row["first_output_ms"], row["wall_ms"])

    def test_headers_are_not_generated_output(self):
        row = m.measure([sys.executable, "-c", "print('Loaded'); print('--- Generation ---')"], False)
        self.assertIsNone(row["first_output_ms"])


if __name__ == "__main__":
    unittest.main()
