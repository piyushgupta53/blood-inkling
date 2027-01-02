"""Run with python3 -m unittest discover -s scripts -p 'test_mac_trials.py'."""

import json
from pathlib import Path
import sys
import tempfile
import mac_checkpoint as c
import unittest
from unittest.mock import patch

import mac_trials as m

BLOOD = """Loaded model in 15 ms (backbone=100 MiB, SSD-stream ClassLRU=8192 MiB, kv=q8, simd=arm64-sdot, passes=3)
[Runtime] threads=4 dense=q8 lm=q8 gate=f32 batch=512 mode=both
[Input]  tokens=128 | FNV-1a token_hash=0x0123456789abcdef
--- Generation ---
abc
--- End Generation ---
[Timing] load=15.0 ms | tok_load=20.0 ms | tokenize=0.01 ms | prefill=128 tok (100.0 ms, 1280.0 tok/s)
[TTFT]   warm_ttft=100.1 ms | cold_ttft=140.0 ms | decode=32 tok (31 post-first in 310.0 ms -> 10.00 ms/tok, 100.00 tok/s)
[SSD-LRU] peak=22.0/8192 MiB | hits=50/100 (50.0%) | disk read=1.23 GB
"""
LLAMA = """system_info: n_threads = 4 (n_threads_batch = 4) / 8
generate: n_ctx = 1024, n_batch = 2048, n_predict = 32, n_keep = 0
temp = 0.000
prompt eval time = 200.0 ms / 128 tokens ( 1.56 ms per token, 640.00 tokens per second)
       eval time = 620.0 ms / 31 runs ( 20.00 ms per token, 50.00 tokens per second)
"""


def trial(config="blood_12g", rnd=0, wall=900):
    llama = config == "llama_cpu"
    return dict(shape_index=1, config=config, round=rnd, cache_mib=0 if llama else 8192,
                command=[config, "--device", "none", "-ngl", "0", "--fit", "off"] if llama else [config],
                ids_fnv64="0x0123456789abcdef", prompt_sha256="prompt", generated_sha256="same",
                prefill_batch=512, last_output_ms=450, threads=4, ids_sha256="matched", ctx=1024,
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
        self.assertEqual((a["stream_tps"], b["stream_tps"]), (100, 100))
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

    def test_runtime_mismatches(self):
        for old, new in [("passes=3", "passes=1"), ("kv=q8", "kv=q4"), ("ClassLRU", "LRU"),
                         ("0x01", "0xab"), ("dense=q8", "dense=q4"), ("gate=f32", "gate=q8"),
                         ("batch=512", "batch=8"), ("threads=4", "threads=1"), ("mode=both", "mode=base")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                m.validate(dict(trial(), stdout=BLOOD.replace(old, new)))
        for old, new in [("n_ctx = 1024", "n_ctx = 2048"), ("temp = 0", "temp = 1"),
                         ("n_threads_batch = 4", "n_threads_batch = 1")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                m.validate(dict(trial("llama_cpu"), stderr=LLAMA.replace(old, new)))
        with self.assertRaises(ValueError):
            m.validate(dict(trial("llama_cpu"), command=["bad"]))
        with self.assertRaises(ValueError):
            m.validate(dict(trial(), last_output_ms=50))

    def test_variants(self):
        mmap = BLOOD.replace("SSD-stream ClassLRU=8192 MiB", "expert-io=mmap zero-copy")
        m.validate(dict(trial("blood_mmap"), cache_mib=0,
                        stdout=mmap.split("[SSD-LRU]")[0] + "[Expert-IO] mode=mmap\n"))
        low = BLOOD.replace("8192", "2560").replace("q8", "q4").replace("gate=f32", "gate=q8")
        m.validate(dict(trial("blood_2.5g_b"), cache_mib=2560, stdout=low))

    def test_token_hash_and_output_boundaries(self):
        self.assertEqual(m.token_hash(b"1,2,3,4,5,6\n"), "0xa3e956c439195de2")
        self.assertEqual(m.token_hash(b"197045,196977,154190,149939,4369,329,196977,197045"),
                         "0xf9a84a483ae9e545")
        for invalid in (b"1,,3", b"1,-2", b"18446744073709551616"):
            with self.assertRaises(ValueError):
                m.token_hash(invalid)
        a = BLOOD.encode()
        i = a.index(m.MARKER) + len(m.MARKER)
        self.assertEqual(m.output_window(a, [(i, 2), (i+1, 3), (i+3, 5), (len(a), 9)], False), (3, 5))
        self.assertEqual(m.output_window(b"abc\n\n", [(1, 2), (3, 4), (5, 6)], True), (2, 4))
        row = dict(trial(), last_output_ms=140)
        m.validate(row)
        self.assertIsNone(row["stream_tps"])

    def test_pinned_sampling_timers_do_not_double_count(self):
        raw = LLAMA + "sampling time = 64.0 ms\nsamplers time = 20.0 ms / 160 tokens\n"
        parsed = m.parse_llama_completion_output("", raw)
        self.assertEqual(parsed["warm_ttft_ms"], 202.0)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            c.initialize(path, {"version": 1}, False)
            spec = dict(config="blood_12g", round=0)
            with patch("mac_trials.measure", return_value=trial()) as run:
                spec["command"] = ["blood_12g"]
                m.checkpoint_trial(path, spec, 0)
                c.initialize(path, {"version": 1}, True)
                m.checkpoint_trial(path, spec, 0)
                run.assert_called_once()
                with self.assertRaises(ValueError):
                    m.checkpoint_trial(path, dict(spec, round=1), 0)
                with self.assertRaises(ValueError):
                    m.checkpoint_trial(path, spec, 2)
                with self.assertRaises(ValueError):
                    c.initialize(path, {"version": 2}, True)
                path.write_text(path.read_text().replace("passes=3", "passes=1"))
                with self.assertRaises(ValueError):
                    m.checkpoint_trial(path, spec, 0)
            with patch("mac_trials.measure", return_value=dict(trial(), exit_code=1)):
                with self.assertRaises(ValueError):
                    m.checkpoint_trial(path, spec, 1)
                self.assertEqual(len(path.read_text().splitlines()), 1)
                self.assertTrue(path.with_suffix(".failed.json").exists())

    def test_model_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("config.json", "tokenizer.json"):
                (root / name).write_text("{}")
            shard = root / "weights.safetensors"
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": shard.name}}))
            with self.assertRaises(FileNotFoundError):
                c.model_files(root, "custom", "")
            shard.write_bytes(b"x")
            with self.assertRaises(ValueError):
                c.model_files(root, c.OFFICIAL, "")
            with self.assertRaises(ValueError):
                c.digest(shard, (1, "bad"))
            self.assertIn(str(shard), c.model_files(root, "custom", ""))
            index.unlink()
            shard.rename(root / "model.safetensors")
            self.assertEqual(len(c.model_files(root, "custom", "")), 3)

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
