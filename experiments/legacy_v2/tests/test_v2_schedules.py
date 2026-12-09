"""Torch-free checks for the v2 schedule helpers and the tuning summarizer.

Run from the package root:  python -m unittest tests.test_v2_schedules -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.v2_schedules import (  # noqa: E402
    PseudoLabelMonitor,
    lr_at,
    parse_class_weights,
    unsup_weight_at,
)
import summarize_tuning  # noqa: E402


class LrSchedule(unittest.TestCase):
    def test_no_warmup_equals_v1_polynomial(self):
        for m in (20, 4000):
            for s in range(1, m + 1):
                v1 = 0.001 * (1 - (s - 1) / m) ** 0.9
                self.assertAlmostEqual(lr_at(s, 0.001, m, 0), v1, places=15)

    def test_warmup_ramps_then_decays(self):
        lrs = [lr_at(s, 0.01, 12000, 500, 0.1) for s in range(1, 12001)]
        self.assertLess(lrs[0], 0.0012)
        self.assertTrue(all(a < b for a, b in zip(lrs[:400], lrs[1:401])))
        self.assertAlmostEqual(lrs[499], 0.01 * (1 - 499 / 12000) ** 0.9, places=12)
        self.assertTrue(all(a >= b for a, b in zip(lrs[500:], lrs[501:])))
        self.assertGreater(lrs[-1], 0.0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            lr_at(0, 0.01, 10)
        with self.assertRaises(ValueError):
            lr_at(11, 0.01, 10)
        with self.assertRaises(ValueError):
            lr_at(1, 0.01, 10, 2, 0.0)


class UnsupWeight(unittest.TestCase):
    def test_start_zero_equals_v1_ramp(self):
        for s in range(1, 4001):
            self.assertEqual(unsup_weight_at(s, 1.0, 0, 1000), min(1.0, s / 1000))

    def test_delayed_start(self):
        self.assertEqual(unsup_weight_at(1500, 1.0, 1500, 1500), 0.0)
        self.assertAlmostEqual(unsup_weight_at(2250, 1.0, 1500, 1500), 0.5)
        self.assertEqual(unsup_weight_at(3000, 1.0, 1500, 1500), 1.0)
        self.assertEqual(unsup_weight_at(5, 2.0, 0, 0), 2.0)


class Misc(unittest.TestCase):
    def test_class_weights(self):
        self.assertIsNone(parse_class_weights(None))
        self.assertEqual(parse_class_weights("1,2.5"), [1.0, 2.5])
        for bad in ("1", "1,2,3", "0,1", "-1,1"):
            with self.assertRaises(ValueError):
                parse_class_weights(bad)

    def test_monitor(self):
        m = PseudoLabelMonitor(1e-3, 3)
        out = [m.update(i, 1.0, 0.0) for i in range(1, 8)]
        self.assertTrue(out[2] and out[5])
        self.assertIsNone(out[3])
        self.assertTrue(m.active)
        self.assertIsNone(m.update(8, 1.0, 0.2))
        self.assertFalse(m.active)
        self.assertIsNone(PseudoLabelMonitor(1e-3, 1).update(1, 0.0, 0.0))

    def test_summarize_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "exp_A" / "lr_0.01_bs8" / "seed_42" / "tuning"
            run.mkdir(parents=True)
            (run / "run_config.json").write_text(json.dumps(
                dict(lr=0.01, batch_size=8, optimizer_config=dict(momentum=0.9))), encoding="utf-8")
            rows = [dict(iter=250 * i, grad_norm=1.0, vegas_val=dict(building_iou=v))
                    for i, v in enumerate((0.1, 0.3, 0.25), start=1)]
            (run / "history.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            out = summarize_tuning.summarize(tmp)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["experiment"], "exp_A")
            self.assertAlmostEqual(out[0]["best_iou"], 0.3)
            self.assertEqual(out[0]["best_iter"], 500)
            self.assertFalse(out[0]["still_rising"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
