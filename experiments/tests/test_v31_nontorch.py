"""v3.1 checks that need no torch: sampling/resume arithmetic, crops, cache, array statistics,
visual selection, nested splits, statistics. Uses the real processed data when present."""
import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import sampling  # noqa: E402
from common.image_store import ImageStore, decode_image, decode_mask, pv_coordinates  # noqa: E402
from common.objects import component_areas, object_stats  # noqa: E402
from common.protocol_v3 import (DEFAULT_DATA, domain_ready, read_semi_split_records, split_records,  # noqa: E402
                                test_records)
from common.visuals import FailureCollector, best_window, comparison_figure, typical_selection  # noqa: E402

CA, CT = DEFAULT_DATA / "CA", DEFAULT_DATA / "CT"
HAVE_CA, HAVE_CT = domain_ready(CA, "CA")[0], domain_ready(CT, "CT")[0]


class Sampling(unittest.TestCase):
    def test_resume_equals_continuation(self):
        full = sampling.ResumableStream(7, 42)
        it = iter(full)
        first = [next(it) for _ in range(40)]
        resumed = iter(sampling.ResumableStream(7, 42, start_draw=23))
        self.assertEqual(first[23:], [next(resumed) for _ in range(17)])
        self.assertEqual(sorted(i for i, _ in first[:7]), list(range(7)))  # each epoch is a permutation
        self.assertEqual(sampling.ResumableStream(7, 42).key(30), first[30])

    def test_domain_alternation_counts(self):
        for k in (1, 2, 3):
            domains = list(range(k))
            for step in range(0, 25):
                seen = [sampling.domain_for_step(s, domains) for s in range(1, step + 1)]
                for i in range(k):
                    self.assertEqual(sampling.domain_draws_before(step, i, k), seen.count(i))

    def test_crop_origin_and_geometry_alignment(self):
        rng = np.random.default_rng(0)
        coords = np.array([[100, 4000], [4900, 20]])
        for _ in range(200):
            y0, x0, fg = sampling.choose_crop_origin(rng, 5000, 5000, 512, coords, 1.0)
            self.assertTrue(fg and 0 <= y0 <= 4488 and 0 <= x0 <= 4488)
            self.assertTrue(any(y0 <= y < y0 + 512 and x0 <= x < x0 + 512 for y, x in coords))
        image = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = (image[..., 0] > 127).astype(np.uint8)
        for seed in range(20):
            params = sampling.geometry_params(np.random.default_rng(seed))
            a, b = sampling.apply_geometry(image, params), sampling.apply_geometry(mask, params)
            self.assertTrue(np.array_equal((a[..., 0] > 127).astype(np.uint8), b))  # pixel aligned
        padded = sampling.crop_with_padding(np.ones((10, 12), np.uint8), 0, 0, 16, 255)
        self.assertEqual(padded.shape, (16, 16))
        self.assertTrue((padded[10:] == 255).all() and (padded[:10, :12] == 1).all())


class Arrays(unittest.TestCase):
    def test_object_stats(self):
        ref = np.zeros((40, 40), bool)
        ref[2:6, 2:6] = True      # 16 px, fully detected
        ref[20:30, 20:30] = True  # 100 px, 40% covered: missed
        pred = np.zeros_like(ref)
        pred[2:6, 2:6] = True
        pred[20:24, 20:30] = True
        pred[35:38, 35:38] = True  # false component
        s = object_stats(ref, pred, (20, 60))
        self.assertEqual((s["n_ref"], s["n_ref_detected"], s["n_pred"], s["n_pred_correct"]), (2, 1, 3, 2))
        self.assertEqual(s["n_ref_by_bin"], [1, 0, 1])
        self.assertEqual(list(component_areas(ref)), [16, 100])

    def test_best_window_matches_brute_force(self):
        rng = np.random.default_rng(3)
        binary = rng.random((300, 260)) < .02
        binary[200:240, 30:70] = True
        n, y0, x0 = best_window(binary, 64, 16)
        ys = sorted(set(range(0, 237, 16)) | {236})
        xs = sorted(set(range(0, 197, 16)) | {196})
        brute = max((int(binary[y:y + 64, x:x + 64].sum()), y, x) for y in ys for x in xs)
        self.assertEqual(n, brute[0])
        self.assertEqual(int(binary[y0:y0 + 64, x0:x0 + 64].sum()), n)


@unittest.skipUnless(HAVE_CA, "processed CA data not available")
class RealCA(unittest.TestCase):
    def test_overfit_crops_contain_pv(self):
        for seed in (42, 43, 44):
            labeled, _, _ = read_semi_split_records(CA, CA / "semi_splits.json", seed, 0.2)
            for rec in sorted(labeled, key=lambda r: r["image"])[:4]:
                mask = decode_mask(CA / rec["mask"])
                coords = pv_coordinates(mask, 50000, seed)
                y0, x0 = sampling.centered_origin(*mask.shape, 512, *sampling.pv_center(coords))
                self.assertGreater(int((mask[y0:y0 + 512, x0:x0 + 512] == 1).sum()), 0, rec["image"])

    def test_cache_region_equals_png(self):
        rec = split_records(CA, "val")[0]
        tmp = tempfile.mkdtemp()
        try:
            store = ImageStore(tmp)
            a = np.asarray(store.image(CA / rec["image"]))[100:612, 200:712]
            b = np.asarray(store.image(CA / rec["image"]))[100:612, 200:712]  # memory-mapped read
            self.assertTrue(np.array_equal(a, decode_image(CA / rec["image"])[100:612, 200:712]))
            self.assertTrue(np.array_equal(a, b))
            self.assertEqual(len(list(Path(tmp).glob("img_*.npy"))), 1)
        finally:
            shutil.rmtree(tmp)

    def test_nested_splits(self):
        import make_nested_splits
        tmp = Path(tempfile.mkdtemp())
        try:
            files = {}
            for ratio in (0.1, 0.05):
                files[ratio] = tmp / f"r{ratio}.json"
                make_nested_splits.main(["--ca_root", str(CA), "--ratio", str(ratio), "--output", str(files[ratio])])
            for seed in (42, 43, 44):
                l20 = {r["image"] for r in read_semi_split_records(CA, CA / "semi_splits.json", seed)[0]}
                l10 = {r["image"] for r in read_semi_split_records(CA, files[0.1], seed, 0.1)[0]}
                l05 = {r["image"] for r in read_semi_split_records(CA, files[0.05], seed, 0.05)[0]}
                self.assertTrue(l05 < l10 < l20)
                self.assertEqual((len(l10), len(l05)), (30, 15))
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(HAVE_CT, "processed CT data not available")
class RealCT(unittest.TestCase):
    def test_typical_selection_and_figure(self):
        records = test_records(CT, "CT")
        store = ImageStore()
        sel = typical_selection(records, CT, store, 42, 1, 5)
        self.assertEqual(sel, typical_selection(records, CT, store, 42, 1, 5))  # fixed before predictions
        self.assertEqual(len(sel), 5)
        w = sel[0]
        rec = next(r for r in records if r["chip"] == w["chip"])
        mask = np.asarray(store.mask(CT / rec["mask"]))
        if w["has_pv"]:
            self.assertGreater(int((mask[w["y0"]:w["y0"] + 512, w["x0"]:w["x0"] + 512] == 1).sum()), 0)
        image = np.asarray(store.image(CT / rec["image"]))
        prob = np.clip(mask.astype(np.float32) * .8 + .1, 0, 1)
        collector = FailureCollector(2)
        collector.add(w["chip"], prob, mask)
        tmp = Path(tempfile.mkdtemp())
        try:
            crop = (prob[w["y0"]:w["y0"] + 512, w["x0"]:w["x0"] + 512] * 255).astype(np.uint8)
            comparison_figure(tmp / "fig.png", "test", image, mask, w, [("B", crop), ("F", 255 - crop)])
            self.assertGreater((tmp / "fig.png").stat().st_size, 10000)
        finally:
            shutil.rmtree(tmp)


class Statistics(unittest.TestCase):
    @unittest.skipUnless(HAVE_CA and HAVE_CT, "needs CA and CT metadata")
    def test_compute_statistics_on_synthetic_rows(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import compute_statistics
        tmp = Path(tempfile.mkdtemp())
        try:
            per = tmp / "final_eval" / "per_image"
            per.mkdir(parents=True)
            rng = random.Random(0)
            ca = test_records(CA, "CA")
            ct = test_records(CT, "CT")
            for exp, rule, bonus in (("A", "main", 0), ("B", "main", 30), ("B_continued", "main", 30),
                                     ("F", "main", 60), ("B_continued", "secondary", 30), ("F", "secondary", 50)):
                for seed in (42, 43, 44):
                    rows = []
                    for d, recs in (("CA", ca), ("CT", ct)):
                        for r in recs:
                            tp = rng.randint(50, 150) + bonus
                            rows.append(dict(experiment=exp, rule=rule, seed=seed, protocol=1, domain=d, chip=r["chip"],
                                             tp=tp, fp=rng.randint(20, 80), fn=rng.randint(20, 80), tn=10000,
                                             ref_pv_pixels=200, pred_pv_pixels=tp + 50, ref_empty=False, block=r["block"],
                                             city="Fresno" if d == "CA" else None,
                                             objects=dict(n_ref=4, n_ref_detected=2, n_ref_by_bin=[2, 1, 1],
                                                          detected_by_bin=[0, 1, 1], n_pred=5, n_pred_correct=3)))
                    (per / f"{exp}__seed{seed}__{rule}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            report = compute_statistics.main([str(tmp), "--ca_root", str(CA), "--ct_root", str(CT), "--resamples", "200"])
            units = report["resampling_units"]
            self.assertEqual(units["CT"]["kinds"], ["block"])
            self.assertEqual(units["CA"]["kinds"], ["grid"])
            self.assertGreater(units["CA"]["n_units"], 3)
            comp = {(c["comparison"], c["domain"]): c for c in report["comparisons"]}
            self.assertGreater(comp[("B[main] - A[main]", "CT")]["mean_diff"], 0)
            self.assertIn(("F[secondary] - B_continued[secondary]", "CA"), comp)
            self.assertTrue((tmp / "analysis" / "summary.csv").is_file())
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
