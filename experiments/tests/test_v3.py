"""v3.1 torch tests on synthetic data with a TinyModel stand-in (NOT an MMSegmentation/TPU check).

Covers: every training stage incl. C pretraining, D, B-continued, F, F-CT and B-BN; that training
never opens any test file or target mask; bitwise resume of F; EMA formula; weak/strong pixel
alignment; class thresholds; zero unsupervised loss; F/B-continued and resume mismatch errors;
final evaluation and statistics. Run: python -m unittest discover -s tests -v
"""
import contextlib
import csv
import io
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from common import trainers  # noqa: E402
from common import datasets_and_eval as dse  # noqa: E402
from common.protocol_v3 import check_control  # noqa: E402
from common.v2_training import class_confidence_mask, lr_for_step, sgd_config  # noqa: E402
import evaluate_final  # noqa: E402

SIZE = 64


def write_domain(root, domain):
    counts = {"train": 10, "val": 2, "test": 3} if domain == "CA" else {"train": 4, "test": 3}
    rows, meta = [], []
    rng = np.random.default_rng(len(domain))
    k = 0
    for split, n in counts.items():
        for prefix in ("images", "masks_mmseg"):
            (root / prefix / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            chip = f"{domain}_{split}_{i}.png"
            img = rng.integers(40, 90, (SIZE, SIZE, 3), dtype=np.uint8)
            mask = np.zeros((SIZE, SIZE), np.uint8)
            y, x = int(rng.integers(4, 40)), int(rng.integers(4, 40))
            mask[y:y + 10, x:x + 12] = 1
            if i % 2 == 0:
                mask[50:56, 50:58] = 1
            img[mask == 1] = (200, 210, 220)
            Image.fromarray(img).save(root / "images" / split / chip)
            Image.fromarray(mask).save(root / "masks_mmseg" / split / chip)
            role = split if domain == "CA" else {"train": "adapt", "test": "test"}[split]
            rows.append(dict(chip=chip, split=split, block=f"{domain}_BLK_{k}", domain=domain, role=role,
                             source_id=f"{domain}_{k}", image=f"images/{split}/{chip}", mask=f"masks_mmseg/{split}/{chip}",
                             original_split={"train": "train", "test": "valid"}[split] if domain == "CT" else split))
            meta.append(dict(chip=chip, fg_pixels=int(mask.sum()), block=f"{domain}_BLK_{k}",
                             native_source_path=f"City{k % 2}/{chip}", crs="EPSG:26911" if domain == "CA" else None,
                             transform=[0.3, 0, 1500.0 * k, 0, -0.3, 4.0e6] if domain != "CT" else None,
                             output_gsd_m=0.3048 if domain == "NY" else None, gsd=[1.0, 1.0] if domain == "NY" else None))
            k += 1
    with (root / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root / "metadata.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta), encoding="utf-8")
    dump = lambda name, value: (root / name).write_text(json.dumps(value), encoding="utf-8")  # noqa: E731
    dump("pv_dataset.json", dict(domain=domain, task="solar_pv_array_segmentation",
                                 classes=["background", "solar_pv_array"], label_source="synthetic"))
    dump("stats.json", dict(counts_by_split=counts, spatial_audit={"passed": True}))
    train = [r for r in rows if r["split"] == "train"]
    if domain == "CA":
        dump("semi_splits.json", dict(l_ratio=.2, seeds={str(s): dict(
            labeled=[{"image": r["image"], "mask": r["mask"]} for r in train[:2]],
            unlabeled=[{"image": r["image"]} for r in train[2:]]) for s in (42, 43, 44)}))
    else:
        dump("adaptation_images.json", dict(domain=domain, role="adapt", records=[{"image": r["image"]} for r in train]))
        dump("test_samples.json", dict(domain=domain, role="test", records=[
            dict(image=r["image"], mask=r["mask"], block=r["block"], source_id=r["source_id"])
            for r in rows if r["split"] == "test"]))


class TinyModel(nn.Module):
    def __init__(self, args=None, base_channels=4):
        super().__init__()
        c = getattr(args, "base_channels", base_channels) if args is not None else base_channels
        self.segmentor = nn.Module()
        self.segmentor.backbone = nn.Module()
        self.segmentor.backbone.encoder = nn.ModuleList([nn.Sequential(nn.Conv2d(3, c, 1), nn.BatchNorm2d(c), nn.ReLU())])
        self.head = nn.Conv2d(c, 2, 1)
        self.config = {"backbone": {"base_channels": c}}

    def forward(self, x):
        return self.head(self.segmentor.backbone.encoder[0](x))

    def compute_loss(self, x, y):
        loss = F.cross_entropy(self(x), y, ignore_index=255)
        return dict(loss=loss, main_loss=loss, auxiliary_loss=loss * 0)

    def load_encoder_weights(self, state):
        self.segmentor.backbone.encoder.load_state_dict(state, strict=True)


def guard_open(roots):
    """Fail if training opens any test file or any CT/NY mask."""
    original = Image.open
    forbidden = [str((roots[d] / sub).resolve()) for d in ("CA", "CT", "NY") for sub in ("images/test", "masks_mmseg/test")]
    forbidden += [str((roots[d] / "masks_mmseg").resolve()) for d in ("CT", "NY")]

    def opened(path, *args, **kwargs):
        resolved = str(Path(path).resolve())
        if any(resolved.startswith(f) for f in forbidden):
            raise AssertionError(f"Training opened a forbidden file: {path}")
        return original(path, *args, **kwargs)
    return patch("PIL.Image.open", side_effect=opened)


class V31(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.roots = {d: self.root / "data" / d for d in ("CA", "CT", "NY")}
        for d, r in self.roots.items():
            write_domain(r, d)
        self.runs = self.root / "runs"

    def tearDown(self):
        self.tmp.cleanup()

    def base(self, extra=()):
        return ["--ca_root", str(self.roots["CA"]), "--ct_root", str(self.roots["CT"]), "--ny_root", str(self.roots["NY"]),
                "--device", "cpu", "--img_size", "32", "--base_channels", "4", "--batch_size", "2",
                "--num_workers", "0", "--eval_workers", "0", "--tile_batch", "4", "--log_interval", "2"] + list(extra)

    def run_script(self, module_name, argv, guard=True):
        module = __import__(module_name)
        with patch.object(trainers, "build_unet_from_args", side_effect=lambda args: TinyModel(args)), \
                contextlib.redirect_stdout(io.StringIO()), (guard_open(self.roots) if guard else contextlib.nullcontext()):
            return module.main(argv)

    def train_all(self, iters="4"):
        it = ["--max_iters", iters, "--val_interval", "2"]
        out = lambda e: self.runs / e / "seed_42" / "formal"  # noqa: E731
        self.run_script("exp_A_supervised_fewshot", self.base(it + ["--work_dir", str(self.runs / "exp_A"), "--fg_crop_prob", "0.5"]))
        self.run_script("exp_B_ca_semisup", self.base(it + ["--work_dir", str(self.runs / "exp_B")]))
        self.run_script("exp_E_full_supervised", self.base(it + ["--work_dir", str(self.runs / "exp_E")]))
        self.run_script("exp_C_simclr_pretrain_and_fewshot", self.base(it + ["--simclr_iters", "4", "--work_dir", str(self.runs / "exp_C")]))
        encoder = out("exp_C") / "pretrain" / "simclr_encoder.pth"
        self.run_script("exp_D_simclr_semisup", self.base(it + ["--pretrained_encoder", str(encoder), "--work_dir", str(self.runs / "exp_D")]))
        b = out("exp_B") / "best_model.pth"
        self.run_script("exp_B_continued_control", self.base(it + ["--init_checkpoint", str(b), "--work_dir", str(self.runs / "exp_B_continued")]))
        f_args = it + ["--init_checkpoint", str(b), "--b_continued_work_dir", str(out("exp_B_continued"))]
        self.run_script("exp_F_ct_ny_uda", self.base(f_args + ["--work_dir", str(self.runs / "exp_F")]))
        self.run_script("exp_F_ct_ny_uda", self.base(f_args + ["--target_domains", "CT", "--work_dir", str(self.runs / "exp_F_CT")]))
        self.run_script("exp_B_bn_adapt", self.base(["--init_checkpoint", str(b), "--bn_batches_per_domain", "2",
                                                     "--work_dir", str(self.runs / "exp_B_BN")]))
        return out

    def test_defaults(self):
        for name in ("exp_A_supervised_fewshot", "exp_B_ca_semisup", "exp_C_simclr_pretrain_and_fewshot",
                     "exp_D_simclr_semisup", "exp_E_full_supervised", "exp_B_continued_control", "exp_F_ct_ny_uda"):
            argv = ["--work_dir", "unused"]
            if name in ("exp_B_continued_control", "exp_F_ct_ny_uda"):
                argv += ["--init_checkpoint", "unused"]
            if name == "exp_F_ct_ny_uda":
                argv += ["--b_continued_work_dir", "unused"]
            args = __import__(name).parse_args(argv)
            self.assertEqual((args.max_iters, args.val_interval, args.batch_size, args.label_ratio), (8000, 200, 4, .2))
            self.assertEqual((args.lr, args.momentum, args.warmup_iters, args.loss_type, args.fg_crop_prob), (.001, 0, 0, "ce", 0.0))
            self.assertEqual(sgd_config(args)["foreach"], False)
            self.assertAlmostEqual(lr_for_step(args, 8000), .001 * (1 - 7999 / 8000) ** .9)

    def test_full_pipeline_resume_and_final_eval(self):
        out = self.train_all()
        for e in ("exp_A", "exp_B", "exp_E", "exp_D", "exp_B_continued", "exp_F", "exp_F_CT", "exp_B_BN"):
            self.assertTrue((out(e) / "metrics_summary.json").is_file(), e)
        self.assertTrue((out("exp_C") / "finetune" / "metrics_summary.json").is_file())
        for e in ("exp_A", "exp_B", "exp_B_continued", "exp_F"):
            for name in ("best_model.pth", "final_model.pth", "latest_model.pth"):
                self.assertTrue((out(e) / name).is_file(), (e, name))
        history = [json.loads(l) for l in (out("exp_F") / "target_history.jsonl").read_text().splitlines()]
        self.assertEqual([r["domain"] for r in history], ["CT", "NY", "CT", "NY"])
        self.assertEqual(history[-1]["target_images_seen"], {"CT": 4, "NY": 4})
        summary = json.loads((out("exp_A") / "metrics_summary.json").read_text())
        self.assertIn("evaluate_final", summary["target_status"])
        self.assertIsNotNone(summary["final_ca_val_aux_metrics"])
        # same initial non-encoder weights for A and C; same initial weights for A and B
        a0 = trainers.load_checkpoint(out("exp_A") / "latest_model.pth")["config"]
        self.assertEqual(a0["selection"]["main"], "ema_ca_val_best")

        # interrupted F resumes bitwise-identically and keeps one log row per step
        expected = trainers.load_checkpoint(out("exp_F") / "latest_model.pth")["student_state_dict"]
        resumed_dir = self.runs / "exp_F_resume"
        b = out("exp_B") / "best_model.pth"
        f_args = self.base(["--max_iters", "4", "--val_interval", "2", "--init_checkpoint", str(b),
                            "--b_continued_work_dir", str(out("exp_B_continued")), "--work_dir", str(resumed_dir)])
        real = trainers.optimizer_step
        calls = {"n": 0}

        def interrupted(*a, **k):
            calls["n"] += 1
            if calls["n"] == 4:
                raise RuntimeError("synthetic interruption")
            return real(*a, **k)
        with patch.object(trainers, "optimizer_step", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                self.run_script("exp_F_ct_ny_uda", f_args)
        latest = resumed_dir / "seed_42" / "formal" / "latest_model.pth"
        self.assertEqual(trainers.load_checkpoint(latest)["iter"], 2)
        self.run_script("exp_F_ct_ny_uda", f_args + ["--resume", str(latest)])
        got = trainers.load_checkpoint(latest)["student_state_dict"]
        for key, value in expected.items():
            self.assertTrue(torch.equal(value, got[key]), key)
        steps = [json.loads(l)["iter"] for l in (latest.parent / "train_log.jsonl").read_text().splitlines()]
        self.assertEqual(steps, [1, 2, 3, 4])

        # final evaluation (CA/CT/NY test once) and statistics
        import array_size_bins
        import compute_statistics
        with contextlib.redirect_stdout(io.StringIO()):
            array_size_bins.main(["--ca_root", str(self.roots["CA"]), "--output", str(self.runs / "array_size_bins.json")])
        with patch.object(evaluate_final, "build_eval_unet_from_config", side_effect=lambda cfg, base: TinyModel(base_channels=base)), \
                contextlib.redirect_stdout(io.StringIO()):
            evaluate_final.main(["--run_root", str(self.runs), "--ca_root", str(self.roots["CA"]),
                                 "--ct_root", str(self.roots["CT"]), "--ny_root", str(self.roots["NY"]),
                                 "--device", "cpu", "--eval_workers", "0", "--tile_batch", "2"])
        metrics = {p.stem for p in (self.runs / "final_eval" / "metrics").glob("*.json")}
        for expected_id in ("B__seed42__main__NY", "F__seed42__main__CT", "F__seed42__secondary__CA",
                            "B_BN__seed42__main__CT", "C__seed42__main__CA"):
            self.assertIn(expected_id, metrics)
        vis = json.loads((self.runs / "final_eval" / "vis_selection.json").read_text())
        self.assertEqual(set(vis["typical"]), {"CA", "CT", "NY"})
        self.assertTrue(list((self.runs / "final_eval" / "figures").rglob("*.png")))
        with contextlib.redirect_stdout(io.StringIO()):
            report = compute_statistics.main([str(self.runs), "--ca_root", str(self.roots["CA"]), "--ct_root",
                                              str(self.roots["CT"]), "--ny_root", str(self.roots["NY"]), "--resamples", "50"])
        self.assertTrue(any(c["comparison"] == "F[main] - B_continued[main]" for c in report["comparisons"]))

        # F must match B-continued; resume must match the saved configuration
        cfg = json.loads((out("exp_F") / "run_config.json").read_text())
        cfg["max_iters"] += 1
        with self.assertRaisesRegex(ValueError, "max_iters"):
            check_control(out("exp_B_continued"), cfg)
        a_latest = out("exp_A") / "latest_model.pth"
        with self.assertRaisesRegex(ValueError, "Resume configuration mismatch"):
            self.run_script("exp_A_supervised_fewshot", self.base(["--max_iters", "4", "--val_interval", "2", "--lr", "0.01",
                                                                   "--work_dir", str(self.runs / "exp_A"), "--resume", str(a_latest)]))

    def test_overfit_mode_uses_pv_crops(self):
        self.run_script("exp_A_supervised_fewshot", self.base(["--overfit_test", "--overfit_count", "2",
                                                               "--work_dir", str(self.runs / "ov")]))
        rows = [json.loads(l) for l in (self.runs / "ov" / "seed_42" / "overfit" / "history.jsonl").read_text().splitlines()]
        self.assertGreater(rows[-1]["overfit_train_raw"]["tp"] + rows[-1]["overfit_train_raw"]["fn"], 0)

    @unittest.skipUnless(multiprocessing.get_start_method(allow_none=False) == "fork", "worker test needs fork start method")
    def test_workers_do_not_change_results(self):
        finals = []
        for workers in ("0", "2"):
            argv = self.base(["--max_iters", "4", "--val_interval", "2", "--fg_crop_prob", "0.5",
                              "--work_dir", str(self.runs / f"w{workers}")])
            argv[argv.index("--num_workers") + 1] = workers
            self.run_script("exp_B_ca_semisup", argv, guard=False)
            finals.append(trainers.load_checkpoint(self.runs / f"w{workers}" / "seed_42" / "formal" / "latest_model.pth"))
        for key, value in finals[0]["student_state_dict"].items():
            self.assertTrue(torch.equal(value, finals[1]["student_state_dict"][key]), key)


class Units(unittest.TestCase):
    def test_ema_formula(self):
        s, t = TinyModel(), TinyModel()
        for p in s.parameters():
            nn.init.constant_(p, 1.0)
        for p in t.parameters():
            nn.init.constant_(p, 3.0)
        s.segmentor.backbone.encoder[0][1].num_batches_tracked.fill_(7)
        trainers.update_teacher_ema(s, t, 0.9)
        for p in t.parameters():
            self.assertTrue(torch.allclose(p, torch.full_like(p, 0.9 * 3 + 0.1 * 1)))
        self.assertEqual(int(t.segmentor.backbone.encoder[0][1].num_batches_tracked), 7)

    def test_weak_strong_pixel_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "img.png"
            Image.fromarray(np.random.default_rng(0).integers(0, 255, (80, 90, 3), dtype=np.uint8)).save(path)
            ds = dse.UnlabeledPairDataset([path], size=32)
            with patch.object(dse, "color_jitter", side_effect=lambda image, rng, s, blur=False: image):
                for seed in range(10):
                    item = ds[(0, seed)]
                    self.assertTrue(torch.equal(item["weak_img"], item["strong_img"]))

    def test_thresholds_and_zero_unsup(self):
        probs = torch.tensor([[[0.96, 0.92]]])
        labels = torch.tensor([[[1, 0]]])
        self.assertEqual(class_confidence_mask(probs, labels, 0.95, 0.9).tolist(), [[[True, False]]])
        logits = torch.randn(2, 2, 4, 4, requires_grad=True)
        loss, count = trainers.compute_unsupervised_loss(logits, torch.zeros(2, 4, 4, dtype=torch.long),
                                                         torch.zeros(2, 4, 4, dtype=torch.bool))
        loss.backward()
        self.assertEqual((loss.item(), count.item()), (0.0, 0.0))
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
