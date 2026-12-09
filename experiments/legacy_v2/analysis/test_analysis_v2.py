"""Synthetic tests for v2 training-revision support in the analysis package.

Run from this folder:  python -m unittest test_analysis_v2 -v
All fixtures are synthetic and live in temporary directories; never report them as results.
"""

from __future__ import annotations

from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

from analysis_core import (
    EXPECTED_COMMON_HASHES,
    EXPECTED_SCHEDULER_CONFIG_V2,
    EXPECTED_SGD_CONFIG_V2,
    V1_TRAINING_SPEC,
    V2_TRAINING_SPEC,
    evaluate_pair_eligibility,
    infer_run_mode,
    load_config,
)
import build_report_assets
import collect_results
from test_analysis import (
    _create_synthetic_dataset,
    _populate_synthetic_formal_runs,
    _write_json,
    _write_jsonl,
    _write_synthetic_ckpt_placeholder,
)

MT = {"B", "B-continued", "D", "F"}
CONT = {"B-continued", "F"}


def _v2_fields(exp: str, lr: float = 0.01) -> dict:
    v2 = {
        "training_spec": V2_TRAINING_SPEC,
        "norm_type": "BN",
        "gn_groups": None,
        "loss": {
            "type": "ce_dice",
            "dice_weight": 1.0,
            "dice": "soft Dice on building class, batch-level, ignore 255",
            "ce_class_weights": None,
            "aux_weight": 0.4,
        },
        "grad_clip_norm": 5.0,
    }
    fields: dict = {
        "training_spec": V2_TRAINING_SPEC,
        "lr": lr,
        "batch_size": 8,
        "optimizer_config": dict(EXPECTED_SGD_CONFIG_V2, lr=lr),
        "scheduler_config": dict(EXPECTED_SCHEDULER_CONFIG_V2),
        "momentum": 0.9,
        "warmup_iters": 500,
        "norm_type": "BN",
        "loss_type": "ce_dice",
        "tuning_run": False,
    }
    if exp in CONT:
        fields["scheduler_config"]["reset_stage_step"] = True
    if exp in MT:
        start = 0 if exp in CONT else 1500
        ramp = 1000 if exp in CONT else 1500
        fields.update({"conf_thresh_building": 0.8, "unsup_start_iter": start, "rampup_iters": ramp})
        v2["mean_teacher"] = {
            "conf_thresh_background": 0.95,
            "conf_thresh_building": 0.8,
            "unsup_weight": 1.0,
            "unsup_start_iter": start,
            "rampup_iters": ramp,
            "rampup_type": "linear_after_unsup_start",
            "ema_decay": 0.99,
        }
    fields["v2_training"] = v2
    return fields


def _convert_to_v2(work_root: Path, created: dict, retag: bool = False, lr: float = 0.01) -> None:
    """Rewrite synthetic v1 runs as v2 runs (optionally with new checkpoint bytes)."""
    new_b: dict[int, str] = {}
    if retag:
        for (exp, seed), info in created.items():
            info["ckpt_sha"] = _write_synthetic_ckpt_placeholder(Path(info["ckpt_path"]), f"v2_{exp}_{seed}")
            if exp == "B":
                new_b[seed] = info["ckpt_sha"]
        tw = work_root / "exp_F" / "three_way_comparison" / "three_way_comparison_summary.json"
        if tw.exists():
            os.remove(tw)
    for (exp, seed), info in created.items():
        seg = Path(info["seg_dir"])
        cfg = json.loads((seg / "run_config.json").read_text(encoding="utf-8"))
        cfg.update(_v2_fields(exp, lr))
        if retag and exp in CONT:
            cfg["init_checkpoint_sha256"] = new_b[seed]
        _write_json(seg / "run_config.json", cfg)
        summ = json.loads((seg / "metrics_summary.json").read_text(encoding="utf-8"))
        summ["config"] = cfg
        if retag and exp in CONT:
            summ["init_checkpoint_sha256"] = new_b[seed]
        if retag and exp == "F":
            fe = summ["final_eval_only_summary"]
            fe["evaluated_checkpoint_sha256"] = info["ckpt_sha"]
            _write_json(seg / "final_evaluation" / "final_eval_summary.json", fe)
        _write_json(seg / "metrics_summary.json", summ)
        hist_path = seg / "history.jsonl"
        rows = [json.loads(x) for x in hist_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            r["lr"] = r.get("lr", 0.005)
            r["grad_norm"] = 1.25
            if exp in MT:
                r["pseudo_label_alert"] = False
        _write_jsonl(hist_path, rows)


class AnalysisV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="synth_analysis_v2_")
        self.tmp = Path(self._tmp.name)
        self.vegas = self.tmp / "vegas"
        self.nc = self.tmp / "nc"
        self.split_sha = _create_synthetic_dataset(self.vegas, nc=False)
        _create_synthetic_dataset(self.nc, nc=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _cfg(self, roots, out="out", **audit):
        overrides = {
            "paths": {
                "result_roots": [str(r) for r in roots],
                "vegas_root": str(self.vegas),
                "nc_root": str(self.nc),
                "output_dir": str(self.tmp / out),
            }
        }
        if audit:
            overrides["collection_and_audit"] = audit
        return load_config(None, overrides=overrides)

    def _v2_root(self, name="v2", retag=False, lr=0.01):
        root = self.tmp / name
        created = _populate_synthetic_formal_runs(root, split_sha=self.split_sha)
        _convert_to_v2(root, created, retag=retag, lr=lr)
        return root, created

    def test_pure_v2_runs_are_published_with_v2_expectations(self) -> None:
        root, created = self._v2_root()
        bundle = collect_results.collect_results(self._cfg([root]))
        runs = bundle["normalized_runs"]["runs"]
        self.assertEqual(bundle["normalized_runs"]["publication_training_spec"], V2_TRAINING_SPEC)
        included = [r for r in runs if r["publication_included"]]
        self.assertEqual(len(included), len(created), [r["exclusion_reasons"] for r in runs if not r["publication_included"]])
        f42 = next(r for r in runs if r["experiment"] == "F" and r["seed"] == 42)
        self.assertEqual(f42["training_spec"], V2_TRAINING_SPEC)
        self.assertEqual(f42["v2_training"]["loss"]["type"], "ce_dice")
        self.assertEqual(f42["mean_teacher_config"]["unsup_start_iter"], 0)
        self.assertEqual(f42["history"][-1]["grad_norm"], 1.25)
        self.assertIs(f42["history"][-1]["pseudo_label_alert"], False)
        rows = {(r["experiment"], r["seed"]): r for r in bundle["run_audit_rows"]}
        self.assertEqual(rows[("B", 42)]["momentum"], 0.9)
        self.assertEqual(rows[("B", 42)]["loss_type"], "ce_dice")
        self.assertEqual(rows[("B", 42)]["unsup_start_iter"], 1500)
        self.assertEqual(rows[("A", 42)]["training_spec"], V2_TRAINING_SPEC)

    def test_v1_behaviour_unchanged_for_pure_v1_roots(self) -> None:
        root = self.tmp / "v1"
        created = _populate_synthetic_formal_runs(root, split_sha=self.split_sha)
        bundle = collect_results.collect_results(self._cfg([root]))
        self.assertEqual(bundle["normalized_runs"]["publication_training_spec"], V1_TRAINING_SPEC)
        self.assertEqual(sum(r["publication_included"] for r in bundle["normalized_runs"]["runs"]), len(created))
        a42 = next(r for r in bundle["run_audit_rows"] if r["experiment"] == "A" and r["seed"] == 42)
        self.assertEqual(a42["training_spec"], V1_TRAINING_SPEC)
        self.assertEqual(a42["loss_type"], "ce")

    def test_mixed_roots_auto_publishes_v2_only(self) -> None:
        v1 = self.tmp / "v1"
        _populate_synthetic_formal_runs(v1, split_sha=self.split_sha)
        v2, created = self._v2_root(retag=True)
        bundle = collect_results.collect_results(self._cfg([v1, v2]))
        runs = bundle["normalized_runs"]["runs"]
        self.assertEqual(bundle["source_inventory"]["observed_training_specs"], [V1_TRAINING_SPEC, V2_TRAINING_SPEC])
        included = [r for r in runs if r["publication_included"]]
        self.assertEqual(len(included), len(created))
        self.assertTrue(all(r["training_spec"] == V2_TRAINING_SPEC for r in included))
        v1_runs = [r for r in runs if r.get("training_spec") is None]
        self.assertTrue(v1_runs)
        for r in v1_runs:
            self.assertIn(f"training_spec_mismatch:expected={V2_TRAINING_SPEC}:actual=v1", r["exclusion_reasons"])
            self.assertNotIn("multiple_conflicting_formal_runs_for_same_experiment_seed", r["exclusion_reasons"])

    def test_forced_v1_excludes_v2_runs(self) -> None:
        root, _ = self._v2_root()
        bundle = collect_results.collect_results(self._cfg([root], publication_training_spec="v1"))
        runs = bundle["normalized_runs"]["runs"]
        self.assertFalse(any(r["publication_included"] for r in runs))
        self.assertTrue(all(
            f"training_spec_mismatch:expected=v1:actual={V2_TRAINING_SPEC}" in r["exclusion_reasons"] for r in runs
        ))

    def test_v2_learning_rate_must_match_configured_expectation(self) -> None:
        root, created = self._v2_root(lr=0.03)
        runs = collect_results.collect_results(self._cfg([root]))["normalized_runs"]["runs"]
        self.assertFalse(any(r["publication_included"] for r in runs))
        self.assertTrue(any("optimizer_mismatch:lr" in x for x in runs[0]["exclusion_reasons"]))
        cfg = self._cfg([root])
        cfg["expected_protocol_v2"]["optimizer"]["lr"] = 0.03
        runs = collect_results.collect_results(cfg)["normalized_runs"]["runs"]
        self.assertEqual(sum(r["publication_included"] for r in runs), len(created))

    def test_tuning_runs_are_recognized_and_excluded(self) -> None:
        self.assertEqual(infer_run_mode({"mode": "tuning"}, None)[0], "tuning")
        self.assertEqual(
            infer_run_mode({"config": {"smoke_test": False, "overfit_test": False, "tuning_run": True}}, None)[0],
            "tuning",
        )
        self.assertEqual(infer_run_mode(None, None, path_hint="/w/exp_A/seed_42/tuning")[0], "tuning")
        root = self.tmp / "tune"
        created = _populate_synthetic_formal_runs(root, split_sha=self.split_sha)
        _convert_to_v2(root, created)
        a_dir = Path(created[("A", 42)]["seg_dir"])
        summ = json.loads((a_dir / "metrics_summary.json").read_text(encoding="utf-8"))
        summ["mode"] = "tuning"
        summ["config"]["tuning_run"] = True
        _write_json(a_dir / "metrics_summary.json", summ)
        runs = collect_results.collect_results(self._cfg([root]))["normalized_runs"]["runs"]
        a42 = next(r for r in runs if r["experiment"] == "A" and r["seed"] == 42)
        self.assertEqual(a42["mode"], "tuning")
        self.assertFalse(a42["publication_included"])

    def test_pair_eligibility_requires_matching_v2_settings(self) -> None:
        root, _ = self._v2_root()
        cfg = self._cfg([root])
        runs = collect_results.collect_results(cfg)["normalized_runs"]["runs"]
        cfg = deepcopy(cfg)
        cfg["collection_and_audit"]["resolved_publication_training_spec"] = V2_TRAINING_SPEC
        get = lambda e: next(r for r in runs if r["experiment"] == e and r["seed"] == 42)  # noqa: E731
        spec = next(c for c in cfg["collection_and_audit"]["paired_comparisons"] if c["comparison_id"] == "F_minus_B-continued")
        base = evaluate_pair_eligibility(get("F"), get("B-continued"), spec, "nc_charlotte", cfg)
        self.assertEqual(base["status"], "eligible", base["reasons"])

        f_loss = deepcopy(get("F"))
        f_loss["v2_training"]["loss"]["type"] = "ce"
        res = evaluate_pair_eligibility(f_loss, get("B-continued"), spec, "nc_charlotte", cfg)
        self.assertEqual(res["status"], "ineligible")
        self.assertTrue(any(r.startswith("v2_training_mismatch:loss") for r in res["reasons"]))

        f_start = deepcopy(get("F"))
        f_start["mean_teacher_config"]["unsup_start_iter"] = 500
        res = evaluate_pair_eligibility(f_start, get("B-continued"), spec, "nc_charlotte", cfg)
        self.assertTrue(any(r.startswith("mean_teacher_param_mismatch:unsup_start_iter") for r in res["reasons"]))

        b_v1 = deepcopy(get("B-continued"))
        b_v1["training_spec"] = None
        res = evaluate_pair_eligibility(get("F"), b_v1, spec, "nc_charlotte", cfg)
        self.assertTrue(any(r.startswith("training_spec_mismatch") for r in res["reasons"]))

        spec_ba = next(c for c in cfg["collection_and_audit"]["paired_comparisons"] if c["comparison_id"] == "B_minus_A")
        res = evaluate_pair_eligibility(get("B"), get("A"), spec_ba, "nc_charlotte", cfg)
        self.assertEqual(res["status"], "eligible", res["reasons"])

    def test_end_to_end_v2_pipeline_and_report_text(self) -> None:
        root, _ = self._v2_root()
        out = self.tmp / "e2e_v2"
        build_report_assets.main([
            "all", "--result_roots", str(root), "--vegas_root", str(self.vegas),
            "--nc_root", str(self.nc), "--output_dir", str(out),
        ])
        stats = json.loads((out / "statistics_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(stats["publication_training_spec"], V2_TRAINING_SPEC)
        self.assertGreater(stats["publication_included_runs"], 0)
        notes = (out / "evidence_notes.md").read_text(encoding="utf-8")
        self.assertIn("v2 training revision", notes)
        self.assertIn("conf_thresh_building", notes)
        self.assertNotIn("2026-12-03 SGD Specification", notes)
        with (out / "run_audit.csv").open(encoding="utf-8") as f:
            header = next(csv.reader(f))
        for col in ("training_spec", "momentum", "warmup_iters", "loss_type", "grad_clip_norm", "unsup_start_iter"):
            self.assertIn(col, header)
        with (out / "comparability_audit.csv").open(encoding="utf-8") as f:
            statuses = {row["comparison_id"]: row for row in csv.DictReader(f) if row["dataset_cohort"] == "nc_charlotte" and row["seed"] == "42"}
        self.assertEqual(statuses["F_minus_B-continued"]["eligibility_status"], "eligible", statuses["F_minus_B-continued"]["reasons"])

    def test_evaluate_runtime_profile_for_v2_package(self) -> None:
        import evaluate_checkpoints

        pkg_root = Path(__file__).resolve().parents[1]
        self.assertTrue((pkg_root / "common" / "v2_training.py").is_file())
        info = evaluate_checkpoints.verify_runtime_directory("A", pkg_root)
        self.assertEqual(info["runtime_profile"], "v2_runtime")
        self.assertTrue(info["verified"])
        self.assertEqual(
            set(info["files"]), set(EXPECTED_COMMON_HASHES["v2_runtime"]["files"])
        )
        info_bc = evaluate_checkpoints.verify_runtime_directory("F", pkg_root, runtime_profile="BC_DE_F_runtime")
        self.assertEqual(info_bc["runtime_profile"], "BC_DE_F_runtime")
        bad = self.tmp / "rt_bad"
        (bad / "common").mkdir(parents=True)
        for rel in EXPECTED_COMMON_HASHES["v2_runtime"]["files"]:
            (bad / rel).write_text("# wrong\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            evaluate_checkpoints.verify_runtime_directory("B", bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
