"""Offline planning controls; all metrics and manifests in these tests synthetic."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contracts.m3 import ContractError, file_sha256, load_json
from src.experiments.m4 import calibrate_quality, estimate_calls, plan_report, select_dev_condition, snapshot, validate_plan


class M4PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = load_json(ROOT / "experiments/m4/plan.json")
        self.conditions = load_json(ROOT / "experiments/m4/conditions.json")

    def test_defaults_are_valid_but_not_frozen_or_formally_ready(self):
        result = plan_report(self.plan, self.conditions)
        self.assertTrue(result["structurally_valid"])
        self.assertFalse(result["settings_complete"])
        self.assertFalse(result["formal_run_ready"])
        self.assertIn("adaptive.brightness_threshold", {x["field"] for x in result["pending_settings"]})

    def test_exp1_need_not_wait_for_later_experiment_settings(self):
        self.plan["generation"]["model"] = None
        fields = {x["field"] for x in plan_report(self.plan, self.conditions, ["exp1"])["pending_settings"]}
        self.assertNotIn("adaptive.brightness_threshold", fields)
        self.assertNotIn("cross_domain.source_domain", fields)
        self.assertIn("generation.model", fields)

    def test_condition_image_history_and_source_confounds_rejected(self):
        for key, value in (("uses_image", True), ("history_strategy", "full"), ("evidence_mode", "fusion_fixed")):
            with self.subTest(key=key):
                conditions = copy.deepcopy(self.conditions)
                conditions["conditions"][0][key] = value
                with self.assertRaises(ContractError):
                    validate_plan(self.plan, conditions)

    def test_budget_difference_and_credentials_rejected(self):
        self.plan["retrieval"]["adaptive_allocation"]["web"] += 1
        with self.assertRaises(ContractError):
            validate_plan(self.plan, self.conditions)
        self.setUp()
        self.plan["generation"]["api_key"] = "synthetic-never-real"
        with self.assertRaises(ContractError):
            validate_plan(self.plan, self.conditions)

    def test_workload_counts_reuse_and_summary_calls(self):
        result = estimate_calls(self.plan)
        self.assertEqual(1970, result["total_excluding_exp5_dev_retries_and_judge"])
        self.assertEqual(120, result["generation_calls"]["exp2_summaries"])
        self.assertEqual(500, result["generation_calls"]["exp4_new_if_clean_reused"])
        self.assertEqual(300, result["generation_calls"]["exp6_new_upper_bound"])
        self.assertFalse(estimate_calls(self.plan, turns=140)["turn_count_is_estimate"])

    def test_reduced_workload_keeps_all_six_variants(self):
        self.plan["active_scale"] = "reduced"
        result = estimate_calls(self.plan)
        self.assertEqual(200, result["generation_calls"]["exp4_new_if_clean_reused"])
        self.assertEqual(120, result["generation_calls"]["exp6_new_upper_bound"])

    def test_partial_or_duplicate_robustness_variants_rejected(self):
        for experiment in ("exp4", "exp6"):
            for mutation in ("missing", "duplicate"):
                with self.subTest(experiment=experiment, mutation=mutation):
                    plan = copy.deepcopy(self.plan)
                    variants = next(e["variants"] for e in plan["experiments"] if e["experiment_id"] == experiment)
                    if mutation == "missing":
                        variants.remove("blur_strong")
                    else:
                        variants.append("blur_strong")
                    with self.assertRaises(ContractError):
                        validate_plan(plan, self.conditions)

    def quality_rows(self):
        return [{"split": "dev", "image_variant": "clean", "manifest_sha256": "a" * 64,
                 "image_sha256": str(index) * 64, "status": "ok", "brightness": index * 10,
                 "sharpness": index * 100} for index in range(1, 6)]

    def test_quantile_is_deterministic_and_deduplicates_images(self):
        rows = self.quality_rows()
        first = calibrate_quality(rows, manifest_sha256="a" * 64)
        second = calibrate_quality(list(reversed(rows)) + [rows[0]], manifest_sha256="a" * 64)
        self.assertEqual(first, second)
        self.assertEqual(18.0, first["brightness_threshold"])
        self.assertEqual(180.0, first["sharpness_threshold"])

    def test_quality_rejects_eval_perturbed_nan_and_conflicting_same_image(self):
        for key, value in (("split", "eval"), ("image_variant", "blur"), ("brightness", float("nan")), ("status", "failed")):
            with self.subTest(key=key):
                rows = self.quality_rows()
                rows[0][key] = value
                with self.assertRaises(ContractError):
                    calibrate_quality(rows, manifest_sha256="a" * 64)
        rows = self.quality_rows()
        rows.append({**rows[0], "sharpness": 999})
        with self.assertRaises(ContractError):
            calibrate_quality(rows, manifest_sha256="a" * 64)

    def score_rows(self):
        return [{"interaction_id": str(i), "condition_id": condition, "split": "dev", "domain": "synthetic_domain",
                 "manifest_sha256": "b" * 64, "status": "ok", "verdict": "CORRECT" if i == 0 else "MISSING"}
                for condition in ("vision_web_none", "vision_fusion_none") for i in range(3)]

    def test_domain_tie_rule_and_wrong_answer_penalty(self):
        rows = self.score_rows()
        self.assertEqual("vision_web_none", select_dev_condition(rows, expected_ids=["0", "1", "2"])["selected_condition_id"])
        rows[-1]["verdict"] = "CORRECT"
        self.assertEqual("vision_fusion_none", select_dev_condition(rows, expected_ids=["0", "1", "2"])["selected_condition_id"])
        rows[-2]["verdict"] = "WRONG"
        self.assertEqual("vision_web_none", select_dev_condition(rows, expected_ids=["0", "1", "2"])["selected_condition_id"])

    def test_domain_selection_rejects_missing_technical_or_test_scores(self):
        for change in ("missing", "technical", "test", "mixed_domain"):
            rows = self.score_rows()
            if change == "missing":
                rows.pop()
            elif change == "technical":
                rows[0]["status"] = "failed"
            elif change == "test":
                rows[0]["split"] = "target_test"
            else:
                rows[0]["domain"] = "another"
            with self.subTest(change=change), self.assertRaises(ContractError):
                select_dev_condition(rows, expected_ids=["0", "1", "2"])

    def test_snapshot_cannot_freeze_pending_plan(self):
        with self.assertRaises(ContractError):
            snapshot(ROOT / "experiments/m4/plan.json", ROOT / "experiments/m4/conditions.json", {}, ["exp1"])

    def write_snapshot_inputs(self, directory):
        self.plan["generation"].update(provider="test", model="test-vision", endpoint="https://example.invalid", vision_verified=True)
        self.plan["evaluation"].update(judge_provider="test", judge_model="test-judge", judge_config_sha256="c" * 64)
        self.plan["adaptive"].update(brightness_threshold=20, sharpness_threshold=30, quality_dev_manifest_sha256="d" * 64)
        self.plan["cross_domain"].update(source_domain="source", target_domain="target")
        def manifest(role, split, domain, image_hash):
            path = directory / (role + ".json")
            value = {"schema_version": "m4.v1", "classification": "official", "dataset_id": "test-only",
                     "revision": "e" * 40, "samples": [{"interaction_id": role, "session_id": role,
                     "turn_index": 0, "split": split, "domain": domain,
                     "images": {"clean": {"image_sha256": image_hash}}}]}
            path.write_text(json.dumps(value), encoding="utf-8")
            return path
        manifests = {"robust_eval": manifest("robust_eval", "eval", "target", "1" * 64),
                     "quality_dev": manifest("quality_dev", "dev", "source", "2" * 64)}
        plan_path = directory / "plan.json"
        plan_path.write_text(json.dumps(self.plan), encoding="utf-8")
        return plan_path, manifests

    def test_snapshot_binds_actual_quality_dev_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path, manifests = self.write_snapshot_inputs(directory)
            with self.assertRaisesRegex(ContractError, "different dev manifest"):
                snapshot(path, ROOT / "experiments/m4/conditions.json", manifests, ["exp6"])
            self.plan["adaptive"]["quality_dev_manifest_sha256"] = file_sha256(manifests["quality_dev"])
            path.write_text(json.dumps(self.plan), encoding="utf-8")
            result = snapshot(path, ROOT / "experiments/m4/conditions.json", manifests, ["exp6"])
            self.assertTrue(result["configuration_frozen"])
            self.assertFalse(result["data_and_run_acceptance_complete"])

    def test_exp1_generation_snapshot_binds_inputs_while_judge_is_pending(self):
        conditions_path = ROOT / "experiments/m4/conditions.json"
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path, manifests = self.write_snapshot_inputs(directory)
            self.plan["evaluation"]["judge_config_sha256"] = None
            path.write_text(json.dumps(self.plan), encoding="utf-8")
            roles = {"single_eval": manifests["robust_eval"]}
            inputs = {name: directory / (name + ".jsonl") for name in ("questions", "evidence")}
            for name, source in inputs.items():
                source.write_text(json.dumps({"fixture": name}) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ContractError, "Settings are pending"):
                snapshot(path, conditions_path, roles, ["exp1"])
            result = snapshot(path, conditions_path, roles, ["exp1"], generation_inputs=inputs)
            self.assertEqual("generation_snapshot", result["record_type"])
            self.assertTrue(result["generation_frozen"])
            self.assertFalse(result["configuration_frozen"])
            self.assertEqual({name: file_sha256(source) for name, source in inputs.items()},
                             result["generation_inputs"])

    def test_validation_task1_binds_exact_subset_and_rejects_public_test(self):
        settings = ROOT / "experiments/m4/validation_task1"
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            _, fixtures = self.write_snapshot_inputs(directory)
            manifest = fixtures["robust_eval"]
            value = load_json(manifest)
            value["dataset_id"] = "crag-mm-2025/crag-mm-single-turn-public"
            plan = load_json(settings / "plan.json")
            plan_path = directory / "validation.json"
            roles = {"single_eval": manifest}

            def freeze():
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                return snapshot(plan_path, settings / "conditions.json", roles, ["validation_task1"])

            manifest.write_text(json.dumps(value), encoding="utf-8")
            plan["validation_subset_manifest_sha256"] = file_sha256(manifest)
            self.assertEqual(1, freeze()["manifests"]["single_eval"]["samples"])
            manifest.write_text(json.dumps(value) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "same frozen course single_eval manifest"):
                freeze()
            value["source_split"] = "public_test"
            manifest.write_text(json.dumps(value), encoding="utf-8")
            plan["validation_subset_manifest_sha256"] = file_sha256(manifest)
            with self.assertRaisesRegex(ContractError, "same frozen course single_eval manifest"):
                freeze()

    def test_exp3_new_generation_does_not_require_exp2_history_settings(self):
        conditions_path = ROOT / "experiments/m4/conditions.json"
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path, manifests = self.write_snapshot_inputs(directory)
            self.plan["history"].update(max_input_tokens=None, token_counter_id=None)
            self.plan["evaluation"]["judge_config_sha256"] = None
            path.write_text(json.dumps(self.plan), encoding="utf-8")
            roles = {"multi_eval": manifests["robust_eval"]}
            inputs = {name: directory / (name + ".jsonl") for name in ("questions", "evidence")}
            for source in inputs.values():
                source.write_text("{}\n", encoding="utf-8")

            with self.assertRaisesRegex(ContractError, "Settings are pending"):
                snapshot(path, conditions_path, roles, ["exp2"], generation_inputs=inputs)
            result = snapshot(path, conditions_path, roles, ["exp3"], generation_inputs=inputs)
            self.assertEqual(["exp3"], result["selected_experiments"])
            self.assertTrue(result["generation_frozen"])

    def test_snapshot_rejects_wrong_role_split_and_image_leakage(self):
        for mutation in ("wrong_split", "overlap"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as folder:
                path, manifests = self.write_snapshot_inputs(Path(folder))
                manifest = load_json(manifests["quality_dev"])
                if mutation == "wrong_split":
                    manifest["samples"][0]["split"] = "eval"
                else:
                    manifest["samples"][0]["images"]["clean"]["image_sha256"] = "1" * 64
                manifests["quality_dev"].write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ContractError):
                    snapshot(path, ROOT / "experiments/m4/conditions.json", manifests, ["exp6"])

    def test_cli_reports_pending_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "report.json"
            args = [sys.executable, "-X", "utf8", str(ROOT / "scripts/m4_plan.py"), "check", "--output", str(output)]
            first = subprocess.run(args, capture_output=True, encoding="utf-8")
            self.assertEqual(0, first.returncode, first.stderr)
            self.assertFalse(json.loads(output.read_text(encoding="utf-8"))["settings_complete"])
            original = output.read_bytes()
            second = subprocess.run(args, capture_output=True, encoding="utf-8")
            self.assertEqual(1, second.returncode)
            self.assertEqual(original, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
