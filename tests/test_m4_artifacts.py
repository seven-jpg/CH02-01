"""Tampering and handoff controls, synthetic only; no network/API/index."""
import copy
from contextlib import redirect_stdout
import io
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contracts.m4 import ContractError, config_sha256, file_sha256, request_sha256, safe_image_path, render_user_prompt

spec = importlib.util.spec_from_file_location("check_m4_artifacts", ROOT / "scripts/check_m4_artifacts.py")
checker_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker_module)


class M4ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="m4-contract-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        runpy.run_path(str(ROOT / "fixtures/synthetic/m4/build_fixture.py"))["build"](self.root)

    def read(self, name):
        return [json.loads(s) for s in (self.root / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]

    def write(self, name, rows):
        (self.root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_check(self, full=True, extra=()):
        argv = ["--manifest", str(self.root / "manifest.json"), "--questions", str(self.root / "questions.jsonl"),
                "--conditions", str(self.root / "conditions.json"), "--image-root", str(self.root)]
        if full:
            for kind in ("answers", "evidence", "requests", "predictions", "scores"):
                argv.extend(["--" + kind, str(self.root / f"{kind}.jsonl")])
        check = checker_module.Checker(checker_module.parser().parse_args([*argv, *extra]))
        code = check.run()
        return code, check.report

    def reject(self, code_fragment):
        code, report = self.run_check()
        self.assertEqual(1, code, report)
        self.assertIn(code_fragment, str(report["errors"]))

    def test_complete_synthetic_is_valid_but_never_formal(self):
        code, report = self.run_check()
        self.assertEqual(0, code, report)
        self.assertFalse(report["formal_ready"])
        self.assertEqual([], report["missing_stages"])
        self.assertEqual(8, report["counts"]["predictions"]["rows"])

    def test_report_cannot_overwrite_input_or_existing_result(self):
        manifest = self.root / "manifest.json"
        original = manifest.read_bytes()
        args = ["--manifest", str(manifest), "--questions", str(self.root / "questions.jsonl"),
                "--conditions", str(self.root / "conditions.json"), "--image-root", str(self.root),
                "--report", str(manifest)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(1, checker_module.main(args))
        self.assertEqual(original, manifest.read_bytes())
        args[-1] = str(self.root / "report.json")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(0, checker_module.main(args))
            saved = Path(args[-1]).read_bytes()
            self.assertEqual(1, checker_module.main(args))
        self.assertEqual(saved, Path(args[-1]).read_bytes())

    def test_data_only_discloses_missing_stages(self):
        code, report = self.run_check(full=False)
        self.assertEqual(0, code, report)
        self.assertIn("predictions", report["missing_stages"])
        self.assertFalse(report["formal_ready"])
        code, report = self.run_check(full=False, extra=["--require-complete"])
        self.assertEqual(1, code)

    def six_variant_manifest(self):
        """Synthetic byte/path fixtures only, not actual image perturbations."""
        variants = ("clean", "blur", "blur_strong", "low_light", "low_light_strong", "occlusion")
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        original = (self.root / "images/fixture.png").read_bytes()
        for variant in variants[1:]:
            image = self.root / "images" / f"{variant}.png"
            image.write_bytes(original)
            for sample in manifest["samples"]:
                sample["images"][variant] = {
                    "image_path": f"images/{variant}.png",
                    "image_sha256": file_sha256(image),
                }
        self.save_data_manifest(manifest)
        return manifest, variants

    def save_data_manifest(self, manifest):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        questions = self.read("questions")
        for row in questions:
            row["manifest_sha256"] = file_sha256(path)
        self.write("questions", questions)

    def test_strong_variants_are_accepted_by_cli(self):
        self.six_variant_manifest()
        for variant in ("blur_strong", "low_light_strong"):
            with self.subTest(variant=variant):
                code, report = self.run_check(full=False, extra=[
                    "--condition", "vision_web_none", "--variant", variant])
                self.assertEqual(0, code, report)
                self.assertEqual(2, report["counts"]["data"]["expected_condition_rows"])

    def test_six_variant_data_handoff_counts_all_conditions(self):
        _, variants = self.six_variant_manifest()
        extra = ["--condition", "vision_web_none", "--condition", "vision_fusion_none"]
        for variant in variants:
            extra.extend(["--variant", variant])
        code, report = self.run_check(full=False, extra=extra)
        self.assertEqual(0, code, report)
        self.assertEqual(24, report["counts"]["data"]["expected_condition_rows"])
        self.assertIn("predictions", report["missing_stages"])
        self.assertFalse(report["formal_ready"])

    def test_final_visual_web_candidates_can_change_by_image_variant(self):
        manifest, _ = self.six_variant_manifest()
        manifest_hash = file_sha256(self.root / "manifest.json")
        image_hash = manifest["samples"][0]["images"]["clean"]["image_sha256"]
        plan = json.loads((ROOT / "experiments/m4/plan.json").read_text(encoding="utf-8"))
        plan["retrieval"].update(pipeline="champion_inspired_v1", web_top_k=3)
        plan_path = self.root / "plan_final.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        evidence = []
        for row in self.read("evidence"):
            if row["condition_id"] != "vision_web_none":
                continue
            for variant in ("clean", "blur"):
                item = copy.deepcopy(row)
                item.update(
                    manifest_sha256=manifest_hash,
                    image_variant=variant,
                    web_query_scope="image",
                    web_query_image_sha256=image_hash,
                    search_queries=[{"kind": "original", "text": row["query"], "status": "ok", "hits": 1}],
                )
                item["candidates"]["image"] = []
                item["candidates"]["web"][0]["doc_id"] = f"web-{variant}"
                item["selected"] = item["candidates"]["web"]
                evidence.append(item)
        self.write("evidence", evidence)
        args = [
            "--condition", "vision_web_none", "--variant", "clean", "--variant", "blur",
            "--evidence", str(self.root / "evidence.jsonl"),
        ]
        code, report = self.run_check(full=False, extra=[*args, "--plan", str(plan_path)])
        self.assertEqual(0, code, report)
        evidence[0]["web_query_image_sha256"] = None
        self.write("evidence", evidence)
        code, report = self.run_check(full=False, extra=[*args, "--plan", str(plan_path)])
        self.assertEqual(1, code, report)
        self.assertIn("Web query scope does not match the image variant", str(report["errors"]))

    def test_explicit_six_variant_scope_rejects_missing_strong_image(self):
        original, variants = self.six_variant_manifest()
        extra = ["--condition", "vision_web_none"]
        for variant in variants:
            extra.extend(["--variant", variant])
        for missing in ("blur_strong", "low_light_strong"):
            with self.subTest(missing=missing):
                manifest = copy.deepcopy(original)
                del manifest["samples"][-1]["images"][missing]
                self.save_data_manifest(manifest)
                code, report = self.run_check(full=False, extra=extra)
                self.assertEqual(1, code, report)
                self.assertIn("Selected variant missing", str(report["errors"]))

    def test_strong_variant_image_hash_must_match_actual_file(self):
        self.six_variant_manifest()
        for variant in ("blur_strong", "low_light_strong"):
            with self.subTest(variant=variant):
                image = self.root / "images" / f"{variant}.png"
                original = image.read_bytes()
                image.write_bytes(b"altered synthetic strong-variant image")
                code, report = self.run_check(full=False, extra=[
                    "--condition", "vision_web_none", "--variant", variant])
                self.assertEqual(1, code, report)
                self.assertIn("Image bytes", str(report["errors"]))
                image.write_bytes(original)

    def test_synthetic_cannot_pass_complete_acceptance(self):
        self.assertEqual(1, self.run_check(extra=["--require-complete"])[0])

    def test_true_image_bytes_are_checked(self):
        (self.root / "images/fixture.png").write_bytes(b"altered")
        self.reject("Image bytes")

    def test_portable_paths_block_windows_drive_and_traversal(self):
        for path in ("../escape.png", "D:/escape.png", "D:escape.png", "/etc/passwd", "images\\fixture.png"):
            with self.subTest(path=path), self.assertRaises(ContractError):
                safe_image_path(self.root, path)

    def test_reference_answer_leakage_rejected(self):
        rows = self.read("questions")
        rows[0]["reference_answer"] = "leaked"
        self.write("questions", rows)
        self.reject("reference-answer")

    def test_nested_generic_answer_field_in_model_input_is_rejected(self):
        rows = self.read("evidence")
        rows[0]["private_metadata"] = {"answer": "must not be here"}
        self.write("evidence", rows)
        self.reject("reference-answer")

    def test_manifest_answer_leakage_rejected_before_questions(self):
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        manifest["samples"][0]["answer"] = "leaked"
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.reject("Manifest must not contain")

    def test_exact_plan_prompt_and_generation_parameters(self):
        generation = {"provider": "synthetic", "model": "synthetic-no-api", "temperature": 0,
            "max_tokens": 75, "prompt": {"system": "SYNTHETIC TEST ONLY", "user": "Evidence:\n{evidence}\nQuestion:\n{query}"}}
        plan = {"schema_version": "m4.v1", "generation": generation}
        (self.root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        requests = self.read("requests")
        predictions = self.read("predictions")
        for request, prediction in zip(requests, predictions):
            effective = request["effective_input"]
            effective["user_prompt"] = render_user_prompt(generation["prompt"]["user"], effective["query"], effective["evidence"])
            request["request_sha256"] = request_sha256(effective)
            request["generation_config_sha256"] = config_sha256(generation)
            prediction["generation_config_sha256"] = request["generation_config_sha256"]
            prediction["request_sha256"] = request["request_sha256"]
        self.write("requests", requests)
        self.write("predictions", predictions)
        extra = ["--plan", str(self.root / "plan.json")]
        code, report = self.run_check(extra=extra)
        self.assertEqual(0, code, report)
        requests[0]["effective_input"]["user_prompt"] += " Extra condition-specific instruction."
        requests[0]["request_sha256"] = request_sha256(requests[0]["effective_input"])
        predictions[0]["request_sha256"] = requests[0]["request_sha256"]
        self.write("requests", requests)
        self.write("predictions", predictions)
        code, report = self.run_check(extra=extra)
        self.assertEqual(1, code, report)
        self.assertIn("shared plan template", str(report["errors"]))

    def test_prompt_renderer_rejects_template_access_and_preserves_literal_query(self):
        for template in ("{query.__class__}{evidence}", "{query!r}{evidence}", "{query}"):
            with self.subTest(template=template), self.assertRaises(ContractError):
                render_user_prompt(template, "question", [])
        self.assertEqual("{literal} \n", render_user_prompt("{query} {evidence}\n", "{literal}", []))

    def evidence_plan(self):
        return {"schema_version": "m4.v1", "generation": {}, "retrieval": {
            "web_only_allocation": {"web": 100, "image": 0},
            "fixed_allocation": {"web": 50, "image": 50},
            "adaptive_allocation": {"web": 75, "image": 25},
            "web_top_k": 1, "image_top_k": 1, "total_evidence_chars": 100},
            "adaptive": {"brightness_threshold": 70, "sharpness_threshold": 60,
                         "missing_quality_policy": "use_fixed_and_record_missing"}}

    def test_source_character_quota_enforced_from_plan(self):
        plan = self.evidence_plan()
        path = self.root / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        extra = ["--plan", str(path), "--evidence", str(self.root / "evidence.jsonl")]
        code, report = self.run_check(full=False, extra=extra)
        self.assertEqual(0, code, report)
        plan["retrieval"]["web_only_allocation"]["web"] = 1
        path.write_text(json.dumps(plan), encoding="utf-8")
        code, report = self.run_check(full=False, extra=extra)
        self.assertEqual(1, code, report)
        self.assertIn("source character quota", str(report["errors"]))

    def test_adaptive_trigger_and_image_hash_match_quality(self):
        config = json.loads((self.root / "conditions.json").read_text(encoding="utf-8"))
        for condition in config["conditions"]:
            if condition["condition_id"] == "vision_fusion_none":
                condition["evidence_mode"] = "fusion_adaptive"
        (self.root / "conditions.json").write_text(json.dumps(config), encoding="utf-8")
        rows = self.read("evidence")
        for row in rows:
            if row["condition_id"] == "vision_fusion_none":
                row.update(quality={"status": "ok", "image_sha256": row["query_image_sha256"], "brightness": 69, "sharpness": 80},
                           adaptive_triggered=True, allocation_used={"web": 75, "image": 25})
        self.write("evidence", rows)
        path = self.root / "plan.json"
        path.write_text(json.dumps(self.evidence_plan()), encoding="utf-8")
        extra = ["--plan", str(path), "--evidence", str(self.root / "evidence.jsonl")]
        code, report = self.run_check(full=False, extra=extra)
        self.assertEqual(0, code, report)
        next(r for r in rows if r["condition_id"] == "vision_fusion_none")["adaptive_triggered"] = False
        self.write("evidence", rows)
        code, report = self.run_check(full=False, extra=extra)
        self.assertEqual(1, code, report)
        self.assertIn("Adaptive trigger", str(report["errors"]))

    def test_evidence_prefix_quota_allowed_but_rewritten_evidence_rejected(self):
        rows = self.read("evidence")
        for row in rows:
            row["selected"] = [{**doc, "text": doc["text"][:10]} for doc in row["selected"]]
        self.write("evidence", rows)
        requests = self.read("requests")
        predictions = self.read("predictions")
        for request, prediction, evidence in zip(requests, predictions, rows):
            request["effective_input"]["evidence"] = evidence["selected"]
            request["request_sha256"] = request_sha256(request["effective_input"])
            prediction["request_sha256"] = request["request_sha256"]
        self.write("requests", requests)
        self.write("predictions", predictions)
        code, report = self.run_check()
        self.assertEqual(0, code, report)
        rows[0]["selected"][0]["text"] = "rewritten unsupported text"
        self.write("evidence", rows)
        self.reject("original text or its prefix")

    def test_previous_answer_configuration_must_match_history(self):
        rows = self.read("predictions")
        previous = next(r for r in rows if r["condition_id"] == "vision_fusion_full" and r["turn_index"] == 0)
        previous["generation_config_sha256"] = "a" * 64
        self.write("predictions", rows)
        self.reject("different generation configuration")

    def test_shared_model_revision_cannot_change_across_conditions(self):
        rows = self.read("requests")
        rows[0]["effective_input"]["model_revision"] = "revision-other"
        rows[0]["request_sha256"] = request_sha256(rows[0]["effective_input"])
        self.write("requests", rows)
        self.reject("Compared conditions")

    def test_duplicate_and_missing_artifact_rows_rejected(self):
        original = self.read("predictions")
        for rows, fragment in ((original + [original[0]], "duplicate"), (original[:-1], "coverage")):
            self.write("predictions", rows)
            self.reject(fragment)

    def test_mutated_manifest_does_not_reuse_stale_hash(self):
        with (self.root / "manifest.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        self.reject("manifest byte hash")

    def test_image_not_allowed_in_text_condition(self):
        rows = self.read("requests")
        rows[0]["effective_input"]["image_sha256"] = "0" * 64
        rows[0]["request_sha256"] = request_sha256(rows[0]["effective_input"])
        self.write("requests", rows)
        self.reject("Generation image")

    def test_actual_evidence_must_match_selection(self):
        rows = self.read("requests")
        rows[0]["effective_input"]["evidence"][0]["text"] = "Other evidence"
        self.write("requests", rows)
        self.reject("Generation evidence")

    def test_future_or_wrong_history_rejected(self):
        rows = self.read("requests")
        target = next(r for r in rows if r["condition_id"] == "vision_fusion_full" and r["turn_index"] == 1)
        target["history_turns"][0]["interaction_id"] = target["interaction_id"]
        self.write("requests", rows)
        self.reject("wrong/future/missing")

    def test_other_condition_answer_is_not_own_history(self):
        rows = self.read("requests")
        target = next(r for r in rows if r["condition_id"] == "vision_fusion_full" and r["turn_index"] == 1)
        target["effective_input"]["history"][1]["content"] = "answer from other condition"
        target["request_sha256"] = request_sha256(target["effective_input"])
        self.write("requests", rows)
        self.reject("History messages")

    def test_score_must_match_exact_prediction(self):
        rows = self.read("scores")
        rows[0]["prediction_sha256"] = "0" * 64
        self.write("scores", rows)
        self.reject("Score does not match")

    def test_request_and_prediction_run_ids_must_match(self):
        predictions = self.read("predictions")
        for row in predictions:
            row["run_id"] = "different-generation-run"
        self.write("predictions", predictions)
        self.reject("Prediction run_id differs")

    def test_compared_scores_cannot_switch_judge_configuration(self):
        rows = self.read("scores")
        rows[0]["evaluation_config_sha256"] = "f" * 64
        self.write("scores", rows)
        self.reject("must share evaluation_config_sha256")

    def test_technical_failure_is_not_refusal(self):
        predictions = self.read("predictions")
        predictions[0].update(status="error", error_code="timeout", prediction=None)
        self.write("predictions", predictions)
        requests = self.read("requests")
        requests[0].update(status="error", error_code="timeout")
        self.write("requests", requests)
        scores = self.read("scores")
        scores[0].update(status="blocked", error_code="generation_failed", verdict=None, prediction_sha256=None)
        self.write("scores", scores)
        code, report = self.run_check()
        self.assertEqual(2, code, report)
        self.assertFalse(report["formal_ready"])
        scores[0].update(status="ok", verdict="MISSING", prediction_sha256="0" * 64)
        self.write("scores", scores)
        self.reject("Score does not match")

    def test_blocked_request_can_have_no_fabricated_input(self):
        for kind in ("requests", "predictions", "scores"):
            rows = self.read(kind)
            rows[0].update(status="blocked", error_code="input_missing")
            if kind == "requests":
                rows[0].update(effective_input=None, request_sha256=None)
            elif kind == "predictions":
                rows[0].update(prediction=None, request_sha256=None)
            else:
                rows[0].update(verdict=None, prediction_sha256=None)
            self.write(kind, rows)
        code, report = self.run_check()
        self.assertEqual(2, code, report)

    def test_reuse_claim_needs_source_artifacts(self):
        rows = self.read("predictions")
        rows[0]["reused_from"] = {k: rows[0][k] for k in ("run_id", "condition_id", "interaction_id", "image_variant")}
        self.write("predictions", rows)
        self.reject("Reuse requires source")

    def test_exact_reuse_can_be_verified_and_changed_prompt_rejected(self):
        source_predictions = self.read("predictions")
        source_requests = self.read("requests")
        for rows in (source_predictions, source_requests):
            for row in rows:
                row["run_id"] = "source-run"
        self.write("source_predictions", source_predictions)
        self.write("source_requests", source_requests)
        rows = self.read("predictions")
        rows[0]["reused_from"] = {k: source_predictions[0][k] for k in ("run_id", "condition_id", "interaction_id", "image_variant")}
        self.write("predictions", rows)
        extra = ["--reuse-predictions", str(self.root / "source_predictions.jsonl"), "--reuse-requests", str(self.root / "source_requests.jsonl")]
        code, report = self.run_check(extra=extra)
        self.assertEqual(0, code, report)
        source_requests[0]["effective_input"]["user_prompt"] = "changed"
        source_requests[0]["request_sha256"] = request_sha256(source_requests[0]["effective_input"])
        source_predictions[0]["request_sha256"] = source_requests[0]["request_sha256"]
        self.write("source_requests", source_requests)
        self.write("source_predictions", source_predictions)
        code, report = self.run_check(extra=extra)
        self.assertEqual(1, code, report)
        self.assertIn("Reuse changed", str(report["errors"]))

    def test_dev_eval_split_overlap_by_image_group_rejected(self):
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        manifest["samples"] = [copy.deepcopy(manifest["samples"][0])]
        manifest["samples"][0].update(interaction_id="other-q", session_id="other-s", split="dev")
        path = self.root / "other.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        code, report = self.run_check(extra=["--other-manifest", str(path)])
        self.assertEqual(1, code)
        self.assertIn("leakage", str(report["errors"]))

    def test_true_session_order_must_start_at_zero(self):
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        manifest["samples"].reverse()
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.reject("ordered turns")


if __name__ == "__main__":
    unittest.main()
