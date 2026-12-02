"""M4 export, replay and figure checks with a mocked judge."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from scripts import analyze_m4, evaluate_m4, generate_m4
from src.contracts.m4 import ContractError, config_sha256, file_sha256, load_json, read_jsonl, row_key
from src.evaluation.m4 import Handoff
from src.evaluation.m4_analysis import compare_session_truthfulness, paired, paired_sessions, session_rows
from src.evaluation.score import make_config, write_new
from src.experiments.m4 import select_dev_condition


class M4PairingTests(unittest.TestCase):
    def test_robustness_pairs_same_question_and_reports_scored_coverage(self):
        clean = [{"interaction_id": "first", "status": "ok", "verdict": "CORRECT"},
                 {"interaction_id": "second", "status": "ok", "verdict": "WRONG"}]
        occluded = [{"interaction_id": "second", "status": "error", "verdict": None},
                    {"interaction_id": "first", "status": "ok", "verdict": "MISSING"}]
        result = paired(clean, occluded, across_variants=True)
        self.assertEqual(2, result["expected"])
        self.assertEqual(["first"], result["common_keys"])
        self.assertEqual(-1, result["accuracy_delta"])
        self.assertEqual(-1, result["truthfulness_delta"])
        with self.assertRaisesRegex(ContractError, "identical expected"):
            paired(clean, occluded[:1], across_variants=True)

    def test_session_comparison_stops_after_wrong_and_missing_and_uses_paired_coverage(self):
        scores = []
        histories = {
            ("a", "one"): ["WRONG", "MISSING", "CORRECT"],
            ("b", "one"): ["WRONG", "CORRECT", "WRONG"],
            ("a", "two"): ["WRONG", "WRONG", "WRONG"],
            ("b", "two"): ["CORRECT", None, "CORRECT"],
        }
        for (condition, session), verdicts in histories.items():
            for turn, verdict in enumerate(verdicts):
                scores.append({"condition_id": condition, "session_id": session,
                               "interaction_id": f"{session}-{turn}", "image_variant": "clean",
                               "turn_index": turn, "status": "ok" if verdict else "error", "verdict": verdict,
                               "error_code": None if verdict else "synthetic_failure"})
        sessions = session_rows(scores)
        a, b = ([row for row in sessions if row["condition_id"] == condition] for condition in ("a", "b"))
        pair = {"from": "a", "to": "b", **paired_sessions(a, b, "all_turns")}
        result = compare_session_truthfulness({row_key(row): row for row in scores}, sessions, [pair])

        self.assertEqual(2, result["groups"]["a"]["scored_sessions"])
        self.assertEqual(1, result["groups"]["b"]["scored_sessions"])
        self.assertEqual(2, result["sessions"][0]["stop_after_turn"])
        self.assertEqual(0, result["sessions"][0]["all_turns"])
        self.assertAlmostEqual(-1 / 3, result["sessions"][0]["official_early_stop"])
        self.assertIsNone(result["sessions"][-1]["official_early_stop"])
        self.assertEqual(1, result["paired"][0]["common_complete_sessions"])
        self.assertAlmostEqual(-1 / 3, result["paired"][0]["truthfulness_delta"]["all_turns"])
        self.assertEqual(0, result["paired"][0]["truthfulness_delta"]["official_early_stop"])


class TargetSelectionTests(unittest.TestCase):
    def test_target_generation_uses_the_frozen_condition_scope(self):
        web, fusion = "vision_web_none", "vision_fusion_none"
        generation = {**load_json(generate_m4.M3_GENERATION), "vision_verified": True}
        experiment = {"experiment_id": "exp5", "manifest_roles": ["target_test"],
                      "conditions": [web, fusion], "variants": ["clean"]}
        plan = {"generation": generation, "experiments": [experiment], "history": {}}
        digest = "a" * 64
        frozen = {"record_type": "generation_snapshot", "generation_frozen": True,
                  "selected_experiments": ["exp5"], "generation_manifest_role": "target_test",
                  "plan": plan, "conditions": {}, "plan_sha256": config_sha256(plan),
                  "conditions_sha256": config_sha256({}), "manifests": {"target_test": {"file_sha256": digest}},
                  "generation_inputs": {"questions": digest, "evidence": digest},
                  "target_selection_sha256": digest, "target_full_evidence_sha256": digest,
                  "target_selected_conditions": [fusion]}
        args = SimpleNamespace(experiment="exp5", role="target_test", condition=None, variant=None,
                               manifest=Path("manifest.json"), questions=Path("questions.jsonl"),
                               snapshot=Path("snapshot.json"), evidence=Path("evidence.jsonl"),
                               image_root=Path("images"), max_api_requests=None)
        checker = Mock(manifest={"classification": "official"}, rows={}, conditions={}, expected=set())
        with patch.object(generate_m4, "load_json", side_effect=lambda path: frozen if path == args.snapshot else generation), \
                patch.object(generate_m4, "file_sha256", return_value=digest) as hashes, \
                patch.object(generate_m4, "Checker", return_value=checker) as checker_class, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(0, generate_m4.batch(args))
            self.assertEqual([fusion], checker_class.call_args.args[0].condition)
            hashes.reset_mock()
            args.condition = [web]
            with self.assertRaisesRegex(ContractError, "match the frozen target test selection"):
                generate_m4.batch(args)
            hashes.assert_called_once_with(args.manifest)

    def test_target_scoring_binds_handoff_and_verifies_its_development_artifacts(self):
        workdir = os.environ.get("E_TEST_WORKDIR")
        if not workdir:
            self.skipTest("Set E_TEST_WORKDIR to retain test process artifacts")
        base = Path(workdir) / ("m4-target-selection-" + uuid4().hex)
        evaluation_hash = "e" * 64
        fusion, web = "vision_fusion_none", "vision_web_none"
        evidence_path = base / "evidence.jsonl"
        evidence_row = {"condition_id": fusion, "interaction_id": "question",
                        "image_variant": "clean", "selected": [{"text": "Original evidence."}]}
        write_new(evidence_path, [evidence_row], jsonl=True)
        manifests = {"target_test": {"file_sha256": "3" * 64, "samples": 1}}
        plan = {"generation": {"prompt": {"system": "Answer the question."}},
                "retrieval": {"web_top_k": 3}}
        conditions = {"conditions": [web, fusion]}
        entries = {}
        for role in ("source_dev", "target_dev"):
            report = base / role / "domain_selection.json"
            scores = report.with_name("scores.jsonl")
            manifest = report.with_name("manifest.json")
            sample = {"interaction_id": role + "-question", "split": "dev", "domain": role}
            write_new(manifest, {"samples": [sample]})
            manifest_hash = file_sha256(manifest)
            manifests[role] = {"file_sha256": manifest_hash, "samples": 1}
            score_rows = [
                {**sample, "status": "ok", "condition_id": condition, "verdict": verdict,
                 "manifest_sha256": manifest_hash, "evaluation_config_sha256": evaluation_hash}
                for condition, verdict in ((web, "WRONG"), (fusion, "CORRECT"))
            ]
            write_new(scores, score_rows, jsonl=True)
            scores_hash = file_sha256(scores)
            computed = select_dev_condition(score_rows, expected_ids=[sample["interaction_id"]])
            run_id = f"exp5-{role}"
            write_new(report, {**computed, "manifest_role": role, "scores_file_sha256": scores_hash,
                               "evaluation_config_sha256": evaluation_hash, "source_generation_run_id": run_id})
            dev_snapshot = report.with_name("generation_snapshot.json")
            write_new(dev_snapshot, {"record_type": "generation_snapshot", "generation_frozen": True,
                                     "selected_experiments": ["exp5"], "generation_manifest_role": role,
                                     "manifests": {role: manifests[role]}, "plan": plan, "conditions": conditions,
                                     "plan_sha256": config_sha256(plan),
                                     "conditions_sha256": config_sha256(conditions)})
            snapshot_hash = file_sha256(dev_snapshot)
            write_new(report.with_name("evaluation.json"), {
                "experiment_id": "exp5", "source_generation_run_id": run_id,
                "evaluation_config_sha256": evaluation_hash,
                "inputs": {"snapshot": {"path": dev_snapshot.name, "sha256": snapshot_hash},
                           "manifest": {"sha256": manifest_hash}},
                "outputs_sha256": {"scores.jsonl": scores_hash},
            })
            entries[role] = {"path": report.relative_to(base).as_posix(), "sha256": file_sha256(report),
                             "manifest_sha256": manifest_hash, "scores_sha256": scores_hash,
                             "generation_snapshot": {"path": dev_snapshot.relative_to(base).as_posix(),
                                                     "sha256": snapshot_hash},
                             "selected_condition_id": fusion, "domain": role}
        selection = {"schema_version": "m4.v1", "record_type": "domain_selection_handoff",
                     "experiment_id": "exp5", "evaluation_config_sha256": evaluation_hash,
                     "selections": entries, "target_test": {
                         "manifest_sha256": manifests["target_test"]["file_sha256"],
                         "evidence_sha256": file_sha256(evidence_path), "n_questions": 1,
                         "selected_conditions": [fusion],
                     }}
        selection_path = base / "selection.json"
        write_new(selection_path, selection)
        snapshot = {"manifests": manifests, "plan": plan, "conditions": conditions,
                    "target_selection_sha256": file_sha256(selection_path),
                    "target_full_evidence_sha256": file_sha256(evidence_path),
                    "target_selected_conditions": [fusion]}

        def bind(path, frozen=snapshot, selected_evidence=evidence_path):
            handoff = Handoff.__new__(Handoff)
            handoff.experiment = {"conditions": [web, fusion]}
            handoff.paths = {"evidence": evidence_path}
            handoff._bind_test_selection(frozen, path, selected_evidence, base)
            return handoff.experiment["conditions"]

        self.assertEqual([fusion], bind(selection_path))
        for section, changed in (("generation", {"prompt": {"system": "Use a different prompt."}}),
                                 ("retrieval", {"web_top_k": 5})):
            with self.subTest(section=section):
                with self.assertRaisesRegex(ContractError, f"{section} settings differ from development"):
                    bind(selection_path, {**snapshot, "plan": {**plan, section: changed}})
        with self.assertRaisesRegex(ContractError, "condition definitions differ from development"):
            bind(selection_path, {**snapshot, "conditions": {"conditions": [fusion]}})
        legacy_path = base / "legacy-selection.json"
        legacy_entries = {role: {name: value for name, value in entry.items() if name != "generation_snapshot"}
                          for role, entry in entries.items()}
        write_new(legacy_path, {**selection, "selections": legacy_entries})
        self.assertEqual([fusion], bind(legacy_path, {**snapshot, "target_selection_sha256": file_sha256(legacy_path)}))
        with self.assertRaisesRegex(ContractError, "conditions differ from the development choices"):
            bind(selection_path, {**snapshot, "target_selected_conditions": [web]})
        with self.assertRaisesRegex(ContractError, "does not match the frozen snapshot"):
            bind(selection_path, {"manifests": manifests})
        with self.assertRaisesRegex(ContractError, "does not bind the precomputed evidence"):
            bind(selection_path, {**snapshot, "target_full_evidence_sha256": None})
        altered_evidence = base / "altered-evidence.jsonl"
        write_new(altered_evidence, [{**evidence_row, "selected": [{"text": "Original evidence"}]}], jsonl=True)
        with self.assertRaisesRegex(ContractError, "must match the precomputed rows"):
            bind(selection_path, selected_evidence=altered_evidence)

        entries["source_dev"]["path"] = "missing.json"
        changed = base / "changed.json"
        write_new(changed, selection)
        with self.assertRaisesRegex(ContractError, "does not match the frozen snapshot"):
            bind(changed)
        with self.assertRaisesRegex(ContractError, "development selection file is missing"):
            bind(changed, {**snapshot, "target_selection_sha256": file_sha256(changed)})

        entries["source_dev"]["path"] = "source_dev/domain_selection.json"
        entries["source_dev"]["selected_condition_id"] = web
        selection["target_test"]["selected_conditions"] = sorted([web, fusion])
        mismatch = base / "different-choice.json"
        write_new(mismatch, selection)
        with self.assertRaisesRegex(ContractError, "development selection metadata differs"):
            bind(mismatch, {**snapshot, "target_selection_sha256": file_sha256(mismatch)})

        source_report = base / entries["source_dev"]["path"]
        false_report = source_report.with_name("different-choice.json")
        write_new(false_report, {**load_json(source_report), "selected_condition_id": web})
        entries["source_dev"].update(path=false_report.relative_to(base).as_posix(),
                                     sha256=file_sha256(false_report))
        false_selection = base / "consistent-but-wrong-choice.json"
        write_new(false_selection, selection)
        with self.assertRaisesRegex(ContractError, "development selection differs from recomputed scores"):
            bind(false_selection, {**snapshot, "target_selection_sha256": file_sha256(false_selection)})

        with (base / "target_dev/scores.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ContractError, "development scores file is missing or its hash differs"):
            bind(selection_path)


class M4EvaluationTests(unittest.TestCase):
    def setUp(self):
        workdir = os.environ.get("E_TEST_WORKDIR")
        if not workdir:
            self.skipTest("Set E_TEST_WORKDIR to retain test process artifacts")
        self.base = Path(workdir) / ("m4-evaluation-" + uuid4().hex)
        self.run_dir = self.base / "mock-run"
        self.output = self.base / "evaluation"
        self.cache = self.base / "judge.jsonl"
        self.config_path = self.base / "config.json"
        write_new(self.config_path, make_config())
        key = ("text_web_none", "q1", "clean")
        prediction = {
            "schema_version": "m4.v1", "condition_id": key[0], "interaction_id": key[1],
            "image_variant": key[2], "manifest_sha256": "m" * 64, "session_id": "s1",
            "turn_index": 0, "split": "eval", "run_id": self.run_dir.name, "status": "ok",
            "prediction": "An example answer.", "request_sha256": "a" * 64,
        }
        predictions = {key: prediction}
        prepared = {key: (prediction["prediction"], None, "llm", "judge-input")}
        self.handoff = SimpleNamespace(
            plan={"evaluation": {}}, paths={}, hashes={}, reuse={}, new_predictions=predictions,
            generation_run_id=self.run_dir.name, role="single_eval", target_selection=None,
            checker=SimpleNamespace(expected={key}, rows={"predictions": predictions}, check_scores=Mock()),
            prepare=Mock(return_value=(prepared, {"judge-input": []})),
        )
        self.reason = "Observation\u2028Rationale\u2029Conclusion.\nResult: CORRECT"
        self.response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reason), finish_reason="stop")],
            usage=None, id="mock-response",
        )
        self.client = Mock()
        self.create = self.client.chat.completions.create
        self.create.return_value = self.response
        settings = {"JUDGE_API_KEY": "mock-key", "RESPONSE_TOKENIZER_PATH": "tokenizer.json"}
        self.enterContext(patch("openai.OpenAI", return_value=self.client))
        for module in (evaluate_m4, analyze_m4):
            self.enterContext(patch.object(module, "Handoff", return_value=self.handoff))
            self.enterContext(patch.object(module, "local_settings", return_value=settings))
            self.enterContext(patch.object(module, "load_tokenizer", return_value=object()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def score(self, *, cache=None, paid=True, request_limit=1):
        args = ["--experiment", "exp1", "--run-dir", str(self.run_dir),
                "--snapshot", str(self.base / "snapshot.json"), "--config", str(self.config_path),
                "--cache", str(cache or self.cache), "--output-dir", str(self.output)]
        if paid:
            args += ["--allow-paid-api", "--max-api-requests", str(request_limit)]
        return evaluate_m4.execute(evaluate_m4.parser().parse_args(args))

    def test_output_lock_serializes_writers_with_different_ledgers(self):
        started = Event()
        release = Event()

        def completion(**kwargs):
            started.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release the mocked judge")
            return self.response

        self.create.side_effect = completion
        other_ledger = self.base / "other.jsonl"
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.score)
            try:
                self.assertTrue(started.wait(10))
                with self.assertRaisesRegex(ContractError, "already in use"):
                    self.score(cache=other_ledger)
                with self.assertRaisesRegex(ContractError, "already in use"):
                    self.score(cache=other_ledger, paid=False)
            finally:
                release.set()
            self.assertEqual(0, first.result())
        self.assertFalse(other_ledger.exists())
        self.create.assert_called_once()
        with self.assertRaisesRegex(ContractError, "existing evaluation.json"):
            self.score(cache=other_ledger)
        self.create.assert_called_once()

    def test_budget_pause_requires_original_ledger_and_only_sends_remaining_input(self):
        prepared, pending = self.handoff.prepare.return_value
        first = next(iter(prepared))
        second = (first[0], "q2", first[2])
        self.handoff.new_predictions[second] = {
            **self.handoff.new_predictions[first], "interaction_id": second[1],
        }
        self.handoff.checker.expected.add(second)
        prepared[second] = (*prepared[first][:-1], "second-judge-input")
        pending["second-judge-input"] = []
        self.assertEqual(2, self.score())
        self.assertFalse((self.output / "evaluation.json").exists())
        self.create.assert_called_once()

        another = self.base / "another.jsonl"
        with self.assertRaisesRegex(ContractError, "original judge ledger and evaluation inputs"):
            self.score(cache=another, request_limit=2)
        self.assertFalse(another.exists())
        self.create.assert_called_once()

        self.assertEqual(0, self.score(request_limit=2))
        self.assertEqual(2, self.create.call_count)
        starts = [row["key"] for row in read_jsonl(self.cache) if row["event"] == "started"]
        self.assertEqual(["judge-input", "second-judge-input"], starts)

    def test_resume_completes_partial_export_without_calling_judge(self):
        def interrupted(path, value, **kwargs):
            if path.name == "judge_requests.jsonl":
                raise OSError("Interrupted before writing the audit")
            return write_new(path, value, **kwargs)

        with patch.object(evaluate_m4, "write_new", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "Interrupted"):
                self.score()
        scores = self.output / "scores.jsonl"
        previous_hash = file_sha256(scores)
        self.assertFalse((self.output / "evaluation.json").exists())
        self.assertEqual(0, self.score())
        self.create.assert_called_once()
        meta = load_json(self.output / "evaluation.json")
        self.assertEqual(previous_hash, meta["outputs_sha256"]["scores.jsonl"])
        self.assertEqual(previous_hash, file_sha256(scores))
        self.assertEqual(meta["outputs_sha256"]["judge_requests.jsonl"],
                         file_sha256(self.output / "judge_requests.jsonl"))

    def test_partial_export_with_missing_cache_never_calls_judge(self):
        scores = self.output / "scores.jsonl"
        write_new(scores, [], jsonl=True)
        with self.assertRaisesRegex(ContractError, "Partial export has unresolved judge inputs"):
            self.score()
        self.create.assert_not_called()
        self.assertEqual([], read_jsonl(scores))
        self.assertFalse((self.output / "judge_requests.jsonl").exists())
        self.assertFalse((self.output / "evaluation.json").exists())

    def test_invalid_partial_export_is_left_for_offline_rebuild(self):
        self.assertEqual(0, self.score())
        self.output = self.base / "partial"
        self.output.mkdir()
        scores = self.output / "scores.jsonl"
        scores.write_bytes(b'{"incomplete":')
        with self.assertRaisesRegex(ContractError, "Cannot verify existing scores.jsonl.*Rebuild offline"):
            self.score()
        self.assertEqual(b'{"incomplete":', scores.read_bytes())
        self.assertFalse((self.output / "judge_requests.jsonl").exists())
        self.assertFalse((self.output / "evaluation.json").exists())
        self.create.assert_called_once()

    def test_incomplete_metadata_reports_offline_rebuild(self):
        self.assertEqual(0, self.score())
        metadata = self.output / "evaluation.json"
        metadata.write_bytes(b'{"incomplete":')
        with self.assertRaisesRegex(ContractError, "existing evaluation.json.*Rebuild offline"):
            self.score()
        with self.assertRaisesRegex(ContractError, "existing evaluation.json.*Rebuild offline"):
            self.score(paid=False)
        self.assertEqual(b'{"incomplete":', metadata.read_bytes())
        self.create.assert_called_once()

    def test_replay_preserves_unicode_separators(self):
        self.assertEqual(0, self.score())
        self.assertEqual(self.reason, read_jsonl(self.output / "scores.jsonl")[0]["judge_reason"])
        self.assertEqual(self.reason, read_jsonl(self.output / "judge_requests.jsonl")[-1]["content"])
        args = SimpleNamespace(output_dir=self.output, run_dir=self.run_dir, experiment="exp1",
                               snapshot=None, data_root=None, source_run_dir=None, no_plot=True,
                               target_selection=None, evidence=None, baseline_run_dir=None)
        with patch.object(analyze_m4, "summarize", return_value=({"failures": []}, [])):
            self.assertEqual(0, analyze_m4.execute(args))
        self.create.assert_called_once()

    def test_published_plot_verifies_hash_and_redraw_uses_new_path(self):
        root = self.base / "results" / "m4"
        output = root / "published"
        output.mkdir(parents=True)
        path = output / "comparison.png"
        path.write_bytes(b"published image")
        report = root / "checks" / "E_exp1-3_scoring.json"
        write_new(report, {"experiments": [{"artifacts": {"comparison.png": {
            "path": "published/comparison.png", "sha256": file_sha256(path)
        }}}]})
        redraw = self.base / "redraw.png"
        def render_png(analysis, destination):
            destination.write_bytes(b"redrawn image")

        with patch.object(analyze_m4, "ROOT", self.base), \
                patch.object(analyze_m4, "render", side_effect=render_png) as render:
            analyze_m4.comparison_plot({}, output, None)
            render.assert_not_called()
            analyze_m4.comparison_plot({}, output, redraw)
            render.assert_called_once_with({}, redraw)
            path.write_bytes(b"changed image")
            with self.assertRaisesRegex(ContractError, "does not match its acceptance record"):
                analyze_m4.comparison_plot({}, output, None)

    def test_missing_matplotlib_reports_install_and_no_plot_options(self):
        with patch.dict(sys.modules, {"matplotlib": None}):
            with self.assertRaisesRegex(ContractError, "install matplotlib or use --no-plot"):
                analyze_m4.local_plot({}, self.output / "comparison.png")

    def test_local_plot_requires_matching_hash_record_and_allows_redraw(self):
        output = self.base / "local"
        output.mkdir()
        path = output / "comparison.png"
        redraw = output / "redraw.png"
        analysis = {"value": 1}

        def render_png(data, destination):
            with destination.open("xb") as stream:
                stream.write(b"local image")

        with patch.object(analyze_m4, "render", side_effect=render_png) as render:
            path.write_bytes(b"preexisting image without a record")
            with self.assertRaisesRegex(ContractError, "hash record is missing or differs"):
                analyze_m4.comparison_plot(analysis, output, None)
            render.assert_not_called()

            new_output = output / "new"
            new_output.mkdir()
            analyze_m4.comparison_plot(analysis, new_output, None)
            analyze_m4.comparison_plot(analysis, new_output, None)
            render.assert_called_once_with(analysis, new_output / "comparison.png")
            with self.assertRaisesRegex(ContractError, "hash record is missing or differs"):
                analyze_m4.comparison_plot({"value": 2}, new_output, None)

            damaged = new_output / "comparison.png"
            damaged.write_bytes(b"incomplete image")
            with self.assertRaisesRegex(ContractError, "hash record is missing or differs"):
                analyze_m4.comparison_plot(analysis, new_output, None)
            analyze_m4.comparison_plot(analysis, new_output, redraw)
            record = load_json(redraw.with_name(redraw.name + ".sha256.json"))
            self.assertEqual(file_sha256(redraw), record["png_sha256"])
            self.assertEqual(b"incomplete image", damaged.read_bytes())
