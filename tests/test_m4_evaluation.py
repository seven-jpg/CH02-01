"""M4 export, replay and figure checks with a mocked judge."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from scripts import analyze_m4, evaluate_m4
from src.contracts.m4 import ContractError, file_sha256, load_json, read_jsonl
from src.evaluation.score import make_config, write_new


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
                               snapshot=None, data_root=None, source_run_dir=None, no_plot=True)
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
