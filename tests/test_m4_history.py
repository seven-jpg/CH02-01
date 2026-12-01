"""History control tests use synthetic conversations and synthetic counters only."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.history.m4 import (  # noqa: E402
    HistoryError, accept_summary, build_history, check_context_budget,
    prepare_summary_request,
)


def synthetic_count(messages):
    """Artificial unit counter, never usable for a real experiment token budget."""
    return sum(len(message["content"].split()) + 4 for message in messages)


def current(index=0, **changes):
    return {
        "session_id": "synthetic-session", "condition_id": "synthetic-condition",
        "image_variant": "clean", "manifest_sha256": "a" * 64,
        "generation_config_sha256": "b" * 64, "interaction_id": f"q-{index}",
        "turn_index": index, "query": f"current unique question {index}", **changes,
    }


def past(count=1):
    return [{**current(i), "prediction": f"generated response {i}", "status": "ok"}
            for i in range(count)]


def build(index=1, strategy="full", records=None, **kwargs):
    return build_history(current(index), past(index) if records is None else records,
                         strategy=strategy, token_counter=synthetic_count,
                         max_history_tokens=1000, **kwargs)


def summary(index=1, records=None):
    request = prepare_summary_request(current(index), past(index) if records is None else records,
                                      token_counter=synthetic_count, tokenizer_id="synthetic-counter-v1",
                                      summary_model="synthetic-model", max_input_tokens=1000)
    state = accept_summary(request, "A compact synthetic history", actual_model="synthetic-model",
                           token_counter=lambda text: len(text.split()))
    return request, state


class M4HistoryTests(unittest.TestCase):
    def test_strong_variants_can_use_shared_no_history_entry(self):
        for variant in ("blur_strong", "low_light_strong"):
            with self.subTest(variant=variant):
                result = build_history(current(image_variant=variant), [], strategy="none",
                                       token_counter=synthetic_count, max_history_tokens=1000)
                self.assertEqual("ok", result["status"])
                self.assertEqual([], result["messages"])

    def test_first_turn_is_empty_in_every_strategy(self):
        for strategy in ("none", "full", "summary", "window2"):
            result = build(0, strategy)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["messages"], [])
            self.assertEqual(result["audit"]["visible_turn_indices"], [])

    def test_full_is_sorted_numerically_and_uses_only_generated_text(self):
        records = past(3)
        for row in records:
            row["image_path"] = "unwanted-image.png"
            row["evidence"] = "unwanted evidence"
        result = build(3, records=list(reversed(records)))
        self.assertEqual(result["audit"]["visible_turn_indices"], [0, 1, 2])
        self.assertEqual([row["content"] for row in result["messages"]], [
            "current unique question 0", "generated response 0", "current unique question 1",
            "generated response 1", "current unique question 2", "generated response 2"])
        self.assertNotIn("unwanted", json.dumps(result["messages"]))

    def test_window2_has_last_two_complete_qa_pairs(self):
        result = build(5, "window2")
        self.assertEqual(result["audit"]["visible_turn_indices"], [3, 4])
        self.assertEqual(len(result["messages"]), 4)
        self.assertEqual(result["messages"][0]["content"], "current unique question 3")
        self.assertEqual(result["audit"]["history_turns"], [
            {"interaction_id": f"q-{index}", "prediction_sha256": hashlib.sha256(
                f"generated response {index}".encode("utf-8")).hexdigest()} for index in (3, 4)
        ])

    def test_none_does_not_depend_on_success_or_completeness(self):
        self.assertEqual(build(5, "none", records=[])["status"], "ok")
        record = {**past(1)[0], "prediction": None, "status": "error"}
        self.assertEqual(build(1, "none", records=[record])["messages"], [])

    def test_missing_or_failed_prefix_blocks_all_history_conditions(self):
        for strategy in ("full", "window2", "summary"):
            missing = build(3, strategy, records=past(3)[1:])
            self.assertEqual(missing["reason"], "missing_previous_turn")
            records = past(3)
            records[0].update(status="error", prediction=None)
            failed = build(3, strategy, records=records)
            self.assertEqual(failed["status"], "blocked")
            self.assertEqual(failed["reason"], "previous_generation_failed")

    def test_normal_refusal_is_successful_history(self):
        records = past(1)
        records[0]["prediction"] = "I don't know."
        result = build(1, records=records)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["messages"][-1]["content"], "I don't know.")

    def test_each_scope_component_prevents_mixing_conditions_or_resumed_runs(self):
        changes = {"session_id": "other-session", "condition_id": "other-condition",
                   "image_variant": "blur", "manifest_sha256": "c" * 64,
                   "generation_config_sha256": "d" * 64}
        for key, value in changes.items():
            with self.subTest(key=key):
                record = {**past(1)[0], key: value}
                with self.assertRaisesRegex(HistoryError, "foreign_history_scope"):
                    build(records=[record])

    def test_current_or_future_turn_and_duplicate_turns_are_rejected(self):
        for bad in (past(2), past(1) * 2):
            with self.assertRaises(HistoryError):
                build(1, records=bad)
        with self.assertRaises(HistoryError):
            build(2, records=[past(1)[0], {**past(2)[1], "interaction_id": "q-0"}])

    def test_reference_fields_and_current_prediction_are_rejected(self):
        for field in ("reference_answer", "ground_truth", "ans_full", "answers", "answer"):
            with self.subTest(field=field), self.assertRaisesRegex(HistoryError, "reference_field_forbidden"):
                build(1, records=[{**past(1)[0], "metadata": {field: "secret answer"}}])
        with self.assertRaisesRegex(HistoryError, "current_prediction_forbidden"):
            build_history(current(1, prediction="not yet generated"), past(1), strategy="full",
                          token_counter=synthetic_count, max_history_tokens=1000)

    def test_malformed_types_and_statuses_fail_explicitly(self):
        for field, value in (("turn_index", True), ("turn_index", -1), ("query", ""),
                             ("manifest_sha256", "wrong"), ("interaction_id", None)):
            with self.subTest(field=field), self.assertRaises(HistoryError):
                build_history(current(1, **{field: value}), past(1), strategy="full",
                              token_counter=synthetic_count, max_history_tokens=1000)
        for change in ({"status": "made_up"}, {"status": "error"}, {"prediction": ""}):
            with self.assertRaises(HistoryError):
                build(records=[{**past(1)[0], **change}])

    def test_budget_blocks_full_without_silent_truncation(self):
        result = build_history(current(3), past(3), strategy="full",
                               token_counter=synthetic_count, max_history_tokens=1)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reason"], "history_budget_exceeded")
        self.assertEqual(result["messages"], [])
        self.assertEqual(result["audit"]["visible_turn_indices"], [0, 1, 2])
        self.assertGreater(result["audit"]["history_tokens"], 1)

    def test_bad_token_counts_are_never_accepted(self):
        for counter in (None, lambda _: -1, lambda _: True, lambda _: 3.5):
            with self.subTest(counter=counter), self.assertRaises(HistoryError):
                build_history(current(1), past(1), strategy="full",
                              token_counter=counter, max_history_tokens=1000)

    def test_summary_request_excludes_current_question_and_covers_all_prior_qa(self):
        request, _ = summary(3)
        serialized = json.dumps(request["messages"])
        self.assertNotIn("current unique question 3", serialized)
        for i in range(3):
            self.assertIn(f"current unique question {i}", serialized)
            self.assertIn(f"generated response {i}", serialized)
        self.assertEqual(request["through_turn_index"], 2)
        self.assertEqual(request["max_output_tokens"], 256)

    def test_first_turn_does_not_request_summary_and_missing_prefix_blocks(self):
        for index, records, expected in ((0, [], "not_needed"), (2, [], "blocked")):
            result = prepare_summary_request(current(index), records, token_counter=synthetic_count,
                                              tokenizer_id="synthetic", summary_model="synthetic",
                                              max_input_tokens=1000)
            self.assertEqual(result["status"], expected)

    def test_summary_requires_actual_api_output_then_uses_single_data_message(self):
        self.assertEqual(build(2, "summary")["reason"], "summary_required")
        request, state = summary(2)
        result = build(2, "summary", summary_state=state)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["messages"]), 1)
        self.assertEqual(result["messages"][0]["role"], "user")
        self.assertIn(state["text"], result["messages"][0]["content"])
        self.assertEqual(result["audit"]["visible_turn_indices"], [0, 1])
        self.assertEqual(result["audit"]["summary_request_sha256"], request["request_sha256"])

    def test_summary_cannot_be_reused_after_prefix_changes_or_next_turn(self):
        _, state = summary(1)
        with self.assertRaisesRegex(HistoryError, "stale_or_foreign_summary"):
            build(2, "summary", summary_state=state)
        records = past(1)
        records[0]["prediction"] = "changed previous API response"
        with self.assertRaisesRegex(HistoryError, "stale_or_foreign_summary"):
            build(1, "summary", records=records, summary_state=state)

    def test_summary_tampering_and_wrong_model_are_rejected(self):
        request, state = summary()
        changed = copy.deepcopy(state)
        changed["text"] = "unrecorded text"
        with self.assertRaisesRegex(HistoryError, "summary_state_hash_mismatch"):
            build(1, "summary", summary_state=changed)
        with self.assertRaisesRegex(HistoryError, "summary_model_mismatch"):
            accept_summary(request, "summary", actual_model="other", token_counter=lambda _: 1)
        request["messages"][0]["content"] = "altered request"
        with self.assertRaisesRegex(HistoryError, "summary_request_hash_mismatch"):
            accept_summary(request, "summary", actual_model="synthetic-model", token_counter=lambda _: 1)

    def test_summary_input_and_output_limits(self):
        request = prepare_summary_request(current(2), past(2), token_counter=synthetic_count,
                                          tokenizer_id="synthetic", summary_model="synthetic-model",
                                          max_input_tokens=1)
        self.assertEqual(request["status"], "blocked")
        with self.assertRaisesRegex(HistoryError, "summary_request_not_ready"):
            accept_summary(request, "summary", actual_model="synthetic-model", token_counter=lambda _: 1)
        request, _ = summary()
        with self.assertRaisesRegex(HistoryError, "summary_output_budget_exceeded"):
            accept_summary(request, "summary", actual_model="synthetic-model", token_counter=lambda _: 257)

    def test_resume_serialization_preserves_deterministic_history(self):
        _, state = summary(2)
        before = build(2, "summary", summary_state=state)
        restored = json.loads(json.dumps(state))
        after = build(2, "summary", summary_state=restored)
        self.assertEqual(before, after)
        self.assertEqual(build(2), build(2, records=list(reversed(past(2)))))

    def test_context_check_counts_entire_actual_multimodal_payload(self):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Synthetic Q"},
            {"type": "image_url", "image_url": {"url": "synthetic-only"}},
        ]}]
        observed = []
        def multimodal_counter(value):
            observed.append(value)
            return 90  # artificial including image, never an actual model estimate
        ok = check_context_budget(messages, token_counter=multimodal_counter,
                                  context_window=100, reserved_output_tokens=10)
        blocked = check_context_budget(messages, token_counter=multimodal_counter,
                                       context_window=100, reserved_output_tokens=11)
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(observed, [messages, messages])


if __name__ == "__main__":
    unittest.main()
