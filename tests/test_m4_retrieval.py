"""M4 检索/融合纯函数测试：不加载索引、模型或网络。"""
from __future__ import annotations

import unittest

from scripts.retrieve_m4 import build_evidence_row, candidate_usable
from src.retrieval.fusion import (
    Allocation,
    FusionError,
    allocation_for_mode,
    dedupe_candidates,
    ordered_candidates,
    quality_trigger,
    select_evidence,
)
from src.retrieval.image_retrieval import (
    ImageRetrievalConfig,
    pick_entity,
    render_entity_text,
    _doc_id,
)


def doc(source: str, doc_id: str, text: str, rank: int = 1, score: float | None = 0.5):
    return {"source": source, "doc_id": doc_id, "text": text, "rank": rank, "score": score}


PLAN = {
    "retrieval": {
        "total_evidence_chars": 12,
        "fixed_allocation": {"web": 5, "image": 7},
        "adaptive_allocation": {"web": 8, "image": 4},
        "web_only_allocation": {"web": 12, "image": 0},
        "image_only_allocation": {"web": 0, "image": 12},
    }
}


class FusionTests(unittest.TestCase):
    def test_order_and_quota(self):
        candidates = {
            "web": [doc("web", "w1", "w" * 10)],
            "image": [doc("image", "i1", "i" * 10)],
        }
        selected, used = select_evidence(candidates, Allocation(5, 7), 12)
        self.assertEqual([item["source"] for item in selected], ["web", "image"])
        self.assertEqual(selected[0]["text"], "w" * 5)
        self.assertEqual(selected[1]["text"], "i" * 7)
        self.assertEqual(used, {"web": 5, "image": 7})

    def test_shortage_does_not_backfill(self):
        candidates = {
            "web": [doc("web", "w1", "w" * 2)],
            "image": [doc("image", "i1", "i" * 10)],
        }
        selected, used = select_evidence(candidates, Allocation(5, 7), 12)
        self.assertEqual(used, {"web": 2, "image": 7})
        self.assertEqual(len(selected[0]["text"]), 2)
        self.assertEqual(len(selected[1]["text"]), 7)

    def test_exact_text_dedupe_keeps_first(self):
        candidates = {
            "web": [doc("web", "w1", "same text")],
            "image": [doc("image", "i1", "same text")],
        }
        selected, used = select_evidence(candidates, Allocation(5, 7), 12)
        self.assertEqual([item["source"] for item in selected], ["web"])
        self.assertEqual(used, {"web": 5, "image": 0})

    def test_tie_breaks_by_doc_id(self):
        candidates = {
            "web": [doc("web", "z", "z"), doc("web", "a", "a")],
            "image": [],
        }
        ordered = ordered_candidates(candidates)
        self.assertEqual([item["doc_id"] for item in ordered], ["a", "z"])

    def test_duplicate_source_doc_id_rejected(self):
        candidates = {
            "web": [doc("web", "w1", "a"), doc("web", "w1", "b")],
            "image": [],
        }
        with self.assertRaises(FusionError):
            ordered_candidates(candidates)

    def test_bad_source_rejected(self):
        candidates = {"web": [doc("image", "i1", "x")], "image": []}
        with self.assertRaises(FusionError):
            ordered_candidates(candidates)

    def test_quality_trigger_strict_less_than(self):
        quality = {"status": "ok", "brightness": 10, "sharpness": 10}
        self.assertFalse(quality_trigger(quality, 10, 10))
        self.assertTrue(quality_trigger({**quality, "brightness": 9}, 10, 10))
        self.assertTrue(quality_trigger({**quality, "sharpness": 9.99}, 10, 10))
        self.assertFalse(quality_trigger({"status": "error"}, 10, 10))

    def test_quality_trigger_requires_thresholds(self):
        with self.assertRaises(FusionError):
            quality_trigger({"status": "ok", "brightness": 1, "sharpness": 1}, None, 10)

    def test_allocation_modes(self):
        self.assertEqual(allocation_for_mode("web", triggered=False, total_chars=12, plan=PLAN).as_dict(),
                         {"web": 12, "image": 0})
        self.assertEqual(allocation_for_mode("image", triggered=False, total_chars=12, plan=PLAN).as_dict(),
                         {"web": 0, "image": 12})
        self.assertEqual(allocation_for_mode("fusion_fixed", triggered=True, total_chars=12, plan=PLAN).as_dict(),
                         {"web": 5, "image": 7})
        self.assertEqual(allocation_for_mode("fusion_adaptive", triggered=False, total_chars=12, plan=PLAN).as_dict(),
                         {"web": 5, "image": 7})
        self.assertEqual(allocation_for_mode("fusion_adaptive", triggered=True, total_chars=12, plan=PLAN).as_dict(),
                         {"web": 8, "image": 4})

    def test_image_only_ignores_web_from_shared_candidate_pool(self):
        image_sha = "a" * 64
        sample = {"interaction_id": "q1", "session_id": "s1", "turn_index": 0,
                  "split": "test", "images": {"clean": {"image_sha256": image_sha}}}
        image = {"status": "ok", "docs": [doc("image", "i1", "i" * 15)]}
        candidate = {
            "web": {"status": "ok", "docs": [doc("web", "w1", "web hit")]},
            "image": image, "image_file_status": "ok",
        }
        result = build_evidence_row(
            key=("vision_image_none", "q1", "clean"), sample=sample, question={"query": "What is this?"},
            condition={"evidence_mode": "image", "uses_image": True}, candidate=candidate,
            run_id="task1", manifest_sha="manifest", plan_sha="plan", retrieval_config_sha="config",
            plan=PLAN, quality=None,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["source_status"], {"web": "not_requested", "image": "ok"})
        self.assertEqual(result["candidates"]["web"], [])
        self.assertEqual([item["text"] for item in result["selected"]], ["i" * 12])
        self.assertEqual(result["query_image_sha256"], image_sha)
        candidate["web"] = {"status": "not_requested", "docs": []}
        self.assertTrue(candidate_usable(candidate, need_image_query=True, need_web_query=False))
        self.assertFalse(candidate_usable(candidate, need_image_query=True))

    def test_dedupe_preserves_web_before_image(self):
        candidates = {
            "image": [doc("image", "i1", "image")],
            "web": [doc("web", "w1", "web")],
        }
        ordered = dedupe_candidates(ordered_candidates(candidates))
        self.assertEqual([item["source"] for item in ordered], ["web", "image"])


class ImageTextTests(unittest.TestCase):
    def test_render_entity_text_is_deterministic(self):
        attributes = {"summary": "A thing.", "type": ["a", "b"], "nested": {"z": 1, "a": 2}}
        first = render_entity_text("Thing", attributes)
        second = render_entity_text("Thing", attributes)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("Entity: Thing\n"))
        self.assertIn("summary: A thing.\n", first)
        self.assertIn('type: ["a","b"]\n', first)
        self.assertIn('nested: {"a":2,"z":1}', first)

    def test_pick_entity_prefers_entity_with_attributes(self):
        metadata = {
            "entities": '["A", "B"]',
            "info": '{"A": {}, "B": {"summary": "x"}}',
        }
        self.assertEqual(pick_entity(metadata), ("B", {"summary": "x"}))

    def test_pick_entity_falls_back_to_first_name(self):
        metadata = {"entities": '["A", "B"]', "info": '{"A": {}, "B": {}}'}
        self.assertEqual(pick_entity(metadata), ("A", {}))

    def test_doc_id_is_stable_and_distinct(self):
        self.assertEqual(_doc_id("1", "Aplets & Cotlets"), _doc_id("1", "Aplets & Cotlets"))
        self.assertNotEqual(_doc_id("1", "Aplets & Cotlets"), _doc_id("1", "Other"))
        self.assertNotIn("\n", _doc_id("1", "A\nB"))

    def test_config_rejects_moving_revision(self):
        with self.assertRaises(ValueError):
            ImageRetrievalConfig.from_dict({
                "index_repo": "r", "index_revision": "main",
                "model_id": "m", "model_revision": "abc123",
                "top_k": 1,
            })


if __name__ == "__main__":
    unittest.main()
