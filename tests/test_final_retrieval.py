import unittest

from src.retrieval.final_retrieval import plan_queries, rank_web_candidates


def web(ident, text, rank=1):
    return {"source": "web", "doc_id": ident, "text": text, "rank": rank, "score": 0.9}


class FinalRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.image = {"source": "image", "rank": 1, "text": "Entity: Majesty palm\nnative: Madagascar"}

    def test_grounded_query_keeps_question_and_omits_attributes(self):
        question = "Where is this plant native to?"
        plans = plan_queries(question, [self.image], [], max_queries=3)
        self.assertEqual(plans[0], {"kind": "original", "text": question})
        self.assertEqual(plans[1], {"kind": "grounded", "text": question + " Pictured entity: Majesty palm"})
        self.assertEqual(plans[2], {"kind": "keywords", "text": "plant native"})
        self.assertEqual(plan_queries(question, [self.image], [], max_queries=1), plans[:1])

    def test_conservative_grounding(self):
        for question in ("Where do these plants grow?", "When did this year start?",
                         "What is 2+2?", "What about this plant and that animal?"):
            plans = plan_queries(question, [self.image], [], max_queries=4)
            self.assertNotIn("grounded", [p["kind"] for p in plans])
        plans = plan_queries("Where does the Majesty palm grow?", [self.image], [], max_queries=4)
        self.assertIn("grounded", [p["kind"] for p in plans])
        plans = plan_queries("Where is this native to?", [self.image, self.image], [], max_queries=4)
        self.assertNotIn("grounded", [p["kind"] for p in plans])

    def test_history_only_for_follow_up(self):
        history = ["What is shown here?", "Which vehicle is this?"]
        plans = plan_queries("How much does it weigh?", [], history, max_queries=4)
        context = next(p["text"] for p in plans if p["kind"] == "history")
        self.assertIn(history[-1], context)
        self.assertNotIn(history[0], context)
        for question in ("What is the capital of France?", "Is it safe to eat raw spinach?",
                         "Where do polar bears spend their winters?"):
            plans = plan_queries(question, [], history, max_queries=4)
            self.assertNotIn("history", [p["kind"] for p in plans])
        self.assertEqual(plan_queries("RED panda?", [], [], max_queries=3),
                         [{"kind": "original", "text": "RED panda?"}])

    def test_rrf_counts_one_vote_per_page_and_query(self):
        plans = [{"kind": "original", "text": "plant habitat"}, {"kind": "keywords", "text": "plant"}]
        first = [web("https://host/page_chunk_1", "plant habitat", 1),
                 web("https://host/page_chunk_2", "another chunk", 2), web("other", "colors", 3)]
        second = [web("https://HOST/page_chunk_3", "next chunk")]
        docs, audit = rank_web_candidates(plans, [first, second], limit=3)
        self.assertEqual([d["doc_id"] for d in docs], [first[0]["doc_id"], "other"])
        self.assertEqual([d["rank"] for d in docs], [1, 2])
        self.assertEqual([v["kind"] for v in audit[0]["votes"]], ["original", "keywords"])
        self.assertEqual(first[-1]["rank"], 3)

    def test_diversity_preserves_distinct_short_claims(self):
        responses = [[web("a", "Cats chase dogs."), web("b", "CATS CHASE DOGS!", 2),
                      web("c", "Dogs chase cats.", 3)]]
        docs, audit = rank_web_candidates([{"kind": "original", "text": "Who chases whom?"}],
                                          responses, limit=3)
        self.assertEqual([row["doc_id"] for row in docs], ["a", "c"])
        self.assertEqual(audit[1]["status"], "duplicate_snippet")

    def test_rerank_anchors_on_original_and_audits_optional_hint(self):
        plans = plan_queries("Where is this plant native to?", [self.image], [], max_queries=2)
        docs = [web("x", "A desert animal"), web("y", "A plant in a temperate habitat", 2)]
        calls = []

        def rerank(query, snippets):
            calls.append(query)
            # The tentative image hint and the original query disagree.
            target = "A desert animal" if "Pictured entity:" in query else "A plant in a temperate habitat"
            return [float(text == target) for text in snippets]

        selected, audit = rank_web_candidates(plans, [docs, docs], limit=1, rerank=rerank)
        self.assertEqual(calls, [p["text"] for p in plans])
        self.assertEqual(selected[0]["doc_id"], "y")
        self.assertTrue(all("rerank_grounded" in row for row in audit))
        with self.assertRaises(ValueError):
            rank_web_candidates(plans, [docs, docs], limit=1, rerank=lambda q, texts: [float("nan")])


if __name__ == "__main__":
    unittest.main()
