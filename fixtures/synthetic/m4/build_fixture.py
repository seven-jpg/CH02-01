"""Build a tiny SYNTHETIC M4 handoff example. Not official experiment data."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.contracts.m4 import file_sha256, object_sha256, query_sha256, request_sha256


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rows(path, values):
    path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values), encoding="utf-8")


def build(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "images").mkdir(exist_ok=True)
    image = directory / "images" / "fixture.png"
    image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="))
    image_hash = file_sha256(image)
    samples = [{"interaction_id": f"synthetic-{i}", "session_id": "synthetic-session",
        "turn_index": i, "split": "eval", "domain": "synthetic", "query_category": "synthetic",
        "image_group_id": "synthetic-image", "images": {"clean": {
            "image_path": "images/fixture.png", "image_sha256": image_hash}}} for i in range(2)]
    manifest = {"schema_version": "m4.v1", "classification": "synthetic",
        "dataset_id": "synthetic-contract-fixture", "revision": "0" * 40, "samples": samples}
    dump(directory / "manifest.json", manifest)
    manifest_hash = file_sha256(directory / "manifest.json")
    conditions = {"schema_version": "m4.v1", "conditions": [
        {"condition_id": "text_web_none", "uses_image": False, "evidence_mode": "web", "history_strategy": "none"},
        {"condition_id": "vision_web_none", "uses_image": True, "evidence_mode": "web", "history_strategy": "none"},
        {"condition_id": "vision_fusion_none", "uses_image": True, "evidence_mode": "fusion_fixed", "history_strategy": "none"},
        {"condition_id": "vision_fusion_full", "uses_image": True, "evidence_mode": "fusion_fixed", "history_strategy": "full"}]}
    dump(directory / "conditions.json", conditions)
    questions, answers, evidence, requests, predictions, scores = [], [], [], [], [], []
    generation_hash = object_sha256({"synthetic": "generation-v1"})
    for sample in samples:
        common = {k: sample[k] for k in ("interaction_id", "session_id", "turn_index", "split")}
        common.update(schema_version="m4.v1", manifest_sha256=manifest_hash)
        questions.append({**common, "domain": "synthetic", "query_category": "synthetic",
                          "query": f"Synthetic question {sample['turn_index']}?"})
        answers.append({**common, "answer": "Synthetic reference, evaluation only"})
        for condition in conditions["conditions"]:
            ident = condition["condition_id"]
            base = {**common, "condition_id": ident, "image_variant": "clean", "run_id": "synthetic-run", "status": "ok"}
            web_doc = {"source": "web", "doc_id": "synthetic-web", "text": "Synthetic web fact.", "rank": 1, "score": 0.9}
            image_doc = {"source": "image", "doc_id": "synthetic-image", "text": "Synthetic image fact.", "rank": 1, "score": None}
            candidates = {"web": [web_doc], "image": [image_doc]}
            selected = [web_doc] if condition["evidence_mode"] == "web" else [web_doc, image_doc]
            evidence.append({**base, "query": questions[-1]["query"], "candidates": candidates,
                "query_image_sha256": None if condition["evidence_mode"] == "web" else image_hash,
                "selected": selected, "retrieval_config_sha256": object_sha256({"synthetic": "retrieval"})})
            history, refs = [], []
            if condition["history_strategy"] == "full" and sample["turn_index"]:
                previous = next(row for row in predictions if row["condition_id"] == ident and row["turn_index"] == 0)
                history = [{"role": "user", "content": questions[0]["query"]},
                           {"role": "assistant", "content": previous["prediction"]}]
                refs = [{"interaction_id": previous["interaction_id"], "prediction_sha256": query_sha256(previous["prediction"])}]
            effective = {"query": questions[-1]["query"], "image_sha256": image_hash if condition["uses_image"] else None,
                "evidence": selected, "history": history, "provider": "synthetic", "model": "synthetic-no-api",
                "generation_parameters": {"temperature": 0, "max_tokens": 75},
                "system_prompt": "SYNTHETIC TEST ONLY", "user_prompt": questions[-1]["query"] + "\nSynthetic evidence attached."}
            req_hash = request_sha256(effective)
            requests.append({**base, "generation_config_sha256": generation_hash,
                "effective_input": effective, "request_sha256": req_hash, "history_turns": refs})
            prediction = f"Synthetic answer {sample['turn_index']} from {ident}"
            predictions.append({**base, "generation_config_sha256": generation_hash,
                "prediction": prediction, "request_sha256": req_hash})
            scores.append({**base, "verdict": "WRONG", "prediction_sha256": query_sha256(prediction),
                "evaluation_config_sha256": object_sha256({"synthetic": "judge"})})
    for name, values in (("questions", questions), ("answers", answers), ("evidence", evidence),
                         ("requests", requests), ("predictions", predictions), ("scores", scores)):
        rows(directory / f"{name}.jsonl", values)
    return directory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.output)
    print("Synthetic fixture written; not official data or performance.")
