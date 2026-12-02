#!/usr/bin/env python3
"""Run M4 generation with Llama 3.2 11B Vision Instruct."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict
import hashlib
from io import BytesIO
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.text_agent import TextAgent, retry_generate
from scripts.check_m4_artifacts import Checker, parser as checker_parser
from src.contracts.m4 import (
    ContractError, canonical_json, config_sha256, file_sha256, find_secret_keys, is_sha256,
    load_json, object_sha256, parse_json, read_jsonl, render_user_prompt,
    request_sha256, row_key, safe_image_path,
)
from src.experiments.m4 import GENERATION_SNAPSHOT_EXPERIMENTS
from src.history.m4 import (
    HistoryError, accept_summary, build_history, check_context_budget,
    prepare_summary_request,
)

M3_GENERATION = ROOT / "experiments/m3/generation.json"
CLOUDFLARE_MODEL = "@cf/meta/llama-3.2-11b-vision-instruct"
CLOUDFLARE_ENDPOINT = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/" + CLOUDFLARE_MODEL
MODEL_FIELDS = ("provider", "model", "endpoint")
PARAMETERS = ("temperature", "top_p", "max_tokens", "seed")
IDENTITY = ("schema_version", "manifest_sha256", "interaction_id", "session_id",
            "turn_index", "split")


def image_part(root, entry):
    path = safe_image_path(root, entry["image_path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["image_sha256"]:
        raise ContractError("Image bytes differ from the manifest")
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ContractError("NVIDIA vision requires the shared image in JPEG or PNG format")
    url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": url}}


def make_messages(effective, image):
    content = effective["user_prompt"]
    if image is not None:
        content = [{"type": "text", "text": content}, image]
    return [{"role": "system", "content": effective["system_prompt"]},
            *effective["history"], {"role": "user", "content": content}]


class RequestLimit(Exception):
    pass


class ProviderPause(RequestLimit):
    pass


class ProviderCalls:
    def __init__(self, generation, limit, neuron_budget=None):
        self.generation = generation
        self.limit = limit
        self.neuron_budget = neuron_budget
        self.agent = TextAgent(generation)
        if not self.agent.credential_configured():
            credentials = ("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN"
                           if self.agent.provider == "cloudflare" else "NVIDIA_API_KEY")
            raise ContractError(f"Load {credentials} in this process before making requests")
        if self.agent.provider == "cloudflare":
            account_id = os.environ["CLOUDFLARE_ACCOUNT_ID"]
            if len(account_id) != 32 or any(char not in "0123456789abcdef" for char in account_id):
                raise ContractError("Invalid Cloudflare account ID")

    @property
    def endpoint_sha256(self):
        return hashlib.sha256(self.agent.endpoint.encode("utf-8")).hexdigest()

    def __call__(self, messages, *, max_tokens=None):
        if self.limit < 1:
            raise RequestLimit
        if self.neuron_budget is not None and self.neuron_budget <= 0:
            raise ProviderPause("neuron_budget_reached")
        agent = self.agent
        if max_tokens is not None:
            agent = TextAgent({**self.generation, "max_tokens": max_tokens},
                              session=self.agent.session)
        started = time.monotonic()
        response, error, retries = retry_generate(
            agent, messages, max_retries=min(self.limit - 1, self.generation.get("max_retries", 0)),
            backoff_s=self.generation.get("retry_backoff_s", 1.0))
        self.limit -= retries + 1
        if self.neuron_budget is not None and response:
            if response.neurons is None:
                self.neuron_budget = 0
            else:
                self.neuron_budget -= response.neurons
        usage = asdict(response) if response else {}
        usage.pop("response", None)
        return response, error, {**usage, "elapsed_s": time.monotonic() - started,
                                 "attempts": retries + 1}


class ModelCounter:
    """Use the frozen local Llama chat processor and its image preprocessing."""

    def __init__(self, directory):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(str(directory), local_files_only=True)

    def text(self, content):
        return len(self.processor.tokenizer.encode(content, add_special_tokens=False))

    def chat(self, messages):
        from PIL import Image

        formatted, images = [], []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    encoded = part["image_url"]["url"].split(",", 1)[1]
                    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                        images.append(image.convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            formatted.append({"role": message["role"], "content": parts})
        prompt = self.processor.apply_chat_template(formatted, tokenize=False,
                                                    add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=images or None,
                                add_special_tokens=False)
        return len(inputs["input_ids"][0])


class CloudflareCounter:
    """Llama 3 text tokens plus an upper bound for one Workers AI image."""

    # Four vision tiles with 1,601 tokens each and one image marker.
    IMAGE_TOKENS = 6405

    def __init__(self, directory, tokenizer_id):
        from tokenizers import Tokenizer

        path = directory / "tokenizer.json"
        if tokenizer_id != "cloudflare-llama32-vision/" + file_sha256(path):
            raise ContractError("Cloudflare tokenizer bytes differ from the snapshot")
        self.tokenizer = Tokenizer.from_file(str(path))

    def text(self, content):
        return len(self.tokenizer.encode(content, add_special_tokens=False).ids)

    def chat(self, messages):
        prompt = ["<|begin_of_text|>"]
        images = 0
        for message in messages:
            prompt.append(f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n")
            content = message["content"]
            if isinstance(content, list):
                images += sum(part["type"] == "image_url" for part in content)
                content = "".join(part["text"] for part in content if part["type"] == "text")
            prompt.extend((content.strip(), "<|eot_id|>"))
        if images > 1:
            raise ContractError("Cloudflare token counting supports one image per request")
        prompt.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return self.text("".join(prompt)) + images * self.IMAGE_TOKENS


def atomic_write(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8", newline="\n")
    temp.replace(path)


def export_rows(path, rows):
    atomic_write(path, "".join(canonical_json(row) + "\n" for row in rows))


def prior_runs(request_paths, prediction_paths):
    def key(row):
        return (row["run_id"], *row_key(row))

    requests = {}
    for path in request_paths:
        for row in read_jsonl(path):
            identity = key(row)
            if identity in requests and requests[identity] != row:
                raise ContractError("Conflicting source request records")
            requests[identity] = row
    result = {}
    for path in prediction_paths:
        for prediction in read_jsonl(path):
            request = requests.get(key(prediction))
            if not request or request.get("status") != "ok" or prediction.get("status") != "ok":
                continue
            digest = request_sha256(request["effective_input"])
            if (digest == request["request_sha256"] == prediction.get("request_sha256")
                    and request["generation_config_sha256"] == prediction.get("generation_config_sha256")
                    and isinstance(prediction.get("prediction"), str) and prediction["prediction"].strip()):
                result[(prediction["interaction_id"], digest)] = prediction
    return result


def generate_turn(base, question, image_entry, condition, evidence, previous, *, generation,
                  history_config, image_root, send, counter, cached, reuse, save_summary):
    def blocked(code):
        request = {**base, "status": "blocked", "error_code": code, "effective_input": None,
                   "request_sha256": None, "history_turns": []}
        return request, {**base, "status": "blocked", "error_code": code,
                         "request_sha256": None, "prediction": None}

    if evidence["status"] in ("error", "blocked"):
        return blocked("retrieval_failed")
    selected = evidence["selected"]
    current = {**base, "query": question["query"]}
    strategy = condition["history_strategy"]
    history, refs, audit, summary_state = [], [], {}, None
    if strategy != "none":
        if strategy == "summary" and base["turn_index"] > 0:
            output_limit = history_config["summary_max_output_tokens"]
            prepared = prepare_summary_request(
                current, previous, token_counter=counter.chat,
                tokenizer_id=history_config["token_counter_id"], summary_model=generation["model"],
                max_input_tokens=history_config["max_input_tokens"] - output_limit,
                max_output_tokens=output_limit)
            if prepared["status"] != "ok":
                return blocked(prepared["reason"])
            summary_state = (cached or {}).get("summary_state")
            if not summary_state or summary_state["summary_request_sha256"] != prepared["request_sha256"]:
                response, error, usage = send(prepared["messages"], max_tokens=output_limit)
                if not error:
                    try:
                        summary_state = accept_summary(
                            prepared, response.response,
                            actual_model=response.response_model or generation["model"],
                            token_counter=counter.text)
                    except HistoryError as exc:
                        error = str(exc)
                summary_record = {**base, "status": "error" if error else "ok",
                                  "error_code": error, "request": prepared,
                                  "usage": usage, "summary_state": summary_state if not error else None}
                save_summary(summary_record)
                if error:
                    return blocked("summary_" + error if not error.startswith("summary_") else error)
        history_result = build_history(
            current, previous, strategy=strategy, summary_state=summary_state,
            token_counter=counter.chat, max_history_tokens=history_config["max_history_tokens"])
        if history_result["status"] != "ok":
            return blocked(history_result["reason"])
        history, audit = history_result["messages"], history_result["audit"]
        refs = audit["history_turns"]

    image = image_part(image_root, image_entry) if condition["uses_image"] else None
    effective = {**{field: generation[field] for field in MODEL_FIELDS},
                 "model_revision": generation.get("model_revision"), "query": current["query"],
                 "image_sha256": image_entry["image_sha256"] if image else None,
                 "evidence": selected, "history": history,
                 "generation_parameters": {key: generation[key] for key in PARAMETERS if key in generation},
                 "system_prompt": generation["prompt"]["system"],
                 "user_prompt": render_user_prompt(generation["prompt"]["user"], current["query"], selected)}
    messages = make_messages(effective, image)
    if counter:
        budget = check_context_budget(messages, token_counter=counter.chat,
                                      context_window=history_config["max_input_tokens"],
                                      reserved_output_tokens=generation["max_tokens"])
        if budget["status"] != "ok":
            return blocked(budget["reason"])
        # The helper hashes wire messages internally; publish only the count and limits.
        audit["context_budget"] = {key: value for key, value in budget.items()
                                   if key != "messages_sha256"}
    digest = request_sha256(effective)
    request = {**base, "effective_input": effective, "request_sha256": digest,
               "history_turns": refs, "history_audit": audit}
    prediction = {**base, "request_sha256": digest}
    source = reuse.get((base["interaction_id"], digest))
    if source:
        origin = {key: source[key] for key in ("run_id", "condition_id", "interaction_id", "image_variant")}
        return ({**request, "status": "ok", "usage": {"attempts": 0}},
                {**prediction, "status": "ok", "prediction": source["prediction"], "reused_from": origin})
    response, error, usage = send(messages)
    outcome = {"status": "error" if error else "ok", "error_code": error}
    return ({**request, **outcome, "usage": usage},
            {**prediction, **outcome, "prediction": response.response if response else None})


def run(checker, generation, history_config, args, send, counter=None, snapshot=None):
    reuse = prior_runs(args.reuse_requests, args.reuse_predictions)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / ".checkpoint.sqlite3"
    if not checkpoint.exists() and any(out.iterdir()):
        raise ContractError("Choose an empty generation directory for a new run")
    generation_hash = config_sha256(generation)
    scope = object_sha256({
        "run_id": args.run_id, "generation": generation, "history": history_config,
        "inputs": checker.report["input_files_sha256"], "scope": sorted(checker.expected),
        "reuse": [file_sha256(path) for path in args.reuse_requests + args.reuse_predictions],
        "snapshot": snapshot,
    })
    stopped = False
    with closing(sqlite3.connect(checkpoint)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS run_scope (id INTEGER PRIMARY KEY CHECK(id = 1), digest TEXT)")
            db.execute("INSERT OR IGNORE INTO run_scope VALUES (1, ?)", (scope,))
            if db.execute("SELECT digest FROM run_scope").fetchone()[0] != scope:
                raise ContractError("Output belongs to another run or input configuration")
            db.execute("CREATE TABLE IF NOT EXISTS turns (key TEXT PRIMARY KEY, request TEXT, prediction TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS summaries (key TEXT PRIMARY KEY, record TEXT)")
        previous = defaultdict(list)
        ordered = sorted(checker.expected, key=lambda key:
                         (key[0] != "vision_fusion_summary", key[0], key[2], checker.questions[key[1]]["session_id"],
                          checker.questions[key[1]]["turn_index"]))
        for condition_id, ident, variant in ordered:
            question = checker.questions[ident]
            key = canonical_json([condition_id, ident, variant])
            queue = previous[(condition_id, variant, question["session_id"])]
            prior = db.execute("SELECT request, prediction FROM turns WHERE key = ?", (key,)).fetchone()
            if prior:
                prediction = parse_json(prior[1])
                if not getattr(args, "retry_errors", False) or prediction["status"] != "error":
                    queue.append({**prediction, "query": question["query"]})
                    continue
            base = {**{field: question[field] for field in IDENTITY},
                    "condition_id": condition_id, "image_variant": variant, "run_id": args.run_id,
                    "generation_config_sha256": generation_hash}
            cached = db.execute("SELECT record FROM summaries WHERE key = ?", (key,)).fetchone()

            def save_summary(record):
                with db:
                    db.execute("INSERT OR REPLACE INTO summaries VALUES (?, ?)",
                               (key, canonical_json(record)))

            try:
                request, prediction = generate_turn(
                    base, question, checker.samples[ident]["images"][variant],
                    checker.conditions[condition_id], checker.rows["evidence"][(condition_id, ident, variant)],
                    queue, generation=generation, history_config=history_config, image_root=checker.args.image_root,
                    send=send, counter=counter, cached=parse_json(cached[0]) if cached else None,
                    reuse=reuse, save_summary=save_summary)
            except ProviderPause as exc:
                print(f"Provider paused the run ({exc}). Resume with the same inputs and output directory.")
                stopped = True
                break
            except RequestLimit:
                stopped = True
                break
            if prior:
                earlier = parse_json(prior[0])
                earlier_usage = earlier.get("usage", {}).copy()
                prior_failures = earlier_usage.pop("prior_failures", [])
                request["usage"]["prior_failures"] = [*prior_failures, {
                    "error_code": earlier["error_code"], "usage": earlier_usage,
                }]
            with db:
                db.execute("INSERT INTO turns VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE "
                           "SET request = excluded.request, prediction = excluded.prediction",
                           (key, canonical_json(request), canonical_json(prediction)))
            queue.append({**prediction, "query": question["query"]})
        rows = db.execute("SELECT request, prediction FROM turns ORDER BY rowid").fetchall()
        export_rows(out / "requests.jsonl", (parse_json(row[0]) for row in rows))
        export_rows(out / "predictions.jsonl", (parse_json(row[1]) for row in rows))
        summaries = db.execute("SELECT record FROM summaries ORDER BY rowid").fetchall()
        if summaries:
            export_rows(out / "summaries.jsonl", (parse_json(row[0]) for row in summaries))
        atomic_write(out / "generation.json", canonical_json(generation) + "\n")
    failures = sum(parse_json(row[1])["status"] != "ok" for row in rows)
    print(f"Records: {len(rows)}/{len(ordered)}. Technical failures: {failures}.")
    return 2 if stopped or failures else 0


def smoke(args):
    generation = load_json(M3_GENERATION)
    if args.provider == "cloudflare":
        generation.update(provider="cloudflare", model=CLOUDFLARE_MODEL, endpoint=CLOUDFLARE_ENDPOINT)
    manifest = load_json(args.manifest)
    samples = Checker.validate_manifest(manifest)
    ident = args.interaction_id or next(iter(samples))
    entry = samples[ident]["images"]["clean"]
    image = image_part(args.image_root, entry)
    prompt = "Describe one clearly visible detail in the attached image."
    messages = make_messages({"system_prompt": "Answer briefly using the attached image.",
                              "user_prompt": prompt, "history": []}, image)
    info = {**{field: generation[field] for field in MODEL_FIELDS + PARAMETERS},
            "manifest_sha256": file_sha256(args.manifest), "interaction_id": ident,
            "image_path": entry["image_path"], "image_sha256": entry["image_sha256"],
            "system_prompt": messages[0]["content"], "user_prompt": prompt,
            "status": "offline_only"}
    if args.live:
        if not args.output:
            raise ContractError("Live smoke checks require --output for their audit")
        with args.output.open("x", encoding="utf-8", newline="\n") as log:
            try:
                response, error, usage = ProviderCalls(generation, 1)(messages)
            except ContractError:
                log.write(canonical_json({**info, "status": "not_sent", "error_code": "credentials_unavailable"}) + "\n")
                raise
            info.update(status="error" if error else "ok", error_code=error,
                        usage=usage, prediction=response.response if response else None)
            log.write(canonical_json(info) + "\n")
    print(canonical_json(info))
    return 2 if info["status"] == "error" else 0


def batch(args):
    snapshot = load_json(args.snapshot)
    if find_secret_keys(snapshot):
        raise ContractError("Credentials cannot be stored in the snapshot")
    plan = snapshot["plan"]
    conditions = snapshot["conditions"]
    manifest_hash = file_sha256(args.manifest)
    manifests = snapshot["manifests"]
    # Older generation snapshots implicitly bound their only manifest role.
    generation_role = snapshot.get("generation_manifest_role")
    if generation_role is None and len(manifests) == 1:
        generation_role = next(iter(manifests))
    generation_frozen = (snapshot.get("record_type") == "generation_snapshot"
                         and snapshot.get("generation_frozen") is True
                         and args.experiment in GENERATION_SNAPSHOT_EXPERIMENTS
                         and snapshot.get("selected_experiments") == [args.experiment]
                         and generation_role == args.role)
    fully_frozen = (snapshot.get("record_type") == "configuration_snapshot"
                    and snapshot.get("configuration_frozen") is True)
    if (not (fully_frozen or generation_frozen)
            or snapshot.get("plan_sha256") != config_sha256(plan)
            or snapshot.get("conditions_sha256") != config_sha256(conditions)
            or manifests.get(args.role, {}).get("file_sha256") != manifest_hash):
        raise ContractError("Snapshot does not bind this plan, condition table and manifest")
    experiments = [exp for exp in plan["experiments"]
                   if exp["experiment_id"] == args.experiment and args.role in exp["manifest_roles"]]
    if len(experiments) != 1 or args.experiment not in snapshot["selected_experiments"]:
        raise ContractError("Experiment/manifest role is not included in the snapshot")
    exp = experiments[0]
    available_conditions = exp.get("new_conditions", exp["conditions"]) if generation_frozen else exp["conditions"]
    if args.experiment == "exp5" and args.role == "target_test":
        if not (generation_frozen and is_sha256(snapshot.get("target_selection_sha256"))
                and is_sha256(snapshot.get("target_full_evidence_sha256"))):
            raise ContractError("Target test generation requires frozen development choices and precomputed evidence")
        if "target_selected_conditions" in snapshot:
            frozen_conditions = snapshot["target_selected_conditions"]
            if (not isinstance(frozen_conditions, list) or not frozen_conditions
                    or any(name not in available_conditions for name in frozen_conditions)
                    or len(frozen_conditions) != len(set(frozen_conditions))):
                raise ContractError("Invalid frozen target test conditions")
            if args.condition and set(args.condition) != set(frozen_conditions):
                raise ContractError("Explicit conditions must match the frozen target test selection")
            available_conditions = frozen_conditions
        elif not args.condition:
            raise ContractError("Legacy target test snapshot requires explicit --condition or a refreshed snapshot")
    if not set(args.condition or available_conditions) <= set(available_conditions):
        raise ContractError("Condition is outside the frozen experiment")
    if not set(args.variant or exp["variants"]) <= set(exp["variants"]):
        raise ContractError("Image variant is outside the frozen experiment")
    if generation_frozen and snapshot.get("generation_inputs") != {
            "questions": file_sha256(args.questions), "evidence": file_sha256(args.evidence)}:
        raise ContractError("Snapshot does not bind these questions and evidence")
    generation = plan["generation"]
    m3 = load_json(M3_GENERATION)
    supported = ({**m3, "provider": "cloudflare", "model": CLOUDFLARE_MODEL, "endpoint": CLOUDFLARE_ENDPOINT}
                 if generation.get("provider") == "cloudflare" else m3)
    if any(generation.get(key) != supported.get(key) for key in MODEL_FIELDS + PARAMETERS):
        raise ContractError("Frozen generation must use Llama 3.2 11B Vision Instruct and the M3 parameters")
    if generation.get("vision_verified") is not True:
        raise ContractError("A real vision check is required before formal generation")

    check_args = checker_parser().parse_args([
        "--conditions", str(args.snapshot), "--manifest", str(args.manifest),
        "--questions", str(args.questions), "--image-root", str(args.image_root),
        "--evidence", str(args.evidence),
    ])
    check_args.condition = args.condition or available_conditions
    check_args.variant = args.variant or exp["variants"]
    checker = Checker(check_args)
    checker.initialize(conditions_config=conditions)
    if checker.manifest["classification"] != "official":
        raise ContractError("Formal generation requires the official manifest")
    checker.plan = plan
    checker.rows["evidence"] = checker.read_stage("evidence")
    checker.check_evidence()
    history_config = plan["history"]
    uses_history = any(row["history_strategy"] != "none" for row in checker.conditions.values())
    counter = None
    if uses_history:
        if (not args.tokenizer_dir or not args.tokenizer_dir.is_dir()
                or not history_config.get("token_counter_id")
                or type(history_config.get("max_input_tokens")) is not int
                or history_config["max_input_tokens"] <= history_config["summary_max_output_tokens"]):
            raise ContractError("History requires the frozen model processor and context budget")
        if generation["provider"] == "cloudflare":
            counter = CloudflareCounter(args.tokenizer_dir, history_config["token_counter_id"])
        else:
            counter = ModelCounter(args.tokenizer_dir)
    if args.max_api_requests is None:
        print(f"Offline preflight passed for {len(checker.expected)} condition/turn/variant rows.")
        return 0
    if args.max_neurons is not None and generation["provider"] != "cloudflare":
        raise ContractError("A neuron budget requires Cloudflare")
    if args.resume_endpoint_sha256 and (generation["provider"] != "cloudflare"
                                        or not is_sha256(args.resume_endpoint_sha256)
                                        or not (args.output / ".checkpoint.sqlite3").is_file()):
        raise ContractError("Cloudflare account changes require an existing checkpoint and its original endpoint hash")
    calls = ProviderCalls(generation, args.max_api_requests, neuron_budget=args.max_neurons)
    run_identity = {"snapshot_sha256": file_sha256(args.snapshot),
                    "service_endpoint_sha256": args.resume_endpoint_sha256 or calls.endpoint_sha256}

    def send(messages, **kwargs):
        response, error, usage = calls(messages, **kwargs)
        if error in {"http_401", "http_402", "http_403", "http_410", "http_429", "cloudflare_model_license_required"}:
            raise ProviderPause(error)
        return response, error, {**usage, "service_endpoint_sha256": calls.endpoint_sha256}

    return run(checker, generation, history_config, args, send, counter, snapshot=run_identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("smoke", help="Build or send one real-image request")
    probe.add_argument("--provider", choices=("cloudflare", "nvidia"), default="cloudflare")
    probe.add_argument("--manifest", type=Path, required=True)
    probe.add_argument("--image-root", type=Path, required=True)
    probe.add_argument("--interaction-id")
    probe.add_argument("--live", action="store_true")
    probe.add_argument("--output", type=Path)
    formal = commands.add_parser("run", help="Preflight or run a frozen condition matrix")
    for name in ("snapshot", "manifest", "questions", "image-root", "evidence", "output"):
        formal.add_argument("--" + name, type=Path, required=True)
    for name in ("experiment", "role", "run-id"):
        formal.add_argument("--" + name, required=True)
    for name in ("condition", "variant"):
        formal.add_argument("--" + name, action="append", default=[])
    for name in ("reuse-requests", "reuse-predictions"):
        formal.add_argument("--" + name, action="append", type=Path, default=[])
    formal.add_argument("--tokenizer-dir", type=Path)
    formal.add_argument("--max-api-requests", type=int, help="Omit for offline preflight")
    formal.add_argument("--max-neurons", type=int, help="Pause after this Cloudflare usage per invocation")
    formal.add_argument("--resume-endpoint-sha256", help="Original checkpoint endpoint hash when changing Cloudflare accounts")
    formal.add_argument("--retry-errors", action="store_true", help="Retry only API error rows in exp1")
    args = parser.parse_args(argv)
    if args.command == "run" and args.max_api_requests is not None and args.max_api_requests < 1:
        parser.error("--max-api-requests must be positive")
    if args.command == "run" and args.max_neurons is not None and args.max_neurons < 1:
        parser.error("--max-neurons must be positive")
    if args.command == "run" and args.retry_errors and args.experiment != "exp1":
        parser.error("--retry-errors is limited to exp1")
    try:
        return smoke(args) if args.command == "smoke" else batch(args)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
