"""Export official CRAG-MM public_test Parquet shards to the M4 handoff format."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import io
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, getproxies, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.prepare_data import (
    _assign_ids,
    _jsonl_bytes,
    _stable_bytes,
    extract_row_turns,
    sha256_hex,
)
from src.contracts.m4 import SCHEMA_VERSION, file_sha256, nonempty


DATASETS = {
    "single": "crag-mm-2025/crag-mm-single-turn-public",
    "multi": "crag-mm-2025/crag-mm-multi-turn-public",
}
ROLES = {"single": "single_eval", "multi": "multi_eval"}
LABELS = ("domain", "query_category", "dynamism", "image_quality")
SHARD_PATTERN = re.compile(r"public_test-(\d+)-of-(\d+)\.parquet")


def write_atomic(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def collect_shards(source: Path) -> list[Path]:
    shards = []
    for path in sorted(source.glob("public_test-*.parquet")):
        match = SHARD_PATTERN.fullmatch(path.name)
        if match:
            shards.append((int(match[1]), int(match[2]), path))
    if not shards:
        raise ValueError(f"{source}: no official public_test Parquet shards found")
    expected = shards[0][1]
    if (any(total != expected for _, total, _ in shards)
            or [index for index, _, _ in shards] != list(range(expected))):
        raise ValueError(f"{source}: public_test Parquet shards are incomplete")
    return [path for _, _, path in shards]


def parquet_label_names(metadata: dict | None) -> dict:
    info = json.loads((metadata or {}).get(b"huggingface", b"{}"))
    turns = info.get("info", {}).get("features", {}).get("turns", {})
    labels = {}
    for label in LABELS:
        field = turns.get("feature", turns).get(label, {})
        labels[label] = field.get("feature", field).get("names")
    return labels


def embedded_bytes(row: dict) -> bytes | None:
    image = row.get("image")
    if isinstance(image, dict):
        image = image.get("bytes")
    return image if isinstance(image, bytes) and image else None


def store_image(data: bytes, output: Path) -> tuple[dict | None, str | None]:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.format == "JPEG":
                extension = "jpg"
            elif image.format == "PNG":
                extension = "png"
            else:
                # The shared generation runner accepts JPEG or PNG.
                buffer = io.BytesIO()
                image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info
                              else "RGB").save(buffer, format="PNG")
                data = buffer.getvalue()
                extension = "png"
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None, "invalid_image"
    digest = sha256_hex(data)
    relative = f"images/{digest}.{extension}"
    destination = output / relative
    if not destination.is_file():
        write_atomic(destination, data)
    return {"image_path": relative, "image_sha256": digest}, None


def retry_after_deadline(header: str | None) -> float:
    if header is None:
        return time() + 60
    if header.isdecimal():
        return time() + max(1, int(header))
    try:
        return max(time() + 1, parsedate_to_datetime(header).timestamp())
    except (TypeError, ValueError, OverflowError):
        return time() + 60


def fetch_image(url: str, output: Path, timeout: float, direct: bool,
                retry_after: dict[str, float], retry_lock: Lock, delay: float = 0) -> tuple[dict | None, str | None]:
    try:
        target = urlsplit(url)
    except ValueError:
        return None, "unsupported_image_url"
    if target.scheme.lower() not in ("http", "https") or not target.hostname:
        return None, "unsupported_image_url"
    cache = output / ".image_urls" / f"{sha256_hex(url.encode('utf-8'))}.json"
    if cache.is_file():
        record = json.loads(cache.read_bytes())
        relative = record["image_path"]
        digest = record["image_sha256"]
        if re.fullmatch(rf"images/{re.escape(digest)}\.[a-z]+", relative):
            image_path = output / relative
            if image_path.is_file() and file_sha256(image_path) == digest:
                return record, None
    with retry_lock:
        if retry_after.get(target.hostname, 0) > time():
            return None, "image_waiting_for_retry_after"
    request = Request(url, headers={
        "User-Agent": "CRAG-MM-course-evaluation/1.0 (educational benchmark; downloads original test images)",
    })
    proxy_configured = not direct and bool(getproxies().keys() & {"http", "https", "all"})
    open_direct = build_opener(ProxyHandler({})).open if direct or proxy_configured else urlopen
    first = open_direct if direct else urlopen
    error = "image_download_failed"
    for open_image in (first, open_direct):
        if delay:
            sleep(delay)
        try:
            with open_image(request, timeout=timeout) as response:
                data = response.read()
        except HTTPError as exc:
            error = f"image_http_{exc.code}"
            if exc.code == 429:
                with retry_lock:
                    retry_after[target.hostname] = retry_after_deadline(exc.headers.get("Retry-After"))
                break
            if not proxy_configured and 400 <= exc.code < 500 and exc.code not in (403, 408):
                break
        except (TimeoutError, URLError, OSError, ValueError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(reason, PermissionError):
                error = "image_network_permission_denied"
            elif isinstance(reason, TimeoutError):
                error = "image_download_timeout"
            else:
                error = "image_download_failed"
        else:
            image, error = store_image(data, output)
            if image is not None:
                write_atomic(cache, _stable_bytes(image))
                return image, None
    return None, error


def export_dataset(kind: str, source: Path, revision: str, output: Path,
                   workers: int, timeout: float, direct: bool, delay: float) -> bool:
    from pyarrow import parquet

    shards = collect_shards(source)
    role = ROLES[kind]
    run = output / role
    run.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    (output / ".image_urls").mkdir(exist_ok=True)
    pending = []
    excluded = []
    seen_sessions = set()
    urls: dict[str, Future] = {}
    retry_after: dict[str, float] = {}
    retry_lock = Lock()
    counts: Counter = Counter()
    files = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for shard in shards:
            source_file = parquet.ParquetFile(shard)
            files.append({"name": shard.name, "sha256": file_sha256(shard), "rows": source_file.metadata.num_rows})
            labels = parquet_label_names(source_file.schema_arrow.metadata)
            for batch in source_file.iter_batches(batch_size=12):
                for row in batch.to_pylist():
                    counts["source_sessions"] += 1
                    session = row.get("session_id")
                    turns, references, _ = extract_row_turns(row, labels)
                    counts["source_turns"] += len(turns)
                    row_meta = {"source_row": counts["source_sessions"], "session_id": session,
                                "turn_count": len(turns)}
                    if not turns or (kind == "single" and len(turns) != 1):
                        excluded.append({**row_meta, "reason": "invalid_turn_count"})
                        continue
                    if not nonempty(session) or session in seen_sessions:
                        excluded.append({**row_meta, "reason": "missing_or_duplicate_session_id"})
                        continue
                    clean_turns = []
                    for index, turn in enumerate(turns):
                        interaction = turn.get("interaction_id")
                        domain = turn.get("domain")
                        category = turn.get("query_category")
                        if not all(nonempty(value) for value in (interaction, turn.get("query"))):
                            break
                        if domain is None or category is None:
                            break
                        clean_turns.append({
                            "interaction_id": interaction, "session_id": session,
                            "turn_index": index, "domain": str(domain), "query_category": str(category),
                            "query": turn["query"], "ground_truth": references.get(interaction),
                        })
                    if len(clean_turns) != len(turns):
                        excluded.append({**row_meta, "reason": "incomplete_session_metadata"})
                        continue
                    seen_sessions.add(session)
                    image_bytes = embedded_bytes(row)
                    image_url = row.get("image_url")
                    if image_bytes:
                        image, error = store_image(image_bytes, output)
                    else:
                        image, error = None, "missing_image"
                    if image is None and nonempty(image_url):
                        if image_url not in urls:
                            urls[image_url] = pool.submit(fetch_image, image_url, output, timeout,
                                                          direct, retry_after, retry_lock, delay)
                        pending.append((row_meta, clean_turns, urls[image_url], "external"))
                    else:
                        pending.append((row_meta, clean_turns, (image, error), "embedded"))

        ready_turns = []
        for row_meta, turns, image_result, source_kind in pending:
            image, error = image_result.result() if isinstance(image_result, Future) else image_result
            if image is None:
                excluded.append({**row_meta, "reason": error})
                continue
            counts[f"{source_kind}_sessions"] += 1
            ready_turns.extend({**turn, "image": image} for turn in turns)

    counts.update(_assign_ids(ready_turns, {"split": "public_test"}))
    ready_turns.sort(key=lambda turn: (turn["session_id"], turn["turn_index"]))
    samples = []
    for turn in ready_turns:
        image = turn["image"]
        samples.append({
            "interaction_id": turn["final_id"],
            "session_id": turn["session_id"],
            "turn_index": turn["turn_index"],
            "split": "eval",
            "domain": turn["domain"],
            "query_category": turn["query_category"],
            "image_group_id": "img:" + image["image_sha256"][:16],
            "images": {"clean": image},
        })
    if len({row["interaction_id"] for row in samples}) != len(samples):
        raise ValueError(f"{role}: interaction IDs are not unique after namespacing")
    manifest = {"schema_version": SCHEMA_VERSION, "classification": "official",
                "dataset_id": DATASETS[kind], "revision": revision,
                "source_split": "public_test", "samples": samples}
    manifest_bytes = _stable_bytes(manifest)
    manifest_sha = sha256_hex(manifest_bytes)
    questions = []
    answers = []
    for sample, turn in zip(samples, ready_turns, strict=True):
        base = {"schema_version": SCHEMA_VERSION, "manifest_sha256": manifest_sha,
                **{key: sample[key] for key in ("interaction_id", "session_id", "turn_index", "split",
                                                "domain", "query_category")}}
        questions.append({**base, "query": turn["query"]})
        if nonempty(turn["ground_truth"]):
            answers.append({**base, "answer": turn["ground_truth"]})
    write_atomic(run / "manifest.json", manifest_bytes)
    write_atomic(run / "questions.jsonl", b"".join(map(_jsonl_bytes, questions)))
    write_atomic(run / "answers.jsonl", b"".join(map(_jsonl_bytes, answers)))
    report = {
        "role": role, "source_split": "public_test", "source_revision": revision, "parquet_files": files,
        "source_sessions": counts["source_sessions"], "source_turns": counts["source_turns"],
        "exported_sessions": counts["embedded_sessions"] + counts["external_sessions"],
        "embedded_sessions": counts["embedded_sessions"], "external_sessions": counts["external_sessions"],
        "exported_turns": len(samples), "reference_count": len(answers),
        "missing_references": len(samples) - len(answers),
        "answers_complete": bool(samples) and len(answers) == len(samples),
        "duplicate_interaction_ids": counts["duplicate_interaction_ids"],
        "excluded_sessions": len(excluded), "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)),
        "image_retry_after_epoch": retry_after,
        "excluded_turns": sum(row["turn_count"] for row in excluded), "manifest_sha256": manifest_sha,
    }
    write_atomic(run / "excluded_sessions.jsonl", b"".join(map(_jsonl_bytes, excluded)))
    write_atomic(run / "coverage.json", _stable_bytes(report))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return bool(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for task in DATASETS:
        parser.add_argument(f"--{task}-dir", type=Path, help="Directory with all public_test Parquet shards")
        parser.add_argument(f"--{task}-revision", help="Exact 40-character Hugging Face commit for the shards")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent external image downloads")
    parser.add_argument("--image-timeout", type=float, default=12, help="Seconds per external image request")
    parser.add_argument("--direct-images", action="store_true", help="Connect to external image hosts without a proxy")
    parser.add_argument("--image-delay", type=float, default=0, help="Seconds each worker waits before an image request")
    args = parser.parse_args()
    jobs = []
    for task in DATASETS:
        source = getattr(args, f"{task}_dir")
        revision = getattr(args, f"{task}_revision")
        if source is not None or revision is not None:
            if source is None or not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
                parser.error(f"provide both --{task}-dir and a pinned --{task}-revision")
            jobs.append((task, source, revision))
    if not jobs or args.workers < 1 or args.image_timeout <= 0 or args.image_delay < 0:
        parser.error("provide at least one dataset, positive workers and timeout, and nonnegative delay")
    try:
        results = [export_dataset(*job, args.output_dir, args.workers, args.image_timeout,
                                  args.direct_images, args.image_delay)
                   for job in jobs]
    except (ImportError, OSError, ValueError) as exc:
        print(f"Public test export failed: {exc}", file=sys.stderr)
        return 2
    return 0 if all(results) else 2


if __name__ == "__main__":
    sys.exit(main())
