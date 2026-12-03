"""Durable per-question checkpoints for local retrieval runs."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3


@contextmanager
def open_checkpoint(path: Path, signature: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute("CREATE TABLE IF NOT EXISTS run_signature (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute("INSERT OR IGNORE INTO run_signature VALUES (1, ?)", (signature,))
            saved, = connection.execute("SELECT value FROM run_signature WHERE id=1").fetchone()
            if saved != signature:
                raise ValueError(f"Checkpoint belongs to a different retrieval run: {path}")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS candidates (interaction_id TEXT, variant TEXT, row_json TEXT NOT NULL, "
                "PRIMARY KEY (interaction_id, variant))"
            )
        yield connection
    finally:
        connection.close()


def read_candidates(connection):
    return {
        (interaction_id, variant): json.loads(row_json)
        for interaction_id, variant, row_json in connection.execute("SELECT * FROM candidates")
    }


def save_candidate(connection, key, row):
    with connection:
        connection.execute("INSERT OR REPLACE INTO candidates VALUES (?, ?, ?)", (*key, json.dumps(row)))
