"""CI retrieval fixture: the default chunks with their vectors, so CI can search without the embedding API.

    python -m src.evals.ci_fixture export   # from the local database (default chunks) to data/ci_chunks.jsonl
    python -m src.evals.ci_fixture load     # into an empty database (CI's pgvector service)

Where the policy PDFs are present (not in CI: they aren't in the repo), the gate checks that the
database chunks equal what ingest would make now, so a change to the chunking code fails the local
gate until the fixture is exported again and committed.
"""

import argparse
import json
from pathlib import Path

from psycopg.types.json import Jsonb

from src.ingestion.db import get_conn, init_schema

FIXTURE = Path("data/ci_chunks.jsonl")
COLUMNS = ("doc_name", "page_number", "chunk_index", "content", "sources")


def export(path: Path = FIXTURE) -> int:
    with get_conn() as conn:
        rows = conn.execute(f"SELECT {', '.join(COLUMNS)}, embedding::text FROM chunks "
                            "WHERE context IS NULL OR context = '' ORDER BY id;").fetchall()
    with path.open("w") as f:
        for r in rows:
            rec = dict(zip(COLUMNS, r[:5]))
            rec["embedding"] = [float(x) for x in r[5].strip("[]").split(",")]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(rows)


def load(path: Path = FIXTURE) -> int:
    init_schema()
    rows = [json.loads(line) for line in path.open()]
    with get_conn() as conn, conn.transaction():
        conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY;")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_name, page_number, chunk_index, content, sources, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                [(r["doc_name"], r["page_number"], r["chunk_index"], r["content"], Jsonb(r["sources"]),
                  json.dumps(r["embedding"])) for r in rows],
            )
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("export", "load"))
    a = ap.parse_args()
    n = export() if a.command == "export" else load()
    print(f"{a.command}: {n} chunks ({FIXTURE})")


if __name__ == "__main__":
    main()
