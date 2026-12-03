"""LLM-written context per chunk (contextual retrieval, step 7).

Each chunk gets 1-2 Norwegian sentences saying which policy and section it belongs
to. Search embeds and indexes `context + "\\n" + content`. The stored content, the
scorer and the generator use the chunk text alone.

The contexts live in `data/chunk_contexts.jsonl`, keyed by the SHA-256 of the chunk
text, so later ingests reuse them without new calls.

Usage:
    python -m src.ingestion.contexts generate --dry-run   # estimate, no API call
    python -m src.ingestion.contexts generate             # paid calls, resumable

Settings: CTX_PROVIDER (default: LLM_PROVIDER or openai), CTX_MODEL (default
gpt-5-mini on openai), CTX_EFFORT (default low).

Spec: docs/specs/step07-contextual-retrieval.md
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from src.llm import generate_structured_usage, resolve

CONTEXT = "llm-gpt-5-mini-1"  # logged with each run when chunks have contexts; "none" otherwise
NO_CONTEXT = "none"
CONTEXTS_PATH = Path("data/chunk_contexts.jsonl")
DEFAULT_CTX_MODEL = "gpt-5-mini"  # wrote fewer vague contexts than gpt-5-nano in a 10-chunk test (step 7)
EST_OUT_TOKENS = 300  # per call: about 100 visible tokens plus reasoning (an assumption, not measured)
# model -> (input, output, cached input) in USD per 1M tokens
PRICES = {"gpt-5-nano": (0.05, 0.40, 0.005), "gpt-5-mini": (0.25, 2.00, 0.025)}

PREFIX = "<document>\n{policy}\n</document>\n"
SUFFIX = """Her er et utdrag fra dokumentet:
<chunk>
{chunk}
</chunk>

Skriv 1-2 korte setninger på norsk som plasserer utdraget i dokumentet, så en søkemotor kan skille det fra tekst i andre forsikringer og andre deler av samme vilkår. Ta med: hvilken forsikring og hvilket dokument det gjelder, hvilket avsnitt og punkt (med nummer) utdraget står under, og om utdraget lister opp hva som dekkes eller hva som ikke dekkes. Ikke gjenta utdraget. Ikke finn på noe som ikke står i dokumentet.

Svar bare med selve konteksten, på norsk. Ikke skriv om oppgaven, brukeren, dokumentet eller utdraget som tekst, og ikke skriv på engelsk.
Form: «Fra vilkårene for <forsikring>, punkt <nummer> <overskrift> under <del>; utdraget <lister opp hva som dekkes | lister opp hva som ikke dekkes | gir regler for> <tema>.» Velg det som stemmer med utdraget."""
PROMPT_TEMPLATE = PREFIX + SUFFIX


class ChunkContext(BaseModel):
    context: str = Field(description="1-2 korte setninger på norsk som plasserer utdraget i dokumentet. Bare konteksten, ingen kommentar om oppgaven.")


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def chunk_key(content: str) -> str:
    """Key of a chunk in the contexts file: SHA-256 of its stored text."""
    return sha256(content)


def prompt_hash() -> str:
    return sha256(PROMPT_TEMPLATE)


def build_prompt(policy: str, chunk: str) -> str:
    return PREFIX.format(policy=policy) + SUFFIX.format(chunk=chunk)


def indexed_text(context: str | None, content: str) -> str:
    """The text search sees for a chunk: context, a newline, then the chunk text. Content alone without context."""
    context = (context or "").strip()
    return f"{context}\n{content}" if context else content


def load_contexts(path: Path = CONTEXTS_PATH) -> dict[str, str]:
    """Return {chunk key: context} from the file. Empty if the file doesn't exist."""
    if not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["key"]] = row["context"]
    return out


def append_context(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def context_label(with_context: int) -> str:
    """CONTEXT for a table where `with_context` rows have a context."""
    return CONTEXT if with_context else NO_CONTEXT


def context_in_use() -> str:
    """CONTEXT label of the chunks table now (needs the database)."""
    from src.ingestion.db import get_conn

    with get_conn() as conn:
        n = conn.execute("SELECT count(*) FROM chunks WHERE context IS NOT NULL AND context <> '';").fetchone()[0]
    return context_label(n)


def settings() -> tuple[str, str]:
    """(provider, model) for context writing."""
    provider, model = resolve("ctx")
    if not os.getenv("CTX_MODEL"):
        model = DEFAULT_CTX_MODEL if provider == "openai" else model
    return provider, model


def policy_texts(pdf_dir: Path = Path("data/policies")) -> dict[str, str]:
    """Whole-policy text per PDF, as the ingest sees it (whitespace collapsed, pages joined)."""
    from src.ingestion.extract import document_pages

    return {p.name: " ".join(" ".join(document_pages(p)).split()) for p in sorted(pdf_dir.glob("*.pdf"))}


def chunk_jobs(pdf_dir: Path = Path("data/policies")) -> list[tuple[str, str, str]]:
    """Return (doc_name, policy text, chunk text) per stored chunk, in policy order."""
    from src.ingestion.ingest import build_rows, merge_chunks

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    texts = policy_texts(pdf_dir)
    rows = merge_chunks(build_rows(pdfs))
    return [(r[0], texts[r[0]], r[3]) for r in rows]


def estimate(jobs: list[tuple[str, str, str]], done: set[str], model: str) -> dict:
    """Token and cost estimate for the calls still to make (chars / 4). No API call.

    cost_usd assumes no prompt cache. cost_cached_usd is a best case: the policy part
    of every call after a policy's first is billed at the cached input price.
    """
    todo = [(d, p, c) for d, p, c in jobs if chunk_key(c) not in done]
    tokens_in = sum(len(build_prompt(p, c)) for _, p, c in todo) / 4
    cached = 0.0
    seen: set[str] = set()
    for d, p, _ in todo:
        if d in seen:
            cached += len(PREFIX.format(policy=p)) / 4
        seen.add(d)
    tokens_out = len(todo) * EST_OUT_TOKENS
    est = {"calls": len(todo), "skipped": len(jobs) - len(todo), "tokens_in": round(tokens_in),
           "cached_tokens_in": round(cached), "tokens_out": tokens_out, "model": model}
    if model in PRICES:
        p_in, p_out, p_cached = PRICES[model]
        est["cost_usd"] = (tokens_in * p_in + tokens_out * p_out) / 1e6
        est["cost_cached_usd"] = ((tokens_in - cached) * p_in + cached * p_cached + tokens_out * p_out) / 1e6
    else:
        est["cost_usd"] = est["cost_cached_usd"] = None
    return est


def print_estimate(est: dict) -> None:
    print(f"Model {est['model']}: {est['calls']} calls to make, {est['skipped']} chunks already have a context")
    print(f"Input tokens (chars/4): {est['tokens_in']:,}; of these, policy text a prompt cache could reuse: {est['cached_tokens_in']:,}")
    print(f"Output tokens (assumed {EST_OUT_TOKENS} per call, reasoning included): {est['tokens_out']:,}")
    if est["cost_usd"] is None:
        print(f"No price for {est['model']} in PRICES.")
    else:
        p_in, p_out, p_cached = PRICES[est["model"]]
        print(f"Price per 1M tokens: {p_in} in, {p_out} out, {p_cached} cached in")
        print(f"Cost without cache: ${est['cost_usd']:.3f}; with the best-case cache: ${est['cost_cached_usd']:.3f}")


def generate(path: Path = CONTEXTS_PATH, dry_run: bool = False, pdf_dir: Path = Path("data/policies"), call=None) -> dict:
    """Write a context for every chunk that has none in the file. Resumable: each result is saved at once."""
    provider, model = settings()
    jobs = chunk_jobs(pdf_dir)
    done = set(load_contexts(path))
    est = estimate(jobs, done, model)
    print_estimate(est)
    if dry_run:
        print("Dry run: no call made, nothing written.")
        return est
    call = call or generate_structured_usage
    phash = prompt_hash()
    made = 0
    for i, (doc, policy, chunk) in enumerate(jobs, start=1):
        key = chunk_key(chunk)
        if key in done:
            continue
        out, tin, tout = call(build_prompt(policy, chunk), ChunkContext, role="ctx", provider=provider, model=model)
        append_context(path, {
            "key": key, "doc_name": doc, "context": out.context.strip(), "model": model, "provider": provider,
            "prompt_sha256": phash, "tokens_in": tin, "tokens_out": tout,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        done.add(key)
        made += 1
        print(f"{i}/{len(jobs)} {doc}")
    est["made"] = made
    return est


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.ingestion.contexts", description="Chunk contexts.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate", help="write a context for each chunk without one (paid LLM calls)")
    p.add_argument("--dry-run", action="store_true", help="print the call and cost estimate, call nothing")
    p.add_argument("--path", type=Path, default=CONTEXTS_PATH)
    args = parser.parse_args(argv)
    generate(args.path, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
