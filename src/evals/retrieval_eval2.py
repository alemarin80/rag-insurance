"""Step 22: larger and harder search questions, and runs that redo the search choices.

Two new splits in one file: `dev2` (150 questions) for the choices, `test2` (100) for one final check.
Each question has one or two answer sentences copied from its source chunks. A question is answered
by a ranking when the chunks hold its answer sentences:
- single: one source chunk, scored like step 0 (nDCG@5 of the first chunk with the answer, Hit@k)
- pair: two chunks of one policy; compare: the same topic in two policies. Scored with all@k: every
  answer sentence is in the top k.

Chunks are split between `dev2` and `test2` before any question is planned, so no chunk serves both.

Usage:
    python -m src.evals.retrieval_eval2 plan                 # free: show the plan, no LLM call
    python -m src.evals.retrieval_eval2 generate             # paid: write the question file once
    python -m src.evals.retrieval_eval2 check [--sample 20]  # hand-check a random test2 sample
    python -m src.evals.retrieval_eval2 run --mode MODE [--split dev2|test2] [--chunk-size N --overlap N]
        [--baseline RUN_ID] [--allow-dirty]
"""

import argparse
import json
import math
import random
import statistics
import sys
import textwrap
import time
from collections.abc import Collection, Sequence
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from src.evals.retrieval_eval import (
    BOOTSTRAP_SAMPLES, COPY_WORDS, EMBEDDINGS_PATH, STYLES, append_jsonl, contains_answer, copies_source, get_embeddings,
    git_state, read_jsonl, save_chunk_snapshot, sha256, time_stats, write_jsonl,
)
from src.ingestion.db import get_conn
from src.ingestion.ingest import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKING_HEADINGS, build_rows, merge_chunks
from src.llm import EMBED_DIM, EMBED_MODEL, generate_structured_usage, resolve
from src.pricing import cost_usd
from src.retrieval import bm25
from src.retrieval.search import (
    MODES, RERANK_MODELS, VECTOR_RERANK, VECTOR_RERANK_MODEL, configure_reranker, rerank_info, rerank_tag, search, warm_reranker,
)

QUESTIONS_PATH = Path("data/retrieval_eval2.jsonl")
OLD_QUESTIONS_PATH = Path("data/retrieval_eval.jsonl")
RUNS_LOG = Path("results/retrieval_runs2.jsonl")
RUNS_DIR = Path("results/runs2")
PDF_DIR = Path("data/policies")

SEED = 42
TEST_SHARE = 0.4  # share of each policy's chunks that only test2 questions use
TOP_K = 20
MAX_ANSWER = 200  # characters, as in scorer version 2
COUNTS = {  # split -> kind -> questions
    "dev2": {"single": 90, "pair": 40, "compare": 20},
    "test2": {"single": 60, "pair": 25, "compare": 15},
}
NEAR_DUPLICATE = 0.5  # share of shared 5-word runs above which two chunks count as the same text
# Comparisons between unrelated products rarely make a real customer question, so most compare pairs stay
# within one product family. The rest may cross families, where shared terms (legal aid, for example) do.
FAMILIES = {
    "fremtind_innbo_standard.pdf": "innbo", "fremtind_innbo_topp.pdf": "innbo",
    "fremtind_bil_ansvar.pdf": "bil", "fremtind_bil_kasko.pdf": "bil",
    "fremtind_reise.pdf": "reise",
}
SAME_FAMILY_SHARE = 0.8
# Extra compare questions (after the first review dropped 14 of 35): same family only, and at least this
# cosine similarity. In the first set, 12 of 14 dropped pairs were below 0.83; most kept pairs were above 0.84.
EXTRA_MIN_SIMILARITY = 0.84
EMBED_PACE = 90  # new query embeddings per minute; the Gemini free tier allows 100
# Strict re-check (after the hand check dropped 3 of 10 questions the first review had kept).
RECHECK_PATH = Path("data/retrieval_eval2_recheck.jsonl")
RECHECK_MODEL = ("openai", "gpt-5")
RECHECK_EFFORT = "medium"
RECHECK_PRICE = (1.25, 10.00)  # USD per million tokens in, out: reference list rate, not billing data
RECHECK_WORKERS = 5
SINGLE_METRICS = ("hit@1", "hit@3", "hit@5", "hit@10", "ndcg@5")
MULTI_METRICS = ("all@3", "all@5", "all@10", "ndcg@5")

PAIR_STYLE = (
    "Write ONE question whose full answer needs information from BOTH excerpts. Both come from the same "
    "policy, so don't ask to compare them."
)
COMPARE_STYLE = (
    "Excerpt A comes from {doc_a} and excerpt B from {doc_b}. Write ONE question a customer would ask to "
    "compare how the two policies handle this point."
)


class SingleQuestion(BaseModel):
    """A simulated customer question and the excerpt text that answers it."""

    question: str
    answer: str


class PairQuestion(BaseModel):
    """A simulated customer question and the text in each excerpt that answers it."""

    question: str
    answer_a: str
    answer_b: str


class Recheck(BaseModel):
    """A strict verdict on one evaluation question."""

    verdict: str  # "keep" or "drop"
    problem: str  # "none", "unclear", "mixed", "answer_mismatch", "one_chunk_enough", "not_a_comparison", "not_answerable"
    reason: str


# Version 2. Version 1 asked whether the answer sentence alone answers the question, and applied the two-excerpt
# rule to every question: gpt-5 then dropped list items under "Dekkes ikke:" and single questions (20 checked).
RUBRIC = """You check questions for a search benchmark over Norwegian insurance policy texts. A customer question is
paired with source excerpt(s). Each answer sentence is copied from its excerpt and only MARKS where the answer is;
search counts as correct when it finds the excerpt that holds it. So judge whether the EXCERPT answers the question,
read with its headings and lists: an item under "Dekkes ikke:" means it is not covered. Be strict: keep only
questions a careful human reviewer would accept without hesitation.

Keep the question only if ALL of these hold:
1. It is ONE clear question a real customer could ask, in natural Norwegian. Not two unrelated questions in one,
   and not a premise that mixes two rules so that no single answer fits.
2. The excerpt(s) answer it fully, without guessing or outside knowledge, and the marked answer sentence(s) sit in
   the part of the excerpt that answers it.
3. Only for kind "pair": one point whose full answer needs BOTH excerpts. Two separate sub-questions glued together
   fail ("mixed"); a question that excerpt A or B answers alone fails ("one_chunk_enough").
4. Only for kind "compare": it asks how the two policies treat the SAME point, and each excerpt gives that policy's
   rule for it. Two different topics, or two questions side by side, fail ("not_a_comparison").
Kind "single" has one excerpt; rules 3 and 4 don't apply to it.

Answer with verdict "keep" or "drop", the main problem (none, unclear, mixed, answer_mismatch, one_chunk_enough,
not_a_comparison, not_answerable) and a one-sentence reason in English."""


def recheck_prompt(q: dict, texts: list[str]) -> str:
    parts = [RUBRIC, f"\nKind: {q['kind']}", f"Question: {q.get('reworded') or q['question']}"]
    for label, src, text, ans in zip("AB", q["sources"], texts, q["answers"]):
        parts += [f"\nExcerpt {label} ({src['doc_name']}, page {src['page_number']}):\n{text}", f"Answer sentence {label}: {ans}"]
    return "\n".join(parts)


# --- chunks ---

def load_chunks_with_vectors() -> list[dict]:
    """Every chunk with its embedding, in a stable order."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT doc_name, page_number, chunk_index, content, embedding FROM chunks "
            "ORDER BY doc_name, page_number, chunk_index;"
        ).fetchall()
    keys = ("doc_name", "page_number", "chunk_index", "content", "vector")
    out = [dict(zip(keys, r)) for r in rows]
    for c in out:
        v = c["vector"]
        c["vector"] = [float(x) for x in (v.to_list() if hasattr(v, "to_list") else v)]
    return out


def chunk_ref(c: dict) -> dict:
    return {"doc_name": c["doc_name"], "page_number": c["page_number"], "chunk_index": c["chunk_index"],
            "sha256": sha256(c["content"].encode())}


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def shared_runs(a: str, b: str, n: int = 5) -> float:
    """Share of a's n-word runs that b also has."""
    def runs(text: str) -> set[tuple[str, ...]]:
        w = text.lower().split()
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}

    ra = runs(a)
    return len(ra & runs(b)) / len(ra) if ra else 0.0


def split_chunks(chunks: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Give each policy's chunks to test2 (TEST_SHARE) or dev2, with a fixed seed."""
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {"dev2": [], "test2": []}
    for doc in sorted({c["doc_name"] for c in chunks}):
        pool = [c for c in chunks if c["doc_name"] == doc]
        rng.shuffle(pool)
        cut = round(len(pool) * TEST_SHARE)
        out["test2"] += pool[:cut]
        out["dev2"] += pool[cut:]
    return out


def round_robin(chunks: list[dict], rng: random.Random, prefer_unused: Collection[str] = frozenset()) -> list[dict]:
    """All chunks in an order that takes one policy at a time; unused chunks first within each policy."""
    docs: dict[str, list[dict]] = {}
    for c in chunks:
        docs.setdefault(c["doc_name"], []).append(c)
    for pool in docs.values():
        rng.shuffle(pool)
        pool.sort(key=lambda c: c["content"] in prefer_unused)  # stable: unused (False) first
    order: list[dict] = []
    while any(docs.values()):
        for name in sorted(docs):
            if docs[name]:
                order.append(docs[name].pop(0))
    return order


def family(doc_name: str) -> str:
    return FAMILIES.get(doc_name, doc_name)


def pick_pairs(pool: list[dict], n: int, same_doc: bool, rng: random.Random, same_family: bool | None = None,
               seen: set[frozenset] | None = None) -> list[tuple[dict, dict]]:
    """n pairs: each anchor with its closest chunk by embedding, in the same policy or another one.

    Neighbors in one policy overlap, and near-duplicate texts would make the question answerable from one
    chunk, so both are skipped. For pairs across policies, `same_family` True keeps both in one product
    family (FAMILIES), False requires two families, None allows either. No pair repeats, also across calls
    that share `seen`.
    """
    pairs: list[tuple[dict, dict]] = []
    seen = set() if seen is None else seen
    for a in round_robin(pool, rng):
        if len(pairs) == n:
            break
        if same_family and not any(family(c["doc_name"]) == family(a["doc_name"]) and c["doc_name"] != a["doc_name"] for c in pool):
            continue  # no other policy of this family in the pool
        def fits(b: dict) -> bool:
            if b is a or (b["doc_name"] == a["doc_name"]) != same_doc:
                return False
            if same_doc and abs(b["chunk_index"] - a["chunk_index"]) <= 1:
                return False
            if not same_doc and same_family is not None and (family(b["doc_name"]) == family(a["doc_name"])) != same_family:
                return False
            return max(shared_runs(a["content"], b["content"]), shared_runs(b["content"], a["content"])) < NEAR_DUPLICATE
        candidates = [b for b in pool if fits(b)]
        if not candidates:
            continue
        b = max(candidates, key=lambda b: cosine(a["vector"], b["vector"]))
        key = frozenset((sha256(a["content"].encode()), sha256(b["content"].encode())))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((a, b))
    if len(pairs) < n:
        raise SystemExit(f"Only {len(pairs)} of {n} {'pair' if same_doc else 'compare'} pairs found.")
    return pairs


def plan(chunks: list[dict], old_answers: Sequence[str] = ()) -> list[tuple[dict, list[dict]]]:
    """(row without question, source chunks) for every question. Deterministic for the same chunks."""
    used = {c["content"] for c in chunks if any(contains_answer(c["content"], a) for a in old_answers)}
    parts = split_chunks(chunks)
    out = []
    for split, pool in parts.items():
        prefix = "d" if split == "dev2" else "t"
        rng = random.Random(f"{SEED}-{split}")
        counts = COUNTS[split]
        singles = round_robin(pool, rng, used)[: counts["single"]]
        if len(singles) < counts["single"]:
            raise SystemExit(f"{split} has {len(pool)} chunks, fewer than {counts['single']}.")
        types = list(STYLES)
        items = [("single", types[i % len(types)], [c]) for i, c in enumerate(singles)]
        items += [("pair", "pair", list(p)) for p in pick_pairs(pool, counts["pair"], True, rng)]
        n_family = math.ceil(counts["compare"] * SAME_FAMILY_SHARE)
        seen: set[frozenset] = set()
        compares = pick_pairs(pool, n_family, False, rng, same_family=True, seen=seen)
        compares += pick_pairs(pool, counts["compare"] - n_family, False, rng, same_family=False, seen=seen)
        items += [("compare", "compare", list(p)) for p in compares]
        for i, (kind, typ, sources) in enumerate(items, start=1):
            row = {"id": f"{prefix}{i:03d}", "split": split, "kind": kind, "type": typ, "question": None,
                   "answers": None, "sources": [chunk_ref(c) for c in sources], "copies": False,
                   "reworded": None, "checked_by": None, "dropped": False, "drop_reason": None}
            out.append((row, sources))
    return out


# --- generate ---

def prompt_for(row: dict, sources: list[dict]) -> str:
    rule = (f"Use plain everyday Norwegian. Don't repeat {COPY_WORDS} or more words in a row from an excerpt. "
            f"Then copy, word for word, the shortest sentence or phrase (at most {MAX_ANSWER} characters)")
    if row["kind"] == "single":
        return (f"You are a Norwegian insurance customer. {STYLES[row['type']]}\nWrite ONE question in Norwegian. "
                f"{rule} from the excerpt that answers it.\n\nExcerpt:\n{sources[0]['content']}")
    style = PAIR_STYLE if row["kind"] == "pair" else COMPARE_STYLE.format(
        doc_a=sources[0]["doc_name"], doc_b=sources[1]["doc_name"])
    return (f"You are a Norwegian insurance customer. {style}\nWrite it in Norwegian. {rule} from each excerpt "
            f"that answers its part: answer_a from excerpt A, answer_b from excerpt B.\n\n"
            f"Excerpt A:\n{sources[0]['content']}\n\nExcerpt B:\n{sources[1]['content']}")


def answers_of(row: dict, out) -> list[str]:
    return [out.answer] if row["kind"] == "single" else [out.answer_a, out.answer_b]


def answers_ok(answers: list[str], sources: list[dict]) -> bool:
    """Each answer is copied from its own excerpt and is at most MAX_ANSWER characters."""
    return all(0 < len(a) <= MAX_ANSWER and contains_answer(c["content"], a) for a, c in zip(answers, sources))


def generate(ask=generate_structured_usage) -> None:
    """Write the question file once. Each question is saved as it arrives; a failed run continues."""
    if QUESTIONS_PATH.exists():
        raise SystemExit(f"{QUESTIONS_PATH} exists. It is generated only once.")
    partial = QUESTIONS_PATH.with_name(QUESTIONS_PATH.stem + ".partial.jsonl")
    done = {r["id"]: r for r in read_jsonl(partial)}
    old = [q["answer"] for q in read_jsonl(OLD_QUESTIONS_PATH) if q.get("answer")]
    items = plan(load_chunks_with_vectors(), old)
    provider, model = resolve("sim")
    print(f"{len(items) - len(done)} questions to write with {provider}/{model} ({len(done)} already saved).")
    for row, sources in items:
        saved = done.get(row["id"])
        if saved:
            if saved["sources"] != row["sources"]:
                raise SystemExit(f"The chunks changed since {partial} was written. Delete it to start again.")
            continue
        schema = SingleQuestion if row["kind"] == "single" else PairQuestion
        tokens = [0, 0]
        for attempt in (1, 2):
            out, tin, tout = ask(prompt_for(row, sources), schema, role="sim", temperature=0.7)
            tokens[0] += tin or 0
            tokens[1] += tout or 0
            copies = any(copies_source(out.question, c["content"]) for c in sources)
            if not copies:
                break
        row.update(question=out.question, answers=answers_of(row, out), copies=copies,
                   answers_ok=answers_ok(answers_of(row, out), sources), attempts=attempt,
                   generator={"provider": provider, "model": model},
                   tokens_in=tokens[0], tokens_out=tokens[1], cost_usd=cost_usd(provider, model, *tokens))
        append_jsonl(partial, row)
        done[row["id"]] = row
        print(f"{row['id']} {row['kind']:7} copies={copies} answers_ok={row['answers_ok']}")
    rows = [done[row["id"]] for row, _ in items]
    write_jsonl(QUESTIONS_PATH, rows)
    partial.unlink(missing_ok=True)
    cost = sum(r.get("cost_usd") or 0 for r in rows)
    print(f"Wrote {len(rows)} questions to {QUESTIONS_PATH}. Cost about ${cost:.4f}.")


# --- check ---

def sample_ids(questions: list[dict], n: int, split: str = "test2", seed: int = SEED) -> list[str]:
    ids = sorted(q["id"] for q in questions if q["split"] == split and not q["dropped"])
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def extra_compare_pairs(pool: list[dict], used: set[frozenset], n: int) -> list[tuple[dict, dict]]:
    """Up to n new same-family pairs across policies, most similar first, above EXTRA_MIN_SIMILARITY.

    A pair already used, a near-duplicate text, or a chunk already in a new pair is skipped.
    """
    candidates = []
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if a["doc_name"] == b["doc_name"] or family(a["doc_name"]) != family(b["doc_name"]):
                continue
            sim = cosine(a["vector"], b["vector"])
            if sim >= EXTRA_MIN_SIMILARITY:
                candidates.append((sim, a, b))
    candidates.sort(key=lambda x: (-x[0], x[1]["doc_name"], x[1]["chunk_index"], x[2]["chunk_index"]))
    pairs, taken = [], set()
    for _, a, b in candidates:
        ka, kb = sha256(a["content"].encode()), sha256(b["content"].encode())
        if frozenset((ka, kb)) in used or ka in taken or kb in taken:
            continue
        if max(shared_runs(a["content"], b["content"]), shared_runs(b["content"], a["content"])) >= NEAR_DUPLICATE:
            continue
        pairs.append((a, b))
        taken |= {ka, kb}
        if len(pairs) == n:
            break
    return pairs


def generate_extra(split: str, n: int, ask=generate_structured_usage) -> None:
    """Append n compare questions to a split, numbered after its last id. Saved one by one."""
    questions = read_jsonl(QUESTIONS_PATH)
    if not questions:
        raise SystemExit(f"No questions. Run generate first ({QUESTIONS_PATH}).")
    pool = split_chunks(load_chunks_with_vectors())[split]
    used = {frozenset(s["sha256"] for s in q["sources"]) for q in questions if q["kind"] == "compare"}
    pairs = extra_compare_pairs(pool, used, n)
    if len(pairs) < n:
        print(f"Only {len(pairs)} new pairs reach similarity {EXTRA_MIN_SIMILARITY}.")
    prefix = "d" if split == "dev2" else "t"
    last = max(int(q["id"][1:]) for q in questions if q["split"] == split)
    provider, model = resolve("sim")
    for k, (a, b) in enumerate(pairs, start=1):
        row = {"id": f"{prefix}{last + k:03d}", "split": split, "kind": "compare", "type": "compare", "question": None,
               "answers": None, "sources": [chunk_ref(a), chunk_ref(b)], "copies": False, "reworded": None,
               "checked_by": None, "dropped": False, "drop_reason": None, "extra": True,
               "similarity": round(cosine(a["vector"], b["vector"]), 3)}
        tokens = [0, 0]
        for attempt in (1, 2):
            out, tin, tout = ask(prompt_for(row, [a, b]), PairQuestion, role="sim", temperature=0.7)
            tokens[0] += tin or 0
            tokens[1] += tout or 0
            copies = any(copies_source(out.question, c["content"]) for c in (a, b))
            if not copies:
                break
        answers = [out.answer_a, out.answer_b]
        row.update(question=out.question, answers=answers, copies=copies, answers_ok=answers_ok(answers, [a, b]),
                   attempts=attempt, generator={"provider": provider, "model": model},
                   tokens_in=tokens[0], tokens_out=tokens[1], cost_usd=cost_usd(provider, model, *tokens))
        questions.append(row)
        write_jsonl(QUESTIONS_PATH, questions)
        print(f"{row['id']} similarity {row['similarity']} copies={copies} answers_ok={row['answers_ok']}")


def check(n: int = 20) -> None:
    """Hand-check a fixed random sample of test2 questions: keep or drop. Saves after each answer."""
    questions = read_jsonl(QUESTIONS_PATH)
    if not questions:
        raise SystemExit(f"No questions. Run generate first ({QUESTIONS_PATH}).")
    chunks = {sha256(c["content"].encode()): c["content"] for c in load_chunks_with_vectors()}
    by_id = {q["id"]: q for q in questions}
    todo = [by_id[i] for i in sample_ids(questions, n) if "user_check" not in by_id[i]]
    for k, q in enumerate(todo, start=1):
        print(f"\n=== {k}/{len(todo)}  {q['id']}  {q['kind']} ===")
        print(textwrap.fill(q.get("reworded") or q["question"], width=90))
        for label, src, ans in zip("AB", q["sources"], q["answers"]):
            print(f"\n--- excerpt {label} ({src['doc_name']} p{src['page_number']}) ---")
            print(textwrap.fill(chunks.get(src["sha256"], "Chunk not in the database."), width=90))
            print(f"--- answer {label}: {ans}")
        while True:
            a = input("\n[k]eep  [d]rop  [q]uit: ").strip().lower()
            if a == "q":
                return
            if a in ("k", "d"):
                q["user_check"] = "keep" if a == "k" else "drop"
                write_jsonl(QUESTIONS_PATH, questions)
                break
    done = [by_id[i] for i in sample_ids(questions, n)]
    drops = sum(q.get("user_check") == "drop" for q in done)
    print(f"\nSample checked: {sum('user_check' in q for q in done)} of {len(done)}, {drops} dropped.")


def recheck(ask=generate_structured_usage, workers: int = RECHECK_WORKERS) -> None:
    """Strict re-check of every question not dropped by the first review, saved one by one; a failed run continues.

    The hand-checked questions are included, so the verdicts can be compared with the human ones first.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    questions = [q for q in read_jsonl(QUESTIONS_PATH) if not q["dropped"]]
    done = {r["id"] for r in read_jsonl(RECHECK_PATH)}
    chunks = {sha256(c["content"].encode()): c["content"] for c in load_chunks_with_vectors()}
    todo = [q for q in questions if q["id"] not in done]
    provider, model = RECHECK_MODEL
    print(f"{len(todo)} questions to re-check with {provider}/{model} ({len(done)} already saved).")

    def one(q: dict) -> dict:
        out, tin, tout = ask(recheck_prompt(q, [chunks[s["sha256"]] for s in q["sources"]]), Recheck,
                             provider=provider, model=model, effort=RECHECK_EFFORT)
        cost = ((tin or 0) * RECHECK_PRICE[0] + (tout or 0) * RECHECK_PRICE[1]) / 1_000_000
        return {"id": q["id"], "verdict": out.verdict.strip().lower(), "problem": out.problem, "reason": out.reason,
                "model": model, "effort": RECHECK_EFFORT, "tokens_in": tin, "tokens_out": tout, "cost_usd": cost}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, q) for q in todo]
        for k, f in enumerate(as_completed(futures), start=1):
            row = f.result()
            append_jsonl(RECHECK_PATH, row)
            print(f"{k}/{len(todo)} {row['id']} {row['verdict']} {row['problem']}")
    report_recheck()


def report_recheck() -> dict:
    """Agreement with the hand check, drops by kind and cost."""
    rows = {r["id"]: r for r in read_jsonl(RECHECK_PATH)}
    questions = {q["id"]: q for q in read_jsonl(QUESTIONS_PATH)}
    hand = {i: questions[i]["user_check"] for i in rows if "user_check" in questions[i]}
    agree = sum((rows[i]["verdict"] == "drop") == (v == "drop") for i, v in hand.items())
    by_kind: dict[str, list[int]] = {}
    for i, r in rows.items():
        k = by_kind.setdefault(f"{questions[i]['split']} {questions[i]['kind']}", [0, 0])
        k[0] += 1
        k[1] += r["verdict"] == "drop"
    out = {"checked": len(rows), "dropped": sum(r["verdict"] == "drop" for r in rows.values()),
           "hand_agreement": f"{agree} of {len(hand)}", "by_kind": by_kind,
           "cost_usd": round(sum(r["cost_usd"] for r in rows.values()), 4)}
    print(json.dumps(out, indent=1))
    for i, v in sorted(hand.items()):
        print(f"  {i}: hand {v}, model {rows[i]['verdict']} ({rows[i]['problem']}): {rows[i]['reason']}")
    return out


# --- scoring ---

def first_rank(correct: list[bool], k: int = TOP_K) -> int | None:
    return next((i for i, c in enumerate(correct[:k], start=1) if c), None)


def score_question(kind: str, ranking: list[str], answers: list[str]) -> dict[str, float]:
    """Metrics for one ranking of chunk texts."""
    ranks = [first_rank([contains_answer(t, a) for t in ranking]) for a in answers]
    first = min((r for r in ranks if r), default=None)
    ndcg = 1 / math.log2(first + 1) if first and first <= 5 else 0.0
    if kind == "single":
        out = {f"hit@{k}": float(bool(first) and first <= k) for k in (1, 3, 5, 10)}
    else:
        out = {f"all@{k}": float(all(r and r <= k for r in ranks)) for k in (3, 5, 10)}
    out["ndcg@5"] = ndcg
    return out


def means(rows: list[dict], metrics: tuple[str, ...]) -> dict[str, float]:
    return {m: round(statistics.fmean(r["metrics"][m] for r in rows), 4) for m in metrics} if rows else {}


def summary(results: list[dict]) -> dict:
    single = [r for r in results if r["kind"] == "single"]
    multi = [r for r in results if r["kind"] != "single"]
    return {
        "single": {"n": len(single), **means(single, SINGLE_METRICS)},
        "multi": {"n": len(multi), **means(multi, MULTI_METRICS)},
        "pair": {"n": sum(r["kind"] == "pair" for r in results), **means([r for r in results if r["kind"] == "pair"], MULTI_METRICS)},
        "compare": {"n": sum(r["kind"] == "compare" for r in results), **means([r for r in results if r["kind"] == "compare"], MULTI_METRICS)},
    }


def compare_runs(new: list[dict], old: list[dict], kinds: tuple[str, ...], metric: str) -> dict:
    """Paired comparison on one metric for some kinds, with a 95% bootstrap interval of the mean difference."""
    before = {r["id"]: r["metrics"][metric] for r in old if r["kind"] in kinds}
    diffs = [r["metrics"][metric] - before[r["id"]] for r in new if r["kind"] in kinds]
    rng = random.Random(SEED)
    boot = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(BOOTSTRAP_SAMPLES))
    low, high = boot[int(0.025 * BOOTSTRAP_SAMPLES)], boot[int(0.975 * BOOTSTRAP_SAMPLES) - 1]
    verdict = "no measurable difference" if low <= 0 <= high else ("better" if low > 0 else "worse")
    return {"n": len(diffs), "better": sum(d > 1e-9 for d in diffs), "worse": sum(d < -1e-9 for d in diffs),
            "mean_difference": statistics.fmean(diffs), "interval": (low, high), "verdict": verdict}


def db_chunks() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT doc_name, page_number, chunk_index, content FROM chunks "
                            "ORDER BY doc_name, page_number, chunk_index;").fetchall()
    return [dict(zip(("doc_name", "page_number", "chunk_index", "content"), r)) for r in rows]


def expected_texts(size: int, overlap: int, headings: bool = False) -> set[str]:
    """The chunk texts that ingest makes with these settings. No API call."""
    return {r[3] for r in merge_chunks(build_rows(sorted(PDF_DIR.glob("*.pdf")), size, overlap, headings))}


def paced_embeddings(texts: list[str], pace: int = EMBED_PACE, sleep=time.sleep) -> dict:
    """get_embeddings, at most `pace` new API calls per minute. Saved vectors cost nothing."""
    saved = {r["question"] for r in read_jsonl(EMBEDDINGS_PATH) if (r["model"], r["dim"]) == (EMBED_MODEL, EMBED_DIM)}
    new = [t for t in dict.fromkeys(texts) if t not in saved]
    for i in range(0, len(new), pace):
        if i:
            print(f"Embedded {i} of {len(new)} new questions; pausing 61 s for the free-tier limit.")
            sleep(61)
        get_embeddings(new[i:i + pace])
    return get_embeddings(texts)


def run(mode: str, split: str = "dev2", size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
        baseline: str | None = None, allow_dirty: bool = False, headings: bool = False) -> dict:
    commit, changed = git_state()
    if changed and not allow_dirty:
        raise SystemExit("Uncommitted changes (commit them or pass --allow-dirty):\n  " + "\n  ".join(changed))
    chunks = db_chunks()
    if {c["content"] for c in chunks} != expected_texts(size, overlap, headings):
        flag = " --headings" if headings else ""
        raise SystemExit(f"The database chunks aren't the {size}/{overlap}{flag} chunks. "
                         f"Run: python -m src.ingestion.ingest --chunk-size {size} --overlap {overlap}{flag}")
    questions = [q for q in read_jsonl(QUESTIONS_PATH) if q["split"] == split and not q["dropped"]]
    if not questions:
        raise SystemExit(f"No questions in split '{split}' of {QUESTIONS_PATH}.")
    unchecked = sum(not q.get("checked_by") for q in questions)
    if unchecked:
        print(f"Warning: {unchecked} of {len(questions)} questions in '{split}' are not checked.")
    texts = {q["id"]: q.get("reworded") or q["question"] for q in questions}
    missing = [q["id"] for q in questions if not all(any(contains_answer(c["content"], a) for c in chunks) for a in q["answers"])]
    if missing:
        print(f"Warning: {len(missing)} questions have an answer sentence in no chunk and can't score: {', '.join(missing)}")
    used = [[q["id"], texts[q["id"]], q["answers"]] for q in questions]
    questions_hash = sha256(json.dumps(used, ensure_ascii=False).encode())

    base = None
    if baseline:
        base = next((r for r in read_jsonl(RUNS_LOG) if r["run_id"] == baseline), None)
        if base is None:
            raise SystemExit(f"No run '{baseline}' in {RUNS_LOG}.")
        if (base["questions_hash"], base["split"]) != (questions_hash, split):
            raise SystemExit("The baseline used different questions or another split.")

    embeddings = {} if mode == "bm25" else paced_embeddings(list(texts.values()))
    if mode in ("bm25", "hybrid_bm25") or mode in RERANK_MODELS:
        bm25.get_index()
    if mode in RERANK_MODELS:
        warm_reranker(mode)
    if mode == VECTOR_RERANK:
        warm_reranker(VECTOR_RERANK_MODEL)
    results = []
    for q in questions:
        vector = embeddings[texts[q["id"]]][0] if embeddings else None
        t0 = time.perf_counter()
        found = search(texts[q["id"]], mode=mode, top_k=TOP_K, query_vector=vector)
        ms = (time.perf_counter() - t0) * 1000
        results.append({"id": q["id"], "kind": q["kind"], "type": q["type"],
                        "ranked": [{"id": c.id, "page": f"{c.doc_name}#p{c.page_number}", "score": round(float(c.score), 4)} for c in found],
                        "metrics": score_question(q["kind"], [c.content for c in found], q["answers"]),
                        "db_ms": round(ms, 1)})

    chunks_hash = sha256(json.dumps(chunks, ensure_ascii=False).encode())
    now = datetime.now(timezone.utc)
    tag = rerank_tag() if mode in RERANK_MODELS or mode == VECTOR_RERANK else ""
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{mode}{tag}-{split}-c{size}{'h' if headings else ''}"
    lengths = sorted(len(c["content"]) for c in chunks)
    record = {
        "run_id": run_id, "time": now.isoformat(timespec="seconds"), "commit": commit, "dirty": bool(changed),
        "method": mode, "split": split, "questions": len(results), "unchecked": unchecked,
        "questions_hash": questions_hash, "missing_answers": missing,
        "chunking": {"size": size, "overlap": overlap, "count": len(chunks), "median_length": statistics.median(lengths),
                     **({"method": CHUNKING_HEADINGS} if headings else {})},
        "chunks_sha256": chunks_hash, "chunks_file": save_chunk_snapshot(chunks_hash).as_posix(),
        "embedding": None if mode == "bm25" else {"model": EMBED_MODEL, "dim": EMBED_DIM},
        **({"rerank": rerank_info(VECTOR_RERANK_MODEL if mode == VECTOR_RERANK else mode)}
           if mode in RERANK_MODELS or mode == VECTOR_RERANK else {}),
        "summary": summary(results), "db_ms": time_stats([r["db_ms"] for r in results]),
    }
    write_jsonl(RUNS_DIR / f"{run_id}.jsonl", results)
    append_jsonl(RUNS_LOG, record)
    report(record)
    if base:
        old = read_jsonl(RUNS_DIR / f"{baseline}.jsonl")
        for label, kinds, metric in (("single", ("single",), "ndcg@5"), ("two-chunk", ("pair", "compare"), "all@5")):
            c = compare_runs(results, old, kinds, metric)
            print(f"Against {baseline}, {label} {metric}: {c['better']} better, {c['worse']} worse, "
                  f"{c['mean_difference']:+.3f} (95% interval {c['interval'][0]:+.3f} to {c['interval'][1]:+.3f}): {c['verdict']}")
    return record


def report(record: dict) -> None:
    s = record["summary"]
    print(f"\nRun {record['run_id']}  ({record['questions']} questions, {record['chunking']['count']} chunks)")
    for name, metrics in (("single", SINGLE_METRICS), ("pair", MULTI_METRICS), ("compare", MULTI_METRICS), ("multi", MULTI_METRICS)):
        if s[name]["n"]:
            print(f"{name:8} n={s[name]['n']:3}  " + "  ".join(f"{m} {s[name][m]:.3f}" for m in metrics))
    print(f"search: median {record['db_ms']['median']} ms, p95 {record['db_ms']['p95']} ms")


def show_plan() -> None:
    old = [q["answer"] for q in read_jsonl(OLD_QUESTIONS_PATH) if q.get("answer")]
    chunks = load_chunks_with_vectors()
    items = plan(chunks, old)
    parts = split_chunks(chunks)
    print(f"{len(chunks)} chunks: {len(parts['dev2'])} for dev2, {len(parts['test2'])} for test2")
    for split in COUNTS:
        rows = [(r, s) for r, s in items if r["split"] == split]
        print(f"{split}: " + ", ".join(f"{k} {sum(r['kind'] == k for r, _ in rows)}" for k in COUNTS[split]))
        uses = {}
        for _, s in rows:
            for c in s:
                uses[c["content"]] = uses.get(c["content"], 0) + 1
        print(f"  chunks used: {len(uses)}, most uses of one chunk: {max(uses.values())}")
    for r, s in [x for x in items if x[0]["kind"] != "single"][:6]:
        print(f"  {r['id']} {r['kind']}: {s[0]['doc_name']}#{s[0]['chunk_index']} + {s[1]['doc_name']}#{s[1]['chunk_index']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.evals.retrieval_eval2", description="Step 22 search evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="show the planned questions, no LLM call")
    sub.add_parser("generate", help="write the question file once (paid LLM calls)")
    p = sub.add_parser("generate-extra", help="append compare questions to a split (paid LLM calls)")
    p.add_argument("--split", choices=tuple(COUNTS), required=True)
    p.add_argument("--n", type=int, required=True)
    p = sub.add_parser("check", help="hand-check a random test2 sample")
    p.add_argument("--sample", type=int, default=20)
    sub.add_parser("recheck", help="strict re-check of every kept question by a stronger model (paid)")
    p = sub.add_parser("run", help="score one search method")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--split", choices=tuple(COUNTS), default="dev2")
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    p.add_argument("--baseline", metavar="RUN_ID")
    p.add_argument("--headings", action="store_true", help="heading-aware chunks (see ingest --headings)")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--rerank-candidates", type=int, help="chunks the reranker reorders (default 20)")
    p.add_argument("--onnx-int8", action="store_true", help="bge reranker as ONNX int8 (see RERANK_ONNX_DIR)")
    args = parser.parse_args(argv)
    if args.command == "plan":
        show_plan()
    elif args.command == "generate":
        generate()
    elif args.command == "generate-extra":
        generate_extra(args.split, args.n)
    elif args.command == "check":
        check(args.sample)
    elif args.command == "recheck":
        recheck()
    else:
        configure_reranker(args.rerank_candidates, args.onnx_int8)
        run(args.mode, args.split, args.chunk_size, args.overlap, args.baseline, args.allow_dirty, args.headings)


if __name__ == "__main__":
    sys.exit(main())
