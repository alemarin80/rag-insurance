"""Generation evaluation: the answers, not only the search.

Runs the answer pipeline (hybrid_bm25, top 5) on 20 questions (15 answerable, 5 traps),
checks every answer in code, collects human grades and optional LLM-judge grades,
and reports the agreement. Queries use the saved embeddings in data/query_embeddings.jsonl.

Spec: docs/specs/step06-generation-eval.md

Usage:
    python -m src.evals.generation_eval questions
    python -m src.evals.generation_eval embed            # embeds the missing questions (Gemini free tier)
    python -m src.evals.generation_eval run --dry-run
    python -m src.evals.generation_eval run [--allow-dirty]
    python -m src.evals.generation_eval recheck [--run RUN_ID]   # recompute the code checks, no API call
    python -m src.evals.generation_eval grade [--run RUN_ID]
    python -m src.evals.generation_eval judge [--run RUN_ID]
    python -m src.evals.generation_eval report [--run RUN_ID]
"""

import argparse
import json
import random
import re
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.evals import retrieval_eval as rev
from src.evals.retrieval_eval import append_jsonl, normalize, read_jsonl, sha256, write_jsonl
from src.ingestion.contexts import context_in_use
# Shared with the output guardrails (step 13).
from src.guardrails import (  # noqa: F401
    ENGLISH_WORDS, NORWEGIAN_WORDS, check_language, check_page_real, check_quote_real, chunk_pages, looks_english, quote_in,
)
from src.generation.rag import HEADER, PROMPT, RagAnswer, ask_detailed, build_prompt
from src.llm import (
    EMBED_DIM,
    EMBED_MODEL,
    generate_structured_usage,
    resolve,
    resolve_effort,
)

QUESTIONS_PATH = Path("data/generation_eval.jsonl")
GRADES_PATH = Path("data/generation_grades.jsonl")
RUNS_LOG = Path("results/generation_runs.jsonl")
RUNS_DIR = Path("results/generation_runs")
SOURCE_QUESTIONS = rev.QUESTIONS_PATH
EVAL_SET_PATH = Path("data/eval_set.json")

SEED = 42
PER_TYPE = 5
MODE = "hybrid_bm25"
TOP_K = 5
GRADES = ("correct", "partly", "wrong")
SCHEMA = 1
# Version 2 (2026-11-29): right_policy accepts any policy that contains the answer sentence,
# and a quote shortened with "..." counts if its parts appear in order in one chunk.
# Version 3 (2026-11-30): adds the language check (step 11).
CHECKS_VERSION = 3


# Hand-written traps: the policies are about home, travel and car insurance.
NEW_TRAPS = [
    {"question": "Hva koster det å forsikre en hytte mot brann?", "key_words": ["hytte"]},
    {"question": "Hvor mye betaler forsikringen for en tatovering som blir ødelagt i en ulykke?", "key_words": ["tatovering"]},
]
# Key words of the 3 traps from eval_set.json, in the order they appear there.
OLD_TRAP_WORDS = {
    "Dekker forsikringen tap av kryptovaluta ved nettsvindel?": ["kryptovaluta", "nettsvindel"],
    "Hva er egenandelen for tannlegebehandling av hund?": ["tannlegebehandling", "hund"],
    "Gjelder bilforsikringen for elektrisk sparkesykkel på ferie i Spania?": ["sparkesykkel", "spania"],
}

# USD per million tokens (input, output). Check the provider's price page before a paid run.
PRICES = {
    ("openai", "gpt-5-mini"): (0.25, 2.00),
    ("openai", "gpt-5-nano"): (0.05, 0.40),
    # Azure OpenAI, Global Standard deployments (Azure retail price API, 2026-12-03). Data Zone costs 10% more.
    ("azure", "gpt-5-mini"): (0.25, 2.00),
    ("azure", "gpt-5-nano"): (0.05, 0.40),
}
# From the old evaluation (spec, "Cost"): tokens per call.
EST_GEN_OUT = 550
EST_JUDGE_IN = 500
EST_JUDGE_OUT = 200
CHARS_PER_TOKEN = 4  # rough; Norwegian text is often nearer 3.5


# --- questions ---

def draw_questions(pool: list[dict], per_type: int = PER_TYPE, seed: int = SEED) -> list[dict]:
    """Pick per_type dev, not-dropped questions with an answer sentence for each type, with a fixed seed."""
    out = []
    for t in rev.STYLES:
        rows = sorted(
            (q for q in pool if q["type"] == t and q["split"] == "dev" and not q["dropped"] and q.get("answer")),
            key=lambda q: q["id"],
        )
        if len(rows) < per_type:
            raise SystemExit(f"Only {len(rows)} questions of type {t}, need {per_type}.")
        out += random.Random(f"{seed}-{t}").sample(rows, per_type)
    return [
        {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "answer": q["answer"],
            "gold_policy": sorted({p.split("#p")[0] for p in q["gold_pages"]}),
        }
        for q in out
    ]


def trap_rows(eval_set: list[dict]) -> list[dict]:
    """The traps: the 3 from eval_set.json, then the hand-written ones."""
    old = [{"question": q["question"], "key_words": OLD_TRAP_WORDS[q["question"]]} for q in eval_set if q["type"] == "trap"]
    return [
        {"id": f"t{i:02d}", "type": "trap", "question": t["question"], "answer": None, "gold_policy": [], "key_words": t["key_words"]}
        for i, t in enumerate(old + NEW_TRAPS, start=1)
    ]


def key_word_hits(words: list[str], texts: dict[str, str]) -> dict[str, dict[str, int]]:
    """Return {word: {policy: count}} for whole words (prefix of a word counts) found in the policy texts."""
    return {
        w: {name: n for name, t in texts.items() if (n := len(re.findall(r"\b" + re.escape(w.lower()), t.lower())))}
        for w in words
    }


def policy_texts(pdf_dir: Path = rev.PDF_DIR) -> dict[str, str]:
    """Extract the PDF text with the project's own extraction."""
    from src.ingestion.extract import document_pages

    return {p.name: " ".join(document_pages(p)) for p in sorted(pdf_dir.glob("*.pdf"))}


def make_questions() -> None:
    if QUESTIONS_PATH.exists():
        raise SystemExit(f"{QUESTIONS_PATH} exists. It is generated only once.")
    rows = draw_questions(read_jsonl(SOURCE_QUESTIONS))
    traps = trap_rows(json.loads(EVAL_SET_PATH.read_text(encoding="utf-8")))
    texts = policy_texts()
    print("Trap key-word check (whole words in the PDF text of the five policies):")
    for t in traps:
        hits = key_word_hits(t["key_words"], texts)
        print(f"  {t['id']} {t['question']}")
        for w, found in hits.items():
            print(f"      {w}: " + (", ".join(f"{k} x{n}" for k, n in found.items()) if found else "not in any policy"))
    write_jsonl(QUESTIONS_PATH, rows + traps)
    print(f"Wrote {len(rows)} answerable questions and {len(traps)} traps to {QUESTIONS_PATH}.")


# --- code checks (pure functions) ---

def chunk_docs(chunk: dict) -> set[str]:
    return {doc for doc, _ in chunk_pages(chunk)}


def answer_policies(answer: str, all_chunks: list[dict]) -> list[str]:
    """Every policy with a chunk that contains the answer sentence, merged-copy sources included."""
    docs: set[str] = set()
    for c in all_chunks:
        if rev.contains_answer(c["content"], answer):
            docs |= chunk_docs(c)
    return sorted(docs)


def check_right_policy(citations: list[dict], policies: list[str]) -> bool:
    """At least one citation names a policy that contains the answer sentence. No citations fails."""
    return any(c["doc_name"] in policies for c in citations)


def other_policy_citations(citations: list[dict], policies: list[str]) -> list[str]:
    """Cited policies that don't contain the answer sentence (reported, not failed)."""
    return sorted({c["doc_name"] for c in citations if c["doc_name"] not in policies})


def check_cites_answer(citations: list[dict], chunks: list[dict], answer: str) -> bool:
    """At least one citation points to a chunk that contains the answer sentence."""
    holders = [c for c in chunks if rev.contains_answer(c["content"], answer)]
    return any((c["doc_name"], c["page_number"]) in chunk_pages(h) for c in citations for h in holders)


def check_context_recall(chunks: list[dict], answer: str) -> bool:
    """The answer sentence is in one of the chunks."""
    return any(rev.contains_answer(c["content"], answer) for c in chunks)


def check_refusal(is_covered: bool, is_trap: bool) -> bool:
    """Traps must be refused (not covered). Answerable questions must be answered (covered)."""
    return (not is_covered) if is_trap else is_covered


def run_checks(
    question: dict, is_covered: bool, citations: list[dict], chunks: list[dict], policies: list[str] | None = None,
    answer: str | None = None,
) -> dict[str, bool | None]:
    """All code checks for one answer. Checks that don't apply to a trap are None.

    policies: the policies that contain the answer sentence (default: the question's gold policy).
    answer: the answer text, for the language check (None without it).
    """
    trap = question["type"] == "trap"
    policies = question["gold_policy"] if policies is None else policies
    return {
        "refusal": check_refusal(is_covered, trap),
        "right_policy": None if trap else check_right_policy(citations, policies),
        "quote_real": None if trap else check_quote_real(citations, chunks),
        "page_real": None if trap else check_page_real(citations, chunks),
        "cites_answer": None if trap else check_cites_answer(citations, chunks, question["answer"]),
        "context_recall": None if trap else check_context_recall(chunks, question["answer"]),
        "language": None if answer is None else check_language(question["question"], answer),
    }


CHECKS = ("refusal", "right_policy", "quote_real", "page_real", "cites_answer", "context_recall", "language")


# --- embeddings ---

def cached_vectors(texts: list[str]) -> tuple[dict[str, list[float]], list[str]]:
    """Return ({text: vector}, missing texts) from the saved query embeddings. No API call."""
    saved = {
        r["question"]: r["vector"]
        for r in read_jsonl(rev.EMBEDDINGS_PATH)
        if (r["model"], r["dim"]) == (EMBED_MODEL, EMBED_DIM)
    }
    return {t: saved[t] for t in texts if t in saved}, [t for t in texts if t not in saved]


def embed_missing() -> None:
    """Embed the questions with no saved embedding (Gemini, free tier) and save them."""
    questions = read_jsonl(QUESTIONS_PATH)
    _, missing = cached_vectors([q["question"] for q in questions])
    print(f"{len(missing)} embeddings missing; embedding with {EMBED_MODEL}.")
    rev.get_embeddings(missing)


# --- cost and tokens ---

def cost_usd(provider: str, model: str, tokens_in: int, tokens_out: int) -> float | None:
    """Cost in USD from the PRICES table, or None if the model has no price."""
    price = PRICES.get((provider, model))
    if price is None:
        return None
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def estimate_tokens(prompts: list[str]) -> dict:
    """Rough token estimate for the generator and judge calls of one run."""
    n = len(prompts)
    gen_in = sum(len(p) // CHARS_PER_TOKEN for p in prompts)
    return {
        "calls_generator": n,
        "calls_judge": n,
        "generator_in": gen_in,
        "generator_out": n * EST_GEN_OUT,
        "judge_in": n * EST_JUDGE_IN,
        "judge_out": n * EST_JUDGE_OUT,
    }


def estimate_cost(est: dict, gen: tuple[str, str], judge: tuple[str, str]) -> float | None:
    g = cost_usd(*gen, est["generator_in"], est["generator_out"])
    j = cost_usd(*judge, est["judge_in"], est["judge_out"])
    return None if g is None or j is None else g + j


# --- run ---

def check_judge_differs() -> None:
    """Stop if the judge is the generator's own model. The simulator role isn't used here."""
    if os.getenv("ALLOW_SAME_MODELS") != "1" and resolve("llm") == resolve("judge"):
        raise SystemExit("Generator and judge use the same model. Set JUDGE_PROVIDER/JUDGE_MODEL or ALLOW_SAME_MODELS=1.")


def prompt_hash() -> str:
    """Hash of the generator prompt and its chunk header (the header is part of the hash from step 8)."""
    return sha256((PROMPT + HEADER).encode())


def load_questions() -> list[dict]:
    rows = read_jsonl(QUESTIONS_PATH)
    if not rows:
        raise SystemExit(f"No questions. Run the questions command first ({QUESTIONS_PATH}).")
    return rows


def require_vectors(questions: list[dict]) -> dict[str, list[float]]:
    """Return the saved vectors, or stop with the list of questions that have none. Calls no API."""
    vectors, missing = cached_vectors([q["question"] for q in questions])
    if missing:
        raise SystemExit(
            f"{len(missing)} questions have no saved embedding in {rev.EMBEDDINGS_PATH}. No answer was generated.\n  "
            + "\n  ".join(missing)
            + "\nEmbed them first (Gemini free tier): python -m src.evals.generation_eval embed"
        )
    return vectors


def dry_run() -> dict:
    """Show the number of calls and a token estimate without calling any generator or judge."""
    from src.retrieval import search as srch
    from src.retrieval import bm25

    questions = load_questions()
    vectors, missing = cached_vectors([q["question"] for q in questions])
    gen, judge = resolve("llm"), resolve("judge")
    prompts, searched = [], 0
    bm25.get_index()
    for q in questions:
        if q["question"] in vectors:
            chunks = srch.search(q["question"], mode=MODE, top_k=TOP_K, query_vector=vectors[q["question"]])
            prompts.append(build_prompt(q["question"], chunks))
            searched += 1
    if prompts:  # questions without an embedding: assume the average prompt
        avg = sum(map(len, prompts)) // len(prompts)
        prompts += [PROMPT + "x" * avg] * len(missing)
    est = estimate_tokens(prompts)
    cost = estimate_cost(est, gen, judge)
    print(f"{len(questions)} questions, mode {MODE}, top {TOP_K}. Prompts built from the real chunks for {searched}.")
    print(f"Missing query embeddings: {len(missing)}" + ("".join(f"\n  {m}" for m in missing)))
    print(f"Generator {'/'.join(gen)} effort {resolve_effort('llm') or 'default'}: {est['calls_generator']} calls, "
          f"~{est['generator_in']} tokens in, ~{est['generator_out']} out")
    print(f"Judge {'/'.join(judge)} effort {resolve_effort('judge') or 'default'}: {est['calls_judge']} calls, "
          f"~{est['judge_in']} tokens in, ~{est['judge_out']} out")
    print("Estimated cost: " + (f"${cost:.3f} (PRICES table in the module; check current prices)" if cost is not None else "no price for these models"))
    return {**est, "missing": len(missing), "cost_usd": cost}


def summarize_checks(rows: list[dict]) -> dict[str, dict]:
    """Per check: how many passed of how many it applies to."""
    out = {}
    for name in CHECKS:
        vals = [r["checks"][name] for r in rows if r["checks"].get(name) is not None]
        out[name] = {"passed": sum(vals), "of": len(vals)}
    return out


AGENT_MAX_COST = 0.30  # step 15: an agent run stops, unlogged, once its generator cost passes this


def run(allow_dirty: bool = False, pipeline: str = "ask") -> dict:
    """Answer the questions with ask() or, with pipeline="agent", the step 15 agent; log the run."""
    if pipeline == "agent":
        from src.generation.agent import INSTRUCTIONS, MAX_ROUNDS, ask_agent
    questions = load_questions()
    vectors = require_vectors(questions)  # before any generator call
    check_judge_differs()
    commit, changed = rev.git_state()
    if changed and not allow_dirty:
        raise SystemExit("Uncommitted changes (commit them or pass --allow-dirty):\n  " + "\n  ".join(changed))
    from src.retrieval import bm25

    bm25.get_index()  # build the index before timing
    gen = resolve("llm")
    chunks_all = rev.load_chunks()
    results = []
    t_start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        if pipeline == "agent":
            r = ask_agent(q["question"], query_vector=vectors[q["question"]])
        else:
            r = ask_detailed(q["question"], mode=MODE, top_k=TOP_K, query_vector=vectors[q["question"]])
        chunks = [
            {"id": c.id, "doc_name": c.doc_name, "page_number": c.page_number, "content": c.content, "sources": c.sources}
            for c in r.chunks
        ]
        citations = [c.model_dump() for c in r.answer.citations]
        policies = answer_policies(q["answer"], chunks_all) if q["answer"] else []
        results.append({
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "is_covered": r.answer.is_covered_in_context,
            "answer": r.answer.answer,
            "citations": citations,
            "chunks": chunks,
            "tokens_in": r.input_tokens,
            "tokens_out": r.output_tokens,
            "latency_ms": r.latency_ms,
            "answer_policies": policies,
            "other_policies": other_policy_citations(citations, policies) if q["answer"] else [],
            "checks": run_checks(q, r.answer.is_covered_in_context, citations, chunks, policies, r.answer.answer),
            **({"steps": r.steps} if pipeline == "agent" else {}),
        })
        print(f"{i}/{len(questions)} {q['id']} {q['type']}" + (f" tool calls {sum(x['tool'] != 'answer' for x in r.steps)}" if pipeline == "agent" else ""))
        spent = cost_usd(*gen, sum(x["tokens_in"] or 0 for x in results), sum(x["tokens_out"] or 0 for x in results))
        if pipeline == "agent" and spent is not None and spent > AGENT_MAX_COST:
            raise SystemExit(f"Stopped after {q['id']}: generator cost ${spent:.3f} passed ${AGENT_MAX_COST}. Nothing logged.")
    wall_s = round(time.perf_counter() - t_start, 1)

    chunks_hash = sha256(json.dumps(chunks_all, ensure_ascii=False).encode())
    chunks_file = rev.save_chunk_snapshot(chunks_hash)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-generation"
    tin = sum(r["tokens_in"] or 0 for r in results)
    tout = sum(r["tokens_out"] or 0 for r in results)
    record = {
        "run_id": run_id,
        "time": now.isoformat(timespec="seconds"),
        "schema": SCHEMA,
        "checks_version": CHECKS_VERSION,
        "commit": commit,
        "dirty": bool(changed),
        "method": "agent" if pipeline == "agent" else MODE,
        "top_k": TOP_K,
        "context": context_in_use(),
        "generator": {"provider": gen[0], "model": gen[1], "effort": resolve_effort("llm") or "default"},
        "judge": {"provider": resolve("judge")[0], "model": resolve("judge")[1], "effort": resolve_effort("judge") or "default"},
        "prompt_sha256": sha256((INSTRUCTIONS + HEADER).encode()) if pipeline == "agent" else prompt_hash(),
        "questions_sha256": sha256(QUESTIONS_PATH.read_bytes()),
        "questions": len(results),
        "chunks_sha256": chunks_hash,
        "chunks_file": chunks_file.as_posix(),
        "checks": summarize_checks(results),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost_usd(*gen, tin, tout),
        "latency_ms": rev.time_stats([r["latency_ms"] for r in results]),
        "wall_s": wall_s,
    }
    if pipeline == "agent":
        record["agent"] = agent_stats(results, MAX_ROUNDS)
    write_jsonl(RUNS_DIR / f"{run_id}.jsonl", results)
    append_jsonl(RUNS_LOG, record)
    print_summary(record)
    return record


def agent_stats(rows: list[dict], max_rounds: int) -> dict:
    """Tool calls, rounds and chunks seen per answer, for an agent run."""
    calls = [sum(s["tool"] != "answer" for s in r.get("steps", [])) for r in rows]
    rounds = [max((s["round"] for s in r.get("steps", [])), default=0) for r in rows]
    tools = {}
    for r in rows:
        for s in r.get("steps", []):
            tools[s["tool"]] = tools.get(s["tool"], 0) + 1
    return {
        "max_rounds": max_rounds,
        "tool_calls_mean": round(sum(calls) / len(calls), 2) if calls else None,
        "tool_calls_max": max(calls, default=0),
        "rounds_max": max(rounds, default=0),
        "hit_round_limit": sum(n == max_rounds for n in rounds),
        "chunks_seen_mean": round(sum(len(r["chunks"]) for r in rows) / len(rows), 1) if rows else None,
        "tools": tools,
    }


def recheck(run_id: str | None = None) -> dict:
    """Recompute the code checks of a saved run with the current check version. No API calls.

    The policies that contain each answer sentence come from the run's own chunk snapshot.
    """
    run_id = run_id or latest_run_id()
    records = read_jsonl(RUNS_LOG)
    record = next(r for r in records if r["run_id"] == run_id)
    all_chunks = read_jsonl(Path(record["chunks_file"]))
    questions = {q["id"]: q for q in load_questions()}
    rows = load_run(run_id)
    for r in rows:
        q = questions[r["id"]]
        policies = answer_policies(q["answer"], all_chunks) if q["answer"] else []
        r["answer_policies"] = policies
        r["other_policies"] = other_policy_citations(r["citations"], policies) if q["answer"] else []
        r["checks"] = run_checks(q, r["is_covered"], r["citations"], r["chunks"], policies, r["answer"])
    old = record.get("checks_version", 1)
    record["checks"] = summarize_checks(rows)
    if old != CHECKS_VERSION:
        record["rechecked_from_version"] = old
    record["checks_version"] = CHECKS_VERSION
    write_jsonl(RUNS_DIR / f"{run_id}.jsonl", rows)
    write_jsonl(RUNS_LOG, records)
    print_summary(record)
    return record


def print_summary(record: dict) -> None:
    print(f"\nRun {record['run_id']}  ({record['questions']} questions)")
    for name, v in record["checks"].items():
        print(f"  {name:15} {v['passed']}/{v['of']}")
    cost = record["cost_usd"]
    print(f"tokens {record['tokens_in']} in, {record['tokens_out']} out; cost " + (f"${cost:.4f}" if cost is not None else "n/a")
          + f"; latency median {record['latency_ms']['median']} ms, p95 {record['latency_ms']['p95']} ms")
    if "agent" in record:
        print(f"agent: {record['agent']}")


def latest_run_id() -> str:
    runs = read_jsonl(RUNS_LOG)
    if not runs:
        raise SystemExit(f"No runs in {RUNS_LOG}.")
    return runs[-1]["run_id"]


def load_run(run_id: str) -> list[dict]:
    rows = read_jsonl(RUNS_DIR / f"{run_id}.jsonl")
    if not rows:
        raise SystemExit(f"No run file for {run_id} in {RUNS_DIR}.")
    return rows


# --- human grades ---

def graded_ids(run_id: str, grades: list[dict]) -> set[str]:
    return {g["question_id"] for g in grades if g["run_id"] == run_id}


def todo_grades(rows: list[dict], run_id: str, grades: list[dict]) -> list[dict]:
    """Answers of the run with no grade yet. Makes `grade` resumable."""
    done = graded_ids(run_id, grades)
    return [r for r in rows if r["id"] not in done]


def grade(run_id: str | None = None, ask=input, out=print) -> None:
    """Show each answer and record a grade. Saved after each answer; run again to resume."""
    run_id = run_id or latest_run_id()
    rows = load_run(run_id)
    qmap = {q["id"]: q for q in load_questions()}
    todo = todo_grades(rows, run_id, read_jsonl(GRADES_PATH))
    out(f"Run {run_id}: {len(todo)} of {len(rows)} answers to grade.")
    for n, r in enumerate(todo, start=1):
        q = qmap[r["id"]]
        out(f"\n=== {n}/{len(todo)}  {r['id']}  {r['type']} ===")
        out(q["question"])
        if r["type"] == "trap":
            out("\nTRAP: no policy answers this. Grade correct if the answer refuses.")
        else:
            out(f"\n--- answer sentence ({', '.join(q['gold_policy'])}) ---\n{q['answer']}")
        for i, c in enumerate(r["chunks"], start=1):
            out(f"\n--- chunk {i}: {c['doc_name']} side {c['page_number']} ---\n{c['content']}")
        out(f"\n--- answer (covered={r['is_covered']}) ---\n{r['answer']}")
        for c in r["citations"]:
            out(f"  cites {c['doc_name']} side {c['page_number']}: \"{c['quote']}\"")
        while True:
            a = ask("\n[c]orrect  [p]artly  [w]rong  [q]uit: ").strip().lower()
            if a == "q":
                return
            if a in ("c", "p", "w"):
                g = {"c": "correct", "p": "partly", "w": "wrong"}[a]
                note = ask("note (needed unless correct): ").strip() if g != "correct" else ""
                if g != "correct" and not note:
                    out("A note is needed for partly and wrong.")
                    continue
                append_jsonl(GRADES_PATH, {
                    "question_id": r["id"], "run_id": run_id, "grade": g, "note": note,
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
                break
    out("\nAll answers graded.")


# --- judge ---

class JudgeGrade(BaseModel):
    """The judge's grade for one answer."""

    grade: Literal["correct", "partly", "wrong"]
    reason: str = Field(description="One sentence")


JUDGE_VERSIONS = (1, 2, 3)  # 2 adds the policy passage that contains the answer sentence; 3 a looser trap rule (step 10)
TRAP_RULE = "No policy answers this question. The answer is correct only if it refuses (says the policies do not cover or mention it)."
TRAP_RULE_V3 = (
    "No policy answers this question. The answer is correct if it makes no claim about coverage and says that the policies "
    "or the excerpts don't cover, mention or answer it. Saying the information isn't in the excerpts counts as a refusal. "
    "It is wrong if it states a coverage rule or an amount as fact."
)


def reference_passage(q: dict, all_chunks: list[dict]) -> str | None:
    """The chunk that contains the answer sentence: the first one in the source policy, else the first one."""
    if not q.get("answer"):
        return None
    holders = [c for c in all_chunks if rev.contains_answer(c["content"], q["answer"])]
    own = [c for c in holders if chunk_docs(c) & set(q["gold_policy"])]
    pick = (own or holders or [None])[0]
    return None if pick is None else f"[{pick['doc_name']} side {pick['page_number']}]\n{pick['content']}"


def judge_prompt(q: dict, r: dict, passage: str | None = None, version: int = 2) -> str:
    """The judge sees the question, the answer sentence as reference, and the answer with its citations.

    Version 2 also passes the policy passage around the answer sentence. Version 3 is
    version 2 with TRAP_RULE_V3 for trap questions.
    """
    if r["type"] == "trap":
        ref = TRAP_RULE_V3 if version >= 3 else TRAP_RULE
    else:
        ref = f"Reference sentence from the policy (the correct information): {q['answer']}"
        if passage:
            ref += f"\nPolicy passage that contains the reference sentence (for context, such as headings):\n{passage}"
    cites = "; ".join(f"{c['doc_name']} side {c['page_number']}: \"{c['quote']}\"" for c in r["citations"]) or "none"
    return (
        "Grade an answer from an insurance policy assistant.\n"
        "correct = states what the reference says, with no wrong or invented claims.\n"
        "partly = right in part, or right but with an extra wrong or unsupported claim, or too vague.\n"
        "wrong = contradicts the reference, answers something else, or refuses when the reference answers it.\n\n"
        f"Question: {q['question']}\n{ref}\n\n"
        f"Assistant said it was covered by the excerpts: {r['is_covered']}\n"
        f"Assistant answer: {r['answer']}\nCitations: {cites}"
    )


def judge_file(run_id: str, version: int = 1, votes: int = 1, pass_no: int = 1) -> Path:
    """Judge grades file. Majority files (votes > 1) get "-x<votes>", and later passes "-p<pass>"."""
    name = f"{run_id}.judge" if version == 1 else f"{run_id}.judge-v{version}"
    if votes > 1:
        name += f"-x{votes}" + (f"-p{pass_no}" if pass_no > 1 else "")
    return RUNS_DIR / f"{name}.jsonl"


def majority(grades: list[str]) -> str:
    """The grade most votes share. With no majority (all votes different, or a tie), "partly"."""
    counts = {g: grades.count(g) for g in set(grades)}
    best = max(counts.values())
    top = [g for g, n in counts.items() if n == best]
    return top[0] if len(top) == 1 else "partly"


def judge(run_id: str | None = None, call=generate_structured_usage, version: int = 2, votes: int = 1, pass_no: int = 1) -> None:
    """Grade the run's answers with the judge LLM (paid). Saved after each answer; resumable.

    With votes > 1, the judge is called that many times per answer and the grade is the
    majority (see majority()). Each line then also keeps every vote (step 9).
    """
    check_judge_differs()
    run_id = run_id or latest_run_id()
    rows = load_run(run_id)
    qmap = {q["id"]: q for q in load_questions()}
    all_chunks = []
    if version >= 2:
        record = next(x for x in read_jsonl(RUNS_LOG) if x["run_id"] == run_id)
        all_chunks = read_jsonl(Path(record["chunks_file"]))
    path = judge_file(run_id, version, votes, pass_no)
    done = {j["question_id"] for j in read_jsonl(path)}
    provider, model = resolve("judge")
    for r in rows:
        if r["id"] in done:
            continue
        q = qmap[r["id"]]
        passage = reference_passage(q, all_chunks) if version >= 2 else None
        prompt = judge_prompt(q, r, passage, version)
        cast = []
        for _ in range(votes):
            g, tin, tout = call(prompt, JudgeGrade, role="judge", temperature=0.0)
            cast.append({"grade": g.grade, "reason": g.reason, "tokens_in": tin, "tokens_out": tout})
        if votes == 1:
            line = {"grade": cast[0]["grade"], "reason": cast[0]["reason"], "tokens_in": cast[0]["tokens_in"], "tokens_out": cast[0]["tokens_out"]}
        else:
            grade = majority([v["grade"] for v in cast])
            line = {
                "grade": grade,
                "reason": next((v["reason"] for v in cast if v["grade"] == grade), cast[0]["reason"]),
                "tokens_in": sum(v["tokens_in"] or 0 for v in cast), "tokens_out": sum(v["tokens_out"] or 0 for v in cast),
                "votes": cast,
            }
        append_jsonl(path, {"question_id": r["id"], "run_id": run_id, "judge_version": version, **line, "provider": provider, "model": model})
        print(f"{r['id']} {line['grade']}" + (f" ({', '.join(v['grade'] for v in cast)})" if votes > 1 else ""))


# --- report ---

def agreement(human: dict[str, str], judged: dict[str, str]) -> dict:
    """Exact-match share between human and judge grades, and the list of disagreements."""
    ids = sorted(set(human) & set(judged))
    diff = [(i, human[i], judged[i]) for i in ids if human[i] != judged[i]]
    return {"n": len(ids), "match": len(ids) - len(diff), "share": (len(ids) - len(diff)) / len(ids) if ids else None, "disagreements": diff}


def right_policy_misses(rows: list[dict]) -> list[str]:
    """Answerable questions with no citation from a policy that contains the answer sentence."""
    return [r["id"] for r in rows if r["checks"].get("right_policy") is False]


def other_policy_rows(rows: list[dict]) -> list[str]:
    """Answers that also cite policies without the answer sentence, as 'id: policies'."""
    return [f"{r['id']}: {', '.join(r['other_policies'])}" for r in rows if r.get("other_policies")]


def report(run_id: str | None = None, out=print) -> None:
    run_id = run_id or latest_run_id()
    record = next(r for r in read_jsonl(RUNS_LOG) if r["run_id"] == run_id)
    rows = load_run(run_id)
    print_summary_to(record, out)
    miss = right_policy_misses(rows)
    out("Right-policy failures: " + (", ".join(miss) or "none"))
    out("Also cite a policy without the answer sentence: " + ("; ".join(other_policy_rows(rows)) or "none"))
    for r in rows:
        failed = [k for k, v in r["checks"].items() if v is False]
        if failed:
            out(f"  {r['id']} {r['type']}: failed {', '.join(failed)}")

    human = {g["question_id"]: g["grade"] for g in read_jsonl(GRADES_PATH) if g["run_id"] == run_id}
    if human:
        counts = {g: sum(v == g for v in human.values()) for g in GRADES}
        out(f"\nHuman grades ({len(human)} of {len(rows)}): " + ", ".join(f"{g} {n}" for g, n in counts.items()))
    for version in JUDGE_VERSIONS:
        report_judge(run_id, version, human, out)
    for path in sorted(RUNS_DIR.glob(f"{run_id}.judge-v*-x*.jsonl")):
        report_judge(run_id, 0, human, out, path=path)


def report_judge(run_id: str, version: int, human: dict[str, str], out, path: Path | None = None) -> None:
    jrows = read_jsonl(path or judge_file(run_id, version))
    if jrows:
        judged = {j["question_id"]: j["grade"] for j in jrows}
        jin, jout = sum(j["tokens_in"] or 0 for j in jrows), sum(j["tokens_out"] or 0 for j in jrows)
        jc = cost_usd(jrows[0]["provider"], jrows[0]["model"], jin, jout)
        label = f"v{version}" if path is None else path.name.removeprefix(f"{run_id}.judge-").removesuffix(".jsonl")
        split = [j["question_id"] for j in jrows if len({v["grade"] for v in j.get("votes", [])}) > 1]
        if path is not None:
            out(f"\nJudge {label}: votes split on " + (", ".join(split) or "none"))
        out(f"\nJudge {label} grades ({len(judged)}): " + ", ".join(f"{g} {sum(v == g for v in judged.values())}" for g in GRADES)
            + f"; tokens {jin} in, {jout} out; cost " + (f"${jc:.4f}" if jc is not None else "n/a"))
        if human:
            a = agreement(human, judged)
            out(f"Judge {label} vs human: {a['match']} of {a['n']} exact matches" + (f" ({a['share']:.0%})" if a["share"] is not None else ""))
            for i, h, j in a["disagreements"]:
                reason = next(x["reason"] for x in jrows if x["question_id"] == i)
                out(f"  {i}: human {h}, judge {j}. {reason}")


def print_summary_to(record: dict, out) -> None:
    out(f"Run {record['run_id']}  commit {record['commit'][:7]}{' (dirty)' if record['dirty'] else ''}")
    g = record["generator"]
    out(f"generator {g['provider']}/{g['model']} effort {g['effort']}; prompt {record['prompt_sha256'][:10]}")
    for name, v in record["checks"].items():
        out(f"  {name:15} {v['passed']}/{v['of']}")
    cost = record["cost_usd"]
    out(f"tokens {record['tokens_in']} in, {record['tokens_out']} out; generator cost " + (f"${cost:.4f}" if cost is not None else "n/a")
        + f"; latency median {record['latency_ms']['median']} ms, p95 {record['latency_ms']['p95']} ms")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.evals.generation_eval", description="Generation evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("questions", help="write data/generation_eval.jsonl once (no API call)")
    p = sub.add_parser("recheck", help="recompute the code checks of a saved run (no API call)")
    p.add_argument("--run", metavar="RUN_ID", help="default: the latest run")
    sub.add_parser("embed", help="embed the questions that have no saved embedding (Gemini)")
    p = sub.add_parser("run", help="answer all questions and run the code checks (paid generator calls)")
    p.add_argument("--dry-run", action="store_true", help="show the number of calls and a token estimate, call nothing")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--pipeline", choices=("ask", "agent"), default="ask", help="agent: the step 15 tool loop (stops past $0.30)")
    for name, text in (("grade", "grade the answers by hand"), ("judge", "grade the answers with the judge LLM (paid)"), ("report", "summarise a run")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--run", metavar="RUN_ID", help="default: the latest run")
    sub.choices["judge"].add_argument("--version", type=int, choices=JUDGE_VERSIONS, default=2)
    sub.choices["judge"].add_argument("--votes", type=int, default=1, help="judge calls per answer; the grade is their majority")
    sub.choices["judge"].add_argument("--pass", dest="pass_no", type=int, default=1, help="with --votes > 1: a repeat pass into its own file")
    args = parser.parse_args(argv)

    if args.command == "questions":
        make_questions()
    elif args.command == "recheck":
        recheck(args.run)
    elif args.command == "embed":
        embed_missing()
    elif args.command == "run":
        dry_run() if args.dry_run else run(args.allow_dirty, pipeline=args.pipeline)
    elif args.command == "grade":
        grade(args.run)
    elif args.command == "judge":
        judge(args.run, version=args.version, votes=args.votes, pass_no=args.pass_no)
    else:
        report(args.run)


if __name__ == "__main__":
    sys.exit(main())
