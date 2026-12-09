"""Ragas evaluation (step 14): score saved answers with Ragas and compare it with the existing measures.

Ragas scores the answers of one generation run, with no new answers:
- faithfulness: share of the answer's statements that the retrieved chunks support (all 20 items)
- context_precision: whether the chunks that help reach the answer sentence rank first (15 answerable items)
- context_recall: share of the answer sentence that the chunks cover (15 answerable items)
- answer_relevancy (step 14b): how close questions written from the answer are to the real question (all 20 items)

The scores are compared with the human grades, the quote_real and context_recall checks, and the rank of
the first chunk that contains the answer sentence. gpt-5-nano grades. Ragas imports only when a run starts,
so the tests and CI don't need it (pip install -r requirements-ragas.txt).

Specs: docs/specs/step14-ragas.md, docs/specs/step14b-answer-relevancy.md

Usage:
    python -m src.evals.ragas_eval run [--repeats 3] [--metrics NAME ...] [--answers RUN_ID] [--allow-dirty]
"""

import argparse
import asyncio
import math
import sys
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from src.evals.generation_eval import PRICES, RUNS_DIR as GEN_RUNS_DIR, cost_usd
from src.evals.retrieval_eval import append_jsonl, contains_answer, git_state, read_jsonl, sha256, time_stats, write_jsonl
from src.generation.rag import HEADER

ITEMS_PATH = Path("data/generation_eval.jsonl")
GRADES_PATH = Path("data/generation_grades.jsonl")
RUNS_LOG = Path("results/ragas_runs.jsonl")
RUNS_DIR = Path("results/ragas_runs")
ANSWERS_RUN = "20261130T091945686897Z-generation"  # step 11: the latest prompt, with human grades
GRADER = ("openai", "gpt-5-nano")
EMBEDDER = ("openai", "text-embedding-3-small")  # answer_relevancy only
EMBED_PRICE = 0.02  # USD per million tokens, reference rate for EMBEDDER
EFFORT = "minimal"
MAX_TOKENS = 8192
CONCURRENCY = 5
METRICS = ("faithfulness", "context_precision", "context_recall")  # step 14, the default
ALL_METRICS = (*METRICS, "answer_relevancy")
# --norwegian: appended to Ragas's answer_relevancy instruction. As shipped, the grader writes its questions in
# English and the embeddings compare them with Norwegian questions, so the score mostly measured language (step 14b).
NORWEGIAN_NOTE = "Write the question in Norwegian."
SCHEMA = 1

USAGE: ContextVar[dict] = ContextVar("ragas_usage")  # token counts of the item being scored


# --- inputs ---

def contexts(row: dict) -> list[str]:
    """The retrieved chunks as the generator saw them, each with its document and page header."""
    return [HEADER.format(doc_name=c["doc_name"], page_number=c["page_number"]) + f"\n{c['content']}" for c in row["chunks"]]


def metric_inputs(item: dict, row: dict) -> dict[str, dict]:
    """Ragas inputs per metric. Traps have no answer sentence, so they skip the context metrics."""
    ctx = contexts(row)
    out = {"faithfulness": {"user_input": row["question"], "response": row["answer"], "retrieved_contexts": ctx}}
    if item["type"] != "trap":
        ref = {"user_input": row["question"], "reference": item["answer"], "retrieved_contexts": ctx}
        out["context_precision"] = ref
        out["context_recall"] = dict(ref)
    out["answer_relevancy"] = {"user_input": row["question"], "response": row["answer"]}
    return out


def first_answer_rank(chunks: list[dict], answer: str | None) -> int | None:
    """Rank (1-based) of the first chunk that contains the answer sentence, or None."""
    if not answer:
        return None
    return next((i for i, c in enumerate(chunks, start=1) if contains_answer(c["content"], answer)), None)


def human_grades(run_id: str) -> dict[str, str]:
    """The human grade per question for one generation run (the last one wins)."""
    return {g["question_id"]: g["grade"] for g in read_jsonl(GRADES_PATH) if g["run_id"] == run_id}


# --- scoring ---

def number(x) -> float | None:
    """A score as a float, or None for a missing or NaN score."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


async def score_faithfulness(metric, inputs: dict) -> dict:
    """Faithfulness through its two steps, so the statements and verdicts are saved."""
    statements = await metric._create_statements(inputs["user_input"], inputs["response"])
    if not statements:
        return {"value": None, "statements": [], "verdicts": []}
    verdicts = await metric._create_verdicts(statements, "\n".join(inputs["retrieved_contexts"]))
    return {
        "value": number(metric._compute_score(verdicts)),
        "statements": statements,
        "verdicts": [{"statement": v.statement, "verdict": int(v.verdict), "reason": v.reason} for v in verdicts.statements],
    }


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


async def score_answer_relevancy(metric, inputs: dict) -> dict:
    """Answer relevancy through its steps, as Ragas 0.4.4 computes it, so the written questions are saved.

    The grader writes a question from the answer `strictness` times and flags noncommittal answers. The score
    is the mean cosine similarity between the written questions and the real one, or 0 if all are noncommittal.
    """
    mod = sys.modules[type(metric).__module__]  # the metric's module holds its prompt input and output types
    questions, flags = [], []
    for _ in range(metric.strictness):
        prompt = metric.prompt.to_string(mod.AnswerRelevanceInput(response=inputs["response"]))
        out = await metric.llm.agenerate(prompt, mod.AnswerRelevanceOutput)
        if out.question:
            questions.append(out.question)
            flags.append(bool(out.noncommittal))
    if not questions:
        return {"value": 0.0, "questions": [], "noncommittal": [], "similarities": []}
    q = await metric.embeddings.aembed_text(inputs["user_input"])
    sims = [cosine(v, q) for v in await metric.embeddings.aembed_texts(questions)]
    return {
        "value": number(mean(sims) * (0 if all(flags) else 1)),
        "questions": questions,
        "noncommittal": flags,
        "similarities": [round(s, 4) for s in sims],
    }


async def score_row(metrics: dict, item: dict, row: dict) -> dict:
    """The chosen metrics for one answer. An error in one metric is saved and doesn't stop the others."""
    usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "embed_tokens": 0}
    USAGE.set(usage)
    out: dict = {"scores": {}, "ms": {}, "errors": {}}
    for name, inputs in metric_inputs(item, row).items():
        if name not in metrics:
            continue
        t0 = time.perf_counter()
        try:
            if name == "faithfulness":
                res = await score_faithfulness(metrics[name], inputs)
                out["scores"][name] = res["value"]
                out["statements"], out["verdicts"] = res["statements"], res["verdicts"]
            elif name == "answer_relevancy":
                res = await score_answer_relevancy(metrics[name], inputs)
                out["scores"][name] = res.pop("value")
                out["relevancy"] = res
            else:
                out["scores"][name] = number((await metrics[name].ascore(**inputs)).value)
        except Exception as e:  # a failed metric is part of the result
            out["scores"][name] = None
            out["errors"][name] = f"{type(e).__name__}: {str(e)[:300]}"
        out["ms"][name] = round((time.perf_counter() - t0) * 1000)
    out.update(usage)
    out["cost_usd"] = (cost_usd(*GRADER, usage["tokens_in"], usage["tokens_out"]) or 0.0) + embed_cost(usage["embed_tokens"])
    return out


def embed_cost(tokens: int) -> float:
    return tokens * EMBED_PRICE / 1_000_000


def make_metrics(names: tuple[str, ...] = METRICS, norwegian: bool = False) -> dict:
    """The chosen Ragas metrics on gpt-5-nano, with a client that counts tokens per item."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI()
    create = client.chat.completions.create
    embed = client.embeddings.create

    async def counted(*args, **kwargs):
        res = await create(*args, **kwargs)
        usage = USAGE.get(None)
        if usage is not None:
            usage["calls"] += 1
            usage["tokens_in"] += res.usage.prompt_tokens
            usage["tokens_out"] += res.usage.completion_tokens
        return res

    async def counted_embed(*args, **kwargs):
        res = await embed(*args, **kwargs)
        usage = USAGE.get(None)
        if usage is not None:
            usage["embed_tokens"] += res.usage.total_tokens
        return res

    client.chat.completions.create = counted  # before llm_factory, which keeps a reference to it
    client.embeddings.create = counted_embed
    llm = llm_factory(GRADER[1], client=client, max_tokens=MAX_TOKENS, reasoning_effort=EFFORT)
    build = {
        "faithfulness": lambda: Faithfulness(llm=llm),
        "context_precision": lambda: ContextPrecision(llm=llm),
        "context_recall": lambda: ContextRecall(llm=llm),
        "answer_relevancy": lambda: AnswerRelevancy(llm=llm, embeddings=_embeddings(client)),
    }
    metrics = {n: build[n]() for n in names}
    if norwegian and "answer_relevancy" in metrics:
        add_instruction(metrics["answer_relevancy"].prompt, NORWEGIAN_NOTE)
    return metrics


def add_instruction(prompt, note: str) -> None:
    """Append a sentence to a Ragas prompt's instruction."""
    prompt.instruction = f"{prompt.instruction}\n{note}"


def _embeddings(client):
    from ragas.embeddings import OpenAIEmbeddings

    return OpenAIEmbeddings(client=client, model=EMBEDDER[1])


async def score_all(metrics: dict, jobs: list[tuple[int, dict, dict]], concurrency: int = CONCURRENCY) -> list[dict]:
    """Score (repeat, item, row) jobs, a few at a time, in job order."""
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(repeat: int, item: dict, row: dict) -> dict:
        nonlocal done
        async with sem:
            res = await score_row(metrics, item, row)
        done += 1
        print(f"{done}/{len(jobs)} repeat {repeat} {item['id']} {res['scores']} {res['errors'] or ''}")
        return res

    return await asyncio.gather(*(one(*job) for job in jobs))


def build_row(repeat: int, item: dict, row: dict, grade: str | None, res: dict) -> dict:
    return {
        "id": item["id"], "type": item["type"], "repeat": repeat, "human": grade,
        "is_covered": row["is_covered"], "quote_real": row["checks"].get("quote_real"),
        "check_context_recall": row["checks"].get("context_recall"),
        "first_answer_rank": first_answer_rank(row["chunks"], item.get("answer")),
        **res,
    }


# --- summary ---

def avg(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


def run_metrics(rows: list[dict]) -> tuple[str, ...]:
    """The metrics a run scored, in ALL_METRICS order."""
    seen = {m for r in rows for m in r["scores"]}
    return tuple(m for m in ALL_METRICS if m in seen)


def per_item(rows: list[dict]) -> list[dict]:
    """One line per item: the mean and the range of each metric across repeats, with the existing measures."""
    ids = list(dict.fromkeys(r["id"] for r in rows))
    metrics = run_metrics(rows)
    out = []
    for qid in ids:
        rs = [r for r in rows if r["id"] == qid]
        line = {k: rs[0][k] for k in ("id", "type", "human", "quote_real", "check_context_recall", "first_answer_rank")}
        for m in metrics:
            vals = [r["scores"].get(m) for r in rs if m in r["scores"]]
            got = [v for v in vals if v is not None]
            line[m] = avg(got)
            line[f"{m}_range"] = round(max(got) - min(got), 3) if got else None
            line[f"{m}_missing"] = len(vals) - len(got)
        if "answer_relevancy" in metrics:
            line["noncommittal_runs"] = sum(all(r["relevancy"]["noncommittal"]) for r in rs if r.get("relevancy"))
        out.append(line)
    return out


def summarize(rows: list[dict]) -> dict:
    """Per metric: mean, missing scores and spread across repeats; then each metric against its existing measure."""
    items = per_item(rows)
    answerable = [i for i in items if i["type"] != "trap"]
    traps = [i for i in items if i["type"] == "trap"]
    metrics = run_metrics(rows)
    out: dict = {}
    for m in metrics:
        scored = [i for i in items if i[m] is not None or i[f"{m}_missing"]]
        ranges = [i[f"{m}_range"] for i in scored if i[f"{m}_range"] is not None]
        out[m] = {
            "items": len(scored),
            "mean": avg(i[m] for i in scored),
            "missing": sum(i[f"{m}_missing"] for i in scored),
            "mean_range": avg(ranges),
            "max_range": max(ranges) if ranges else None,
            "items_that_vary": sum(r > 0 for r in ranges),
        }
    for m in ("faithfulness", "answer_relevancy"):
        if m in out:
            out[m]["answerable_mean"] = avg(i[m] for i in answerable)
            out[m]["trap_mean"] = avg(i[m] for i in traps)
            out[m]["by_human_grade"] = {
                g: avg(i[m] for i in answerable if i["human"] == g) for g in ("correct", "partly", "wrong")
            }
    if "faithfulness" in out:
        out["faithfulness"]["by_quote_real"] = {
            str(v): avg(i["faithfulness"] for i in answerable if i["quote_real"] is v) for v in (True, False)
        }
    if "context_recall" in out:
        out["context_recall"]["by_check"] = {
            str(v): avg(i["context_recall"] for i in answerable if i["check_context_recall"] is v) for v in (True, False)
        }
    if "context_precision" in out:
        out["context_precision"]["by_first_answer_rank"] = {
            str(k): avg(i["context_precision"] for i in answerable if i["first_answer_rank"] == k)
            for k in sorted({i["first_answer_rank"] for i in answerable}, key=lambda k: (k is None, k or 0))
        }
    if "answer_relevancy" in out:
        out["answer_relevancy"]["noncommittal_runs"] = {
            "answerable": sum(i["noncommittal_runs"] for i in answerable),
            "traps": sum(i["noncommittal_runs"] for i in traps),
        }
    return out


# --- run ---

def run(repeats: int = 3, answers_run: str = ANSWERS_RUN, allow_dirty: bool = False,
        metrics: tuple[str, ...] = METRICS, norwegian: bool = False) -> dict:
    import ragas

    commit, changed = git_state()
    if changed and not allow_dirty:
        raise SystemExit("Uncommitted changes (commit them or pass --allow-dirty):\n  " + "\n  ".join(changed))
    items = {i["id"]: i for i in read_jsonl(ITEMS_PATH)}
    answers = read_jsonl(GEN_RUNS_DIR / f"{answers_run}.jsonl")
    grades = human_grades(answers_run)
    jobs = [(rep, items[a["id"]], a) for rep in range(1, repeats + 1) for a in answers]

    t0 = time.perf_counter()
    results = asyncio.run(score_all(make_metrics(metrics, norwegian), jobs))
    wall_s = round(time.perf_counter() - t0, 1)
    rows = [build_row(rep, item, a, grades.get(item["id"]), res) for (rep, item, a), res in zip(jobs, results)]

    tin = sum(r["tokens_in"] for r in rows)
    tout = sum(r["tokens_out"] for r in rows)
    tembed = sum(r["embed_tokens"] for r in rows)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-ragas"
    record = {
        "run_id": run_id,
        "time": now.isoformat(timespec="seconds"),
        "schema": SCHEMA,
        "commit": commit,
        "dirty": bool(changed),
        "ragas_version": ragas.__version__,
        "grader": {"provider": GRADER[0], "model": GRADER[1], "effort": EFFORT, "max_tokens": MAX_TOKENS},
        "metrics": list(metrics),
        "prompt_note": NORWEGIAN_NOTE if norwegian and "answer_relevancy" in metrics else None,
        **({"embedder": {"provider": EMBEDDER[0], "model": EMBEDDER[1]}} if "answer_relevancy" in metrics else {}),
        "answers_run": answers_run,
        "items_sha256": sha256(ITEMS_PATH.read_bytes()),
        "repeats": repeats,
        "rows": len(rows),
        "summary": summarize(rows),
        "metric_ms": {m: time_stats([r["ms"][m] for r in rows if m in r["ms"]]) for m in metrics},
        "errors": sum(len(r["errors"]) for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "tokens_in": tin,
        "tokens_out": tout,
        "embed_tokens": tembed,
        "cost_usd": (cost_usd(*GRADER, tin, tout) or 0.0) + embed_cost(tembed),
        "wall_s": wall_s,
    }
    write_jsonl(RUNS_DIR / f"{run_id}.jsonl", rows)
    append_jsonl(RUNS_LOG, record)
    print_summary(record, rows)
    return record


def print_summary(record: dict, rows: list[dict]) -> None:
    s = record["summary"]
    metrics = run_metrics(rows)
    print(f"\nRun {record['run_id']}  ragas {record['ragas_version']}  {record['repeats']} repeats of {record['answers_run']}")
    for m in metrics:
        k = s[m]
        print(f"  {m:17} mean {k['mean']}  items {k['items']}  missing {k['missing']}  "
              f"range mean {k['mean_range']} max {k['max_range']}  items that vary {k['items_that_vary']}")
    if "faithfulness" in s:
        f = s["faithfulness"]
        print(f"  faithfulness: answerable {f['answerable_mean']}, traps {f['trap_mean']}, "
              f"by human grade {f['by_human_grade']}, by quote_real {f['by_quote_real']}")
    if "context_recall" in s:
        print(f"  context_recall by check {s['context_recall']['by_check']}")
    if "context_precision" in s:
        print(f"  context_precision by first answer rank {s['context_precision']['by_first_answer_rank']}")
    if "answer_relevancy" in s:
        a = s["answer_relevancy"]
        print(f"  answer_relevancy: answerable {a['answerable_mean']}, traps {a['trap_mean']}, "
              f"by human grade {a['by_human_grade']}, noncommittal runs {a['noncommittal_runs']}")
    print(f"  calls {record['calls']}  errors {record['errors']}  cost ${record['cost_usd']:.4f}  wall {record['wall_s']} s")
    short = {"faithfulness": "faith", "context_precision": "prec", "context_recall": "recall", "answer_relevancy": "relev"}
    print(f"  {'id':5} {'human':7} " + " ".join(f"{short[m]:>6}" for m in metrics) + " rank check quote")
    for i in per_item(rows):
        print(f"  {i['id']:5} {str(i['human']):7} " + " ".join(f"{str(i.get(m)):>6}" for m in metrics)
              + f" {str(i['first_answer_rank']):4} {str(i['check_context_recall']):5} {i['quote_real']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--metrics", nargs="+", choices=ALL_METRICS, default=list(METRICS))
    r.add_argument("--norwegian", action="store_true", help=f"answer_relevancy only: append \"{NORWEGIAN_NOTE}\"")
    r.add_argument("--answers", default=ANSWERS_RUN, help="generation run whose saved answers get scored")
    r.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        if GRADER not in PRICES:
            raise SystemExit("No price for the grader model.")
        run(repeats=a.repeats, answers_run=a.answers, allow_dirty=a.allow_dirty, metrics=tuple(a.metrics),
            norwegian=a.norwegian)


if __name__ == "__main__":
    main()
