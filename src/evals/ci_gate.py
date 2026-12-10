"""CI quality gate: free, deterministic checks compared with a committed baseline.

Checks (no API call):
    1. the guardrail rules on every item of data/guardrail_eval.jsonl: blocked reason and masks, per item
       (Content Safety and the classifier are off, so the result doesn't depend on a model)
    2. the output checks on the saved answers of a generation run
    3. with --retrieval: search on the 125 dev2 questions with `vector` and `hybrid_bm25`, on a database
       loaded from data/ci_chunks.jsonl (python -m src.evals.ci_fixture load) and the committed question
       vectors. Single-chunk nDCG@5 and two-chunk all@5 may move by at most RETRIEVAL_TOLERANCE, because
       the vector index is approximate.

Any difference from results/ci_baseline.json fails the build. When a change is intended, rewrite
the baseline with --update and commit it, so the new numbers show up in review.

Usage:
    python -m src.evals.ci_gate [--retrieval] [--update]
"""

import argparse
import json
import sys
from pathlib import Path

from src import guardrails as g
from src.evals.guardrail_eval import ANSWERS_RUN, ITEMS_PATH, output_checks
from src.evals.retrieval_eval import read_jsonl

BASELINE = Path("results/ci_baseline.json")
RETRIEVAL_MODES = ("vector", "hybrid_bm25")
RETRIEVAL_TOLERANCE = 0.005


def retrieval_numbers(split: str = "dev2") -> dict:
    """Single-chunk nDCG@5 and two-chunk all@5 per search mode, as the eval runner scores them. Writes no run file."""
    from src.evals import retrieval_eval2 as r2
    from src.retrieval.search import search

    chunks = r2.db_chunks()
    if not any(r2.PDF_DIR.glob("*.pdf")):  # CI: the policy PDFs aren't in the repo, so chunks can't be re-cut
        print("No policy PDFs here: not checking that the fixture matches the current chunking code.")
    elif {c["content"] for c in chunks} != r2.expected_texts(r2.CHUNK_SIZE, r2.CHUNK_OVERLAP):
        raise SystemExit("The database chunks aren't the default chunks: the chunking changed or the fixture is old. "
                         "Run `python -m src.evals.ci_fixture export` on a database with the new chunks and commit it.")
    questions = [q for q in read_jsonl(r2.QUESTIONS_PATH) if q["split"] == split and not q["dropped"]]
    texts = {q["id"]: q.get("reworded") or q["question"] for q in questions}
    vectors = r2.get_embeddings(list(texts.values()))  # all saved: no API call
    out = {}
    for mode in RETRIEVAL_MODES:
        if mode == "hybrid_bm25":
            r2.bm25.get_index()
        results = []
        for q in questions:
            found = search(texts[q["id"]], mode=mode, top_k=r2.TOP_K, query_vector=vectors[texts[q["id"]]][0])
            results.append({"kind": q["kind"], "metrics": r2.score_question(q["kind"], [c.content for c in found], q["answers"])})
        s = r2.summary(results)
        out[mode] = {"single_ndcg@5": round(s["single"]["ndcg@5"], 4), "two_chunk_all@5": round(s["multi"]["all@5"], 4)}
    return out


def current(retrieval: bool = False) -> dict:
    """The gate's numbers for the current code and data."""
    items = {}
    for item in read_jsonl(ITEMS_PATH):
        rec = g.check_input(item["question"], classifier=False, safety=False)
        items[item["id"]] = {"blocked": rec["blocked"], "masked": sorted(rec["masked"])}
    oc = output_checks(ANSWERS_RUN)
    out = {
        "guardrail_items": items,
        "guardrail_blocked": sum(v["blocked"] is not None for v in items.values()),
        "output_checks": {"run_id": oc["run_id"], "counts": oc["counts"], "flagged": sorted(f["id"] for f in oc["flagged"])},
    }
    if retrieval:
        out["retrieval_dev2"] = retrieval_numbers()
    return out


def differences(base: dict, now: dict) -> list[str]:
    """Readable lines for every item or count that changed."""
    out = []
    old, new = base["guardrail_items"], now["guardrail_items"]
    for key in sorted(old.keys() | new.keys()):
        if old.get(key) != new.get(key):
            out.append(f"guardrail item {key}: {old.get(key)} -> {new.get(key)}")
    if base["output_checks"] != now["output_checks"]:
        out.append(f"output checks: {base['output_checks']} -> {now['output_checks']}")
    for mode, metrics in now.get("retrieval_dev2", {}).items():
        for metric, value in metrics.items():
            old = base.get("retrieval_dev2", {}).get(mode, {}).get(metric)
            if old is None or abs(value - old) > RETRIEVAL_TOLERANCE:
                out.append(f"retrieval {mode} {metric}: {old} -> {value}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", action="store_true", help="also score search (needs the CI fixture in the database)")
    ap.add_argument("--update", action="store_true", help="rewrite the baseline from the current code")
    a = ap.parse_args()
    now = current(retrieval=a.retrieval)
    if a.update:
        if not a.retrieval and BASELINE.exists():  # keep the stored retrieval numbers
            old = json.loads(BASELINE.read_text())
            if "retrieval_dev2" in old:
                now["retrieval_dev2"] = old["retrieval_dev2"]
        BASELINE.write_text(json.dumps(now, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"Wrote {BASELINE}: {len(now['guardrail_items'])} guardrail items, {now['guardrail_blocked']} blocked by the rules.")
        return
    diff = differences(json.loads(BASELINE.read_text()), now)
    print(f"Guardrail items {len(now['guardrail_items'])}, blocked by the rules {now['guardrail_blocked']}; "
          f"output checks {now['output_checks']['counts']}")
    if a.retrieval:
        print(f"Retrieval on dev2: {now['retrieval_dev2']}")
    if diff:
        print("Quality gate FAILED: results differ from results/ci_baseline.json "
              "(if intended, run `python -m src.evals.ci_gate --update` and commit):")
        print("\n".join(f"  {line}" for line in diff))
        sys.exit(1)
    print("Quality gate passed.")


if __name__ == "__main__":
    main()
