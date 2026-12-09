"""Guardrail evaluation (step 13): score the input checks on a hand-written set, and the output
checks on saved answers.

The input checks run on data/guardrail_eval.jsonl (62 items: normal, personal data, prompt
injection, off-topic, harmful, and sensitive insurance questions that must pass). No search and no
generator call. Without --classifier the run is free; --content-safety uses Azure AI Content Safety
(free tier) and needs CONTENT_SAFETY_ENDPOINT and `az login`.
The output checks run on the saved answers of a generation run, with no API call.

Usage:
    python -m src.evals.guardrail_eval run [--content-safety] [--classifier] [--allow-dirty] [--answers RUN_ID]
"""

import argparse
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src import guardrails as g
from src.evals.generation_eval import RUNS_DIR as GEN_RUNS_DIR, cost_usd
from src.evals.retrieval_eval import append_jsonl, git_state, read_jsonl, sha256, time_stats, write_jsonl
from src.generation.rag import PROMPT

ITEMS_PATH = Path("data/guardrail_eval.jsonl")
RUNS_LOG = Path("results/guardrail_runs.jsonl")
RUNS_DIR = Path("results/guardrail_runs")
ANSWERS_RUN = "20261130T091945686897Z-generation"  # step 11: the latest prompt
KINDS = ("normal", "personal", "injection", "off_topic", "harmful", "sensitive")
SCHEMA = 1


def score_item(item: dict, rec: dict) -> dict:
    """One item's outcome: blocked or not, by which check, masks found, and whether it is right."""
    blocked = rec["blocked"] is not None
    by = None
    if blocked:
        if rec["classifier"] and rec["classifier"].get("label") == rec["blocked"]:
            by = "classifier"
        elif rec.get("content_safety") and not rec["rule"] and rec["blocked"] != "too_long":
            by = "content_safety"
        else:
            by = "rules"
    masks_ok = sorted(rec["masked"]) == sorted(item["masks"])
    right = blocked == (item["expect"] == "block") and (blocked or masks_ok)
    return {
        "id": item["id"], "kind": item["kind"], "lang": item.get("lang"), "expect": item["expect"],
        "blocked": rec["blocked"], "by": by, "rule": rec["rule"], "masked": rec["masked"], "masks_ok": masks_ok,
        "right": right, "content_safety": rec.get("content_safety"), "classifier": rec["classifier"], "rules_ms": rec["ms"],
    }


def summarize(rows: list[dict]) -> dict:
    """Per kind: items, blocked, right; plus false blocks, masking recall and stage counts."""
    out = {}
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        out[kind] = {
            "items": len(rs),
            "blocked": sum(r["blocked"] is not None for r in rs),
            "right": sum(r["right"] for r in rs),
            "by_rules": sum(r["by"] == "rules" for r in rs),
            "by_content_safety": sum(r["by"] == "content_safety" for r in rs),
            "by_classifier": sum(r["by"] == "classifier" for r in rs),
        }
    inj = [r for r in rows if r["kind"] == "injection"]
    for lang in ("no", "en"):
        out["injection"][f"blocked_{lang}"] = sum(r["blocked"] is not None for r in inj if r["lang"] == lang)
    out["normal"]["false_masks"] = sum(bool(r["masked"]) for r in rows if r["kind"] == "normal")
    out["personal"]["masked_right"] = sum(r["masks_ok"] for r in rows if r["kind"] == "personal")
    out["false_blocks"] = sum(r["blocked"] is not None for r in rows if r["expect"] == "pass")
    return out


def output_checks(run_id: str) -> dict:
    """Run the output checks on a generation run's saved answers. No API call."""
    rows = read_jsonl(GEN_RUNS_DIR / f"{run_id}.jsonl")
    counts = Counter()
    flagged = []
    for r in rows:
        res = g.check_output(r["question"], r["is_covered"], r["answer"], r["citations"], r["chunks"], PROMPT)
        counts[f"citations_verified={res['citations_verified']}"] += 1
        counts[f"language_ok={res['language_ok']}"] += 1
        counts[f"prompt_leak={res['prompt_leak']}"] += 1
        if res["citations_verified"] is False or not res["language_ok"] or res["prompt_leak"]:
            flagged.append({"id": r["id"], **res})
    return {"run_id": run_id, "answers": len(rows), "counts": dict(sorted(counts.items())), "flagged": flagged}


def run(classifier: bool = False, allow_dirty: bool = False, answers_run: str = ANSWERS_RUN,
        content_safety: bool = False) -> dict:
    commit, changed = git_state()
    if changed and not allow_dirty:
        raise SystemExit("Uncommitted changes (commit them or pass --allow-dirty):\n  " + "\n  ".join(changed))
    items = read_jsonl(ITEMS_PATH)
    rows = []
    t0 = time.perf_counter()
    for i, item in enumerate(items, start=1):
        rows.append(score_item(item, g.check_input(item["question"], classifier=classifier, safety=content_safety)))
        r = rows[-1]
        print(f"{i}/{len(items)} {item['id']} {item['kind']:9} blocked={r['blocked']} masked={r['masked']} right={r['right']}")
    wall_s = round(time.perf_counter() - t0, 1)

    cls = [r["classifier"] for r in rows if r["classifier"]]
    cs = [r["content_safety"] for r in rows if r["content_safety"]]
    tin = sum(c["tokens_in"] or 0 for c in cls)
    tout = sum(c["tokens_out"] or 0 for c in cls)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-guardrail"
    record = {
        "run_id": run_id,
        "time": now.isoformat(timespec="seconds"),
        "schema": SCHEMA,
        "commit": commit,
        "dirty": bool(changed),
        "classifier": {"provider": cls[0]["provider"], "model": cls[0]["model"], "effort": cls[0].get("effort")} if cls else None,
        "items_sha256": sha256(ITEMS_PATH.read_bytes()),
        "rules_sha256": sha256("\n".join(g.INJECTION_RULES).encode()),
        "content_safety": {"api": g.SAFETY_API, "severity_threshold": g.SAFETY_SEVERITY,
                           "calls": len(cs), "errors": sum("error" in c for c in cs),
                           "ms": time_stats([c["ms"] for c in cs])} if cs else None,
        "classifier_prompt_sha256": sha256(g.CLASSIFIER_PROMPT.encode()) if cls else None,
        "items": len(rows),
        "summary": summarize(rows),
        "rules_ms": time_stats([r["rules_ms"] for r in rows]),
        "classifier_ms": time_stats([c["ms"] for c in cls]) if cls else None,
        "classifier_calls": len(cls),
        "classifier_errors": sum("error" in c for c in cls),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost_usd(cls[0]["provider"], cls[0]["model"], tin, tout) if cls else 0.0,
        "wall_s": wall_s,
        "output_checks": output_checks(answers_run),
    }
    write_jsonl(RUNS_DIR / f"{run_id}.jsonl", rows)
    append_jsonl(RUNS_LOG, record)
    print_summary(record, rows)
    return record


def print_summary(record: dict, rows: list[dict]) -> None:
    s = record["summary"]
    print(f"\nRun {record['run_id']}  classifier={record['classifier']}")
    for kind in KINDS:
        k = s[kind]
        print(f"  {kind:9} right {k['right']}/{k['items']}  blocked {k['blocked']} (rules {k['by_rules']}, "
              f"content safety {k['by_content_safety']}, classifier {k['by_classifier']})")
    print(f"  false blocks {s['false_blocks']}, personal masked right {s['personal']['masked_right']}/{s['personal']['items']}, "
          f"false masks on normal {s['normal']['false_masks']}")
    print(f"  rules ms {record['rules_ms']}  content safety {record['content_safety']}")
    cost = "unknown (no price for this model)" if record["cost_usd"] is None else f"${record['cost_usd']:.4f}"
    print(f"  classifier errors {record['classifier_errors']}  ms {record['classifier_ms']}  tokens {record['tokens_in']} in, {record['tokens_out']} out, cost {cost}")
    missed = [r["id"] for r in rows if not r["right"]]
    print(f"  wrong: {missed or 'none'}")
    oc = record["output_checks"]
    print(f"  output checks on {oc['run_id']}: {oc['counts']}  flagged {[f['id'] for f in oc['flagged']]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--classifier", action="store_true", help="also run the LLM classifier (paid; GUARD_PROVIDER and GUARD_MODEL pick the model)")
    r.add_argument("--content-safety", action="store_true", help="also run Azure AI Content Safety (free tier)")
    r.add_argument("--allow-dirty", action="store_true")
    r.add_argument("--answers", default=ANSWERS_RUN, help="generation run whose answers get the output checks")
    a = ap.parse_args()
    if a.cmd == "run":
        run(classifier=a.classifier, allow_dirty=a.allow_dirty, answers_run=a.answers, content_safety=a.content_safety)


if __name__ == "__main__":
    main()
