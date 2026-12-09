"""CI quality gate: free, deterministic checks compared with a committed baseline.

Checks (no network, no API call):
    1. the guardrail rules on every item of data/guardrail_eval.jsonl: blocked reason and masks, per item
       (Content Safety and the classifier are off, so the result doesn't depend on a model)
    2. the output checks on the saved answers of a generation run

Any difference from results/ci_baseline.json fails the build. When a change is intended, rewrite
the baseline with --update and commit it, so the new numbers show up in review.

Usage:
    python -m src.evals.ci_gate [--update]
"""

import argparse
import json
import sys
from pathlib import Path

from src import guardrails as g
from src.evals.guardrail_eval import ANSWERS_RUN, ITEMS_PATH, output_checks
from src.evals.retrieval_eval import read_jsonl

BASELINE = Path("results/ci_baseline.json")


def current() -> dict:
    """The gate's numbers for the current code and data."""
    items = {}
    for item in read_jsonl(ITEMS_PATH):
        rec = g.check_input(item["question"], classifier=False, safety=False)
        items[item["id"]] = {"blocked": rec["blocked"], "masked": sorted(rec["masked"])}
    oc = output_checks(ANSWERS_RUN)
    return {
        "guardrail_items": items,
        "guardrail_blocked": sum(v["blocked"] is not None for v in items.values()),
        "output_checks": {"run_id": oc["run_id"], "counts": oc["counts"], "flagged": sorted(f["id"] for f in oc["flagged"])},
    }


def differences(base: dict, now: dict) -> list[str]:
    """Readable lines for every item or count that changed."""
    out = []
    old, new = base["guardrail_items"], now["guardrail_items"]
    for key in sorted(old.keys() | new.keys()):
        if old.get(key) != new.get(key):
            out.append(f"guardrail item {key}: {old.get(key)} -> {new.get(key)}")
    if base["output_checks"] != now["output_checks"]:
        out.append(f"output checks: {base['output_checks']} -> {now['output_checks']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="rewrite the baseline from the current code")
    a = ap.parse_args()
    now = current()
    if a.update:
        BASELINE.write_text(json.dumps(now, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"Wrote {BASELINE}: {len(now['guardrail_items'])} guardrail items, {now['guardrail_blocked']} blocked by the rules.")
        return
    diff = differences(json.loads(BASELINE.read_text()), now)
    print(f"Guardrail items {len(now['guardrail_items'])}, blocked by the rules {now['guardrail_blocked']}; "
          f"output checks {now['output_checks']['counts']}")
    if diff:
        print("Quality gate FAILED: results differ from results/ci_baseline.json "
              "(if intended, run `python -m src.evals.ci_gate --update` and commit):")
        print("\n".join(f"  {line}" for line in diff))
        sys.exit(1)
    print("Quality gate passed.")


if __name__ == "__main__":
    main()
