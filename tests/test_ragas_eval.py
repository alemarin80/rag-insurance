"""Ragas evaluation tests (step 14). No API call and no Ragas import: the metrics are faked."""

import asyncio
import math
import subprocess
import sys
from types import SimpleNamespace

from src.evals import ragas_eval as re_

CHUNKS = [
    {"doc_name": "bil.pdf", "page_number": 2, "content": "Innledning uten svar."},
    {"doc_name": "bil.pdf", "page_number": 3, "content": "Egenandel 4000 kr ved glasskade."},
]
ROW = {"id": "q1", "question": "Hva er egenandelen?", "answer": "Egenandelen er 4000 kr.", "is_covered": True,
       "chunks": CHUNKS, "checks": {"quote_real": True, "context_recall": True}}
ITEM = {"id": "q1", "type": "exact_lookup", "answer": "Egenandel 4000 kr ved glasskade."}
TRAP = {"id": "t1", "type": "trap", "answer": None}


def test_contexts_carry_the_generator_header():
    assert re_.contexts(ROW)[1] == "[Dokument: bil.pdf, side: 3]\nEgenandel 4000 kr ved glasskade."


def test_metric_inputs_and_traps_get_only_faithfulness():
    inputs = re_.metric_inputs(ITEM, ROW)
    assert set(inputs) == set(re_.METRICS)
    assert inputs["faithfulness"]["response"] == ROW["answer"]
    assert inputs["context_recall"]["reference"] == ITEM["answer"]
    assert set(re_.metric_inputs(TRAP, ROW)) == {"faithfulness"}


def test_first_answer_rank():
    assert re_.first_answer_rank(CHUNKS, ITEM["answer"]) == 2
    assert re_.first_answer_rank(CHUNKS, "Ikke i teksten.") is None
    assert re_.first_answer_rank(CHUNKS, None) is None


class FakeFaithfulness:
    async def _create_statements(self, question, response):
        re_.USAGE.get()["calls"] += 1
        re_.USAGE.get()["tokens_in"] += 1000
        re_.USAGE.get()["tokens_out"] += 100
        return ["s1", "s2"]

    async def _create_verdicts(self, statements, context):
        assert context.startswith("[Dokument: bil.pdf, side: 2]")
        return SimpleNamespace(statements=[SimpleNamespace(statement=s, verdict=i == 0, reason="r")
                                           for i, s in enumerate(statements)])

    def _compute_score(self, verdicts):
        return sum(v.verdict for v in verdicts.statements) / len(verdicts.statements)


class FakeScore:
    def __init__(self, value):
        self.value = value

    async def ascore(self, **kwargs):
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value)


def fake_metrics(recall=1.0):
    return {"faithfulness": FakeFaithfulness(), "context_precision": FakeScore(0.5), "context_recall": FakeScore(recall)}


def test_score_row_saves_verdicts_tokens_and_cost():
    res = asyncio.run(re_.score_row(fake_metrics(), ITEM, ROW))
    assert res["scores"] == {"faithfulness": 0.5, "context_precision": 0.5, "context_recall": 1.0}
    assert [v["verdict"] for v in res["verdicts"]] == [1, 0]
    assert (res["calls"], res["tokens_in"], res["tokens_out"]) == (1, 1000, 100)
    assert math.isclose(res["cost_usd"], (1000 * 0.05 + 100 * 0.40) / 1e6)


def test_score_row_keeps_going_after_an_error_and_drops_nan():
    res = asyncio.run(re_.score_row(fake_metrics(recall=ValueError("bad json")), ITEM, ROW))
    assert res["scores"]["context_recall"] is None and "bad json" in res["errors"]["context_recall"]
    assert res["scores"]["context_precision"] == 0.5
    nan = asyncio.run(re_.score_row(fake_metrics(recall=float("nan")), ITEM, ROW))
    assert nan["scores"]["context_recall"] is None and not nan["errors"]


def test_score_all_keeps_job_order_and_counts_tokens_per_job():
    jobs = [(1, ITEM, ROW), (1, TRAP, ROW), (2, ITEM, ROW)]
    res = asyncio.run(re_.score_all(fake_metrics(), jobs, concurrency=2))
    assert [set(r["scores"]) for r in res] == [set(re_.METRICS), {"faithfulness"}, set(re_.METRICS)]
    assert all(r["tokens_in"] == 1000 for r in res)


def row(qid, typ, rep, human, faith, prec=None, recall=None, rank=None, check=None, quote=None):
    scores = {"faithfulness": faith}
    if typ != "trap":
        scores.update(context_precision=prec, context_recall=recall)
    return {"id": qid, "type": typ, "repeat": rep, "human": human, "quote_real": quote,
            "check_context_recall": check, "first_answer_rank": rank, "scores": scores}


def test_summarize():
    rows = [
        row("q1", "exact_lookup", 1, "correct", 1.0, 1.0, 1.0, rank=1, check=True, quote=True),
        row("q1", "exact_lookup", 2, "correct", 0.5, 1.0, 1.0, rank=1, check=True, quote=True),
        row("q2", "messy_user", 1, "wrong", 0.0, 0.0, 0.0, rank=None, check=False, quote=False),
        row("q2", "messy_user", 2, "wrong", None, 0.0, 0.0, rank=None, check=False, quote=False),
        row("t1", "trap", 1, "correct", 0.0),
        row("t1", "trap", 2, "correct", 0.0),
    ]
    s = re_.summarize(rows)
    f = s["faithfulness"]
    assert f["items"] == 3 and f["missing"] == 1 and f["items_that_vary"] == 1 and f["max_range"] == 0.5
    assert f["answerable_mean"] == 0.375 and f["trap_mean"] == 0.0
    assert f["by_human_grade"] == {"correct": 0.75, "partly": None, "wrong": 0.0}
    assert f["by_quote_real"] == {"True": 0.75, "False": 0.0}
    assert s["context_recall"]["items"] == 2 and s["context_recall"]["by_check"] == {"True": 1.0, "False": 0.0}
    assert s["context_precision"]["by_first_answer_rank"] == {"1": 1.0, "None": 0.0}


def test_module_does_not_import_ragas():
    code = "import sys, src.evals.ragas_eval; print('ragas' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "False"
