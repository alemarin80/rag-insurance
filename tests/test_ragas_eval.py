"""Ragas evaluation tests (steps 14 and 14b). No API call and no Ragas import: the metrics are faked."""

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


def test_metric_inputs_and_traps_skip_the_context_metrics():
    inputs = re_.metric_inputs(ITEM, ROW)
    assert set(inputs) == set(re_.ALL_METRICS)
    assert inputs["faithfulness"]["response"] == ROW["answer"]
    assert inputs["context_recall"]["reference"] == ITEM["answer"]
    assert inputs["answer_relevancy"] == {"user_input": ROW["question"], "response": ROW["answer"]}
    assert set(re_.metric_inputs(TRAP, ROW)) == {"faithfulness", "answer_relevancy"}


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


# --- answer_relevancy (step 14b) ---
# score_answer_relevancy finds the prompt types in the metric's module, so they are defined here.

class AnswerRelevanceInput(SimpleNamespace):
    pass


class AnswerRelevanceOutput:
    pass


class FakeRelevancyLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    async def agenerate(self, prompt, output_type):
        assert prompt == "prompt: Egenandelen er 4000 kr." and output_type is AnswerRelevanceOutput
        re_.USAGE.get()["calls"] += 1
        re_.USAGE.get()["tokens_in"] += 500
        re_.USAGE.get()["tokens_out"] += 50
        question, noncommittal = self.outputs.pop(0)
        return SimpleNamespace(question=question, noncommittal=noncommittal)


class FakeEmbeddings:
    VECTORS = {"Hva er egenandelen?": [1.0, 0.0], "same": [2.0, 0.0], "orthogonal": [0.0, 3.0]}

    async def aembed_text(self, text):
        re_.USAGE.get()["embed_tokens"] += 10
        return self.VECTORS[text]

    async def aembed_texts(self, texts):
        re_.USAGE.get()["embed_tokens"] += 10 * len(texts)
        return [self.VECTORS[t] for t in texts]


class FakeRelevancy:
    def __init__(self, outputs):
        self.strictness = len(outputs)
        self.prompt = SimpleNamespace(to_string=lambda inp: f"prompt: {inp.response}")
        self.llm = FakeRelevancyLLM(outputs)
        self.embeddings = FakeEmbeddings()


def test_answer_relevancy_is_mean_cosine_and_saves_questions_and_cost():
    metric = FakeRelevancy([("same", 0), ("orthogonal", 0), ("same", 1)])
    res = asyncio.run(re_.score_row({"answer_relevancy": metric}, ITEM, ROW))
    assert set(res["scores"]) == {"answer_relevancy"}
    assert math.isclose(res["scores"]["answer_relevancy"], 2 / 3)
    assert res["relevancy"] == {"questions": ["same", "orthogonal", "same"], "noncommittal": [False, False, True],
                                "similarities": [1.0, 0.0, 1.0]}
    assert (res["calls"], res["embed_tokens"]) == (3, 40)
    assert math.isclose(res["cost_usd"], (1500 * 0.05 + 150 * 0.40 + 40 * 0.02) / 1e6)


def test_answer_relevancy_is_zero_when_every_question_is_noncommittal():
    res = asyncio.run(re_.score_row({"answer_relevancy": FakeRelevancy([("same", 1), ("same", 1)])}, TRAP, ROW))
    assert res["scores"] == {"answer_relevancy": 0.0}
    assert res["relevancy"]["noncommittal"] == [True, True]


def test_answer_relevancy_without_questions_is_zero_and_skips_embeddings():
    res = asyncio.run(re_.score_row({"answer_relevancy": FakeRelevancy([("", 0)])}, ITEM, ROW))
    assert res["scores"] == {"answer_relevancy": 0.0} and res["embed_tokens"] == 0


def test_add_instruction_appends_the_norwegian_note():
    prompt = SimpleNamespace(instruction="Generate a question for the given answer.")
    re_.add_instruction(prompt, re_.NORWEGIAN_NOTE)
    assert prompt.instruction == "Generate a question for the given answer.\nWrite the question in Norwegian."


def relevancy_row(qid, typ, rep, human, value, noncommittal):
    return {"id": qid, "type": typ, "repeat": rep, "human": human, "quote_real": None, "check_context_recall": None,
            "first_answer_rank": None, "scores": {"answer_relevancy": value},
            "relevancy": {"questions": ["q"], "noncommittal": [noncommittal], "similarities": [value]}}


def test_summarize_answer_relevancy_alone():
    rows = [
        relevancy_row("q1", "exact_lookup", 1, "correct", 0.9, False),
        relevancy_row("q1", "exact_lookup", 2, "correct", 0.7, False),
        relevancy_row("q2", "messy_user", 1, "wrong", 0.0, True),
        relevancy_row("t1", "trap", 1, "correct", 0.0, True),
    ]
    s = re_.summarize(rows)
    assert set(s) == {"answer_relevancy"}
    a = s["answer_relevancy"]
    assert a["items"] == 3 and a["max_range"] == 0.2 and a["items_that_vary"] == 1
    assert a["answerable_mean"] == 0.4 and a["trap_mean"] == 0.0
    assert a["by_human_grade"] == {"correct": 0.8, "partly": None, "wrong": 0.0}
    assert a["noncommittal_runs"] == {"answerable": 1, "traps": 1}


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
