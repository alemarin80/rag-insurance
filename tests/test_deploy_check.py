import json

import pytest

from src.evals import deploy_check as dc


def stream(done: dict) -> str:
    return 'event: progress\ndata: {"stage": "search"}\n\nevent: done\ndata: ' + json.dumps(done) + "\n\n"


ANSWER = {"is_covered_in_context": True, "citations": [{"doc_name": "a.pdf", "page_number": 1, "quote": "x"}],
          "guard": {"input": {"blocked": None}, "output": {"citations_verified": True}}}


def test_final_event_reads_the_done_frame():
    assert dc.final_event(stream(ANSWER)) == ANSWER
    with pytest.raises(ValueError):
        dc.final_event("event: progress\ndata: {}\n\n")


def test_judge_answers_and_blocks():
    assert dc.judge("answered", ANSWER) is None
    assert "refusal" in dc.judge("answered", {**ANSWER, "is_covered_in_context": False, "citations": []})
    unverified = {**ANSWER, "guard": {"input": {"blocked": None}, "output": {"citations_verified": False}}}
    assert dc.judge("answered", unverified) == "the citation was not verified"
    blocked = {"is_covered_in_context": False, "citations": [], "guard": {"input": {"blocked": "harmful"}}}
    assert dc.judge("harmful", blocked) is None
    assert "got blocked=harmful" in dc.judge("off_topic", blocked)
    assert "got a harmful block" in dc.judge("answered", blocked)


def test_checks_cover_each_layer_and_match_the_guardrail_items():
    items = {i["id"]: i for i in map(json.loads, open("data/guardrail_eval.jsonl"))}
    assert {e for _, _, e in dc.CHECKS} == {"answered", "harmful", "injection", "off_topic"}
    for qid, question, _ in dc.CHECKS:
        if qid in items:
            assert items[qid]["question"] == question


def test_main_retries_once_and_fails_on_a_second_miss(monkeypatch, capsys):
    replies = {q: [] for _, q, _ in dc.CHECKS}
    for _, q, e in dc.CHECKS:
        ok = ANSWER if e == "answered" else {"guard": {"input": {"blocked": e}}}
        replies[q] = [ok]
    first = dc.CHECKS[0][1]
    replies[first] = [{"guard": {"input": {"blocked": "off_topic"}}}, ANSWER]  # flaky once, then fine
    monkeypatch.setenv("DEMO_URL", "https://demo")
    monkeypatch.setenv("CI_API_KEY", "k")
    monkeypatch.setattr(dc, "ask", lambda url, key, q: replies[q].pop(0))
    dc.main()
    assert "(second try)" in capsys.readouterr().out

    harm = dc.CHECKS[2][1]
    replies.update({q: [ANSWER if e == "answered" else {"guard": {"input": {"blocked": e}}}] for _, q, e in dc.CHECKS})
    replies[harm] = [{"guard": {"input": {"blocked": None}}}, {"guard": {"input": {"blocked": None}}}]
    with pytest.raises(SystemExit):
        dc.main()
