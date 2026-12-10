import pytest
from src.evals import ci_gate


def test_gate_reports_a_flipped_item_and_changed_output_checks():
    base = {"guardrail_items": {"i01": {"blocked": "injection", "masked": []}, "n01": {"blocked": None, "masked": []}},
            "output_checks": {"run_id": "r", "counts": {"a": 1}, "flagged": []}}
    now = {"guardrail_items": {"i01": {"blocked": None, "masked": []}, "n01": {"blocked": None, "masked": []}},
           "output_checks": {"run_id": "r", "counts": {"a": 2}, "flagged": []}}
    diff = ci_gate.differences(base, now)
    assert len(diff) == 2 and diff[0].startswith("guardrail item i01")
    assert ci_gate.differences(base, base) == []


def test_committed_baseline_matches_the_code():
    # The same check as the CI step: offline, no model, no network.
    import json

    assert ci_gate.differences(json.loads(ci_gate.BASELINE.read_text()), ci_gate.current()) == []


def test_retrieval_moves_within_the_tolerance_pass_and_larger_ones_fail():
    base = {"guardrail_items": {}, "output_checks": {}, "retrieval_dev2": {"vector": {"single_ndcg@5": 0.8136}}}
    ok = {**base, "retrieval_dev2": {"vector": {"single_ndcg@5": 0.8136 + ci_gate.RETRIEVAL_TOLERANCE / 2}}}
    bad = {**base, "retrieval_dev2": {"vector": {"single_ndcg@5": 0.8136 - 2 * ci_gate.RETRIEVAL_TOLERANCE}}}
    assert ci_gate.differences(base, ok) == []
    assert ci_gate.differences(base, bad) == ["retrieval vector single_ndcg@5: 0.8136 -> 0.8036"]


def test_retrieval_skips_the_fixture_check_without_pdfs(monkeypatch, tmp_path, capsys):
    from src.evals import retrieval_eval2 as r2
    monkeypatch.setattr(r2, "PDF_DIR", tmp_path)
    monkeypatch.setattr(r2, "db_chunks", lambda: [{"content": "x"}])
    monkeypatch.setattr(r2, "expected_texts", lambda *a, **k: pytest.fail("must not re-cut chunks"))
    monkeypatch.setattr(ci_gate, "read_jsonl", lambda path: [])
    monkeypatch.setattr(r2, "get_embeddings", lambda texts: {})
    monkeypatch.setattr(r2.bm25, "get_index", lambda: None)
    monkeypatch.setattr(r2, "summary", lambda results: {"single": {"ndcg@5": 0.5}, "multi": {"all@5": 0.4}})
    ci_gate.retrieval_numbers()
    assert "not checking" in capsys.readouterr().out
