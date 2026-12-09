"""Step 22 tests: question planning, generation, scoring and chunk-size ingest. No API call, no database."""

import math
from types import SimpleNamespace

import pytest

from src.evals import retrieval_eval2 as e2
from src.ingestion import ingest

WORDS = "alfa beta gamma delta epsilon zeta eta theta iota kappa lambda my ny ksi omikron pi rho sigma tau ypsilon".split()


def text(doc: int, i: int) -> str:
    """Distinct text per chunk: no 5-word run is shared between two chunks."""
    return " ".join(f"{w}{doc}x{i}" for w in WORDS) + f". Svar {doc} {i}."


def fake_chunks(docs: int = 5, per_doc: int = 40) -> list[dict]:
    return [{"doc_name": f"doc{d}.pdf", "page_number": i // 3 + 1, "chunk_index": i, "content": text(d, i),
             "vector": [math.cos(i / 7), math.sin(i / 7), 0.1 * d]}
            for d in range(docs) for i in range(per_doc)]


@pytest.fixture(autouse=True)
def fake_families(monkeypatch):
    """The fake policies form the same families as the real ones: two pairs and one on its own."""
    monkeypatch.setattr(e2, "FAMILIES", {"doc0.pdf": "innbo", "doc1.pdf": "innbo", "doc2.pdf": "bil",
                                         "doc3.pdf": "bil", "doc4.pdf": "reise"})


# --- planning ---

def test_split_gives_each_chunk_to_one_split():
    chunks = fake_chunks()
    parts = e2.split_chunks(chunks)
    dev, test = ({c["content"] for c in parts[s]} for s in ("dev2", "test2"))
    assert not dev & test and len(dev | test) == len(chunks)
    assert len(test) == 5 * round(40 * e2.TEST_SHARE)


def test_plan_counts_ids_and_no_chunk_in_both_splits():
    chunks = fake_chunks()
    items = e2.plan(chunks)
    assert items == e2.plan(chunks)  # deterministic
    for split, counts in e2.COUNTS.items():
        rows = [r for r, _ in items if r["split"] == split]
        assert {k: sum(r["kind"] == k for r in rows) for k in counts} == counts
    assert len({r["id"] for r, _ in items}) == len(items)
    used = {s: {c["content"] for r, src in items if r["split"] == s for c in src} for s in e2.COUNTS}
    assert not used["dev2"] & used["test2"]
    singles = [r for r, _ in items if r["kind"] == "single" and r["split"] == "test2"]
    assert {r["type"] for r in singles} == set(e2.STYLES)


def test_plan_prefers_chunks_the_old_questions_did_not_use():
    chunks = fake_chunks()
    old = [f"Svar {d} {i}." for d in range(5) for i in range(0, 40, 2)]  # every even chunk is used
    pool = e2.split_chunks(chunks)["dev2"]
    unused = sum(c["chunk_index"] % 2 for c in pool)
    singles = [s[0] for r, s in e2.plan(chunks, old) if r["kind"] == "single" and r["split"] == "dev2"]
    odd = sum(c["chunk_index"] % 2 for c in singles)
    assert odd >= min(unused, len(singles)) - 5  # unused chunks come first in each policy


def test_pairs_skip_neighbors_near_duplicates_and_respect_the_policy_rule():
    chunks = fake_chunks(docs=2, per_doc=10)
    chunks[5]["content"] = chunks[3]["content"] + " Litt mer."  # near-duplicate of chunk 3
    rng = __import__("random").Random(1)
    for a, b in e2.pick_pairs(chunks, 6, same_doc=True, rng=rng):
        assert a["doc_name"] == b["doc_name"] and abs(a["chunk_index"] - b["chunk_index"]) > 1
        assert {a["chunk_index"], b["chunk_index"]} != {3, 5} or a["doc_name"] != "doc0.pdf"
    for a, b in e2.pick_pairs(chunks, 6, same_doc=False, rng=rng):
        assert a["doc_name"] != b["doc_name"]
    with pytest.raises(SystemExit):
        e2.pick_pairs(chunks[:2], 1, same_doc=True, rng=rng)


def test_extra_compare_pairs_are_same_family_similar_new_and_disjoint(monkeypatch):
    monkeypatch.setattr(e2, "EXTRA_MIN_SIMILARITY", 0.99)
    chunks = fake_chunks(docs=4, per_doc=6)
    used = {frozenset(e2.sha256(c["content"].encode()) for c in (chunks[0], chunks[6]))}  # doc0#0 + doc1#0
    pairs = e2.extra_compare_pairs(chunks, used, 50)
    keys = [e2.sha256(c["content"].encode()) for p in pairs for c in p]
    assert pairs and len(keys) == len(set(keys))  # no chunk in two new pairs
    for a, b in pairs:
        assert a["doc_name"] != b["doc_name"] and e2.family(a["doc_name"]) == e2.family(b["doc_name"])
        assert e2.cosine(a["vector"], b["vector"]) >= 0.99
        assert frozenset((e2.sha256(a["content"].encode()), e2.sha256(b["content"].encode()))) not in used


def test_most_compare_pairs_stay_within_one_product_family():
    items = e2.plan(fake_chunks())
    for split, counts in e2.COUNTS.items():
        pairs = [s for r, s in items if r["split"] == split and r["kind"] == "compare"]
        same = [e2.family(a["doc_name"]) == e2.family(b["doc_name"]) for a, b in pairs]
        assert len(pairs) == counts["compare"]
        assert sum(same) == math.ceil(counts["compare"] * e2.SAME_FAMILY_SHARE)
        assert len({frozenset((a["content"], b["content"])) for a, b in pairs}) == len(pairs)


# --- generation ---

@pytest.fixture
def gen_env(monkeypatch, tmp_path):
    monkeypatch.setattr(e2, "QUESTIONS_PATH", tmp_path / "q2.jsonl")
    monkeypatch.setattr(e2, "OLD_QUESTIONS_PATH", tmp_path / "old.jsonl")
    monkeypatch.setattr(e2, "load_chunks_with_vectors", fake_chunks)
    monkeypatch.setattr(e2, "resolve", lambda role: ("openai", "gpt-5-nano"))
    return tmp_path


class FakeAsk:
    """The simulator: copies the excerpt on the first call if asked to, and answers with each excerpt's last sentence."""

    def __init__(self, copy_first: bool = False, fail_at: int | None = None):
        self.calls: list[str] = []
        self.copy_first, self.fail_at = copy_first, fail_at

    def __call__(self, prompt, schema, **kwargs):
        self.calls.append(prompt)
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("api down")
        excerpts = [line for line in prompt.split("\n") if line.startswith("alfa")]
        answers = [x.split(". ")[-1] for x in excerpts]
        copying = len(self.calls) == 1 and self.copy_first
        question = " ".join(excerpts[0].split()[:5]) if copying else f"Hva gjelder {len(self.calls)}?"
        if schema is e2.SingleQuestion:
            return schema(question=question, answer=answers[0]), 100, 20
        return schema(question=question, answer_a=answers[0], answer_b=answers[1]), 200, 30


def test_generate_writes_every_question_once_with_answers_from_the_excerpts(gen_env):
    ask = FakeAsk()
    e2.generate(ask)
    rows = e2.read_jsonl(e2.QUESTIONS_PATH)
    assert len(rows) == 250 and len(ask.calls) == 250
    assert all(r["answers_ok"] for r in rows)
    assert all(len(r["answers"]) == (1 if r["kind"] == "single" else 2) for r in rows)
    assert math.isclose(rows[0]["cost_usd"], (100 * 0.05 + 20 * 0.40) / 1e6)
    with pytest.raises(SystemExit):
        e2.generate(ask)  # never regenerated


def test_generate_asks_again_once_when_the_question_copies_the_excerpt(gen_env):
    ask = FakeAsk(copy_first=True)
    e2.generate(ask)
    first = e2.read_jsonl(e2.QUESTIONS_PATH)[0]
    assert first["attempts"] == 2 and first["copies"] is False and len(ask.calls) == 251


def test_generate_continues_after_a_failure_without_repeating_calls(gen_env):
    with pytest.raises(RuntimeError):
        e2.generate(FakeAsk(fail_at=4))
    assert len(e2.read_jsonl(gen_env / "q2.partial.jsonl")) == 3
    ask = FakeAsk()
    e2.generate(ask)
    assert len(ask.calls) == 247 and not (gen_env / "q2.partial.jsonl").exists()


def test_answers_ok():
    src = [{"content": "Egenandelen er 4000 kr ved glasskade."}]
    assert e2.answers_ok(["egenandelen er  4000 kr"], src)
    assert not e2.answers_ok(["5000 kr"], src)
    assert not e2.answers_ok(["x" * 201], [{"content": "x" * 300}])


# --- scoring ---

def test_score_single_question():
    ranking = ["a", "b", "her står svaret", "d"]
    m = e2.score_question("single", ranking, ["Svaret"])
    assert m == {"hit@1": 0.0, "hit@3": 1.0, "hit@5": 1.0, "hit@10": 1.0, "ndcg@5": 1 / math.log2(4)}
    assert e2.score_question("single", ranking, ["mangler"])["ndcg@5"] == 0.0


def test_score_two_chunk_question_needs_every_answer():
    ranking = ["svar a", "x", "x", "x", "svar b", "x"]
    m = e2.score_question("pair", ranking, ["svar a", "svar b"])
    assert m == {"all@3": 0.0, "all@5": 1.0, "all@10": 1.0, "ndcg@5": 1.0}
    assert e2.score_question("compare", ranking, ["svar a", "svar c"])["all@10"] == 0.0


def test_summary_and_paired_comparison_by_kind():
    def r(qid, kind, v):
        metrics = {m: v for m in (e2.SINGLE_METRICS if kind == "single" else e2.MULTI_METRICS)}
        return {"id": qid, "kind": kind, "metrics": metrics}
    old = [r("a", "single", 0.0), r("b", "single", 0.0), r("c", "pair", 0.0)]
    new = [r("a", "single", 1.0), r("b", "single", 1.0), r("c", "pair", 1.0)]
    s = e2.summary(new)
    assert s["single"]["n"] == 2 and s["single"]["ndcg@5"] == 1.0 and s["pair"]["all@5"] == 1.0 and s["compare"]["n"] == 0
    c = e2.compare_runs(new, old, ("single",), "ndcg@5")
    assert (c["n"], c["better"], c["verdict"]) == (2, 2, "better")
    m = e2.compare_runs(new, old, ("pair", "compare"), "all@5")  # single rows have no all@5
    assert (m["n"], m["better"]) == (1, 1)


def test_paced_embeddings_pause_only_between_batches_of_new_texts(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(e2, "read_jsonl", lambda path: [{"model": e2.EMBED_MODEL, "dim": e2.EMBED_DIM, "question": "old"}])
    monkeypatch.setattr(e2, "get_embeddings", lambda texts: calls.append(list(texts)) or {t: ([0.0], 1.0) for t in texts})
    e2.paced_embeddings(["old", "a", "b", "c", "a"], pace=2, sleep=sleeps.append)
    assert calls[:2] == [["a", "b"], ["c"]] and sleeps == [61]
    assert calls[-1] == ["old", "a", "b", "c", "a"]


def test_recheck_saves_verdicts_resumes_and_reports_hand_agreement(monkeypatch, tmp_path):
    monkeypatch.setattr(e2, "QUESTIONS_PATH", tmp_path / "q2.jsonl")
    monkeypatch.setattr(e2, "RECHECK_PATH", tmp_path / "recheck.jsonl")
    chunk = {"content": "Egenandel 4000 kr.", "vector": [1.0]}
    monkeypatch.setattr(e2, "load_chunks_with_vectors", lambda: [chunk])
    src = [{"doc_name": "x.pdf", "page_number": 1, "sha256": e2.sha256(chunk["content"].encode())}]
    rows = [{"id": f"t{i}", "split": "test2", "kind": "single", "question": f"Spm {i}?", "reworded": None,
             "answers": ["Egenandel 4000 kr."], "sources": src, "dropped": i == 3} for i in range(4)]
    rows[0]["user_check"], rows[1]["user_check"] = "drop", "keep"
    e2.write_jsonl(e2.QUESTIONS_PATH, rows)
    prompts = []

    def ask(prompt, schema, **kwargs):
        prompts.append(prompt)
        assert kwargs == {"provider": "openai", "model": "gpt-5", "effort": e2.RECHECK_EFFORT}
        verdict = "drop" if "Spm 0?" in prompt else "keep"
        return schema(verdict=verdict.upper(), problem="none", reason="r"), 1000, 100

    e2.append_jsonl(e2.RECHECK_PATH, {"id": "t2", "verdict": "keep", "problem": "none", "reason": "r", "cost_usd": 0.0})
    e2.recheck(ask, workers=2)
    assert len(prompts) == 2 and all(e2.RUBRIC in p and "Excerpt A (x.pdf, page 1)" in p for p in prompts)
    out = e2.report_recheck()
    assert out["checked"] == 3 and out["dropped"] == 1 and out["hand_agreement"] == "2 of 2"
    assert math.isclose(out["cost_usd"], round(2 * (1000 * 1.25 + 100 * 10.0) / 1e6, 4))


def test_sample_ids_are_fixed_kept_and_from_test2():
    qs = [{"id": f"t{i:03d}", "split": "test2", "dropped": i < 10} for i in range(100)]
    qs.append({"id": "d001", "split": "dev2", "dropped": False})
    ids = e2.sample_ids(qs, 20)
    assert ids == e2.sample_ids(qs, 20) and len(ids) == 20
    assert all(i.startswith("t") and int(i[1:]) >= 10 for i in ids)


# --- chunk size in ingest ---

def test_chunk_size_and_overlap_are_parameters():
    sentences = [f"Setning nummer {i} her." for i in range(60)]
    small = ingest.chunk_sentences(sentences, size=100, overlap=30)
    default = ingest.chunk_sentences(sentences)
    assert all(len(t) <= 100 for _, t in small) and len(small) > len(default)
    assert ingest.chunk_text("x" * 250, size=100, overlap=20) == ["x" * 100, "x" * 100, "x" * 90, "x" * 10]


def test_vector_cache_round_trip_keeps_only_the_current_model(tmp_path, monkeypatch):
    path = tmp_path / "vectors.jsonl"
    ingest.cache_vectors({"a": [1.0], "b": [2.0]}, path)
    ingest.cache_vectors({"a": [9.0], "c": [3.0]}, path)  # "a" is kept, not replaced
    assert ingest.cached_vectors(path) == {"a": [1.0], "b": [2.0], "c": [3.0]}
    monkeypatch.setattr(ingest, "EMBED_DIM", 1)
    assert ingest.cached_vectors(path) == {}


def test_ingest_reuses_cached_vectors_and_rejects_contexts_at_other_sizes(tmp_path, monkeypatch):
    class Conn:
        inserted: list = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def transaction(self):
            return self

        def execute(self, *a):
            return None

        def cursor(self):
            conn = self

            class Cur:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def executemany(self, sql, rows):
                    conn.inserted = rows
            return Cur()

    (tmp_path / "x.pdf").write_bytes(b"")
    monkeypatch.setattr(ingest, "VECTOR_CACHE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(ingest, "get_conn", Conn)
    monkeypatch.setattr(ingest, "init_schema", lambda: None)
    monkeypatch.setattr(ingest, "current_vectors", lambda: {})
    monkeypatch.setattr(ingest, "build_rows", lambda pdfs, size, overlap, headings=False: [("x.pdf", 1, 0, f"tekst {size}")])
    ingest.cache_vectors({"tekst 600": [6.0]}, tmp_path / "cache.jsonl")
    embed = SimpleNamespace(calls=0)

    def fake_embed(texts):
        embed.calls += 1
        return [[1.0] for _ in texts]

    ingest.ingest_policies(tmp_path, embed=fake_embed, pause=0, size=600, overlap=100)
    assert embed.calls == 0
    ingest.ingest_policies(tmp_path, embed=fake_embed, pause=0, size=2000, overlap=300)
    assert embed.calls == 1 and "tekst 2000" in ingest.cached_vectors(tmp_path / "cache.jsonl")
    with pytest.raises(SystemExit):
        ingest.ingest_policies(tmp_path, embed=fake_embed, pause=0, contexts={}, size=600, overlap=100)
