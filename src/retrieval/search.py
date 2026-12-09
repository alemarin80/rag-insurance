"""Hybrid and vector retrieval over ingested insurance policy chunks.

Supports dense cosine similarity search via pgvector, hybrid search
combining pgvector with Norwegian full-text search (tsvector) via Reciprocal
Rank Fusion (RRF), BM25 word search, and hybrid_bm25 (pgvector and BM25
merged with RRF), hybrid_bm25_rerank (the top 20 of hybrid_bm25, reordered by
a cross-encoder) and hybrid_bm25_rerank_gte (the same with a lighter cross-encoder).
"""

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from google import genai
from google.genai import types
from src.ingestion.db import get_conn
from src.retrieval.bm25 import bm25_search
from src.llm import EMBED_MODEL, EMBED_DIM

client = genai.Client()

# Rerank mode -> (model, revision). The revision is the Hugging Face commit the model is pinned to.
RERANK_MODELS = {
    "hybrid_bm25_rerank": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "hybrid_bm25_rerank_gte": ("Alibaba-NLP/gte-multilingual-reranker-base", "9ba3cad4568fc0c9299265c963d1eb11df23840d"),
}
# Step 22: the bge cross-encoder of hybrid_bm25_rerank on the top 20 vector results, once vector search led.
VECTOR_RERANK = "vector_rerank"
VECTOR_RERANK_MODEL = "hybrid_bm25_rerank"  # the rerank mode whose model it uses
MODES = ("vector", "hybrid", "bm25", "hybrid_bm25") + tuple(RERANK_MODELS) + (VECTOR_RERANK,)
RRF_K = 60
CANDIDATES = 30  # chunks per side before fusion
RERANK_CANDIDATES = 20  # hybrid_bm25 chunks the reranker reorders
RERANK_MAX_LENGTH = 512  # tokens per (question, chunk) pair
# Optional: the bge model exported to ONNX with int8 dynamic quantization (made once by a script, kept out of git).
RERANK_ONNX_INT8 = False
RERANK_ONNX_DIR = Path(os.getenv("RERANK_ONNX_DIR", "~/.cache/rag_insurance/bge-reranker-v2-m3-onnx")).expanduser()
RERANK_ONNX_FILE = "model_int8.onnx"  # written by src/retrieval/export_onnx_reranker.py

_rerankers: dict = {}


def rrf_fuse(*rankings: list[int], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge ranked lists of chunk ids by Reciprocal Rank Fusion.

    Each id scores the sum of 1 / (k + rank) over the lists it appears in.
    Returns (id, score) pairs, best first, ties broken by id.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


@dataclass
class RetrievedChunk:
    """A retrieved policy chunk with source metadata and ranking score."""

    id: int
    doc_name: str
    page_number: int
    content: str
    score: float
    sources: list[dict] = field(default_factory=list)  # every doc_name and page_number with this text


def embed_query(query: str) -> list[float]:
    """Generate an EMBED_DIM-dim RETRIEVAL_QUERY embedding for a user question."""
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    return res.embeddings[0].values


def _hybrid_bm25(query: str, q_vec: list[float], top_k: int) -> list[RetrievedChunk]:
    """Merge the vector and BM25 rankings with RRF and return the top_k chunks."""
    with get_conn() as conn:
        vec_rows = conn.execute(
            """
            SELECT id, doc_name, page_number, content, sources
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (q_vec, CANDIDATES),
        ).fetchall()
    word_rows = bm25_search(query, CANDIDATES)
    rows_by_id = {r[0]: (*r[:4], r[4] if len(r) > 4 else []) for r in vec_rows}
    rows_by_id.update({r[0]: (*r[:4], r[5] if len(r) > 5 else []) for r in word_rows if r[0] not in rows_by_id})
    fused = rrf_fuse([r[0] for r in vec_rows], [r[0] for r in word_rows])
    return [RetrievedChunk(*rows_by_id[i][:4], score, rows_by_id[i][4]) for i, score in fused[:top_k]]


def configure_reranker(candidates: int | None = None, onnx_int8: bool | None = None) -> None:
    """Change how many candidates the reranker reorders, or switch the bge model to ONNX int8. Drops loaded models."""
    global RERANK_CANDIDATES, RERANK_ONNX_INT8
    if candidates is not None:
        RERANK_CANDIDATES = candidates
    if onnx_int8 is not None:
        RERANK_ONNX_INT8 = onnx_int8
    _rerankers.clear()


def rerank_tag() -> str:
    """Run-id suffix for settings that differ from the default (20 candidates, PyTorch float32)."""
    return (f"-k{RERANK_CANDIDATES}" if RERANK_CANDIDATES != 20 else "") + ("-onnx8" if RERANK_ONNX_INT8 else "")


def get_reranker(mode: str = "hybrid_bm25_rerank"):
    """Load the cross-encoder of a rerank mode once per process. torch is imported here, not at module level."""
    if mode not in _rerankers:
        model, revision = RERANK_MODELS[mode]
        if RERANK_ONNX_INT8:
            if mode != "hybrid_bm25_rerank":
                raise ValueError("ONNX int8 exists only for the bge model (hybrid_bm25_rerank, vector_rerank).")
            _rerankers[mode] = _load_onnx_reranker(RERANK_ONNX_DIR / RERANK_ONNX_FILE, model, revision)
            return _rerankers[mode]
        import torch
        from sentence_transformers import CrossEncoder

        # float32 for every model: gte's config asks for float16, which is several times slower on a CPU.
        _rerankers[mode] = CrossEncoder(
            model, revision=revision, max_length=RERANK_MAX_LENGTH, device="cpu", model_kwargs={"dtype": torch.float32}
        )
    return _rerankers[mode]


class _OnnxCrossEncoder:
    """The bge cross-encoder as an int8 ONNX model, scored with onnxruntime. Same predict() output as CrossEncoder."""

    def __init__(self, path: Path, model: str, revision: str, threads: int = 4):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # physical cores; hyperthreads are slower
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)

    def predict(self, pairs, show_progress_bar=False):
        import numpy as np

        enc = self.tokenizer([q for q, _ in pairs], [t for _, t in pairs], padding=True, truncation=True,
                             max_length=RERANK_MAX_LENGTH, return_tensors="np")
        logits = self.session.run(["logits"], {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0]
        return 1 / (1 + np.exp(-logits[:, 0]))  # sigmoid, as CrossEncoder applies for one label


def _load_onnx_reranker(path: Path, model: str, revision: str) -> _OnnxCrossEncoder:
    if not path.exists():
        raise FileNotFoundError(f"No ONNX reranker at {path}. Run: python -m src.retrieval.export_onnx_reranker")
    return _OnnxCrossEncoder(path, model, revision)


def warm_reranker(mode: str = "hybrid_bm25_rerank") -> None:
    """Load the model and score one pair, so the first timed search doesn't pay for the setup."""
    _cross_encoder_scores([("Hva dekker forsikringen?", "Forsikringen dekker skade på bilen.")], mode)


def rerank_info(mode: str = "hybrid_bm25_rerank") -> dict:
    """Return what a run record needs: model, revision (commit hash of the local copy), versions, candidates."""
    from importlib.metadata import version

    from huggingface_hub import snapshot_download

    model, revision = RERANK_MODELS[mode]
    snapshot = Path(snapshot_download(model, revision=revision, local_files_only=True))
    info = {
        "model": model,
        "revision": snapshot.name,
        "max_length": RERANK_MAX_LENGTH,
        "dtype": "float32",
        "candidates": RERANK_CANDIDATES,
        "sentence-transformers": version("sentence-transformers"),
        "torch": version("torch"),
    }
    if RERANK_ONNX_INT8:
        from hashlib import sha256

        onnx_file = RERANK_ONNX_DIR / RERANK_ONNX_FILE
        info |= {"dtype": "int8 (ONNX dynamic quantization)", "onnx_file": RERANK_ONNX_FILE,
                 "onnx_sha256": sha256(onnx_file.read_bytes()).hexdigest(), "onnxruntime": version("onnxruntime")}
    return info


def _cross_encoder_scores(pairs: list[tuple[str, str]], mode: str = "hybrid_bm25_rerank") -> list[float]:
    """Score (question, chunk text) pairs with the model of a rerank mode. Higher means a better answer."""
    return [float(x) for x in get_reranker(mode).predict(pairs, show_progress_bar=False)]


def rerank(query: str, chunks: list[RetrievedChunk], mode: str = "hybrid_bm25_rerank") -> list[RetrievedChunk]:
    """Reorder chunks by cross-encoder score, best first. Ties keep the input order.

    Each returned chunk is a copy of an input chunk with the reranker score as its score.
    """
    if not chunks:
        return []
    scores = _cross_encoder_scores([(query, c.content) for c in chunks], mode)
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])  # sorted is stable
    return [replace(chunks[i], score=scores[i]) for i in order]


def search(
    query: str, mode: str = "hybrid", top_k: int = 5, query_vector: list[float] | None = None
) -> list[RetrievedChunk]:
    """Retrieve top_k relevant policy chunks using 'vector', 'hybrid' (RRF), 'bm25', 'hybrid_bm25', 'hybrid_bm25_rerank' or 'hybrid_bm25_rerank_gte' mode.

    Pass query_vector to reuse a saved embedding instead of calling the API.
    'bm25' needs no embedding and can return fewer than top_k chunks.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown search mode {mode!r}. Use one of {', '.join(MODES)}.")
    if mode == "bm25":
        return [RetrievedChunk(*r) for r in bm25_search(query, top_k)]
    q_vec = embed_query(query) if query_vector is None else query_vector
    if mode == "hybrid_bm25":
        return _hybrid_bm25(query, q_vec, top_k)
    if mode in RERANK_MODELS:
        return rerank(query, _hybrid_bm25(query, q_vec, RERANK_CANDIDATES), mode)[:top_k]
    if mode == VECTOR_RERANK:
        return rerank(query, search(query, "vector", RERANK_CANDIDATES, q_vec), VECTOR_RERANK_MODEL)[:top_k]
    with get_conn() as conn:
        if mode == "vector":
            rows = conn.execute(
                """
                SELECT id, doc_name, page_number, content,
                       1 - (embedding <=> %s::vector) AS score, sources
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (q_vec, q_vec, top_k),
            ).fetchall()
        else:  # hybrid via Reciprocal Rank Fusion (RRF)
            rows = conn.execute(
                """
                WITH vec AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS r
                    FROM chunks LIMIT 30
                ),
                fts AS (
                    SELECT id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(content_tsv, plainto_tsquery('norwegian', %s)) DESC
                    ) AS r
                    FROM chunks
                    WHERE content_tsv @@ plainto_tsquery('norwegian', %s)
                    LIMIT 30
                ),
                rrf AS (
                    SELECT COALESCE(vec.id, fts.id) AS id,
                           COALESCE(1.0 / (60 + vec.r), 0.0) + COALESCE(1.0 / (60 + fts.r), 0.0) AS score
                    FROM vec FULL OUTER JOIN fts ON vec.id = fts.id
                )
                SELECT c.id, c.doc_name, c.page_number, c.content, rrf.score, c.sources
                FROM rrf JOIN chunks c ON c.id = rrf.id
                ORDER BY rrf.score DESC
                LIMIT %s;
                """,
                (q_vec, query, query, top_k),
            ).fetchall()
    return [RetrievedChunk(*r) for r in rows]