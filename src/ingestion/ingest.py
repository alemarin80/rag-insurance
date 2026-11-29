"""Ingests insurance policy PDFs into Postgres with pgvector embeddings.

Reads all `.pdf` files from `data/policies/`, extracts text page-by-page using
PyMuPDF (two-column cover tables written per column, see `extract.py`), joins
each PDF's pages and cuts the text at sentence ends into chunks of at most 1,200 characters, generates
`RETRIEVAL_DOCUMENT` embeddings (EMBED_DIM dims) via the Gemini API, and stores chunks, page
metadata, and embeddings in the `chunks` table (with a generated Norwegian
`tsvector` column for hybrid search).

Usage:
    python -m src.ingestion.ingest
"""

import re
import time
from bisect import bisect_right
from pathlib import Path
from google import genai
from google.genai import types
from src.ingestion.db import get_conn, init_schema
from src.ingestion.extract import document_pages
from src.llm import EMBED_MODEL, EMBED_DIM

client = genai.Client()
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
CHUNKING = "sentences-1200-200"  # logged with each run; earlier runs cut every 1,200 characters per page
BATCH = 50
BATCH_PAUSE = 35  # seconds; the free tier embeds at most 100 texts per minute

def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

# Sentence splitting, from an audit of the 5 policy PDFs (docs/specs/step2b-sentence-chunking.md).
ABBREVIATIONS = {"jf", "nr", "pkt", "iht", "fal", "eks", "ca"}
_END = re.compile(r"(?<=[.!?])\s+")
_BULLET = re.compile(r"\s+(?=[•·]\s+[A-ZÆØÅ0-9])")
_ORDINAL = re.compile(r"\d+\.")  # "16. juni", "36. svangerskapsuke"
_DATE = re.compile(r"\d{2}\.\d{2}\.")  # "01.01. 2025"


def _keeps_together(before: str, after: str) -> bool:
    """True if a period followed by space doesn't end a sentence."""
    tokens = before.split()
    token = tokens[-1] if tokens else ""
    word = token.lstrip("(").rstrip(".").lower()
    if word in ABBREVIATIONS:
        return True
    following = after.split()[0] if after.split() else ""
    if _ORDINAL.fullmatch(token):
        if following[:1].islower():
            return True
        # A heading number right after a sentence end: "eierskiftet. 2. Hvor gjelder"
        if len(tokens) < 2 or tokens[-2].endswith((".", "!", "?")):
            return True
    return bool(_DATE.fullmatch(token) and re.fullmatch(r"\d{4}\W*", following))


def split_sentences(text: str) -> list[str]:
    """Split collapsed policy text into sentences and list items."""
    cuts = {m.start(): m.end() for m in _BULLET.finditer(text)}
    for m in _END.finditer(text):
        if not _keeps_together(text[: m.start()], text[m.end():]):
            cuts[m.start()] = m.end()
    parts, start = [], 0
    for begin in sorted(cuts):
        if begin >= start:
            parts.append(text[start:begin])
            start = cuts[begin]
    parts.append(text[start:])
    return [p for p in parts if p.strip()]


def embed_batch(texts: list[str]) -> list[list[float]]:
    res = client.models.embed_content(
        model=EMBED_MODEL,
        # One Content per text. A plain list of strings is merged into a single
        # embedding by gemini-embedding-2, which silently dropped most chunks.
        contents=[types.Content(parts=[types.Part(text=t)]) for t in texts],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBED_DIM,
        ),
    )
    vecs = [e.values for e in res.embeddings]
    assert len(vecs) == len(texts), f"Got {len(vecs)} embeddings for {len(texts)} texts"
    return vecs

def _joined(sentences: list[int], parts: list[str]) -> int:
    return sum(len(parts[i]) for i in sentences) + max(len(sentences) - 1, 0)


def chunk_sentences(sentences: list[str]) -> list[tuple[int, str]]:
    """Group sentences into chunks. Return (index of the first sentence, text) per chunk.

    Sentences are added until the next one would pass CHUNK_SIZE. The next chunk
    starts with the last sentences of the previous one, up to CHUNK_OVERLAP characters.
    A sentence longer than CHUNK_SIZE is cut by characters.
    """
    chunks: list[tuple[int, str]] = []
    current: list[int] = []

    def flush():
        if current:
            chunks.append((current[0], " ".join(sentences[i] for i in current)))

    for i, sentence in enumerate(sentences):
        if len(sentence) > CHUNK_SIZE:
            flush()
            current = []
            chunks += [(i, piece) for piece in chunk_text(sentence)]
            continue
        if current and _joined(current + [i], sentences) > CHUNK_SIZE:
            flush()
            tail: list[int] = []
            for j in reversed(current):
                if _joined([j, *tail], sentences) > CHUNK_OVERLAP:
                    break
                tail.insert(0, j)
            while tail and _joined([*tail, i], sentences) > CHUNK_SIZE:
                tail.pop(0)
            current = tail
        current.append(i)
    flush()
    return chunks


def chunk_document(pages: list[str]) -> list[tuple[int, str]]:
    """Return (page_number, content) per chunk. A chunk is cited by the page where it starts."""
    texts = [" ".join(p.split()) for p in pages]
    starts, pos = [], 0
    for t in texts:
        starts.append(pos)
        pos += len(t) + 1
    full = " ".join(texts)
    sentences = split_sentences(full)
    offsets, pos = [], 0
    for s in sentences:
        pos = full.find(s, pos)
        offsets.append(pos)
        pos += len(s)
    out = []
    for first, content in chunk_sentences(sentences):
        out.append((bisect_right(starts, offsets[first]), content))
    return out


def build_rows(pdfs: list[Path]) -> list[tuple[str, int, int, str]]:
    """Return (doc_name, page_number, chunk_index, content) for every chunk."""
    rows = []
    for pdf in pdfs:
        for c_idx, (page, chunk) in enumerate(chunk_document(document_pages(pdf))):
            rows.append((pdf.name, page, c_idx, chunk))
    return rows


def ingest_policies(pdf_dir: Path = Path("data/policies"), embed=None, pause: float = BATCH_PAUSE):
    """Rebuild the chunks table. All embeddings are computed before the table changes."""
    embed = embed or embed_batch
    init_schema()
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    assert pdfs, f"No PDFs found in {pdf_dir}"
    rows = build_rows(pdfs)
    vecs = []
    for i in range(0, len(rows), BATCH):
        if i:
            time.sleep(pause)
        vecs += embed([r[3] for r in rows[i : i + BATCH]])
        print(f"Embedded {len(vecs)} of {len(rows)} chunks")
    with get_conn() as conn, conn.transaction():
        conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY;")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_name, page_number, chunk_index, content, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(*r, v) for r, v in zip(rows, vecs)],
            )
    for pdf in pdfs:
        print(f"Ingested {pdf.name}: {sum(r[0] == pdf.name for r in rows)} chunks")


if __name__ == "__main__":
    ingest_policies()
