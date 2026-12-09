"""Ingests insurance policy PDFs into Postgres with pgvector embeddings.

Reads all `.pdf` files from `data/policies/`, extracts text page-by-page using
PyMuPDF (two-column cover tables written per column, see `extract.py`), joins
each PDF's pages and cuts the text at sentence ends into chunks of at most 1,200 characters, generates
`RETRIEVAL_DOCUMENT` embeddings (EMBED_DIM dims) via the Gemini API, and stores chunks, page
metadata, and embeddings in the `chunks` table (with a generated Norwegian
`tsvector` column for hybrid search).

Usage:
    python -m src.ingestion.ingest
    python -m src.ingestion.ingest --contexts   # embed and index context + chunk text (step 7)
    python -m src.ingestion.ingest --chunk-size 600 --overlap 100   # step 22 experiments, local database only
    python -m src.ingestion.ingest --headings   # heading-aware chunks (experiment), local database only
"""

import argparse
import json
import re
import time
from bisect import bisect_right
from pathlib import Path
from psycopg.types.json import Jsonb
from google import genai
from google.genai import types
from src.ingestion.contexts import CONTEXTS_PATH, chunk_key, indexed_text, load_contexts
from src.ingestion.db import get_conn, init_schema
from src.ingestion.extract import document_pages
from src.llm import EMBED_MODEL, EMBED_DIM

client = genai.Client()
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
CHUNKING = "sentences-1200-200"  # logged with each run; earlier runs cut every 1,200 characters per page
DEDUP = "identical-text-1"  # logged with each run; earlier runs stored identical chunks more than once
BATCH = 50
BATCH_PAUSE = 35  # seconds; the free tier embeds at most 100 texts per minute
# Step 22: chunk vectors by text, so switching chunk sizes back and forth doesn't embed the same text twice.
# Local only (git-ignored); each line holds the model and dimension it was made with.
VECTOR_CACHE = Path("data/chunk_vectors.local.jsonl")

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

# Sentence splitting, from an audit of the 5 policy PDFs.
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


def chunk_sentences(sentences: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, str]]:
    """Group sentences into chunks. Return (index of the first sentence, text) per chunk.

    Sentences are added until the next one would pass `size`. The next chunk
    starts with the last sentences of the previous one, up to `overlap` characters.
    A sentence longer than `size` is cut by characters.
    """
    chunks: list[tuple[int, str]] = []
    current: list[int] = []

    def flush():
        if current:
            chunks.append((current[0], " ".join(sentences[i] for i in current)))

    for i, sentence in enumerate(sentences):
        if len(sentence) > size:
            flush()
            current = []
            chunks += [(i, piece) for piece in chunk_text(sentence, size, overlap)]
            continue
        if current and _joined(current + [i], sentences) > size:
            flush()
            tail: list[int] = []
            for j in reversed(current):
                if _joined([j, *tail], sentences) > overlap:
                    break
                tail.insert(0, j)
            while tail and _joined([*tail, i], sentences) > size:
                tail.pop(0)
            current = tail
        current.append(i)
    flush()
    return chunks


# Heading-aware chunks (experiment, local database only): chunks never cross a numbered section start,
# and each chunk starts with its heading path in brackets.
CHUNKING_HEADINGS = "headings-1200-200"
HEADING_MIN = 300  # a shorter section is joined with the next one
_HEADING = re.compile(r"(\d{1,2}(?:\.\d{1,2})*)\.?\s+(?=[A-ZÆØÅ])")
_SECTION_NUMBER = re.compile(r"\d{1,2}(?:\.\d{1,2})*\.?")
TITLE_WORDS = 6


def heading_label(sentence: str) -> tuple[str, str] | None:
    """(section number, label) if the sentence starts a numbered section, else None.

    The label is the number and at most TITLE_WORDS title words, cut before "Dekkes"/"Omfattes",
    the next section number, or after a word ending in ":" or ".".
    """
    m = _HEADING.match(sentence)
    if not m:
        return None
    number, words = m.group(1), []
    for w in sentence[m.end():].split():
        if w.rstrip(":") in ("Dekkes", "Omfattes") or _SECTION_NUMBER.fullmatch(w) or len(words) == TITLE_WORDS:
            break
        words.append(w.rstrip(":."))
        if w.endswith((":", ".")):
            break
    prefix = number if "." in number else f"{number}."
    return number, " ".join([prefix, *words])


def chunk_by_headings(sentences: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, str]]:
    """Group sentences into chunks within sections. Return (index of the first sentence, text) per chunk."""
    sections: list[tuple[int, int, list[str]]] = []  # (first sentence, end, heading path)
    parent: tuple[str, str] | None = None
    start, path = 0, []
    for i, sentence in enumerate(sentences):
        head = heading_label(sentence)
        if head is None:
            continue
        if i > start:
            sections.append((start, i, path))
        number, label = head
        if "." not in number:
            parent, path = head, [label]
        elif parent and number.startswith(parent[0] + "."):
            path = [parent[1], label]
        else:
            path = [label]
        start = i
    sections.append((start, len(sentences), path))

    def length(a: int, b: int) -> int:
        return _joined(list(range(a, b)), sentences)

    groups: list[tuple[int, int, list[str]]] = []
    for sec in sections:
        if groups:
            a, b, labels = groups[-1]
            if length(a, b) < HEADING_MIN and length(a, sec[1]) <= size:
                groups[-1] = (a, sec[1], labels + [x for x in sec[2] if x not in labels])
                continue
        groups.append((sec[0], sec[1], list(sec[2])))

    out = []
    for a, b, labels in groups:
        prefix = f"[{' > '.join(labels)}] " if labels else ""
        for first, text in chunk_sentences(sentences[a:b], size, overlap):
            out.append((a + first, prefix + text))
    return out


def chunk_document(pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
                   headings: bool = False) -> list[tuple[int, str]]:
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
    chunker = chunk_by_headings if headings else chunk_sentences
    for first, content in chunker(sentences, size, overlap):
        out.append((bisect_right(starts, offsets[first]), content))
    return out


def build_rows(pdfs: list[Path], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
               headings: bool = False) -> list[tuple[str, int, int, str]]:
    """Return (doc_name, page_number, chunk_index, content) for every chunk."""
    rows = []
    for pdf in pdfs:
        for c_idx, (page, chunk) in enumerate(chunk_document(document_pages(pdf), size, overlap, headings)):
            rows.append((pdf.name, page, c_idx, chunk))
    return rows


def dedup_key(text: str) -> str:
    """Group key: list marks unified and whitespace collapsed."""
    return " ".join(text.replace("·", "•").split())


def merge_chunks(rows: list[tuple[str, int, int, str]]) -> list[tuple[str, int, int, str, list[dict]]]:
    """Store each text once. Return (doc_name, page_number, chunk_index, content, sources) per group.

    The row keeps the text and the position of its first chunk. `sources` lists
    every place the text comes from, in reading order.
    """
    groups: dict[str, tuple] = {}
    for doc, page, idx, content in rows:
        source = {"doc_name": doc, "page_number": page}
        key = dedup_key(content)
        if key not in groups:
            groups[key] = (doc, page, idx, content, [source])
        elif source not in groups[key][4]:
            groups[key][4].append(source)
    return list(groups.values())


def current_vectors() -> dict[str, list[float]]:
    """Return {content: embedding} for rows embedded from the content alone. Empty if the table is empty or missing.

    Rows with a context are left out: their vector comes from context + content.
    """
    with get_conn() as conn:
        return {c: [float(x) for x in (v.to_list() if hasattr(v, "to_list") else v)] for c, v in conn.execute("SELECT content, embedding FROM chunks WHERE context IS NULL OR context = '';").fetchall()}


def vectors_for(texts: list[str], existing: dict[str, list[float]], embed, pause: float = BATCH_PAUSE) -> list[list[float]]:
    """Return one vector per text. Texts that already have a vector are not embedded again."""
    new = [t for t in dict.fromkeys(texts) if t not in existing]
    fresh: dict[str, list[float]] = {}
    for i in range(0, len(new), BATCH):
        if i:
            time.sleep(pause)
        fresh.update(zip(new[i : i + BATCH], embed(new[i : i + BATCH])))
        print(f"Embedded {len(fresh)} of {len(new)} new texts")
    return [existing[t] if t in existing else fresh[t] for t in texts]


def cached_vectors(path: Path | None = None) -> dict[str, list[float]]:
    """Return {content: embedding} from the local cache, for the current model and dimension only."""
    path = path or VECTOR_CACHE
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {r["content"]: r["vector"] for r in rows if (r["model"], r["dim"]) == (EMBED_MODEL, EMBED_DIM)}


def cache_vectors(vectors: dict[str, list[float]], path: Path | None = None) -> None:
    """Append the vectors the cache doesn't hold yet."""
    path = path or VECTOR_CACHE
    have = cached_vectors(path)
    new = {t: v for t, v in vectors.items() if t not in have}
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for t, v in new.items():
                f.write(json.dumps({"model": EMBED_MODEL, "dim": EMBED_DIM, "content": t, "vector": v}, ensure_ascii=False) + "\n")


def ingest_policies(
    pdf_dir: Path = Path("data/policies"), embed=None, pause: float = BATCH_PAUSE, existing=None, contexts: dict[str, str] | None = None,
    size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP, headings: bool = False,
):
    """Rebuild the chunks table. All embeddings are known before the table changes.

    With contexts ({chunk key: context}, see contexts.py) every chunk is embedded from
    context + content, all texts in one pass, and the context is stored. Every chunk
    needs a context then; otherwise nothing changes. Without contexts, chunks are
    embedded from the content alone and stored with context NULL.

    `size` and `overlap` set the chunk length (step 22). Without contexts and without `existing`,
    vectors are also read from and written to the local cache, so earlier sizes need no new embedding.
    """
    embed = embed or embed_batch
    init_schema()
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    assert pdfs, f"No PDFs found in {pdf_dir}"
    if contexts is not None and ((size, overlap) != (CHUNK_SIZE, CHUNK_OVERLAP) or headings):
        raise SystemExit("Contexts exist only for the default chunks.")
    all_rows = build_rows(pdfs, size, overlap, headings)
    rows = merge_chunks(all_rows)
    print(f"{len(all_rows)} chunks of up to {size} characters ({overlap} overlap), {len(rows)} after storing identical texts once")
    use_cache = contexts is None and existing is None
    if contexts is None:
        ctxs: list[str | None] = [None] * len(rows)
        have = {**cached_vectors(), **current_vectors()} if existing is None else existing
    else:
        ctxs = [contexts.get(chunk_key(r[3])) for r in rows]
        missing = sum(not c for c in ctxs)
        if missing:
            raise SystemExit(f"{missing} of {len(rows)} chunks have no context. Run: python -m src.ingestion.contexts generate")
        have = {}  # old vectors come from the content alone, so none can be reused
    vecs = vectors_for([indexed_text(c, r[3]) for r, c in zip(rows, ctxs)], have, embed, pause)
    if use_cache:
        cache_vectors({**have, **{r[3]: v for r, v in zip(rows, vecs)}})
    with get_conn() as conn, conn.transaction():
        conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY;")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_name, page_number, chunk_index, content, sources, embedding, context) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [(*r[:4], Jsonb(r[4]), v, c) for r, v, c in zip(rows, vecs, ctxs)],
            )
    for pdf in pdfs:
        print(f"Ingested {pdf.name}: {sum(r[0] == pdf.name for r in rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the chunks table from the policy PDFs.")
    parser.add_argument("--contexts", nargs="?", const=CONTEXTS_PATH, type=Path, metavar="FILE",
                        help=f"embed context + chunk text, contexts read from FILE (default {CONTEXTS_PATH})")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help=f"maximum chunk length in characters (default {CHUNK_SIZE})")
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP, help=f"overlap between chunks in characters (default {CHUNK_OVERLAP})")
    parser.add_argument("--headings", action="store_true",
                        help="experiment: chunks never cross a numbered section and start with the heading path")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be at least 0 and smaller than --chunk-size")
    ingest_policies(contexts=load_contexts(args.contexts) if args.contexts else None,
                    size=args.chunk_size, overlap=args.overlap, headings=args.headings)
