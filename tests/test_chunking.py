"""Sentence chunking. No API, no database."""

from src.ingestion.ingest import CHUNK_OVERLAP, CHUNK_SIZE, chunk_document, chunk_sentences, split_sentences


def sentence(n: int, length: int = 100) -> str:
    return f"S{n} " + "x" * (length - len(f"S{n} ") - 1) + "."


def test_chunks_end_at_sentence_ends_and_stay_within_the_limit():
    page = " ".join(sentence(n) for n in range(40))
    chunks = chunk_document([page])
    assert len(chunks) > 1
    for _, content in chunks:
        assert len(content) <= CHUNK_SIZE
        assert content.endswith(".")
        assert content.startswith("S")


def test_next_chunk_starts_with_whole_sentences_of_the_previous_one():
    sentences = [sentence(n) for n in range(40)]
    chunks = chunk_sentences(sentences)
    for (_, a), (_, b) in zip(chunks, chunks[1:]):
        first = b.split(". ")[0] + "."
        shared = [s for s in sentences if s in a and s in b]
        assert shared, "no overlap"
        assert len(" ".join(shared)) <= CHUNK_OVERLAP
        assert a.endswith(shared[-1])
        assert b.startswith(shared[0])
        assert first == shared[0]


def test_overlap_is_dropped_when_the_next_sentence_would_not_fit_with_it():
    sentences = [sentence(0, 1000), sentence(1, 150), sentence(2, 1100)]
    chunks = [c for _, c in chunk_sentences(sentences)]
    assert chunks == [f"{sentences[0]} {sentences[1]}", sentences[2]]
    assert all(len(c) <= CHUNK_SIZE for c in chunks)


def test_a_chunk_crosses_a_page_break_and_is_cited_by_its_first_page():
    pages = [sentence(0, 290) + " " + sentence(1, 290), sentence(2, 290) + " " + sentence(3, 290)]
    chunks = chunk_document(pages)
    assert chunks == [(1, " ".join(sentence(n, 290) for n in range(4)))]


def test_a_chunk_that_starts_on_page_two_is_cited_by_page_two():
    pages = [sentence(0, 1000), sentence(1, 500) + " " + sentence(2, 500)]
    assert [p for p, _ in chunk_document(pages)] == [1, 2]


def test_page_number_is_where_the_chunk_starts():
    pages = [sentence(0, 1000), sentence(1, 1000), sentence(2, 1000)]
    assert [p for p, _ in chunk_document(pages)] == [1, 2, 3]


def test_an_empty_page_does_not_shift_page_numbers():
    pages = [sentence(0, 1000), "", sentence(1, 1000)]
    assert [p for p, _ in chunk_document(pages)] == [1, 3]


def test_no_split_at_jf():
    text = "Selskapet svarer jf. domstolloven § 218 for kostnadene. Neste setning."
    chunks = chunk_document([text])
    assert chunks == [(1, text)]
    assert len(split_sentences(text)) == 2


def test_a_sentence_over_the_limit_is_cut_by_characters():
    long = "ord " * 400
    chunks = chunk_document([sentence(0, 100) + " " + long.strip() + ". " + sentence(1, 100)])
    assert all(len(c) <= CHUNK_SIZE for _, c in chunks)
    assert chunks[0][1] == sentence(0, 100)
    assert chunks[-1][1] == sentence(1, 100)


def test_whitespace_is_collapsed():
    assert chunk_document(["Første  setning.\nAndre setning."]) == [(1, "Første setning. Andre setning.")]


def test_no_text_gives_no_chunks():
    assert chunk_document(["", "  "]) == []


# --- heading-aware chunks (experiment) ---

from src.ingestion.ingest import HEADING_MIN, heading_label  # noqa: E402

POLICY = (
    "Innledning om vilkårene. "
    "4. Hvilke skader som erstattes Selskapet erstatter tilfeldige skader. "
    "4.1 Brann Dekkes: Skade ved brann. " + " ".join(f"Regel {n} om brann gjelder her." for n in range(12)) + " "
    "4.2 Vann og annen væske Dekkes: Skade ved utstrømning. " + " ".join(f"Regel {n} om vann gjelder her." for n in range(60)) + " "
    "4.3 Bruddskade Dekkes: Brudd på glass."
)


def test_heading_label_takes_the_number_and_a_short_title():
    assert heading_label("4.2 Vann og annen væske Dekkes: Skade ved utstrømning.") == ("4.2", "4.2 Vann og annen væske")
    assert heading_label("4. Hvilke skader som erstattes Selskapet erstatter tilfeldige skader.")[1] == \
        "4. Hvilke skader som erstattes Selskapet erstatter"
    assert heading_label("6. Egenandel") == ("6", "6. Egenandel")
    assert heading_label("Skade ved brann.") is None
    assert heading_label("4 000 kroner i egenandel.") is None


def test_heading_chunks_never_cross_a_section_start():
    chunks = [c for _, c in chunk_document([POLICY], headings=True)]
    for c in chunks:
        body = c.split("] ", 1)[1] if c.startswith("[") else c
        assert not ("Regel 3 om brann" in body and "Bruddskade" in body)
        assert not ("om vann" in body and "Bruddskade Dekkes" in body)
    assert any(c.startswith("[4. Hvilke skader som erstattes Selskapet erstatter > 4.3 Bruddskade]") for c in chunks)


def test_long_section_is_cut_by_sentences_and_every_piece_keeps_its_heading():
    chunks = [c for _, c in chunk_document([POLICY], headings=True)]
    water = [c for c in chunks if "om vann" in c]
    assert len(water) > 1
    assert all("> 4.2 Vann og annen væske]" in c for c in water)
    assert all(len(c.split("] ", 1)[1]) <= CHUNK_SIZE for c in water)


def test_short_sections_join_the_next_one():
    chunks = [c for _, c in chunk_document([POLICY], headings=True)]
    # "4. Hvilke skader ..." is shorter than HEADING_MIN, so it goes with "4.1 Brann".
    assert len("4. Hvilke skader som erstattes Selskapet erstatter tilfeldige skader.") < HEADING_MIN
    first_brann = next(c for c in chunks if "4.1 Brann Dekkes" in c)
    assert "Selskapet erstatter tilfeldige skader." in first_brann


def test_text_before_the_first_heading_has_no_prefix():
    chunks = [c for _, c in chunk_document([POLICY], headings=True)]
    assert chunks[0].startswith("Innledning") or "Innledning om vilkårene." in chunks[0]


def test_default_chunking_is_unchanged_by_the_option():
    assert chunk_document([POLICY]) == chunk_document([POLICY], headings=False)
