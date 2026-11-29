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
