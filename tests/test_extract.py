"""Table-aware page extraction, on small generated PDFs. No API, no database."""

import fitz

from src.ingestion.extract import document_pages

LEFT, RIGHT = 45, 300


def make_pdf(tmp_path, pages):
    """pages: list of [(x, y, text)]. Returns the PDF path."""
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page(width=595, height=842)
        for x, y, text in lines:
            page.insert_text((x, y), text, fontsize=9)
    path = tmp_path / "p.pdf"
    doc.save(path)
    return path


def test_columns_are_written_apart(tmp_path):
    pdf = make_pdf(tmp_path, [[
        (LEFT, 100, "Omfattes"), (RIGHT, 100, "Omfattes ikke"),
        (LEFT, 115, "Innbo i hjemmet."), (RIGHT, 115, "Gjenstander innført i strid med toll."),
        (LEFT, 127, "Løsøre som"), (LEFT, 139, "eies av andre."),
    ]])
    assert document_pages(pdf) == [
        "Omfattes: Innbo i hjemmet. Løsøre som eies av andre. "
        "Omfattes ikke: Gjenstander innført i strid med toll."
    ]


def test_a_table_ends_at_the_next_section_heading(tmp_path):
    pdf = make_pdf(tmp_path, [[
        (LEFT, 100, "Dekkes"), (RIGHT, 100, "Dekkes ikke"),
        (LEFT, 115, "Brann."), (RIGHT, 115, "Slitasje."),
        (LEFT, 140, "3.5 Yrkesskade"), (LEFT, 155, "Vanlig tekst."),
    ]])
    assert document_pages(pdf) == ["Dekkes: Brann. Dekkes ikke: Slitasje. 3.5 Yrkesskade Vanlig tekst."]


def test_a_table_continued_at_the_next_page_top_keeps_its_labels(tmp_path):
    pdf = make_pdf(tmp_path, [
        [(LEFT, 780, "Dekkes"), (RIGHT, 780, "Dekkes ikke"), (LEFT, 795, "Storm."), (RIGHT, 795, "Frost.")],
        [(LEFT, 90, "og flom."), (RIGHT, 90, "Skade fra dyr."), (LEFT, 140, "2. Erstatning")],
    ])
    assert document_pages(pdf)[1] == "Dekkes: og flom. Dekkes ikke: Skade fra dyr. 2. Erstatning"


def test_no_continuation_after_a_table_that_ended_mid_page(tmp_path):
    pdf = make_pdf(tmp_path, [
        [(LEFT, 100, "Dekkes"), (RIGHT, 100, "Dekkes ikke"), (LEFT, 115, "Storm."), (RIGHT, 115, "Frost."),
         (LEFT, 140, "3. Neste del"), (LEFT, 155, "Tekst.")],
        [(LEFT, 90, "Overskrift"), (RIGHT, 90, "Høyre tekst.")],
    ])
    assert document_pages(pdf)[1] == "Overskrift Høyre tekst."


def test_text_outside_tables_keeps_its_order(tmp_path):
    pdf = make_pdf(tmp_path, [[(LEFT, 100, "1. Ansvar"), (350, 100, "Vilkårs id: FFE-1 av 01.01.2025"), (LEFT, 115, "Tekst.")]])
    assert document_pages(pdf) == ["1. Ansvar Vilkårs id: FFE-1 av 01.01.2025 Tekst."]


def test_a_failing_embedding_call_leaves_the_table_alone(tmp_path, monkeypatch):
    import pytest
    from unittest.mock import MagicMock
    from src.ingestion import ingest

    make_pdf(tmp_path, [[(LEFT, 100, "Tekst.")]])
    conn = MagicMock()
    monkeypatch.setattr(ingest, "init_schema", lambda: None)
    monkeypatch.setattr(ingest, "get_conn", conn)

    def fail(texts):
        raise RuntimeError("API down")

    with pytest.raises(RuntimeError):
        ingest.ingest_policies(tmp_path, embed=fail, existing={})
    conn.assert_not_called()
