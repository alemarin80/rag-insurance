"""Page text extraction that keeps two-column cover tables apart.

The policies list what is covered and what isn't in two-column tables with the
header `Omfattes` / `Omfattes ikke` or `Dekkes` / `Dekkes ikke`. Plain
`page.get_text()` mixes the two columns. This module writes each such table as
`Omfattes: <left column> Omfattes ikke: <right column>` where the table stands,
and keeps all other text in its original order.

Spec: docs/specs/step02a-table-extraction.md
"""

import re

import fitz  # PyMuPDF

EXTRACTION = "cover-tables"  # logged with each run; runs without it used plain get_text()
RIGHT_COLUMN_X = 280  # left column lines start at x 45-75, right column lines at x 284-312
HEADER = re.compile(r"(Omfattes|Dekkes)")
HEADING = re.compile(r"\d+(\.\d+)*\.?\s+\S")  # a section heading such as "3.5 Yrkesskadeforsikring"
MERGE_GAP = 40  # a table body starting this close below a lone header belongs to it
PAGE_TOP = 120  # a table continued from the previous page starts above this y
PAGE_BOTTOM = 80  # a table that ends this close to the page bottom may continue on the next page
LINE_GAP = 20  # lines of one table cell are closer than this


def _lines(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    """Return the page's text lines in reading order, as (rect, text)."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            if text.strip():
                out.append((fitz.Rect(line["bbox"]), text))
    return out


def _header_pairs(lines: list[tuple[fitz.Rect, str]]) -> list[tuple[fitz.Rect, tuple[str, str]]]:
    """Find header rows: 'Omfattes' on the left and 'Omfattes ikke' on the right, on one row."""
    pairs = []
    for rect, text in lines:
        word = text.strip()
        if rect.x0 < RIGHT_COLUMN_X and HEADER.fullmatch(word):
            for r2, t2 in lines:
                if r2.x0 >= RIGHT_COLUMN_X and t2.strip() == f"{word} ikke" and abs(r2.y0 - rect.y0) < 3:
                    pairs.append((rect | r2, (word, f"{word} ikke")))
    return pairs


def find_regions(page: fitz.Page, lines, carry: tuple[str, str] | None):
    """Return [(rect, labels)] for the cover tables on the page, top to bottom."""
    headers = _header_pairs(lines)
    tables = [t for t in page.find_tables().tables if t.col_count == 2]
    regions, used = [], set()
    for tab in tables:
        box = fitz.Rect(tab.bbox)
        inside = [labels for rect, labels in headers if box.intersects(rect)]
        if inside:
            regions.append((box, inside[0]))
        elif tab.row_count == 1 and carry and box.y0 < PAGE_TOP:  # continued from the previous page
            regions.append((box, carry))
        else:
            continue
        used.add(id(tab))
    for rect, labels in headers:
        if any(r.intersects(rect) for r, _ in regions):
            continue
        below = [fitz.Rect(t.bbox) for t in tables if 0 <= t.bbox[1] - rect.y1 < MERGE_GAP]
        if below:
            box = rect | below[0]
            regions = [(r, l) for r, l in regions if not r.intersects(below[0])]
        else:  # the table runs to the next table, the next section heading or the page end
            ends = [r.y0 for r, _ in regions if r.y0 > rect.y1]
            ends += [r.y0 for r, t in lines if r.y0 > rect.y1 and r.x0 < 50 and HEADING.match(t.strip())]
            box = fitz.Rect(page.rect.x0, rect.y0, page.rect.x1, min(ends, default=page.rect.y1) - 1)
        regions.append((box, labels))
    if carry and not any(r.y0 < PAGE_TOP for r, _ in regions):
        top = _continued_band(page, lines, regions)
        if top:
            regions.append((top, carry))
    return sorted(regions, key=lambda r: r[0].y0)


def _continued_band(page: fitz.Page, lines, regions) -> fitz.Rect | None:
    """Find a continued table at the page top that find_tables() missed, from its right-column lines."""
    right = list(
        r for r, t in lines
        if r.x0 >= RIGHT_COLUMN_X and not t.startswith("Vilkårs id")
        and not any(b.contains(r.tl + (1, 1)) for b, _ in regions)
    )
    right.sort(key=lambda r: r.y0)
    if not right or right[0].y0 >= PAGE_TOP:
        return None
    bottom = right[0].y1
    for r in right[1:]:
        if r.y0 - bottom > LINE_GAP:
            break
        bottom = max(bottom, r.y1)
    return fitz.Rect(page.rect.x0, page.rect.y0, page.rect.x1, bottom + 1)


def _table_text(region: fitz.Rect, labels: tuple[str, str], lines) -> str:
    left, right = [], []
    for rect, text in lines:
        if region.contains(rect.tl + (1, 1)) and text.strip() not in labels:
            (left if rect.x0 < RIGHT_COLUMN_X else right).append(text)
    parts = [f"{label}: {' '.join(col)}" for label, col in zip(labels, (left, right)) if col]
    return " ".join(parts)


def page_text(page: fitz.Page, carry: tuple[str, str] | None = None) -> tuple[str, tuple[str, str] | None]:
    """Return the page text with cover tables written per column, and the labels of its last table."""
    lines = _lines(page)
    regions = find_regions(page, lines, carry)
    out, done = [], set()
    for rect, text in lines:
        hit = next((i for i, (box, _) in enumerate(regions) if box.contains(rect.tl + (1, 1))), None)
        if hit is None:
            out.append(text)
        elif hit not in done:
            done.add(hit)
            out.append(_table_text(*regions[hit], lines))
    ends_low = regions and regions[-1][0].y1 > page.rect.y1 - PAGE_BOTTOM
    last = regions[-1][1] if ends_low else None
    return " ".join(" ".join(out).split()), last


def document_pages(path) -> list[str]:
    """Return the text of every page, carrying table labels across page breaks."""
    pages, carry = [], None
    for page in fitz.open(path):
        text, carry = page_text(page, carry)
        pages.append(text)
    return pages
