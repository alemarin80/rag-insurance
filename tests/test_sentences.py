"""Sentence splitting edge cases found in the policy PDFs. No API, no database."""

import pytest

from src.ingestion.ingest import split_sentences

CASES = [
    # Plain sentence ends, also before a numbered heading.
    ("Egenandelen er 4 000 kroner. Selskapet betaler resten.",
     ["Egenandelen er 4 000 kroner.", "Selskapet betaler resten."]),
    ("men ikke lenger enn 14 dager etter eierskiftet. 2. Hvor gjelder forsikringen",
     ["men ikke lenger enn 14 dager etter eierskiftet.", "2. Hvor gjelder forsikringen"]),
    ("tilbake til selskapet. 1. 1 Ansvar Omfattes", ["tilbake til selskapet.", "1. 1 Ansvar Omfattes"]),
    # Abbreviations before lowercase, §, digits and capitals.
    ("rettshjelpere jf. domstolloven § 218, rettsgebyr",
     ["rettshjelpere jf. domstolloven § 218, rettsgebyr"]),
    ("falle bort jf. fal. §§ 4-6 og 4-7. 3.10.1 Trimmet bil",
     ["falle bort jf. fal. §§ 4-6 og 4-7.", "3.10.1 Trimmet bil"]),
    ("ikke ansvarlig jf. FAL § 13 - 8. Selskapet kan",
     ["ikke ansvarlig jf. FAL § 13 - 8.", "Selskapet kan"]),
    ("lov av 16. juni 1989 nr. 65 om yrkesskadeforsikring.",
     ["lov av 16. juni 1989 nr. 65 om yrkesskadeforsikring."]),
    ("skade som framgår i pkt. 2.4.1 og 2.4.2. Erstatningen er",
     ["skade som framgår i pkt. 2.4.1 og 2.4.2.", "Erstatningen er"]),
    ("dekker egenandelen iht. kontrakt ved skade", ["dekker egenandelen iht. kontrakt ved skade"]),
    ("Småelektriske kjøretøy (eks. el-sparkesykkel, ståhjuling ol).",
     ["Småelektriske kjøretøy (eks. el-sparkesykkel, ståhjuling ol)."]),
    ("Samlet (ca. 9,3 millioner nok) per år.", ["Samlet (ca. 9,3 millioner nok) per år."]),
    # Ordinals and dates.
    ("Fødsel fra og med 36. svangerskapsuke", ["Fødsel fra og med 36. svangerskapsuke"]),
    ("Vilkårs id: FFE-002.001-008 av 01.01. 2025 Det framgår", ["Vilkårs id: FFE-002.001-008 av 01.01. 2025 Det framgår"]),
    ("Se nærmere bestemmelser i punkt 7. 3.6 Naturskade",
     ["Se nærmere bestemmelser i punkt 7.", "3.6 Naturskade"]),
    # Decimals and section numbers without a space don't split.
    ("Gjelder fra 01.01.2023 etter punkt 10.7.1 og 1,5 år", ["Gjelder fra 01.01.2023 etter punkt 10.7.1 og 1,5 år"]),
    # List marks start an item before a capital or digit, not before a lowercase continuation.
    ("Omfattes ikke · Ansvar etter lov · Skade på bil",
     ["Omfattes ikke", "· Ansvar etter lov", "· Skade på bil"]),
    ("Dekkes • Tyveri av reisegods • Ran", ["Dekkes", "• Tyveri av reisegods", "• Ran"]),
    ("Bonustap beregnes ikke ved · fører- og passasjerulykke", ["Bonustap beregnes ikke ved · fører- og passasjerulykke"]),
    ("skadeserstatningslovens § 1-2, nr. 2. · Ansvar i yrke",
     ["skadeserstatningslovens § 1-2, nr. 2.", "· Ansvar i yrke"]),
    # Parentheses with a period inside and after.
    ("Innhold på telefon (bilder, musikk, apper o.l.), eller kostnader.",
     ["Innhold på telefon (bilder, musikk, apper o.l.), eller kostnader."]),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_split_sentences_keeps_every_character_but_spaces():
    text = " ".join(t for t, _ in CASES)
    assert "".join(split_sentences(text)).replace(" ", "") == text.replace(" ", "")
