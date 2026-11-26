"""Cherche, dans les PDF complets, les pages qui parlent d'HbA1c et de personnes âgées."""
import re
from pathlib import Path

import pymupdf

ORIGINALS = Path(__file__).resolve().parent.parent / "data" / "originals"

# Pages (numérotation d'origine) déjà présentes dans le corpus
IN_CORPUS = {
    "messages_cles.pdf": [(1, 7)],
    "guide_parcours.pdf": [(9, 14), (24, 36)],
    "recommandations_2024.pdf": [(17, 28)],
}

percent = re.compile(r"\d[\d,.]*\s?%")

for pdf in sorted(ORIGINALS.glob("*.pdf")):
    doc = pymupdf.open(pdf)
    for number, page in enumerate(doc, start=1):
        text = page.get_text()
        if "HbA1c" in text and re.search(r"âgé|75 ans|fragile", text):
            in_corpus = any(a <= number <= b for a, b in IN_CORPUS.get(pdf.name, []))
            status = "DANS le corpus" if in_corpus else "HORS corpus"
            print(f"\n=== {pdf.name} p.{number} | {status}")
            lines = [l.strip() for l in text.splitlines() if percent.search(l)]
            for line in lines[:8]:
                print("    ", line[:160])