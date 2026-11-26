"""Diagnostic : où apparaît 'HbA1c' dans tout le corpus, et à quel rang pour la question ?"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pymupdf

from src import config
from src.embedder import embed_texts
from src.indexer import load_index

question = " ".join(sys.argv[1:]) or "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?"
store = load_index()
scores = store.vectors @ embed_texts([question])[0]
order = np.argsort(-scores)
rank_of = {int(i): rank for rank, i in enumerate(order, start=1)}

print(f"Question : {question}\n")
print("=== Chunks qui mentionnent HbA1c (ou hémoglobine glyquée) ===\n")
pattern = re.compile(r"hba1c|hémoglobine glyquée", re.IGNORECASE)
found = 0
for i, chunk in enumerate(store.chunks):
    match = pattern.search(chunk["text"])
    if match:
        found += 1
        meta = chunk["metadata"]
        start = max(0, match.start() - 100)
        snippet = chunk["text"][start:match.end() + 180].replace("\n", " ")
        print(f"rang {rank_of[i]:>3}/{len(store)} | score={scores[i]:.3f} | {meta['source']} p.{meta['page']}")
        print(f"   ...{snippet}...\n")
print(f"Total : {found} chunks mentionnent HbA1c\n")

print("=== Images par page dans l'extrait de la recommandation ===")
doc = pymupdf.open(config.DATA_DIR / "recommandations_medicamenteux.pdf")
for number, page in enumerate(doc, start=1):
    print(f"page {number} : {len(page.get_images())} image(s), {len(page.get_text())} caractères de texte")