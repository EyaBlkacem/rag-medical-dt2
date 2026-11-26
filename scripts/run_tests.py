"""Exécute les 5 tests T1 à T5 et enregistre les résultats dans tests_results.md."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.generator import generate_answer
from src.indexer import load_index

TESTS = [
    ("T1 : explicite",
     "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?"),
    ("T2 : explicite",
     "Quels sont les critères diagnostiques du prédiabète ?"),
    ("T3 : multi-passages",
     "Quelles mesures non médicamenteuses proposer en première intention, "
     "et quand faut-il passer à un traitement médicamenteux ?"),
    ("T4 : reformulation",
     "Jusqu'à quelle valeur d'hémoglobine glyquée vise-t-on chez un senior fragile ?"),
    ("T5 : absente",
     "Quel est le traitement recommandé du diabète de type 1 chez l'enfant ?"),
]

lines = []
for name, question in TESTS:
    result = generate_answer(question)
    lines.append(f"## {name}\n")
    lines.append(f"**Question :** {question}\n")
    lines.append(f"**Réponse générée :**\n\n{result['answer']}\n")
    lines.append("**Sources affichées :** " + (", ".join(result["sources"]) or "aucune") + "\n")
    lines.append("**Passages récupérés :**\n")
    for rank, chunk in enumerate(result["chunks"], start=1):
        preview = chunk["text"][:160].replace("\n", " ")
        tag = " (voisin)" if chunk.get("neighbor") else ""
        lines.append(f"{rank}. score {chunk['score']:.3f} | {chunk['citation']}{tag} | {preview}...")
    lines.append("")
    print(f"{name} : terminé")

# Vérification de l'absence pour T5 : recherche de mots-clés dans tout le corpus
store = load_index()
pattern = re.compile(r"enfant|pédiatr|type 1\b", re.IGNORECASE)
hits = [c for c in store.chunks if pattern.search(c["text"])]
lines.append("## Vérification T5 : mots-clés « enfant », « pédiatrie », « type 1 » dans le corpus\n")
lines.append(f"{len(hits)} chunks contiennent au moins un de ces mots.\n")
for chunk in hits[:12]:
    m = pattern.search(chunk["text"])
    start = max(0, m.start() - 80)
    context = chunk["text"][start:m.end() + 120].replace("\n", " ")
    lines.append(f"- {chunk['metadata']['source']} p.{chunk['metadata']['page']} : ...{context}...")

output = ROOT / "tests_results.md"
output.write_text("\n".join(lines), encoding="utf-8")
print(f"\nRésultats enregistrés dans {output}")