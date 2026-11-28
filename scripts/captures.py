"""Affiche, étape par étape, les sorties à capturer pour la fiche-réponse.

Usage : python scripts/captures.py <numéro> [question]
  1 : documents chargés
  2 : texte extrait, avant et après prétraitement
  3 : deux chunks avec leurs métadonnées
  4 : indexation (nombre de vecteurs et dimension)
  5 : question + passages récupérés avec leurs sources
  6 : question + réponse finale + sources
"""
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_QUESTION = "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?"


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.fill(line, width) if line.strip() else "" for line in text.splitlines())


def show_documents(question: str) -> None:
    import pymupdf
    from src import config

    print(f"Documents chargés depuis {config.DATA_DIR.relative_to(config.BASE_DIR)}\n")
    total = 0
    for pdf in sorted(config.DATA_DIR.glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            pages = len(doc)
        total += pages
        print(f"- {pdf.name:<42} {pages:>3} pages | {pdf.stat().st_size // 1024:>4} Ko")
    print(f"\nTotal : {total} pages")


def show_text(question: str) -> None:
    from src import config
    from src.loader import clean_text, load_pdf_pages, remove_repeated_lines

    path = config.DATA_DIR / "recommandations_medicamenteux.pdf"
    raw = load_pdf_pages(path)[1]["text"]
    cleaned = clean_text(remove_repeated_lines(load_pdf_pages(path))[1]["text"])

    print(f"Document : {path.name} | page 2 de l'extrait\n")
    print("=== AVANT prétraitement (texte brut de PyMuPDF) ===")
    print(wrap(raw[:600]))
    print("\n=== APRÈS prétraitement (loader.py : remove_repeated_lines + clean_text) ===")
    print(wrap(cleaned[:600]))


def show_chunks(question: str) -> None:
    from src import config
    from src.chunker import chunk_corpus
    from src.loader import load_corpus

    chunks = chunk_corpus(load_corpus())
    print(f"chunk_size={config.CHUNK_SIZE} | chunk_overlap={config.CHUNK_OVERLAP} | "
          f"unité : caractères | total : {len(chunks)} chunks\n")

    wanted = [
        next(c for c in chunks
             if c["metadata"]["source"] == "guide_definitions_diagnostic.pdf"
             and c["metadata"]["chunk_index"] == 1),
        next(c for c in chunks if c["id"] == "recommandations_annexe_objectifs_p1_c2"),
    ]
    for number, chunk in enumerate(wanted, start=1):
        print(f"--- Chunk exemple {number} ---")
        print("id        :", chunk["id"])
        print("metadata  :", chunk["metadata"])
        print("longueur  :", len(chunk["text"]), "caractères")
        print("contenu   :")
        print(wrap(chunk["text"]), "\n")


def show_index(question: str) -> None:
    from src import config
    from src.indexer import load_index

    store = load_index()
    print("Index rechargé depuis", config.INDEX_DIR.relative_to(config.BASE_DIR))
    print("Modèle d'embedding :", config.EMBEDDING_MODEL_REPO)
    print("Nombre de vecteurs indexés :", len(store))
    print("Dimension des vecteurs     :", store.vectors.shape[1])
    print("Type des vecteurs          :", store.vectors.dtype, "(normalisés L2)")
    print("Type d'index               : plat (recherche exacte, similarité cosinus)")
    for file in sorted(config.INDEX_DIR.iterdir()):
        print(f"Fichier : {file.name} ({file.stat().st_size // 1024} Ko)")


def show_retrieval(question: str) -> None:
    from src.retriever import retrieve

    results = retrieve(question)
    print(f"Question : {question}\n")
    print(f"{len(results)} passages récupérés (Top-k + voisins) :\n")
    for rank, r in enumerate(results, start=1):
        tag = " (passage voisin)" if r["neighbor"] else ""
        print(f"[{rank}] score = {r['score']:.3f} | {r['citation']}{tag}")
        print(wrap(r["text"][:260].replace("\n", " ") + "...", 100), "\n")


def show_answer(question: str) -> None:
    from src.generator import generate_answer

    result = generate_answer(question)
    print(f"Question : {question}\n")
    print("Réponse :\n")
    print(wrap(result["answer"]))
    print("\nSources affichées :")
    for source in result["sources"] or ["aucune"]:
        print(f"- {source}")


COMMANDS = {
    "1": show_documents, "2": show_text, "3": show_chunks,
    "4": show_index, "5": show_retrieval, "6": show_answer,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    COMMANDS[sys.argv[1]](" ".join(sys.argv[2:]) or DEFAULT_QUESTION)