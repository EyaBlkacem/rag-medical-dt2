"""Étapes 1-2 du pipeline RAG : loading, parsing et preprocessing des PDF."""
import re
from collections import Counter
from pathlib import Path

import pymupdf

from src import config


def load_pdf_pages(pdf_path: Path) -> list[dict]:
    """Loading + parsing : extrait le texte brut de chaque page d'un PDF."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            pages.append({
                "text": page.get_text(),
                "source": pdf_path.name,
                "page": number,
            })
    return pages


def remove_repeated_lines(pages: list[dict], min_ratio: float = 0.5) -> list[dict]:
    """Preprocessing : supprime les en-têtes et pieds de page.

    Une ligne qui se répète sur au moins la moitié des pages d'un même document
    (ex. « HAS • Stratégie thérapeutique ... • mai 2024 ») est retirée. Les lignes
    très courtes (grades « AE », « B », tirets...) sont conservées : ce sont des
    éléments des tableaux de recommandations, pas des en-têtes.
    """
    if len(pages) < 3:
        return pages

    counter = Counter()
    for page in pages:
        lines = {line.strip() for line in page["text"].splitlines() if line.strip()}
        counter.update(lines)

    threshold = max(3, int(len(pages) * min_ratio))
    repeated = {
        line for line, n in counter.items()
        if n >= threshold and 20 <= len(line) < 150
    }

    for page in pages:
        kept = [line for line in page["text"].splitlines() if line.strip() not in repeated]
        page["text"] = "\n".join(kept)
    return pages


def clean_text(text: str) -> str:
    """Preprocessing : normalise le texte d'une page."""
    text = text.replace("\xa0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # mots coupés en fin de ligne
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if not re.fullmatch(r"\d{1,3}", line)]  # numéros de page
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_corpus(data_dir: Path = config.DATA_DIR) -> list[dict]:
    """Charge tous les PDF du dossier et renvoie une liste de pages nettoyées."""
    corpus = []
    for pdf_path in sorted(Path(data_dir).glob("*.pdf")):
        pages = remove_repeated_lines(load_pdf_pages(pdf_path))
        for page in pages:
            page["text"] = clean_text(page["text"])
            if page["text"]:
                corpus.append(page)
    return corpus


if __name__ == "__main__":
    corpus = load_corpus()
    sources = sorted({p["source"] for p in corpus})
    print(f"{len(corpus)} pages chargées depuis {len(sources)} documents\n")
    for source in sources:
        pages = [p for p in corpus if p["source"] == source]
        chars = sum(len(p["text"]) for p in pages)
        print(f"- {source} : {len(pages)} pages, {chars} caractères")
    print("\n--- Aperçu : première page du premier document ---")
    print(corpus[0]["text"][:700])