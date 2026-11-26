"""Étape 3 du pipeline RAG : chunking et métadonnées."""
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.loader import load_corpus

MIN_CHUNK_CHARS = 100  # on ignore les fragments trop courts (légendes, bruit) # on ignore les fragments trop courts (bruit)


def split_by_sections(text: str, rules: dict) -> list[str]:
    """Découpe un tableau par profil de patient, chaque morceau gardant son titre."""
    markers = "|".join(re.escape(m) for m in rules["markers"])
    parts = [p.strip() for p in re.split(rf"(?m)^(?=(?:{markers}))", text) if p.strip()]
    if len(parts) <= 1:
        return parts
    return [parts[0]] + [f"{rules['header']}\n{part}" for part in parts[1:]]


def chunk_corpus(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Découpe chaque page en chunks et attache les métadonnées de provenance."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        stem = Path(page["source"]).stem
        rules = config.SECTION_SPLITS.get(page["source"])
        pieces = split_by_sections(page["text"], rules) if rules else []
        if len(pieces) <= 1:
            pieces = splitter.split_text(page["text"])

        for index, piece in enumerate(pieces):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append({
                "id": f"{stem}_p{page['page']}_c{index}",
                "text": piece,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": index,
                },
            })
    return chunks


if __name__ == "__main__":
    chunks = chunk_corpus(load_corpus())
    lengths = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks créés")
    print(f"Longueur min / moyenne / max : {min(lengths)} / {sum(lengths) // len(lengths)} / {max(lengths)} caractères")