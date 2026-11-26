"""Étape 5 du pipeline RAG : indexation dans un vector store local (NumPy)."""
import json
from pathlib import Path

import numpy as np

from src import config
from src.chunker import chunk_corpus
from src.embedder import embed_texts
from src.loader import load_corpus

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"


class VectorStore:
    """Vector store local à index plat (recherche exacte).

    Les vecteurs sont normalisés : le produit scalaire équivaut donc à la
    similarité cosinus (même principe que IndexFlatIP de FAISS).
    """

    def __init__(self, vectors: np.ndarray, chunks: list[dict]):
        self.vectors = vectors
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[dict]:
        """Renvoie les k chunks les plus proches, avec leur score de similarité."""
        scores = self.vectors @ query_vector
        top_indices = np.argsort(-scores)[:k]
        return [
            {
                "id": self.chunks[i]["id"],
                "text": self.chunks[i]["text"],
                "metadata": self.chunks[i]["metadata"],
                "score": float(scores[i]),
            }
            for i in top_indices
        ]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        with open(directory / CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        directory = Path(directory)
        vectors_path = directory / VECTORS_FILE
        chunks_path = directory / CHUNKS_FILE
        if not vectors_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                "Index introuvable. Lance d'abord : python -m src.indexer"
            )
        vectors = np.load(vectors_path)
        with open(chunks_path, encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(vectors, chunks)


def build_index() -> VectorStore:
    """Indexation : charge le corpus, le découpe, calcule les embeddings et les stocke."""
    chunks = chunk_corpus(load_corpus())
    vectors = embed_texts([c["text"] for c in chunks])
    store = VectorStore(vectors, chunks)
    store.save(config.INDEX_DIR)
    return store


def load_index() -> VectorStore:
    """Recharge l'index depuis le disque."""
    return VectorStore.load(config.INDEX_DIR)


if __name__ == "__main__":
    store = build_index()
    print(f"\n{len(store)} chunks indexés")
    print(f"Dimension des embeddings : {store.vectors.shape[1]}")
    print(f"Index stocké dans : {config.INDEX_DIR}")
    print(f"Vérification (rechargement depuis le disque) : {len(load_index())} vecteurs")