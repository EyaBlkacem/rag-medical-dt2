"""Étape 6 du pipeline RAG : retrieval Top-k avec passages voisins."""
import sys
from functools import lru_cache

import numpy as np

from src import config
from src.embedder import embed_texts
from src.indexer import VectorStore, load_index

NEIGHBOR_HITS = 3    # nombre de meilleurs passages dont on ajoute les voisins
MAX_PASSAGES = 10    # nombre maximal de passages envoyés au LLM


@lru_cache(maxsize=1)
def _get_store() -> VectorStore:
    """Charge l'index une seule fois."""
    return load_index()


def format_citation(metadata: dict) -> str:
    """Construit la citation avec le numéro de page du document d'origine."""
    source = metadata["source"]
    original_page = metadata["page"] + config.PAGE_OFFSETS.get(source, 0)
    return f"{source} (p. {original_page})"


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    """Retrieval : Top-k par similarité, puis ajout des passages voisins des meilleurs."""
    store = _get_store()
    scores = store.vectors @ embed_texts([question])[0]
    top = [int(i) for i in np.argsort(-scores)[:k]]

    selected = list(top)
    for i in top[:NEIGHBOR_HITS]:
        for j in (i - 1, i + 1):
            same_source = (
                0 <= j < len(store)
                and store.chunks[j]["metadata"]["source"] == store.chunks[i]["metadata"]["source"]
            )
            if same_source and j not in selected and len(selected) < MAX_PASSAGES:
                selected.append(j)

    results = []
    for i in selected:
        chunk = store.chunks[i]
        results.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[i]),
            "citation": format_citation(chunk["metadata"]),
            "neighbor": i not in top,
        })
    return results


def print_results(question: str, results: list[dict]) -> None:
    print(f"\nQuestion : {question}")
    print(f"{len(results)} passages récupérés :")
    for rank, r in enumerate(results, start=1):
        tag = " (voisin)" if r["neighbor"] else ""
        print(f"\n[{rank}] score={r['score']:.3f} | {r['citation']}{tag}")
        print(r["text"][:350].replace("\n", " ") + "...")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Quels sont les critères diagnostiques du prédiabète ?"
    print_results(question, retrieve(question))