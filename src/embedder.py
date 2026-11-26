"""Étape 4 du pipeline RAG : embeddings (ONNX Runtime, sans PyTorch)."""
import os
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # téléchargement HTTP classique

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from src import config


def _download_tokenizer() -> str:
    """Télécharge tokenizer.json (à la racine du dépôt, sinon dans onnx/)."""
    try:
        return hf_hub_download(config.EMBEDDING_MODEL_REPO, "tokenizer.json")
    except Exception:
        return hf_hub_download(config.EMBEDDING_MODEL_REPO, "onnx/tokenizer.json")


@lru_cache(maxsize=1)
def _load_model():
    """Charge le modèle ONNX et le tokenizer (téléchargés au premier lancement)."""
    model_path = hf_hub_download(config.EMBEDDING_MODEL_REPO, config.EMBEDDING_ONNX_FILE)
    tokenizer = Tokenizer.from_file(_download_tokenizer())
    tokenizer.enable_truncation(max_length=config.EMBEDDING_MAX_TOKENS)
    pad_id = tokenizer.token_to_id("<pad>")
    tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session, tokenizer


def embed_texts(texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Embeddings : transforme des textes en vecteurs normalisés (mean pooling + L2)."""
    session, tokenizer = _load_model()
    input_names = {i.name for i in session.get_inputs()}
    vectors = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encodings = tokenizer.encode_batch(batch)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        feed = {name: value for name, value in feed.items() if name in input_names}

        output = session.run(None, feed)[0]
        if output.ndim == 3:  # un vecteur par token -> mean pooling avec le masque
            m = mask[:, :, None].astype("float32")
            pooled = (output * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        else:                 # déjà un vecteur par texte
            pooled = output

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        vectors.append(pooled / np.clip(norms, 1e-12, None))

        if len(texts) > batch_size:
            print(f"  embeddings : {min(start + batch_size, len(texts))}/{len(texts)}", end="\r")

    if len(texts) > batch_size:
        print()
    return np.vstack(vectors).astype("float32")


if __name__ == "__main__":
    phrases = [
        "Quel est l'objectif d'HbA1c chez un patient diabétique ?",
        "La cible glycémique recommandée pour une personne atteinte de diabète.",
        "Recette de gâteau au chocolat avec des œufs et du sucre.",
    ]
    v = embed_texts(phrases)
    print("Forme des embeddings :", v.shape)
    print("Similarité question / texte proche   :", round(float(v[0] @ v[1]), 3))
    print("Similarité question / texte éloigné  :", round(float(v[0] @ v[2]), 3))