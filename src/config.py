"""Configuration centralisée du projet RAG (paramètres et chemins)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Chemins ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
INDEX_DIR = BASE_DIR / "vector_store"

# --- Chunking ---
CHUNK_SIZE = 600         # en caractères (adapté à la limite de tokens du modèle)
CHUNK_OVERLAP = 100      # en caractères

# --- Embeddings (ONNX Runtime, sans PyTorch) ---
EMBEDDING_MODEL_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_ONNX_FILE = "onnx/model.onnx"
EMBEDDING_MAX_TOKENS = 256

# --- Retrieval ---
TOP_K = 6
MIN_SCORE = 0.35         # en dessous, la question est jugée hors corpus


# --- LLM (Groq) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"  # à vérifier dans la console Groq
LLM_TEMPERATURE = 0.1

# --- Pages d'origine : décalage entre l'extrait et le document HAS complet ---
PAGE_OFFSETS = {
    "messages_cles.pdf": 0,                       # pages 1 à 7
    "guide_definitions_diagnostic.pdf": 8,        # pages 9 à 14 du guide
    "guide_traitement.pdf": 23,                   # pages 24 à 36 du guide
    "recommandations_medicamenteux.pdf": 16,      # pages 17 à 28 de la recommandation
    "recommandations_annexe_objectifs.pdf": 41,   # page 42 de la recommandation (annexe)
}

# --- Découpage par sections pour les tableaux (au lieu du découpage par taille) ---
SECTION_SPLITS = {
    "recommandations_annexe_objectifs.pdf": {
        "header": "Annexe 3. Objectifs glycémiques cibles d'HbA1c selon le profil du patient DT2 (rappel des recommandations de 2013)",
        "markers": ["Cas général", "Personnes âgées", "Patients avec ant",
                    "Patients avec insuf", "Patientes enceintes"],
    },
}
