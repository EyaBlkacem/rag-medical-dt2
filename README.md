# Assistant documentaire RAG : diabète de type 2

Mini-projet RAG du module *Prompt Engineering & Agentic IA* (5e année Génie Informatique DS, AU 2026/2027).

L'assistant répond à des questions sur la prise en charge du diabète de type 2 de l'adulte, **uniquement à partir d'un corpus de documents de la Haute Autorité de Santé (HAS)**. Chaque réponse cite ses sources (document et page). Quand le corpus ne permet pas de répondre, l'assistant le dit au lieu d'inventer.

> Outil pédagogique : il ne remplace pas l'avis d'un professionnel de santé et ne fournit ni diagnostic ni prescription personnalisée.

## Corpus (39 pages)

Les extraits utilisés sont dans `data/raw/`. Les numéros de page affichés dans les citations sont ceux des **documents HAS d'origine**.

| Fichier du corpus | Pages d'origine | Document HAS | URL |
|---|---|---|---|
| `messages_cles.pdf` | 1 à 7 (en entier) | Parcours de soins du patient adulte vivant avec un DT2 : 14 messages clés (juin 2025) | https://www.has-sante.fr/upload/docs/application/pdf/2025-07/parcours_de_soins_du_patient_adulte_vivant_avec_un_diabete_de_type_2_-_14_messages_cles_pour_ameliorer_votre_pratique.pdf |
| `guide_definitions_diagnostic.pdf` | 9 à 14 | Parcours de soins du patient adulte vivant avec un DT2 : Guide (juillet 2025) | https://www.has-sante.fr/upload/docs/application/pdf/2025-07/parcours_de_soins_du_patient_adulte_vivant_avec_un_diabete_de_type_2_-_guide_2025-07-15_16-42-8_797.pdf |
| `guide_traitement.pdf` | 24 à 36 | Même guide | (idem) |
| `recommandations_medicamenteux.pdf` | 17 à 28 | Stratégie thérapeutique du patient vivant avec un DT2 : recommandations (mai 2024) | https://has-sante.fr/upload/docs/application/pdf/2024-06/strategie_therapeutique_du_patient_vivant_avec_un_diabete_de_type_2_-_recommandations.pdf |
| `recommandations_annexe_objectifs.pdf` | 42 (annexe 3 : objectifs d'HbA1c) | Même recommandation | (idem) |

Les extraits ont été créés avec `scripts/prepare_corpus.py` (commande `subset`) à partir des PDF complets.

## Architecture du pipeline

| Étape | Fichier | Fonction(s) |
|---|---|---|
| Loading et parsing | `src/loader.py` | `load_pdf_pages`, `load_corpus` |
| Prétraitement | `src/loader.py` | `remove_repeated_lines`, `clean_text` |
| Chunking et métadonnées | `src/chunker.py` | `chunk_corpus`, `split_by_sections` |
| Embeddings | `src/embedder.py` | `embed_texts` |
| Indexation (vector store) | `src/indexer.py` | `build_index`, classe `VectorStore` |
| Retrieval Top-k | `src/retriever.py` | `retrieve`, `format_citation` |
| Augmentation du prompt | `src/generator.py` | `build_prompt` |
| Génération et sources | `src/generator.py` | `generate_answer`, `cited_sources`, `is_refusal` |
| Interface | `app.py` | application Streamlit |
| Paramètres | `src/config.py` | constantes (chunking, Top-k, modèle...) |

## Choix techniques

- **Parsing** : PyMuPDF.
- **Chunking** : `RecursiveCharacterTextSplitter` (LangChain), 600 caractères, chevauchement de 100. Le tableau des objectifs d'HbA1c (annexe 3) est découpé **par profil de patient** (`split_by_sections`), pour ne pas séparer les valeurs de leurs libellés.
- **Embeddings** : `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions), exécuté avec ONNX Runtime.
- **Vector store** : index plat NumPy (recherche exacte, similarité cosinus). Chroma, FAISS et PyTorch ont été écartés car ils étaient bloqués par la stratégie de sécurité du poste de développement.
- **Retrieval** : Top-6 par similarité cosinus, auxquels s'ajoutent les passages voisins des 3 meilleurs résultats.
- **LLM** : Groq, modèle `openai/gpt-oss-120b`, température 0.
- **Question absente du corpus** : deux protections. (1) Si le meilleur score de similarité est inférieur à `MIN_SCORE`, le LLM n'est pas appelé. (2) Le prompt impose une phrase de refus quand les extraits ne suffisent pas ; dans ce cas aucune source n'est affichée.

## Installation

Python 3.10 ou plus récent.

```bash
python -m venv .venv
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
# Windows cmd       : .venv\Scripts\activate.bat
# Linux / macOS     : source .venv/bin/activate
python -m pip install -r requirements.txt
```

Crée un fichier `.env` à la racine (modèle : `.env.example`) avec ta clé API Groq (https://console.groq.com) :

```
GROQ_API_KEY=ta_cle_ici
```

## Utilisation

```bash
# 1. Construire l'index (le modèle d'embedding, environ 470 Mo, est téléchargé au premier lancement)
python -m src.indexer

# 2. Lancer l'application
python -m streamlit run app.py
```

L'interface propose un **mode diagnostic** (passages récupérés et scores), un historique de session et des questions d'exemple.

En ligne de commande :

```bash
python -m src.retriever "Quels sont les critères diagnostiques du prédiabète ?"
python -m src.generator "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?"
```

## Tests

```bash
python scripts/run_tests.py
```

Le script exécute les 5 tests de la fiche (T1 à T5) et écrit les résultats dans `tests_results.md`. Les versions précédentes (`tests_results_v1.md`, `tests_results_v2.md`) montrent l'effet des améliorations successives.

## Limites connues

- Le modèle d'embedding dépend du vocabulaire : une question très reformulée peut faire remonter le bon passage à un rang élevé.
- Le corpus est un sous-ensemble (39 pages) : les questions hors de ces pages reçoivent un refus.
- Les réponses du LLM peuvent varier légèrement d'une exécution à l'autre.