"""Étapes 7-8 du pipeline RAG : augmentation du contexte et génération (Groq)."""
import re
import sys

from groq import Groq

from src import config
from src.retriever import retrieve

INSUFFICIENT_MESSAGE = (
    "Les documents du corpus ne contiennent pas assez d'informations "
    "pour répondre à cette question de manière fiable."
)

SYSTEM_PROMPT = f"""Tu es un assistant documentaire spécialisé dans la prise en charge du diabète de type 2 (DT2) chez l'adulte. Tu t'adresses à des étudiants et à des professionnels de santé.

RÈGLES STRICTES
1. Réponds UNIQUEMENT à partir des extraits fournis dans le CONTEXTE. N'utilise jamais tes connaissances générales.
2. Si les extraits ne permettent pas de répondre, réponds : "{INSUFFICIENT_MESSAGE}" (tu peux préciser ce qui manque). N'invente rien.
3. Cite tes sources dans le texte avec le numéro de l'extrait entre crochets, par exemple [1] ou [2][3], après chaque affirmation importante.
4. Reprends fidèlement les valeurs chiffrées, seuils et grades de recommandation tels qu'ils apparaissent dans les extraits.
5. Tu ne poses pas de diagnostic et tu ne donnes pas de prescription personnalisée. Pour une situation individuelle, rappelle qu'il faut consulter un professionnel de santé.
6. Réponds en français, de façon claire et concise.
7. Si les extraits distinguent plusieurs profils de patients (par exemple plusieurs catégories de personnes âgées), présente chaque profil avec sa valeur, sans les fusionner.
8. Si un extrait précise qu'une valeur est un rappel de recommandations antérieures, mentionne-le.
9. Si la réponse est complète, ne l'accompagne pas de la phrase de refus.
10. Ne présente jamais comme une règle générale une recommandation qui concerne une population particulière (personnes âgées, femmes enceintes, insuffisants rénaux...) : précise toujours la population concernée.
"""


def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """Context augmentation : insère les chunks numérotés dans le prompt."""
    context = "\n\n".join(
        f"[{i}] Source : {chunk['citation']}\n{chunk['text']}"
        for i, chunk in enumerate(chunks, start=1)
    )
    user_message = f"CONTEXTE :\n{context}\n\nQUESTION : {question}\n\nRéponse :"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def is_refusal(answer: str) -> bool:
    """Détecte la phrase de refus, quelle que soit la forme de l'apostrophe."""
    normalized = answer.lower().replace("\u2019", "'")
    return "ne contiennent pas assez d'informations" in normalized


def cited_sources(answer: str, chunks: list[dict]) -> list[str]:
    """Ne garde que les sources réellement citées dans la réponse ([1], 【2】, [1, 3]...)."""
    numbers = set()
    for group in re.findall(r"[\[\u3010]([\d,;\s]+)[\]\u3011]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    cited = [chunks[n - 1]["citation"] for n in sorted(numbers) if 1 <= n <= len(chunks)]
    return list(dict.fromkeys(cited))


def generate_answer(question: str, k: int = config.TOP_K) -> dict:
    """Génération : récupère le contexte, appelle le LLM et renvoie réponse + sources."""
    chunks = retrieve(question, k)

    # Protection 1 : question hors corpus -> pas d'appel au LLM
    if not chunks or chunks[0]["score"] < config.MIN_SCORE:
        return {
            "answer": INSUFFICIENT_MESSAGE,
            "sources": [],
            "chunks": chunks,
            "sufficient": False,
        }

    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY introuvable : vérifie le fichier .env")

    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=build_prompt(question, chunks),
        temperature=config.LLM_TEMPERATURE,
    )
    answer = response.choices[0].message.content.strip()

    # Protection 2 : le LLM a lui-même constaté que le contexte ne suffit pas
    sufficient = not is_refusal(answer)
    sources = cited_sources(answer, chunks) if sufficient else []

    if sufficient and not sources:
        answer += (
            "\n\nAttention : aucune référence explicite n'a été identifiée dans la réponse. "
            "Vérifie les passages récupérés (mode diagnostic)."
        )

    return {"answer": answer, "sources": sources, "chunks": chunks, "sufficient": sufficient}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?"
    result = generate_answer(question)
    print(f"\nQuestion : {question}")
    print(f"Meilleur score de similarité : {result['chunks'][0]['score']:.3f}")
    print(f"\nRéponse :\n{result['answer']}")
    if result["sources"]:
        print("\nSources :")
        for source in result["sources"]:
            print(f"- {source}")