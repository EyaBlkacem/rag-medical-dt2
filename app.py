"""Interface Streamlit de l'assistant documentaire RAG sur le diabète de type 2."""
import streamlit as st

from src import config
from src.generator import generate_answer

st.set_page_config(page_title="Assistant DT2", page_icon="🩺", layout="wide")

EXAMPLES = [
    "Quel est l'objectif d'HbA1c pour une personne âgée de plus de 75 ans ?",
    "Quand faut-il prescrire un traitement médicamenteux ?",
    "Quels sont les traitements recommandés de l'hypertension artérielle ?",
]

if "history" not in st.session_state:
    st.session_state.history = []


def render_answer(item: dict, diagnostic: bool) -> None:
    """Affiche une réponse, ses sources et (si activé) le détail du retrieval."""
    if item["sufficient"]:
        st.markdown(item["answer"])
    else:
        st.warning(item["answer"])

    if item["sources"]:
        st.markdown("**Sources**")
        for source in item["sources"]:
            st.markdown(f"- {source}")

    if diagnostic:
        with st.expander(f"Mode diagnostic : {len(item['chunks'])} passages récupérés"):
            st.caption(f"Seuil de similarité : {config.MIN_SCORE} · Top-k : {len(item['chunks'])}")
            for rank, chunk in enumerate(item["chunks"], start=1):
                st.markdown(f"**[{rank}]** score `{chunk['score']:.3f}` · {chunk['citation']}")
                st.text(chunk["text"])


# ---------- Barre latérale ----------
with st.sidebar:
    st.header("Paramètres")
    diagnostic = st.toggle("Mode diagnostic", value=False,
                           help="Affiche les passages récupérés et leurs scores de similarité.")
    top_k = st.slider("Passages utilisés (Top-k)", min_value=1, max_value=8, value=config.TOP_K)

    st.subheader("Exemples de questions")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

    if st.button("Effacer l'historique", use_container_width=True):
        st.session_state.history = []
        st.rerun()

        st.caption("Corpus : 5 extraits de 3 publications HAS (39 pages) sur le diabète de type 2.")

# ---------- Page principale ----------
st.title("🩺 Assistant documentaire : diabète de type 2")
st.caption(
    "Outil pédagogique fondé sur des documents de la HAS. Il ne remplace pas l'avis "
    "d'un professionnel de santé et ne fournit ni diagnostic ni prescription personnalisée."
)

for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        render_answer(item, diagnostic)

question = st.chat_input("Pose ta question sur le diabète de type 2...")
if not question:
    question = st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans le corpus..."):
                result = generate_answer(question, k=top_k)
        except Exception as error:
            st.error(f"Erreur lors de la génération de la réponse : {error}")
        else:
            item = {"question": question, **result}
            st.session_state.history.append(item)
            render_answer(item, diagnostic)