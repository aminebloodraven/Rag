"""
Interface Streamlit du CMC Intelligent Assistant.
Lancement : streamlit run app.py
"""
from pathlib import Path

import streamlit as st

import config
from scripts import index_documents
from src import assistant, llm, rag

st.set_page_config(page_title="CMC Intelligent Assistant", page_icon="🎓", layout="wide")

STYLE = """
<style>
.bulle-utilisateur {background:#eef4ff;border-radius:12px;padding:10px 14px;margin:6px 0;}
.source {font-size:0.85rem;color:#444;border-left:3px solid #4a6cf7;padding:4px 10px;margin:4px 0;}
.limite {font-size:0.9rem;color:#8a5a00;background:#fff7e6;border-radius:8px;padding:8px 12px;}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def initialiser_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "etat" not in st.session_state:
        st.session_state.etat = assistant.nouvel_etat()


def afficher_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f" | page {s['page']}" if s["page"] else ""
            section = f" | section : {s['section']}" if s["section"] else ""
            st.markdown(
                f"<div class='source'><b>{s['fichier']}</b>{page}<br>"
                f"Pôle : {s['pole']} | Filière : {s['filiere']}{section}</div>",
                unsafe_allow_html=True,
            )


def afficher_historique():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["texte"])
            if message.get("sources"):
                afficher_sources(message["sources"])


def barre_laterale():
    with st.sidebar:
        st.header("Statut du système")

        ok_llm, message_llm = llm.verifier_llm()
        st.markdown(("🟢 " if ok_llm else "🔴 ") + f"**LLM {llm.nom_fournisseur()}** : " + message_llm)

        statut = index_documents.statut_index()
        icone = "🟢" if statut["a_jour"] else "🟠"
        st.markdown(f"{icone} **Index ChromaDB** : {statut['message']}")
        if statut["date"]:
            st.caption(f"{statut['nb_passages']} passages · indexé le {statut['date']}")

        st.divider()
        st.subheader("Documents")
        for fichier in rag.lister_documents():
            etiquette = " *(exclu de l'indexation)*" if rag.est_exclu(fichier) else ""
            st.markdown(f"- {fichier.name}{etiquette}")

        ajout = st.file_uploader("Ajouter un document", type=["pdf", "docx", "txt", "json"])
        if ajout is not None and st.button("Enregistrer le document"):
            (config.DOSSIER_DATA / ajout.name).write_bytes(ajout.getbuffer())
            st.success("Document enregistré. Réindexez pour le rendre disponible.")
            st.rerun()

        if st.button("Réindexer les documents", use_container_width=True):
            with st.spinner("Indexation en cours (le premier lancement peut être long)…"):
                try:
                    st.success(index_documents.indexer(forcer=True))
                except Exception as erreur:
                    st.error(f"L'indexation a échoué : {erreur}")

        st.divider()
        if st.button("Réinitialiser la conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.etat = assistant.nouvel_etat()
            st.rerun()


def traiter_et_afficher(message):
    st.session_state.messages.append({"role": "user", "texte": message})
    with st.chat_message("user"):
        st.markdown(message)
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents…"):
            try:
                resultat = assistant.traiter_message(message, st.session_state.etat)
            except Exception as erreur:
                resultat = assistant.reponse(
                    f"Une erreur inattendue est survenue ({type(erreur).__name__}). "
                    "Réessayez, ou réindexez les documents.", "erreur", erreur=True)
        st.markdown(resultat["texte"])
        afficher_sources(resultat["sources"])
        if resultat.get("intention") and not resultat["erreur"]:
            detail = f"Intention : {resultat['intention']}"
            if resultat["confiance"] is not None:
                detail += f" · similarité : {resultat['confiance']:.2f}"
            st.caption(detail)
    st.session_state.messages.append({
        "role": "assistant", "texte": resultat["texte"], "sources": resultat["sources"]})


def main():
    initialiser_session()
    barre_laterale()
    st.title("🎓 CMC Intelligent Assistant")
    st.caption("Posez vos questions sur les pôles, filières, métiers et programmes de la CMC.")
    afficher_historique()
    message = st.chat_input("Votre question…")
    if message:
        traiter_et_afficher(message)


main()
