"""
Interface Streamlit du CMC Intelligent Assistant.
Lancement : streamlit run app.py   (ou LANCER.bat)
"""
import hashlib
import os
import time
from html import escape
from pathlib import Path

import streamlit as st

import config
from scripts import index_documents
from src import assistant, llm, rag

st.set_page_config(page_title="CMC Intelligent Assistant", page_icon="🎓", layout="centered")

st.markdown("""
<style>
.block-container {max-width:860px;padding-top:2.5rem;}
.entete {background:radial-gradient(circle at 90% 0%,#4b83ff 0%,transparent 45%),
         linear-gradient(120deg,#0f1b38,#1f4fd8);color:#fff;border-radius:22px;
         padding:28px 30px;margin-bottom:14px;box-shadow:0 14px 34px rgba(31,79,216,.22);}
.entete h1 {color:#fff;font-size:1.85rem;margin:0;padding:0;}
.entete p {margin:8px 0 0;opacity:.85;}
.badge {display:inline-block;margin:14px 8px 0 0;background:rgba(255,255,255,.16);border-radius:99px;
        padding:4px 12px;font-size:.82rem;}
.stButton button, .stDownloadButton button {border-radius:14px;transition:.15s;}
.stButton button:hover {transform:translateY(-2px);box-shadow:0 6px 16px rgba(31,79,216,.16);}
[data-testid="stChatMessage"] {border:1px solid #e3e9f7;border-radius:18px;padding:14px 16px;}
[data-testid="stChatInput"] {border-radius:18px;}
</style>
""", unsafe_allow_html=True)

SUGGESTIONS = [
    (":material/palette:", "Quelles sont les filières du pôle Design ?"),
    (":material/smart_toy:", "Quels sont les débouchés en Intelligence Artificielle ?"),
    (":material/smartphone:", "Quelles compétences en Développement Mobile ?"),
    (":material/explore:", "Peux-tu me conseiller une formation ?"),
]
AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}
PAGES = ["💬 Discussion", "🧭 Filières"]


def initialiser_session():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("etat", assistant.nouvel_etat())
    st.session_state.setdefault(
        "mode", config.MODE_API if os.environ.get("CMC_MODE") == "1" else config.MODE_LOCAL)


def charger_modeles(reglages):
    """Liste des modèles, mise en cache dans la session (la clé n'est stockée que hachée)."""
    empreinte = (reglages.mode, reglages.fournisseur, reglages.url,
                 hashlib.sha256(reglages.cle.encode()).hexdigest())
    cache = st.session_state.setdefault("modeles", {})
    if empreinte not in cache:
        try:
            cache[empreinte] = (llm.lister_modeles(reglages), "")
        except llm.ErreurLLM as erreur:
            cache[empreinte] = ([], str(erreur))
    return cache[empreinte]


def choisir_modele(reglages):
    modeles, erreur = [], ""
    if reglages.mode == config.MODE_LOCAL or (reglages.cle and (reglages.fournisseur != "autre" or reglages.url)):
        modeles, erreur = charger_modeles(reglages)
    if reglages.mode == config.MODE_LOCAL:
        prefere = config.MODELE_LOCAL
    else:
        prefere = config.FOURNISSEURS[reglages.fournisseur]["modele"]
    if erreur:
        st.error(erreur)
        if st.button("Réessayer", use_container_width=True):
            st.session_state.modeles = {}
            st.rerun()
    cle_widget = f"modele_{reglages.mode}_{reglages.fournisseur}"
    if modeles:
        if prefere and prefere not in modeles and reglages.mode == config.MODE_API:
            modeles = [prefere] + modeles
        index = modeles.index(prefere) if prefere in modeles else 0
        return st.selectbox("Modèle", modeles, index=index, key=cle_widget + "_liste")
    if reglages.mode == config.MODE_LOCAL and not erreur:
        st.warning(f"Aucun modèle installé. Commande : ollama pull {config.MODELE_LOCAL}")
    return st.text_input("Nom du modèle", value=prefere, key=cle_widget + "_texte").strip()


def reglages_modele():
    st.subheader("Modèle")
    mode = st.radio("Mode", [config.MODE_LOCAL, config.MODE_API], key="mode",
                    horizontal=True,
                    format_func=lambda m: "0 · Local" if m == config.MODE_LOCAL else "1 · API")
    reglages = llm.Reglages(mode=mode)
    if mode == config.MODE_API:
        reglages.fournisseur = st.selectbox("Fournisseur", list(config.FOURNISSEURS),
                                            format_func=lambda f: config.FOURNISSEURS[f]["nom"])
        if reglages.fournisseur == "autre":
            reglages.url = st.text_input("URL de base", placeholder="https://exemple.com/v1").strip()
        # Un champ par fournisseur : une clé n'est jamais envoyée à un autre service
        saisie = st.text_input("Votre clé API", type="password", key=f"cle_{reglages.fournisseur}")
        reglages.cle = saisie.strip() or llm.cle_environnement(reglages.fournisseur)
        st.caption("La clé reste en mémoire pendant la session, elle n'est pas enregistrée.")
        if not reglages.cle:
            st.info("Saisissez votre clé pour utiliser ce mode.")
    else:
        st.caption("Gratuit et hors ligne : les questions restent sur cet ordinateur.")
    reglages.modele = choisir_modele(reglages)
    return reglages


def tester_connexion(reglages):
    if st.button("Tester la connexion", icon=":material/bolt:", use_container_width=True):
        passage = {"texte": "La CMC propose des formations.", "fichier": "test"}
        with st.spinner("Test en cours…"):
            try:
                debut = time.perf_counter()
                llm.generer_reponse("Que propose la CMC ?", [passage], reglages)
                st.success(f"Le modèle répond ({time.perf_counter() - debut:.1f} s).")
            except llm.ErreurLLM as erreur:
                st.error(str(erreur))


def gestion_documents():
    statut = index_documents.statut_index()
    with st.expander(("🟢" if statut["a_jour"] else "🟠") + " Documents et index"):
        st.caption(statut["message"])
        if statut["date"]:
            st.caption(f"{statut['nb_passages']} passages · indexé le {statut['date']}")
        for fichier in rag.lister_documents():
            st.markdown(f"- {fichier.name}" + (" *(exclu)*" if rag.est_exclu(fichier) else ""))
        ajout = st.file_uploader("Ajouter un document", type=["pdf", "docx", "txt", "json"])
        if ajout is not None and st.button("Enregistrer le document"):
            (config.DOSSIER_DATA / Path(ajout.name).name).write_bytes(ajout.getbuffer())
            st.success("Document enregistré. Réindexez pour le rendre disponible.")
        if st.button("Réindexer les documents", use_container_width=True):
            with st.spinner("Indexation en cours (le premier lancement peut être long)…"):
                try:
                    st.success(index_documents.indexer(forcer=True))
                except Exception as erreur:
                    st.error(f"L'indexation a échoué : {erreur}")


def afficher_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/description:"):
        for s in sources:
            with st.container(border=True):
                details = [s["pole"], s["filiere"]]
                if s["page"]:
                    details.insert(0, f"page {s['page']}")
                st.markdown(f"**{s['fichier']}**")
                st.caption(" · ".join(details))
                st.markdown(f"> {s['extrait']}")
                if s.get("similarite") is not None:
                    st.progress(min(max(s["similarite"], 0.0), 1.0),
                                text=f"Similarité {s['similarite']:.2f}")


def traiter_et_afficher(message, reglages):
    st.session_state.messages.append({"role": "user", "texte": message})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(message)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Recherche dans les documents…"):
            debut = time.perf_counter()
            try:
                resultat = assistant.traiter_message(message, st.session_state.etat, reglages)
            except Exception as erreur:
                resultat = assistant.reponse(
                    f"Une erreur inattendue est survenue ({type(erreur).__name__}). "
                    "Réessayez, ou réindexez les documents.", "erreur", erreur=True)
    detail = ""
    if resultat["sources"]:
        detail = f"{reglages.modele} · {time.perf_counter() - debut:.1f} s"
    st.session_state.messages.append({
        "role": "assistant", "texte": resultat["texte"], "sources": resultat["sources"],
        "detail": detail})
    st.rerun()


def poser(question):
    """Depuis la page Filières : revient à la discussion avec la question."""
    st.session_state.question_en_attente = question
    st.session_state.page = PAGES[0]


def filieres_par_pole():
    collection = rag.ouvrir_collection()
    poles = {}
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        if meta.get("filiere"):
            poles.setdefault(meta.get("pole_origine") or "Autres", set()).add(meta["filiere"])
    return {pole: sorted(noms) for pole, noms in sorted(poles.items())}


def page_filieres():
    try:
        poles = filieres_par_pole()
    except rag.ErreurIndex as erreur:
        st.info(str(erreur))
        return
    recherche = st.text_input("Rechercher une filière", placeholder="design, mobile, réseaux…")
    for pole, filieres in poles.items():
        visibles = [f for f in filieres if recherche.lower() in f.lower()]
        if not visibles:
            continue
        st.subheader(pole)
        colonnes = st.columns(2)
        for i, filiere in enumerate(visibles):
            with colonnes[i % 2].container(border=True):
                st.markdown(f"**{filiere}**")
                gauche, droite = st.columns(2)
                gauche.button("Compétences", key=f"c_{pole}_{filiere}", use_container_width=True,
                              on_click=poser, args=(f"Quelles compétences en {filiere} ?",))
                droite.button("Débouchés", key=f"d_{pole}_{filiere}", use_container_width=True,
                              on_click=poser, args=(f"Quels sont les débouchés en {filiere} ?",))


def page_discussion(reglages):
    choix = st.session_state.pop("question_en_attente", None)
    if not st.session_state.messages and not choix:
        st.markdown("**Par où commencer ?**")
        colonnes = st.columns(2)
        for i, (icone, suggestion) in enumerate(SUGGESTIONS):
            if colonnes[i % 2].button(suggestion, icon=icone, use_container_width=True):
                choix = suggestion
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["texte"])
            if message.get("detail"):
                st.caption(message["detail"])
            afficher_sources(message.get("sources"))
    message = st.chat_input("Posez votre question…") or choix
    if message:
        traiter_et_afficher(message, reglages)


def main():
    initialiser_session()
    with st.sidebar:
        reglages = reglages_modele()
        tester_connexion(reglages)
        st.divider()
        gestion_documents()
        if st.session_state.messages:
            texte = "\n\n".join(
                ("Vous : " if m["role"] == "user" else "Assistant : ") + m["texte"]
                for m in st.session_state.messages)
            st.download_button("Télécharger la conversation", texte, "conversation_cmc.txt",
                               icon=":material/download:", use_container_width=True)
        if st.button("Nouvelle conversation", icon=":material/add_comment:", use_container_width=True):
            st.session_state.messages = []
            st.session_state.etat = assistant.nouvel_etat()
            st.rerun()

    mode = "Local" if reglages.mode == config.MODE_LOCAL else config.FOURNISSEURS[reglages.fournisseur]["nom"]
    badges = [f"{reglages.mode} · {mode}", reglages.modele]
    html = "".join(f"<span class='badge'>{escape(b)}</span>" for b in badges if b)
    st.markdown("<div class='entete'><h1>🎓 CMC Intelligent Assistant</h1>"
                "<p>Trouvez votre voie : pôles, filières, métiers et programmes de la CMC.</p>"
                f"{html}</div>", unsafe_allow_html=True)

    page = st.radio("Page", PAGES, key="page", horizontal=True, label_visibility="collapsed")
    if page == PAGES[1]:
        page_filieres()
    else:
        page_discussion(reglages)


main()
