"""
Chef d'orchestre du chatbot.

Pour chaque message :
1. le NLU détermine l'intention ;
2. salutation, merci, hors sujet : réponse directe, sans recherche ;
3. orientation : dialogue en 4 questions, puis recherche RAG ;
4. question : recherche RAG, contrôle de pertinence, puis LLM ;
5. si la réponse n'est pas dans les documents : refus clair, sans invention.
"""
import re

import config
from src import dialogue, llm, nlu, rag
from src.rag import ErreurEmbedding, ErreurIndex

MESSAGE_SALUTATION = ("Bonjour ! Je suis l'assistant de la CMC. Posez-moi une question sur les "
                      "pôles, les filières, les métiers ou les programmes, ou demandez-moi une orientation.")
MESSAGE_POLITESSE = ("Je vais bien, merci ! Comment puis-je vous aider ? Posez-moi une question "
                     "sur les formations CMC, ou demandez-moi une orientation.")
MESSAGE_SECRETARIAT = ("Je n'ai pas cette information dans les documents que je consulte. Pour les "
                       "inscriptions, les tarifs, les bourses, les conditions d'admission ou les "
                       "coordonnées, adressez-vous directement au secrétariat de votre centre CMC.")
MESSAGE_MERCI = "Avec plaisir ! N'hésitez pas si vous avez d'autres questions."
MESSAGE_HORS_SUJET = ("Je peux répondre uniquement aux questions sur les formations de la CMC "
                      "(pôles, filières, métiers, programmes).")
MESSAGE_VIDE = "Votre message est vide. Posez une question sur les formations CMC."
MESSAGE_REINIT = "La conversation a été réinitialisée."


def nouvel_etat():
    """État conservé pendant la session (dialogue en cours)."""
    return {"dialogue": dialogue.nouveau_dialogue(), "filiere": None}


def reponse(texte, intention, confiance=None, sources=None, erreur=False):
    return {
        "texte": texte,
        "intention": intention,
        "confiance": confiance,
        "sources": sources or [],
        "erreur": erreur,
    }


def formater_sources(passages):
    """Sources uniques (fichier, page, section) des passages utilisés."""
    vues, sources = set(), []
    for p in passages:
        cle = (p["fichier"], p.get("page", -1), p.get("section", ""))
        if cle in vues:
            continue
        vues.add(cle)
        sources.append({
            "fichier": p["fichier"],
            "page": p["page"] if p.get("page", -1) > 0 else None,
            "pole": p["pole"],
            "filiere": p.get("filiere") or "Pôle entier",
            "section": p.get("section") or None,
            "similarite": p.get("similarite"),
            "extrait": p["texte"],
        })
    return sources


def repondre_depuis_documents(question_recherche, verifier_termes=True, reglages=None):
    """
    Pipeline RAG complet. Renvoie une réponse (dict) prête à afficher.
    verifier_termes=False pour le dialogue d'orientation (texte libre de l'utilisateur).
    """
    try:
        passages = _rechercher_avec_filiere(question_recherche, verifier_termes)
    except (ErreurIndex, ErreurEmbedding) as erreur:
        return reponse(str(erreur), "erreur", erreur=True)
    if not passages:
        return reponse(config.PHRASE_REFUS, "refus")

    meilleure = passages[0]["similarite"]
    if meilleure < config.SEUIL_SIMILARITE:
        return reponse(config.PHRASE_REFUS, "refus", confiance=meilleure)

    if verifier_termes:
        absents = rag.termes_absents(question_recherche, passages)
        if absents:
            texte = (config.PHRASE_REFUS + " Les documents ne parlent pas de : "
                     + ", ".join(absents) + ".")
            return reponse(texte, "refus", confiance=meilleure)

    utiles = [p for p in passages
              if p["similarite"] >= config.SEUIL_SIMILARITE - config.MARGE_SIMILARITE]
    try:
        texte = llm.generer_reponse(question_recherche, utiles, reglages)
    except llm.ErreurLLM as erreur:
        return reponse(str(erreur), "erreur", confiance=meilleure, erreur=True)

    if config.PHRASE_REFUS.lower() in texte.lower():
        return reponse(config.PHRASE_REFUS, "refus", confiance=meilleure)
    return reponse(texte, "question", confiance=meilleure, sources=formater_sources(utiles))


def _rechercher_avec_filiere(question, verifier_termes):
    """
    Si la question cite une filière, cherche d'abord dans cette filière.
    Si cela ne donne rien de pertinent, repasse sur tout le corpus (pas de réponse perdue).
    """
    filieres = nlu.detecter_filieres(question, _filieres_disponibles()) if verifier_termes else []
    if filieres:
        passages = rag.rechercher(question, filieres=filieres)
        if passages and passages[0]["similarite"] >= config.SEUIL_SIMILARITE:
            return passages
    return rag.rechercher(question)


def _demarrer_orientation(etat):
    question = dialogue.demarrer(etat["dialogue"])
    texte = ("Je vais vous poser quelques questions pour mieux vous orienter. "
             "Vous pouvez répondre « passer » à n'importe quelle question.\n\n" + question)
    return reponse(texte, "orientation")


def _continuer_dialogue(message, etat, reglages):
    dial = etat["dialogue"]
    termine = dialogue.enregistrer_reponse(dial, message)
    if not termine:
        return reponse(dialogue.question_courante(dial), "orientation")

    requete = dialogue.texte_recherche(dial)
    limite = dialogue.limites(dial)
    dialogue.terminer(dial)
    if requete is None:
        filieres = _filieres_disponibles()
        texte = ("Je n'ai pas assez d'informations pour vous orienter : vous n'avez indiqué ni "
                 "domaine d'intérêt ni compétence. Voici les filières disponibles : "
                 + ", ".join(filieres) + ". Dites-moi celle qui vous intéresse pour aller plus loin.")
        return reponse(texte, "orientation", erreur=not filieres)

    resultat = repondre_depuis_documents(requete, verifier_termes=False, reglages=reglages)
    if limite:
        resultat["texte"] = resultat["texte"] + "\n\n" + limite
    resultat["intention"] = "orientation"
    return resultat


def _filieres_disponibles():
    try:
        return rag.lister_filieres()
    except (ErreurIndex, ErreurEmbedding):
        return []


SUITE = re.compile(r"^(et\b|aussi\b)|\b(cette filiere|la filiere|ses|son|sa|elle)\b")


def completer_question(message, etat):
    """« Et ses débouchés ? » reprend la dernière filière citée dans la conversation."""
    citees = nlu.detecter_filieres(message, _filieres_disponibles())
    if citees:
        etat["filiere"] = citees[-1]
    elif etat.get("filiere") and SUITE.search(nlu.normaliser(message)):
        return f"{message} (filière {etat['filiere']})"
    return message


def traiter_message(message, etat, reglages=None):
    """Point d'entrée unique utilisé par l'interface."""
    message = (message or "").strip()
    if etat["dialogue"]["actif"]:
        if nlu.detecter_intention(message) == "reinitialisation":
            dialogue.terminer(etat["dialogue"])
            return reponse(MESSAGE_REINIT, "reinitialisation")
        return _continuer_dialogue(message, etat, reglages)

    intention = nlu.detecter_intention(message)
    if intention == "vide":
        return reponse(MESSAGE_VIDE, "vide")
    if intention == "reinitialisation":
        return reponse(MESSAGE_REINIT, "reinitialisation")
    if intention == "salutation":
        return reponse(MESSAGE_SALUTATION, "salutation")
    if intention == "secretariat":
        return reponse(MESSAGE_SECRETARIAT, "secretariat")
    if intention == "politesse":
        return reponse(MESSAGE_POLITESSE, "politesse")
    if intention == "merci":
        return reponse(MESSAGE_MERCI, "merci")
    if intention == "hors_sujet":
        return reponse(MESSAGE_HORS_SUJET, "hors_sujet")
    if intention == "orientation":
        return _demarrer_orientation(etat)
    return repondre_depuis_documents(completer_question(message, etat), reglages=reglages)
