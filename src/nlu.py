"""
NLU par règles et lexique (sans TensorFlow, sans modèle entraîné).

Ce module répond à trois questions simples :
1. Quelle est l'intention du message ? (salutation, merci, orientation, question, hors sujet...)
2. Quelles filières sont citées ?
3. L'utilisateur veut-il passer une question du dialogue ?

Les listes de mots sont volontairement courtes et lisibles.
"""
import difflib
import re

from src.texte import sans_accent

INTENTIONS_PRIORITAIRES = {
    "reinitialisation": ["reinitialiser", "recommencer", "nouvelle conversation", "effacer la conversation"],
    "orientation": ["conseille", "conseiller", "orienter", "orientation", "me correspond",
                    "correspondre", "quelle formation pour moi", "quel metier pour moi",
                    "je suis interesse", "je suis interessee", "mon profil",
                    "je veux devenir", "je souhaite devenir", "je voudrais devenir",
                    "quelle formation choisir", "quel metier choisir", "quel metier me convient"],
}

SALUTATIONS = {"bonjour", "bonsoir", "salut", "hello", "coucou", "hey", "salam"}
REMERCIEMENTS = {"merci"}

# Mots du domaine CMC : si aucun n'apparaît, la question est hors sujet
MOTS_DOMAINE = {
    "filieres", "poles", "metiers", "formation", "formations", "modules", "competences",
    "debouches", "programmes",
    "cmc", "tamesna", "pole", "filiere", "metier", "debouche", "competence",
    "module", "programme", "objectif", "presentation", "digital", "design", "developpement",
    "developpeur", "infrastructure", "intelligence", "artificielle", "ia", "reseau", "systeme",
    "cybersecurite", "cloud", "data", "analyst", "python", "mobile", "fullstack", "graphique",
    "ui", "ux", "ingenieur", "technicien", "programmation", "etudier", "apprendre", "cours",
    "enseigne", "enseignees", "enseignes", "etudes", "bourse", "frais", "inscription",
    "admission", "salaire", "duree", "diplome", "stage", "stages", "cmc",
}

# Abréviations courantes (SMS, chat) : remplacées avant l'analyse
ABREVIATIONS = {
    "bjr": "bonjour", "bsr": "bonsoir", "slt": "salut", "cc": "salut", "wsh": "salut",
    "stp": "s il vous plait", "svp": "s il vous plait", "mrc": "merci", "tkt": "pas de souci",
}

# Formules de politesse : réponse aimable, sans recherche documentaire
FORMULES_POLITESSE = ["ca va", "cv", "comment ca va", "comment tu vas", "comment vas tu",
                      "comment allez vous", "ca roule", "ca va bien", "tu vas bien"]

# Questions administratives : réponse fixe renvoyant vers le secrétariat (pas dans les documents)
RACINES_SECRETARIAT = ["inscri", "tarif", "prix", "cout", "frais", "bourse", "admission",
                       "candidat", "contact", "telephone", "horaire", "adresse", "secretariat", "duree"]

PHRASES_PASSER = ["passer", "je passe", "passe", "je ne sais pas", "ne sais pas",
                  "sais pas", "pas de reponse", "aucune idee", "je ne sais plus"]


def normaliser(message):
    """Minuscules, sans accents, ponctuation retirée : 'Bonjour !' -> 'bonjour'."""
    return " ".join(re.findall(r"[a-z0-9]+", sans_accent(message)))


def remplacer_abreviations(texte_normalise):
    return " ".join(ABREVIATIONS.get(mot, mot) for mot in texte_normalise.split())


def vocabulaire_connu():
    """Mots reconnus : salutations, domaine CMC, formules et mots de l'intention."""
    mots = set(SALUTATIONS) | set(REMERCIEMENTS) | set(MOTS_DOMAINE)
    for expression in FORMULES_POLITESSE + PHRASES_PASSER:
        mots.update(normaliser(expression).split())
    for expressions in INTENTIONS_PRIORITAIRES.values():
        for expression in expressions:
            mots.update(normaliser(expression).split())
    return mots


VOCABULAIRE = vocabulaire_connu()


def corriger_fautes(texte_normalise):
    """
    Corrige les petites fautes de frappe : 'bonjuor' -> 'bonjour'.
    Seuls les mots d'au moins 4 lettres inconnus du vocabulaire sont corrigés, et seulement
    si un mot très proche existe (ratio >= 0.8). Les autres mots sont laissés tels quels.
    """
    corriges = []
    for mot in texte_normalise.split():
        if len(mot) >= 4 and mot not in VOCABULAIRE:
            proches = difflib.get_close_matches(mot, sorted(VOCABULAIRE), n=1, cutoff=0.8)
            corriges.append(proches[0] if proches else mot)
        else:
            corriges.append(mot)
    return " ".join(corriges)


def analyser(message):
    """Normalisation complète : minuscules, sans accents, abréviations, fautes de frappe."""
    return corriger_fautes(remplacer_abreviations(normaliser(message)))


def contient_expression(texte_normalise, expressions):
    """Vrai si une expression (mot ou phrase) apparaît dans le texte normalisé."""
    for expression in expressions:
        if re.search(r"\b" + re.escape(normaliser(expression)) + r"\b", texte_normalise):
            return True
    return False


def est_passer(message):
    """Vrai si l'utilisateur veut passer la question en cours du dialogue."""
    texte = normaliser(message)
    return any(texte == normaliser(p) or texte.startswith(normaliser(p) + " ") for p in PHRASES_PASSER)


MOTS_POLITESSE = {"ca", "va", "cv", "comment", "tu", "vous", "vas", "allez", "bien", "roule",
                  "tes", "etes", "vont", "et", "toi", "ton", "ta", "le", "la",
                  "salut", "bonjour", "bonsoir", "hey", "hello"}


def tous_mots_politesse(texte_normalise):
    """Vrai si chaque mot du message est un mot de politesse ('cv formation' est donc exclu)."""
    return all(mot in MOTS_POLITESSE for mot in texte_normalise.split())


def contient_racine(texte_normalise, racines):
    """Vrai si un mot du texte commence par une des racines (ex. 'inscri' -> 'inscription')."""
    return any(mot.startswith(racine) for mot in texte_normalise.split() for racine in racines)


def contient_mot_domaine(texte_normalise):
    return any(mot in MOTS_DOMAINE for mot in texte_normalise.split())


def detecter_intention(message):
    """
    Renvoie une intention parmi :
    'vide', 'reinitialisation', 'orientation', 'politesse', 'secretariat', 'salutation',
    'merci', 'question', 'hors_sujet'.
    L'ordre des tests compte : les cas les plus précis passent en premier.
    """
    texte = analyser(message)
    if not texte:
        return "vide"
    if contient_expression(texte, INTENTIONS_PRIORITAIRES["reinitialisation"]):
        return "reinitialisation"
    if contient_expression(texte, INTENTIONS_PRIORITAIRES["orientation"]):
        return "orientation"
    if contient_expression(texte, FORMULES_POLITESSE) and tous_mots_politesse(texte):
        return "politesse"
    if contient_racine(texte, RACINES_SECRETARIAT):
        return "secretariat"
    mots = texte.split()
    if len(mots) <= 4 and any(m in SALUTATIONS for m in mots) and not contient_mot_domaine(texte):
        return "salutation"
    if any(m in REMERCIEMENTS for m in mots) and not contient_mot_domaine(texte):
        return "merci"
    if contient_mot_domaine(texte):
        return "question"
    return "hors_sujet"


def detecter_filieres(message, filieres):
    """Renvoie les filières (issues de l'index) explicitement citées dans le message."""
    texte = normaliser(message)
    trouvees = []
    for filiere in filieres:
        if re.search(r"\b" + re.escape(normaliser(filiere)) + r"\b", texte):
            trouvees.append(filiere)
    return trouvees
