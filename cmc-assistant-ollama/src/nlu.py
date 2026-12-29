"""
NLU par règles et lexique (sans TensorFlow, sans modèle entraîné).

Ce module répond à trois questions simples :
1. Quelle est l'intention du message ? (salutation, merci, orientation, question, hors sujet...)
2. Quelles filières sont citées ?
3. L'utilisateur veut-il passer une question du dialogue ?

Les listes de mots sont volontairement courtes et lisibles.
"""
import re

from src.texte import sans_accent

INTENTIONS_PRIORITAIRES = {
    "reinitialisation": ["reinitialiser", "recommencer", "nouvelle conversation", "effacer la conversation"],
    "orientation": ["conseille", "conseiller", "orienter", "orientation", "me correspond",
                    "correspondre", "quelle formation pour moi", "quel metier pour moi",
                    "je suis interesse", "je suis interessee", "mon profil"],
}

SALUTATIONS = {"bonjour", "bonsoir", "salut", "hello", "coucou", "hey", "salam"}
REMERCIEMENTS = {"merci"}

# Mots du domaine CMC : si aucun n'apparaît, la question est hors sujet
MOTS_DOMAINE = {
    "filieres", "poles", "metiers", "formation", "formations", "modules", "competences",
    "debouches", "programmes",
    "cmc", "tamesna", "pole", "filiere", "formation", "metier", "debouche", "competence",
    "module", "programme", "objectif", "presentation", "digital", "design", "developpement",
    "developpeur", "infrastructure", "intelligence", "artificielle", "ia", "reseau", "systeme",
    "cybersecurite", "cloud", "data", "analyst", "python", "mobile", "fullstack", "graphique",
    "ui", "ux", "ingenieur", "technicien", "programmation", "etudier", "apprendre", "cours",
    "enseigne", "enseignees", "enseignes", "etudes", "bourse", "frais", "inscription",
    "admission", "salaire", "duree", "diplome", "stage", "stages", "cmc",
}

PHRASES_PASSER = ["passer", "je passe", "passe", "je ne sais pas", "ne sais pas",
                  "sais pas", "pas de reponse", "aucune idee", "je ne sais plus"]


def normaliser(message):
    """Minuscules, sans accents, ponctuation retirée : 'Bonjour !' -> 'bonjour'."""
    return " ".join(re.findall(r"[a-z0-9]+", sans_accent(message)))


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


def contient_mot_domaine(texte_normalise):
    return any(mot in MOTS_DOMAINE for mot in texte_normalise.split())


def detecter_intention(message):
    """
    Renvoie une intention parmi :
    'vide', 'reinitialisation', 'salutation', 'merci', 'orientation',
    'question', 'hors_sujet'.
    L'ordre des tests compte : les cas les plus précis passent en premier.
    """
    texte = normaliser(message)
    if not texte:
        return "vide"
    if contient_expression(texte, INTENTIONS_PRIORITAIRES["reinitialisation"]):
        return "reinitialisation"
    if contient_expression(texte, INTENTIONS_PRIORITAIRES["orientation"]):
        return "orientation"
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
