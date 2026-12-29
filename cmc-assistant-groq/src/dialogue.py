"""
Dialogue d'orientation : 4 questions posées à l'utilisateur.

Les réponses viennent uniquement de l'utilisateur. Rien n'est déduit des documents.
Chaque question peut être passée ; le chatbot continue avec les informations disponibles
et signale les limites de sa recommandation.
"""
from src import nlu

QUESTIONS = [
    ("interet", "Quel domaine vous intéresse ? (par exemple : programmation, données, réseaux, design)"),
    ("competence", "Quelles compétences avez-vous déjà ? (par exemple : bases en informatique, dessin, mathématiques)"),
    ("niveau", "Quel est votre niveau d'études actuel ?"),
    ("objectif", "Quel est votre objectif ? (par exemple : trouver un emploi rapidement, poursuivre vos études)"),
]

NOMS_CHAMPS = {
    "interet": "domaine d'intérêt",
    "competence": "compétences",
    "niveau": "niveau d'études",
    "objectif": "objectif",
}


def nouveau_dialogue():
    return {"actif": False, "position": 0, "reponses": {}}


def demarrer(dialogue):
    """Démarre le dialogue et renvoie la première question."""
    dialogue.update({"actif": True, "position": 0, "reponses": {}})
    return question_courante(dialogue)


def question_courante(dialogue):
    return QUESTIONS[dialogue["position"]][1]


def enregistrer_reponse(dialogue, message):
    """
    Enregistre la réponse à la question en cours (None si l'utilisateur passe).
    Renvoie True quand les 4 questions ont été traitées.
    """
    champ = QUESTIONS[dialogue["position"]][0]
    dialogue["reponses"][champ] = None if nlu.est_passer(message) else message.strip()
    dialogue["position"] += 1
    return dialogue["position"] >= len(QUESTIONS)


def terminer(dialogue):
    dialogue["actif"] = False


def texte_recherche(dialogue):
    """
    Phrase envoyée au RAG pour l'orientation.
    Renvoie None si l'utilisateur n'a rien indiqué sur son intérêt ni ses compétences.
    """
    interet = dialogue["reponses"].get("interet")
    competence = dialogue["reponses"].get("competence")
    objectif = dialogue["reponses"].get("objectif")
    if not interet and not competence:
        return None
    morceaux = []
    if interet:
        morceaux.append(f"intérêt pour {interet}")
    if competence:
        morceaux.append(f"compétences : {competence}")
    if objectif:
        morceaux.append(f"objectif : {objectif}")
    return "Quelle formation de la CMC correspond à un profil " + ", ".join(morceaux) + " ?"


def limites(dialogue):
    """Liste claire des informations non fournies, à afficher avec la recommandation."""
    manquants = [NOMS_CHAMPS[c] for c, _ in QUESTIONS if not dialogue["reponses"].get(c)]
    if not manquants:
        return ""
    return ("Limites de cette recommandation : vous n'avez pas indiqué votre "
            + ", ".join(manquants) + ". Elle ne prend donc pas ces éléments en compte.")
