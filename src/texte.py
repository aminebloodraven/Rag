"""
Outils de texte communs à tout le projet.
"""
import unicodedata

# Sigles qui doivent rester en majuscules dans l'affichage
SIGLES = {"UI", "UX", "IA", "SOC"}


def sans_accent(texte):
    """'Développement' -> 'developpement' : minuscules, sans accents."""
    decompose = unicodedata.normalize("NFD", texte)
    return "".join(c for c in decompose if unicodedata.category(c) != "Mn").lower()


def nom_propre(texte):
    """
    Remet en forme un nom écrit tout en majuscules :
    'DÉVELOPPEMENT DIGITAL' -> 'Développement Digital'.
    Un nom déjà écrit normalement (ex. 'UI/UX Design') est gardé tel quel.
    """
    texte = texte.strip()
    if not texte.isupper():
        return texte
    mots = []
    for mot in texte.split():
        if "/" in mot or mot in SIGLES:
            mots.append(mot)
        else:
            mots.append(mot.capitalize())
    return " ".join(mots)
