"""
Tests avec le VRAI modèle d'embeddings et l'index ChromaDB.
Nécessite : indexation faite (scripts/index_documents.py) et modèle téléchargé.
Si le modèle ou l'index est indisponible, les tests sont IGNORÉS (et le signalent) : ils ne réussissent pas à tort.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import rag  # noqa: E402

CAS_POLES_ET_PAGES = [
    # (question, filière attendue, page attendue ou None)
    ("Quelles compétences sont développées en filière Développement Mobile ?", "Développement Mobile", 2),
    ("Quels modules compose le programme de Développement Fullstack ?", "Développement Fullstack", 3),
    ("Quelles compétences sont enseignées en Réseaux et Systèmes ?", "Réseaux et Systèmes", None),
    ("Que forme la filière Design Graphique ?", "Design Graphique", None),
    ("Quels sont les débouchés de la filière Intelligence Artificielle ?", "Intelligence Artificielle", None),
    ("Que forme le pôle Infrastructure Digitale ?", None, None),
]

CAS_ABSENTS = [
    "Quel est le salaire moyen d'un développeur mobile ?",
    "Quelle est la durée de la formation Design Graphique ?",
    "Y a-t-il des bourses d'études à la CMC ?",
    "Quels sont les frais d'inscription en Réseaux et Systèmes ?",
    "Quelles sont les conditions d'admission en Intelligence Artificielle ?",
]


def _modele_disponible():
    try:
        rag.charger_modele_embedding()
        rag.ouvrir_collection()
        return True, ""
    except Exception as erreur:
        return False, str(erreur)


DISPONIBLE, RAISON = _modele_disponible()


@unittest.skipUnless(DISPONIBLE, f"Test réel non exécuté : {RAISON}")
class TestRechercheReelle(unittest.TestCase):

    def test_filiere_et_page_trouvees(self):
        for question, filiere, page in CAS_POLES_ET_PAGES:
            passages = rag.rechercher(question)
            meilleur = passages[0]
            if filiere:
                self.assertEqual(meilleur["filiere"], filiere, question)
            if page:
                self.assertEqual(meilleur["page"], page, question)
            self.assertEqual(meilleur["pole"], config.POLE_UNIQUE)

    def test_questions_absentes_sous_seuil_ou_bloquees(self):
        """Une question absente doit être refusée : similarité sous le seuil OU termes manquants."""
        for question in CAS_ABSENTS:
            passages = rag.rechercher(question)
            sous_seuil = passages[0]["similarite"] < config.SEUIL_SIMILARITE
            bloquee = bool(rag.termes_absents(question, passages))
            self.assertTrue(sous_seuil or bloquee, f"réponse acceptée à tort : {question}")


if __name__ == "__main__":
    unittest.main()
