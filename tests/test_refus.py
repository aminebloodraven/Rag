"""
Tests du refus : le chatbot ne doit pas répondre quand les documents ne contiennent pas l'information.
Ces tests utilisent le corpus entier comme approximation des passages retrouvés (rapide, hors modèle).
Le test réel avec la recherche vectorielle est dans test_recherche_reelle.py.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import rag  # noqa: E402

QUESTIONS_DOCUMENTS = [
    "Quelles compétences sont développées en filière Développement Mobile ?",
    "Quels sont les débouchés de la filière Intelligence Artificielle ?",
    "Quelles sont les filières du pôle Design ?",
    "Quels modules compose le programme de Développement Fullstack ?",
    "Quelles compétences sont enseignées en Réseaux et Systèmes ?",
    "Que forme le pôle Infrastructure Digitale ?",
    "Que fait un Data Analyst ?",
    "Quels langages de programmation sont enseignés en intelligence artificielle ?",
    "Que forme la filière Design Graphique ?",
    "Quels métiers peut-on exercer après une formation en développement mobile ?",
    "Que forme le pôle Développement Digital ?",
    "Que forme le pôle Design ?",
]

QUESTIONS_ABSENTES = [
    "Quel est le salaire moyen d'un développeur mobile ?",
    "Quelle est la durée de la formation Design Graphique ?",
    "Y a-t-il des bourses d'études à la CMC ?",
    "Quels sont les frais d'inscription en Réseaux et Systèmes ?",
    "Quelles sont les conditions d'admission en Intelligence Artificielle ?",
]


class TestRefus(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.corpus = [{"texte": p["texte"]} for p in rag.construire_passages()]

    def test_questions_documentaires_non_bloquees(self):
        for question in QUESTIONS_DOCUMENTS:
            self.assertEqual(rag.termes_absents(question, self.corpus), [], question)

    def test_questions_absentes_bloquees(self):
        for question in QUESTIONS_ABSENTES:
            self.assertTrue(rag.termes_absents(question, self.corpus), question)

    def test_termes_manquants_nommes(self):
        absents = rag.termes_absents("Quel est le salaire moyen ?", self.corpus)
        self.assertIn("salaire", absents)


if __name__ == "__main__":
    unittest.main()
