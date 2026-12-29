"""
Non-régression du classificateur d'intention sur le jeu étiqueté (tests/donnees/jeu_intentions.csv).
Seuil de 90 % : ce test empêche de dégrader le classificateur. Il ne prouve pas la qualité sur
des messages réels : ajoutez vos propres messages dans le CSV et lancez scripts/evaluer_intentions.py.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import evaluer_intentions  # noqa: E402


class TestIntentions(unittest.TestCase):

    def test_precision_sur_jeu_etiquete(self):
        precision = evaluer_intentions.afficher(evaluer_intentions.DEFAUT)
        self.assertGreaterEqual(precision, 0.90)

    def test_secretariat_sans_recherche(self):
        from unittest import mock
        from src import assistant, rag
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("Comment je m'inscris à la CMC ?", assistant.nouvel_etat())
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "secretariat")
        self.assertIn("secrétariat", r["texte"])


if __name__ == "__main__":
    unittest.main()
