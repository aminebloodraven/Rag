"""
Tests de l'orchestration et des erreurs, sans modèle réel :
le RAG et Ollama sont remplacés par des fausses fonctions (mocks).
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import assistant, llm, rag  # noqa: E402
from src.rag import ErreurEmbedding, ErreurIndex  # noqa: E402

PASSAGE_BON = {"texte": "Le pôle Design forme des graphistes.", "fichier": "pole_design.docx",
               "page": -1, "pole": config.POLE_UNIQUE, "pole_origine": "Design",
               "filiere": "", "section": "Presentation Du Pole : Design", "similarite": 0.91}
PASSAGE_FAIBLE = dict(PASSAGE_BON, similarite=0.70)


class TestOrchestration(unittest.TestCase):

    def setUp(self):
        self.etat = assistant.nouvel_etat()

    def test_salutation_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("Bonjour", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "salutation")

    def test_hors_sujet_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("Quelle est la recette de la pizza ?", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "hors_sujet")

    def test_similarite_insuffisante_donne_refus(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_FAIBLE]), \
             mock.patch.object(llm, "generer_reponse") as genere:
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        genere.assert_not_called()
        self.assertEqual(r["texte"], config.PHRASE_REFUS)

    def test_termes_absents_donnent_refus_sans_llm(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse") as genere:
            r = assistant.traiter_message("Quel est le salaire moyen en design ?", self.etat)
        genere.assert_not_called()
        self.assertIn("salaire", r["texte"])

    def test_reponse_avec_sources(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value="Le pôle Design forme des graphistes."):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertEqual(r["texte"], "Le pôle Design forme des graphistes.")
        self.assertEqual(r["sources"][0]["fichier"], "pole_design.docx")
        self.assertIsNone(r["sources"][0]["page"])

    def test_refus_du_llm_repris_comme_refus(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value=config.PHRASE_REFUS):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertEqual(r["intention"], "refus")
        self.assertEqual(r["sources"], [])

    def test_index_absent_message_clair(self):
        with mock.patch.object(rag, "rechercher", side_effect=ErreurIndex("Index absent.")):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertTrue(r["erreur"])
        self.assertEqual(r["texte"], "Index absent.")

    def test_modele_embedding_indisponible_message_clair(self):
        with mock.patch.object(rag, "rechercher", side_effect=ErreurEmbedding("Modèle absent.")):
            r = assistant.traiter_message("Que forme le pôle Design ?", self.etat)
        self.assertTrue(r["erreur"])

    def test_orientation_complete_avec_limites(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", return_value="Le design peut convenir."):
            assistant.traiter_message("Peux-tu me conseiller une formation ?", self.etat)
            assistant.traiter_message("le design", self.etat)
            assistant.traiter_message("passer", self.etat)
            assistant.traiter_message("bac", self.etat)
            r = assistant.traiter_message("passer", self.etat)
        self.assertEqual(r["intention"], "orientation")
        self.assertIn("Limites de cette recommandation", r["texte"])
        self.assertFalse(self.etat["dialogue"]["actif"])

    def test_reinitialisation_pendant_dialogue(self):
        assistant.traiter_message("Peux-tu me conseiller ?", self.etat)
        r = assistant.traiter_message("réinitialiser", self.etat)
        self.assertEqual(r["intention"], "reinitialisation")
        self.assertFalse(self.etat["dialogue"]["actif"])


class TestOllama(unittest.TestCase):

    def test_ollama_arrete(self):
        import requests
        with mock.patch.object(llm.requests, "get", side_effect=requests.ConnectionError()):
            ok, message = llm.verifier_ollama()
        self.assertFalse(ok)
        self.assertIn("pas démarré", message)

    def test_modele_non_installe(self):
        faux = mock.Mock(status_code=200)
        faux.json.return_value = {"models": [{"name": "autre:latest"}]}
        with mock.patch.object(llm.requests, "get", return_value=faux):
            ok, message = llm.verifier_ollama()
        self.assertFalse(ok)
        self.assertIn("ollama pull", message)

    def test_generation_connexion_coupee_leve_erreur_claire(self):
        import requests
        with mock.patch.object(llm.requests, "post", side_effect=requests.ConnectionError()):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        self.assertIn("pas démarré", str(contexte.exception))

    def test_generation_sans_passage_refuse_sans_appeler_ollama(self):
        with mock.patch.object(llm.requests, "post") as post:
            with self.assertRaises(llm.ErreurLLM):
                llm.generer_reponse("q", [])
        post.assert_not_called()

    def test_erreur_llm_affichee_comme_erreur_sans_inventer(self):
        with mock.patch.object(rag, "rechercher", return_value=[PASSAGE_BON]), \
             mock.patch.object(llm, "generer_reponse", side_effect=llm.ErreurLLM("Ollama arrêté.")):
            r = assistant.traiter_message("Que forme le pôle Design ?", nouvel_etat())
        self.assertTrue(r["erreur"])
        self.assertEqual(r["texte"], "Ollama arrêté.")


def nouvel_etat():
    return assistant.nouvel_etat()


if __name__ == "__main__":
    unittest.main()
