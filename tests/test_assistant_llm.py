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

    def test_ca_va_sans_recherche(self):
        with mock.patch.object(rag, "rechercher") as recherche:
            r = assistant.traiter_message("cv", self.etat)
        recherche.assert_not_called()
        self.assertEqual(r["intention"], "politesse")
        self.assertIn("Je vais bien", r["texte"])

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


class TestGroq(unittest.TestCase):
    """Tests de l'intégration Groq avec des réponses simulées (aucun appel réel, aucune clé réelle)."""
    CLE_FACTICE = "gsk_TEST_NE_PAS_UTILISER_0000"

    def setUp(self):
        self.mode = mock.patch.object(config, "FOURNISSEUR_LLM", "groq")
        self.mode.start()
        self.env = mock.patch.dict("os.environ", {config.VARIABLE_CLE_API: self.CLE_FACTICE})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.mode.stop()

    @staticmethod
    def reponse_http(code, contenu=None, entetes=None):
        faux = mock.Mock(status_code=code, headers=entetes or {})
        faux.json.return_value = {"choices": [{"message": {"content": contenu or ""}}]}
        return faux

    def test_cle_absente_message_clair_sans_appel(self):
        with mock.patch.dict("os.environ", {}, clear=True), \
             mock.patch.object(llm.requests, "post") as post:
            ok, message = llm.verifier_llm()
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        post.assert_not_called()
        self.assertFalse(ok)
        self.assertIn("GROQ_API_KEY", message)
        self.assertIn("GROQ_API_KEY", str(contexte.exception))

    def test_verifier_llm_sans_appel_reseau(self):
        with mock.patch.object(llm.requests, "post") as post, \
             mock.patch.object(llm.requests, "get") as get:
            ok, _ = llm.verifier_llm()
        post.assert_not_called()
        get.assert_not_called()
        self.assertTrue(ok)

    def test_reponse_reussie(self):
        with mock.patch.object(llm.requests, "post", return_value=self.reponse_http(200, "Le pôle Design forme des graphistes.")):
            texte = llm.generer_reponse("Que forme le pôle Design ?", [PASSAGE_BON])
        self.assertEqual(texte, "Le pôle Design forme des graphistes.")

    def test_requete_bien_formee(self):
        with mock.patch.object(llm.requests, "post", return_value=self.reponse_http(200, "ok")) as post:
            llm.generer_reponse("Que forme le pôle Design ?", [PASSAGE_BON])
        corps = post.call_args.kwargs["json"]
        entetes = post.call_args.kwargs["headers"]
        self.assertEqual(post.call_args.args[0], config.URL_GROQ)
        self.assertEqual(corps["model"], config.MODELE_GROQ)
        self.assertEqual(entetes["Authorization"], "Bearer " + self.CLE_FACTICE)
        self.assertLessEqual(corps["max_completion_tokens"], 400)
        self.assertEqual(post.call_args.kwargs["timeout"], config.DELAI_LLM_SECONDES)

    def test_erreur_401(self):
        with mock.patch.object(llm.requests, "post", return_value=self.reponse_http(401)):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        self.assertIn("refusée", str(contexte.exception))

    def test_erreur_429_limite_gratuite(self):
        reponse = self.reponse_http(429, entetes={"retry-after": "12"})
        with mock.patch.object(llm.requests, "post", return_value=reponse):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        self.assertIn("Limite gratuite", str(contexte.exception))
        self.assertIn("12", str(contexte.exception))

    def test_timeout(self):
        import requests
        with mock.patch.object(llm.requests, "post", side_effect=requests.Timeout()):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        self.assertIn("délai", str(contexte.exception))

    def test_connexion_coupee(self):
        import requests
        with mock.patch.object(llm.requests, "post", side_effect=requests.ConnectionError()):
            with self.assertRaises(llm.ErreurLLM) as contexte:
                llm.generer_reponse("q", [PASSAGE_BON])
        self.assertIn("connexion", str(contexte.exception))

    def test_reponse_vide_ou_inattendue(self):
        faux = mock.Mock(status_code=200, headers={})
        faux.json.return_value = {"autre": "chose"}
        with mock.patch.object(llm.requests, "post", return_value=faux):
            with self.assertRaises(llm.ErreurLLM):
                llm.generer_reponse("q", [PASSAGE_BON])

    def test_la_cle_n_apparait_jamais_dans_les_messages(self):
        import requests
        messages = []
        for effet in [requests.Timeout(), requests.ConnectionError()]:
            with mock.patch.object(llm.requests, "post", side_effect=effet):
                try:
                    llm.generer_reponse("q", [PASSAGE_BON])
                except llm.ErreurLLM as erreur:
                    messages.append(str(erreur))
        for code in [401, 429, 500]:
            with mock.patch.object(llm.requests, "post", return_value=self.reponse_http(code)):
                try:
                    llm.generer_reponse("q", [PASSAGE_BON])
                except llm.ErreurLLM as erreur:
                    messages.append(str(erreur))
        self.assertTrue(messages)
        for m in messages:
            self.assertNotIn(self.CLE_FACTICE, m)
            self.assertNotIn("gsk_", m)


def nouvel_etat():
    return assistant.nouvel_etat()


class TestOllama(unittest.TestCase):
    def setUp(self):
        mode = mock.patch.object(config, "FOURNISSEUR_LLM", "ollama")
        mode.start()
        self.addCleanup(mode.stop)


    def test_ollama_arrete(self):
        import requests
        with mock.patch.object(llm.requests, "get", side_effect=requests.ConnectionError()):
            ok, message = llm.verifier_llm()
        self.assertFalse(ok)
        self.assertIn("pas démarré", message)

    def test_modele_non_installe(self):
        faux = mock.Mock(status_code=200)
        faux.json.return_value = {"models": [{"name": "autre:latest"}]}
        with mock.patch.object(llm.requests, "get", return_value=faux):
            ok, message = llm.verifier_llm()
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
