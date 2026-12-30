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


class TestModes(unittest.TestCase):
    """Mode 0 (local) et mode 1 (API) avec des réponses simulées : aucun appel réel."""
    CLE = "cle_FACTICE_0000"

    def api(self, fournisseur="groq", **kw):
        return llm.Reglages(mode=1, fournisseur=fournisseur, modele="m", cle=self.CLE, **kw)

    @staticmethod
    def http(data, code=200, entetes=None):
        faux = mock.Mock(status_code=code, headers=entetes or {})
        faux.json.return_value = data
        return faux

    OPENAI = {"choices": [{"message": {"content": "ok"}}]}

    def appeler(self, reglages, data):
        with mock.patch.object(llm.requests, "post", return_value=self.http(data)) as post:
            texte = llm.generer_reponse("q", [PASSAGE_BON], reglages)
        return texte, post.call_args

    def test_mode_0_appelle_ollama_sans_cle(self):
        texte, appel = self.appeler(llm.Reglages(mode=0, modele="m"), {"message": {"content": "ok"}})
        self.assertEqual(texte, "ok")
        self.assertEqual(appel.args[0], config.URL_OLLAMA + "/api/chat")
        self.assertNotIn("headers", appel.kwargs)

    def test_chaque_fournisseur_compatible_openai(self):
        for nom, infos in config.FOURNISSEURS.items():
            if infos["format"] != "openai" or nom == "autre":
                continue
            _, appel = self.appeler(self.api(nom), self.OPENAI)
            self.assertEqual(appel.args[0], infos["url"] + "/chat/completions")
            self.assertEqual(appel.kwargs["headers"]["Authorization"], "Bearer " + self.CLE)
            self.assertFalse(appel.kwargs["allow_redirects"])

    def test_format_anthropic(self):
        texte, appel = self.appeler(self.api("anthropic"),
                                    {"content": [{"type": "text", "text": "bonjour"}]})
        self.assertEqual(texte, "bonjour")
        self.assertTrue(appel.args[0].endswith("/messages"))
        self.assertEqual(appel.kwargs["headers"]["x-api-key"], self.CLE)
        self.assertIn("system", appel.kwargs["json"])

    def test_url_personnalisee(self):
        _, appel = self.appeler(self.api("autre", url="https://exemple.test/v1/"), self.OPENAI)
        self.assertEqual(appel.args[0], "https://exemple.test/v1/chat/completions")

    def test_cle_absente_aucun_appel(self):
        with mock.patch.object(llm.requests, "post") as post:
            with self.assertRaises(llm.ErreurLLM):
                llm.generer_reponse("q", [PASSAGE_BON], llm.Reglages(mode=1, modele="m"))
        post.assert_not_called()

    def test_erreurs_claires_sans_la_cle(self):
        import requests
        effets = [requests.Timeout(), requests.ConnectionError()]
        effets += [self.http({}, code) for code in (400, 401, 404, 429, 500)]
        effets.append(self.http({"autre": 1}))
        for effet in effets:
            cible = ({"side_effect": effet} if isinstance(effet, Exception)
                     else {"return_value": effet})
            with mock.patch.object(llm.requests, "post", **cible):
                with self.assertRaises(llm.ErreurLLM) as contexte:
                    llm.generer_reponse("q", [PASSAGE_BON], self.api())
            self.assertNotIn(self.CLE, str(contexte.exception))

    def test_la_cle_n_apparait_pas_dans_les_reglages_affiches(self):
        self.assertNotIn(self.CLE, repr(self.api()))

    def test_liste_des_modeles(self):
        data = {"data": [{"id": "models/b"}, {"id": "a"}]}
        with mock.patch.object(llm.requests, "get", return_value=self.http(data)):
            self.assertEqual(llm.lister_modeles(self.api("gemini")), ["a", "b"])


class TestRechercheHybride(unittest.TestCase):

    def test_mot_exact_remonte_et_meilleur_semantique_reste_en_tete(self):
        base = {"pole_origine": "", "filiere": ""}
        candidats = [dict(base, texte=f"texte général {i}") for i in range(20)]
        candidats[18]["texte"] = "La cybersécurité protège les réseaux."
        resultat = rag.fusionner("métiers en cybersécurité", candidats, 3)
        self.assertIs(resultat[0], candidats[0])
        self.assertIn(candidats[18], resultat)


class TestQuestionsDeSuivi(unittest.TestCase):

    def test_la_filiere_precedente_est_reprise(self):
        etat = assistant.nouvel_etat()
        with mock.patch.object(assistant, "_filieres_disponibles", return_value=["Développement Mobile"]):
            assistant.completer_question("Parle-moi du Développement Mobile", etat)
            question = assistant.completer_question("Et ses débouchés ?", etat)
        self.assertIn("Développement Mobile", question)


def nouvel_etat():
    return assistant.nouvel_etat()


if __name__ == "__main__":
    unittest.main()
