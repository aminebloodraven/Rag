"""Tests du NLU (intentions, filières, passer) et du dialogue d'orientation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import dialogue, nlu  # noqa: E402


class TestNlu(unittest.TestCase):

    def test_salutation(self):
        self.assertEqual(nlu.detecter_intention("Bonjour !"), "salutation")

    def test_merci(self):
        self.assertEqual(nlu.detecter_intention("merci beaucoup"), "merci")

    def test_hors_sujet(self):
        for question in ["Quelle est la recette de la pizza margherita ?",
                         "Quel temps fera-t-il demain à Paris ?",
                         "Qui a remporté la Coupe du monde de football en 2018 ?",
                         "Comment réparer une chambre à air de vélo ?",
                         "Quel est le meilleur film de science-fiction de tous les temps ?"]:
            self.assertEqual(nlu.detecter_intention(question), "hors_sujet", question)

    def test_questions_cmc(self):
        for question in ["Que forme le pôle Design ?", "Que fait un Data Analyst ?",
                         "Quels métiers pour la cybersécurité ?"]:
            self.assertEqual(nlu.detecter_intention(question), "question", question)

    def test_bourses_sont_du_secretariat(self):
        self.assertEqual(nlu.detecter_intention("Y a-t-il des bourses d'études à la CMC ?"), "secretariat")

    def test_orientation(self):
        self.assertEqual(nlu.detecter_intention("Peux-tu me conseiller une formation ?"), "orientation")
        self.assertEqual(nlu.detecter_intention("Je suis intéressé par la programmation et la data"), "orientation")

    def test_abreviations_et_fautes(self):
        for message in ["bjr", "slt", "Bonjuor", "bonjoru"]:
            self.assertEqual(nlu.detecter_intention(message), "salutation", message)
        for message in ["mrc", "merci bcp"]:
            self.assertEqual(nlu.detecter_intention(message), "merci", message)

    def test_politesse_ca_va(self):
        for message in ["cv", "ca va", "Ça va ?", "comment ça va"]:
            self.assertEqual(nlu.detecter_intention(message), "politesse", message)

    def test_cv_avec_autre_mot_n_est_pas_une_politesse(self):
        self.assertNotEqual(nlu.detecter_intention("cv formation"), "politesse")
        self.assertEqual(nlu.detecter_intention("cv design"), "question")

    def test_fautes_ne_changent_pas_les_hors_sujet(self):
        for message in ["Quelle est la recette de la pizza margherita ?",
                        "Quel temps fera-t-il demain à Paris ?",
                        "Qui a remporté la Coupe du monde de football en 2018 ?",
                        "Comment réparer une chambre à air de vélo ?"]:
            self.assertEqual(nlu.detecter_intention(message), "hors_sujet", message)

    def test_reinitialisation(self):
        self.assertEqual(nlu.detecter_intention("réinitialiser"), "reinitialisation")

    def test_message_vide(self):
        self.assertEqual(nlu.detecter_intention("   "), "vide")

    def test_detection_filieres(self):
        filieres = ["Développement Mobile", "Intelligence Artificielle", "UI/UX Design"]
        self.assertEqual(nlu.detecter_filieres("Quels débouchés en intelligence artificielle ?", filieres),
                         ["Intelligence Artificielle"])
        self.assertEqual(nlu.detecter_filieres("Quelle est la filière UI/UX Design ?", filieres),
                         ["UI/UX Design"])

    def test_passer(self):
        for texte in ["passer", "Je passe", "je ne sais pas", "Je ne sais pas trop"]:
            self.assertTrue(nlu.est_passer(texte), texte)
        self.assertFalse(nlu.est_passer("Je veux programmer"))


class TestDialogue(unittest.TestCase):

    def test_quatre_questions_dans_l_ordre(self):
        dial = dialogue.nouveau_dialogue()
        dialogue.demarrer(dial)
        self.assertIn("domaine", dialogue.question_courante(dial).lower())
        self.assertFalse(dialogue.enregistrer_reponse(dial, "programmation"))
        self.assertIn("compétences", dialogue.question_courante(dial).lower())
        self.assertFalse(dialogue.enregistrer_reponse(dial, "bases en Python"))
        self.assertIn("niveau", dialogue.question_courante(dial).lower())
        self.assertFalse(dialogue.enregistrer_reponse(dial, "bac"))
        self.assertIn("objectif", dialogue.question_courante(dial).lower())
        self.assertTrue(dialogue.enregistrer_reponse(dial, "emploi rapide"))

    def test_passer_une_question(self):
        dial = dialogue.nouveau_dialogue()
        dialogue.demarrer(dial)
        dialogue.enregistrer_reponse(dial, "passer")
        self.assertIsNone(dial["reponses"]["interet"])
        self.assertEqual(dial["position"], 1)

    def test_limites_signalees(self):
        dial = dialogue.nouveau_dialogue()
        dialogue.demarrer(dial)
        dialogue.enregistrer_reponse(dial, "réseaux")
        for _ in range(3):
            dialogue.enregistrer_reponse(dial, "je ne sais pas")
        texte = dialogue.limites(dial)
        self.assertIn("compétences", texte)
        self.assertIn("niveau d'études", texte)
        self.assertNotIn("domaine d'intérêt", texte)

    def test_requete_vide_si_rien_indique(self):
        dial = dialogue.nouveau_dialogue()
        dialogue.demarrer(dial)
        for _ in range(4):
            dialogue.enregistrer_reponse(dial, "passer")
        self.assertIsNone(dialogue.texte_recherche(dial))

    def test_requete_contient_seulement_les_reponses_donnees(self):
        dial = dialogue.nouveau_dialogue()
        dialogue.demarrer(dial)
        dialogue.enregistrer_reponse(dial, "données")
        dialogue.enregistrer_reponse(dial, "passer")
        dialogue.enregistrer_reponse(dial, "bac+2")
        dialogue.enregistrer_reponse(dial, "passer")
        requete = dialogue.texte_recherche(dial)
        self.assertIn("données", requete)
        self.assertNotIn("objectif :", requete)


if __name__ == "__main__":
    unittest.main()
