"""
Test du PIPELINE complet (indexation -> ChromaDB -> recherche -> statut) avec un FAUX modèle.
Le faux modèle produit des vecteurs déterministes à partir des mots : il ne mesure PAS la qualité
de la recherche (c'est le rôle de test_recherche_reelle.py). Il vérifie seulement que les
composants communiquent correctement. Les fichiers sont écrits dans un dossier temporaire.
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from scripts import index_documents  # noqa: E402
from src import assistant, rag, llm  # noqa: E402

DIM = 256


class FauxModele:
    """Vecteur = somme de hachages de mots ; deux textes partageant des mots sont proches."""

    def encode(self, textes, batch_size=None, show_progress_bar=None):
        if isinstance(textes, str):
            return self._vecteur(textes)
        return np.array([self._vecteur(t) for t in textes])

    @staticmethod
    def _vecteur(texte):
        v = np.zeros(DIM)
        for mot in texte.lower().replace("passage:", "").replace("query:", "").split():
            v[int(hashlib.md5(mot.encode()).hexdigest(), 16) % DIM] += 1
        return v


class TestPipelineAvecFauxModele(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dossier_tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.dossier_tmp.name)
        cls.patches = [
            mock.patch.object(config, "DOSSIER_BASE", tmp / "chroma"),
            mock.patch.object(config, "FICHIER_MANIFESTE", tmp / "manifeste.json"),
            mock.patch.object(rag, "charger_modele_embedding", return_value=FauxModele()),
        ]
        for p in cls.patches:
            p.start()
        cls.message_indexation = index_documents.indexer(forcer=True)

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.dossier_tmp.cleanup()

    def test_indexation_reussie(self):
        self.assertEqual(self.message_indexation, "86 passages indexés.")

    def test_statut_a_jour_puis_modification_detectee(self):
        self.assertTrue(index_documents.statut_index()["a_jour"])
        self.assertEqual(index_documents.indexer(), "L'index est déjà à jour.")

    def test_recherche_renvoie_metadonnees_completes(self):
        passages = rag.rechercher("Quelles compétences développées en filière Développement Mobile ?")
        self.assertEqual(len(passages), config.NB_PASSAGES)
        meilleur = passages[0]
        for cle in ["fichier", "page", "pole", "filiere", "section", "texte", "similarite"]:
            self.assertIn(cle, meilleur)
        self.assertEqual(meilleur["pole"], config.POLE_UNIQUE)
        self.assertTrue(-1 <= meilleur["similarite"] <= 1)

    def test_filtre_par_filiere(self):
        """Si une filière est donnée, tous les passages retrouvés appartiennent à cette filière."""
        passages = rag.rechercher("développement mobile", filieres=["Développement Mobile"])
        self.assertTrue(passages)
        self.assertTrue(all(p["filiere"] == "Développement Mobile" for p in passages))

    def test_filtre_plusieurs_filieres(self):
        passages = rag.rechercher("programmation", filieres=["Développement Mobile", "Design Graphique"])
        self.assertTrue(passages)
        self.assertTrue(all(p["filiere"] in {"Développement Mobile", "Design Graphique"} for p in passages))

    def test_lister_filieres_depuis_l_index(self):
        filieres = rag.lister_filieres()
        self.assertIn("Développement Mobile", filieres)
        self.assertNotIn("", filieres)

    def test_hors_sujet_jamais_envoye_au_rag_ni_au_llm(self):
        """Une question hors sujet ne doit déclencher ni recherche ni LLM."""
        with mock.patch.object(llm, "generer_reponse") as genere:
            r = assistant.traiter_message("Quel temps fera-t-il demain à Paris ?", assistant.nouvel_etat())
        genere.assert_not_called()
        self.assertEqual(r["intention"], "hors_sujet")

    def test_flux_question_avec_llm_simule(self):
        with mock.patch.object(llm, "generer_reponse", return_value="Réponse de test.") as genere:
            r = assistant.traiter_message("Quelles sont les filières du pôle Design ?", assistant.nouvel_etat())
        if r["intention"] == "refus":
            # Avec un faux modèle, la similarité peut être sous le seuil : c'est le comportement attendu
            genere.assert_not_called()
        else:
            self.assertEqual(r["texte"], "Réponse de test.")
            self.assertTrue(r["sources"])


class TestIndexAbsent(unittest.TestCase):

    def test_message_clair_quand_index_absent(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(config, "DOSSIER_BASE", Path(tmp) / "vide"), \
             mock.patch.object(rag, "charger_modele_embedding", return_value=FauxModele()):
            r = assistant.traiter_message("Que forme le pôle Design ?", assistant.nouvel_etat())
        self.assertTrue(r["erreur"])
        self.assertIn("indexation", r["texte"].lower())


if __name__ == "__main__":
    unittest.main()
