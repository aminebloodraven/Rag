"""Tests de l'indexation : pôles, filières, pages PDF, sections, exclusion."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import rag  # noqa: E402


class TestIndexation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.passages = rag.construire_passages()

    def test_nombre_de_passages(self):
        self.assertEqual(len(self.passages), 86)

    def test_test_long_exclu_mais_fichier_conserve(self):
        self.assertFalse(any(p["fichier"] == "test_long.txt" for p in self.passages))
        self.assertTrue((config.DOSSIER_DATA / "test_long.txt").exists())

    def test_pole_unique_pour_tous_les_passages(self):
        self.assertEqual({p["pole"] for p in self.passages}, {config.POLE_UNIQUE})

    def test_pole_d_origine_conserve(self):
        origines = {p["pole_origine"] for p in self.passages}
        self.assertEqual(origines, {"Développement Digital", "Design",
                                    "Infrastructure Digitale", "Intelligence Artificielle"})

    def test_filieres_reelles(self):
        filieres = {p["filiere"] for p in self.passages if p["filiere"]}
        for attendue in ["Développement Mobile", "Développement Fullstack", "Design Graphique",
                         "Réseaux et Systèmes", "Intelligence Artificielle", "UI/UX Design"]:
            self.assertIn(attendue, filieres)

    def test_pages_pdf_reelles(self):
        pages = {p["page"] for p in self.passages if p["fichier"].endswith(".pdf")}
        self.assertEqual(pages, {1, 2, 3})

    def test_pas_de_page_pour_les_autres_formats(self):
        for p in self.passages:
            if not p["fichier"].endswith(".pdf"):
                self.assertEqual(p["page"], -1)

    def test_pages_pdf_coherentes_avec_le_contenu(self):
        """Mobile : page 2 ; Fullstack : page 3 ; présentation du pôle : page 1."""
        def pages_de(filiere):
            return {p["page"] for p in self.passages if p["filiere"] == filiere}
        self.assertEqual(pages_de("Développement Mobile"), {2})
        self.assertEqual(pages_de("Développement Fullstack"), {3})

    def test_sections_renseignees_pour_chaque_format(self):
        for suffixe in [".docx", ".json", ".txt", ".pdf"]:
            sections = [p["section"] for p in self.passages if p["fichier"].endswith(suffixe)]
            self.assertTrue(sections and all(sections), f"section vide pour {suffixe}")

    def test_texte_embedding_contient_prefixe_passage(self):
        for p in self.passages[:5]:
            self.assertTrue(rag.texte_pour_embedding(p).startswith("passage: "))

    def test_sigles_conserves(self):
        self.assertIn("UI/UX Design", {p["filiere"] for p in self.passages})


if __name__ == "__main__":
    unittest.main()
