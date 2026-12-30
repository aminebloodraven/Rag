"""
Comparaison du temps de réponse : mode 0 (Ollama local) contre mode 1 (API Groq).
Le même contexte retrouvé par le RAG est envoyé aux deux. Résultats dans
resultats_comparaison_llm.csv. La partie API n'est mesurée que si GROQ_API_KEY est définie.

Usage : .venv\\Scripts\\python.exe scripts\\comparer_llm.py
"""
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import llm, rag  # noqa: E402

FICHIER_CSV = config.RACINE / "resultats_comparaison_llm.csv"
QUESTIONS = [
    "Quelles compétences sont développées en filière Développement Mobile ?",
    "Quels sont les débouchés de la filière Intelligence Artificielle ?",
    "Quelles sont les filières du pôle Design ?",
    "Que forme le pôle Infrastructure Digitale ?",
    "Que fait un Data Analyst ?",
]


def main():
    modes = [("Ollama (local)", llm.Reglages(modele=config.MODELE_LOCAL), 0)]
    cle = llm.cle_environnement("groq")
    if cle:
        reglages = llm.Reglages(mode=config.MODE_API, cle=cle,
                                modele=config.FOURNISSEURS["groq"]["modele"])
        modes.append(("Groq (API)", reglages, 7))   # pause : limite gratuite par minute
    lignes = []
    for question in QUESTIONS:
        passages = rag.rechercher(question)
        for nom, reglages, pause in modes:
            debut, erreur = time.perf_counter(), ""
            try:
                llm.generer_reponse(question, passages, reglages)
            except llm.ErreurLLM as exc:
                erreur = str(exc)
            duree = round(time.perf_counter() - debut, 3)
            lignes.append({"question": question, "modele": nom, "secondes": duree, "erreur": erreur})
            print(f"{nom:16s} {duree:8.2f} s  {'ECHEC' if erreur else ''} | {question[:55]}")
            time.sleep(pause)
    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    for nom, _, _ in modes:
        ok = [x["secondes"] for x in lignes if x["modele"] == nom and not x["erreur"]]
        print(f"{nom}: médiane {statistics.median(ok):.2f} s" if ok else f"{nom}: aucune mesure réussie")


if __name__ == "__main__":
    main()
