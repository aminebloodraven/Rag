"""
Mesure le classificateur d'intention sur un jeu de messages étiquetés.

Usage (depuis le dossier du projet) :
    python scripts/evaluer_intentions.py
    python scripts/evaluer_intentions.py mon_fichier.csv

Format CSV : message;intention (séparateur point-virgule, première ligne = en-tête).
Pour une mesure honnête, ajoutez VOS propres messages : le jeu fourni a été écrit
par le développeur qui a aussi écrit les règles, donc il est optimiste.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import nlu  # noqa: E402

DEFAUT = Path(__file__).resolve().parent.parent / "tests" / "donnees" / "jeu_intentions.csv"


def evaluer(fichier):
    with open(fichier, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f, delimiter=";"))
    erreurs, justes = [], 0
    matrice = Counter()
    par_classe = defaultdict(lambda: {"vp": 0, "fp": 0, "fn": 0})
    for ligne in lignes:
        attendue, predite = ligne["intention"], nlu.detecter_intention(ligne["message"])
        matrice[(attendue, predite)] += 1
        if attendue == predite:
            justes += 1
            par_classe[attendue]["vp"] += 1
        else:
            erreurs.append((ligne["message"], attendue, predite))
            par_classe[predite]["fp"] += 1
            par_classe[attendue]["fn"] += 1
    return lignes, justes, erreurs, par_classe


def afficher(fichier):
    lignes, justes, erreurs, par_classe = evaluer(fichier)
    print(f"Jeu : {fichier.name} | {len(lignes)} messages")
    print(f"Précision globale : {justes}/{len(lignes)} = {justes / len(lignes):.1%}\n")
    print(f"{'intention':16s} {'précision':>10s} {'rappel':>8s}")
    for classe in sorted(par_classe):
        c = par_classe[classe]
        precision = c["vp"] / (c["vp"] + c["fp"]) if c["vp"] + c["fp"] else 0
        rappel = c["vp"] / (c["vp"] + c["fn"]) if c["vp"] + c["fn"] else 0
        print(f"{classe:16s} {precision:>10.0%} {rappel:>8.0%}")
    if erreurs:
        print("\nErreurs :")
        for message, attendue, predite in erreurs:
            print(f"  - « {message} » : attendu {attendue}, obtenu {predite}")
    return justes / len(lignes)


if __name__ == "__main__":
    afficher(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAUT)
