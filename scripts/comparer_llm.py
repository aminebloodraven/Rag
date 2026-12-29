"""
Comparaison du temps d'exécution : LLM LOCAL (Ollama) contre API EN LIGNE (Groq).

- Mesure avec la bibliothèque standard `time` (time.perf_counter, précision de la microseconde).
- Le MÊME contexte (passages retrouvés par le RAG) est envoyé aux deux modèles : comparaison équitable.
- Résultats : fichier resultats_comparaison_llm.csv + résumé affiché (moyenne, médiane, min, max).

Prérequis : index créé (LANCER.bat une fois), Ollama lancé avec le modèle installé,
et la variable GROQ_API_KEY définie (sinon seule la partie Ollama est mesurée).

Usage (depuis le dossier du projet) :
    .venv\\Scripts\\python.exe scripts\\comparer_llm.py
"""
import csv
import os
import statistics
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import llm, rag  # noqa: E402

FICHIER_CSV = Path(__file__).resolve().parent.parent / "resultats_comparaison_llm.csv"
URL_OLLAMA = "http://localhost:11434/api/chat"
MODELE_OLLAMA = "qwen2.5:3b-instruct-q4_K_M"
PAUSE_ENTRE_APPELS_GROQ = 7        # secondes : reste sous la limite gratuite de 10 requêtes/minute
DELAI_MAX_SECONDES = 300

QUESTIONS = [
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
]


def appel_ollama(messages):
    """Renvoie (texte, durée en s, nombre de tokens générés)."""
    corps = {"model": MODELE_OLLAMA, "messages": messages, "stream": False,
             "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": config.MAX_TOKENS_REPONSE}}
    debut = time.perf_counter()
    reponse = requests.post(URL_OLLAMA, json=corps, timeout=DELAI_MAX_SECONDES)
    duree = time.perf_counter() - debut
    reponse.raise_for_status()
    donnees = reponse.json()
    return donnees["message"]["content"].strip(), duree, donnees.get("eval_count", "")


def appel_groq(messages):
    """Renvoie (texte, durée en s, nombre de tokens générés). La clé n'est jamais affichée."""
    cle = llm.lire_cle_api()
    corps = {"model": config.MODELE_GROQ, "messages": messages, "temperature": 0.1,
             "max_completion_tokens": config.MAX_TOKENS_REPONSE, "reasoning_effort": "low"}
    entetes = {"Authorization": f"Bearer {cle}", "Content-Type": "application/json"}
    debut = time.perf_counter()
    reponse = requests.post(config.URL_GROQ, json=corps, headers=entetes, timeout=DELAI_MAX_SECONDES)
    duree = time.perf_counter() - debut
    if reponse.status_code != 200:
        raise RuntimeError(f"Groq a répondu avec le code HTTP {reponse.status_code}")
    donnees = reponse.json()
    texte = donnees["choices"][0]["message"]["content"] or ""
    return texte.strip(), duree, donnees.get("usage", {}).get("completion_tokens", "")


def message_erreur(erreur, cle):
    """Message d'erreur sans la clé, même si elle apparaissait dans le texte de l'erreur."""
    texte = f"{type(erreur).__name__}: {erreur}"
    return texte.replace(cle, "***") if cle else texte


def mesurer():
    cle = llm.lire_cle_api()
    if not cle:
        print("ATTENTION : GROQ_API_KEY absente, seule la partie Ollama sera mesurée.\n")

    try:
        contextes = [(q, rag.rechercher(q)) for q in QUESTIONS]
    except (rag.ErreurIndex, rag.ErreurEmbedding) as erreur:
        print(f"Impossible de préparer le contexte : {erreur}")
        return None

    fournisseurs = [("Ollama (local)", appel_ollama)]
    if cle:
        fournisseurs.append(("Groq (API)", appel_groq))

    lignes = []
    for question, passages in contextes:
        messages = llm.construire_messages(question, passages)
        for nom, fonction in fournisseurs:
            try:
                texte, duree, tokens = fonction(messages)
                erreur = ""
            except Exception as exc:               # on mesure les échecs aussi
                texte, duree, tokens = "", None, ""
                erreur = message_erreur(exc, cle)
            lignes.append({
                "question": question, "fournisseur": nom,
                "temps_secondes": round(duree, 3) if duree is not None else "",
                "tokens_generes": tokens, "erreur": erreur,
                "debut_reponse": texte[:120],
            })
            print(f"{nom:16s} {duree if duree is not None else 'ECHEC':>8} s  | {question[:55]}")
            if nom.startswith("Groq"):
                time.sleep(PAUSE_ENTRE_APPELS_GROQ)

    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0].keys()), delimiter=";")
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    return lignes


def resumer(lignes):
    print("\n" + "=" * 60 + "\nRÉSUMÉ DES TEMPS (secondes)\n" + "=" * 60)
    for nom in sorted({l["fournisseur"] for l in lignes}):
        ok = [l["temps_secondes"] for l in lignes if l["fournisseur"] == nom and l["temps_secondes"] != ""]
        echecs = sum(1 for l in lignes if l["fournisseur"] == nom and l["erreur"])
        if not ok:
            print(f"{nom}: aucune mesure réussie ({echecs} échec(s))")
            continue
        print(f"{nom}: {len(ok)} réussies, {echecs} échec(s) | moyenne {statistics.mean(ok):.2f} | "
              f"médiane {statistics.median(ok):.2f} | min {min(ok):.2f} | max {max(ok):.2f}")
    print(f"\nDétail enregistré dans : {FICHIER_CSV.name}")
    print("Note : le PREMIER appel Ollama charge le modèle en mémoire et est plus lent ;"
          " regardez aussi la médiane.")


if __name__ == "__main__":
    resultat = mesurer()
    if resultat:
        resumer(resultat)
