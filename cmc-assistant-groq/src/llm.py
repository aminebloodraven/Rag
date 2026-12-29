"""
Génération de la réponse avec Groq API (Free Tier).

- La clé est lue dans la variable d'environnement GROQ_API_KEY. Elle n'est jamais
  écrite dans le code, ni affichée, ni journalisée.
- Le modèle ne reçoit que les passages retrouvés par le RAG.
- Toute erreur (clé absente, quota gratuit atteint, timeout, réseau) lève une
  ErreurLLM avec un message clair : aucune réponse n'est inventée.
"""
import os

import requests

import config


class ErreurLLM(Exception):
    """Le LLM ne peut pas répondre. Le message est destiné à l'utilisateur (sans clé)."""


SYSTEME = (
    "Tu es l'assistant de la CMC. Tu réponds en français. "
    "Tu réponds UNIQUEMENT à partir des extraits fournis. "
    "Si les extraits ne contiennent pas la réponse, réponds exactement : "
    f"« {config.PHRASE_REFUS} » "
    "N'invente rien et n'utilise aucune connaissance extérieure. "
    "Réponds de façon claire et concise."
)


def lire_cle_api():
    """Renvoie la clé Groq depuis l'environnement, ou une chaîne vide. Ne la journalise jamais."""
    return os.environ.get(config.VARIABLE_CLE_API, "").strip()


def verifier_llm():
    """
    Vérifie la configuration SANS appeler l'API (pour ne pas consommer le quota gratuit).
    Renvoie (ok, message). La validité réelle de la clé n'est connue qu'au premier appel.
    """
    if not lire_cle_api():
        return False, (f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                       "(voir README, section 2).")
    return True, f"Groq configuré (modèle {config.MODELE_LLM}). Clé présente."


def construire_messages(question, passages):
    extraits = []
    for i, p in enumerate(passages, start=1):
        source = p["fichier"] + (f", page {p['page']}" if p.get("page", -1) > 0 else "")
        extraits.append(f"[{i}] ({source}) {p['texte']}")
    contenu = "Extraits des documents CMC :\n" + "\n\n".join(extraits)
    contenu += f"\n\nQuestion : {question}"
    return [{"role": "system", "content": SYSTEME}, {"role": "user", "content": contenu}]


def _message_erreur_http(code, reponse):
    """Messages clairs pour les codes d'erreur de Groq. Le corps de la réponse n'est pas affiché."""
    if code == 401:
        return "Clé API refusée par Groq (invalide ou révoquée). Vérifiez GROQ_API_KEY."
    if code == 429:
        attente = reponse.headers.get("retry-after")
        precision = f" Réessayez dans environ {attente} seconde(s)." if attente else ""
        return ("Limite gratuite de Groq atteinte (requêtes ou tokens par minute ou par jour)."
                + precision + " Le quota quotidien se réinitialise chaque jour.")
    if code == 400:
        return "Groq a refusé la requête (modèle ou paramètre non supporté)."
    if code >= 500:
        return "Le service Groq est temporairement indisponible. Réessayez plus tard."
    return f"Groq a répondu avec une erreur (code {code})."


def generer_reponse(question, passages):
    """Renvoie le texte généré. Lève ErreurLLM en cas de problème."""
    if not passages:
        raise ErreurLLM(config.PHRASE_REFUS)
    cle = lire_cle_api()
    if not cle:
        raise ErreurLLM(f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                        "puis relancez l'application.")
    corps = {
        "model": config.MODELE_LLM,
        "messages": construire_messages(question, passages),
        "temperature": 0.1,
        "max_completion_tokens": config.MAX_TOKENS_REPONSE,
        "reasoning_effort": "low",
    }
    entetes = {"Authorization": f"Bearer {cle}", "Content-Type": "application/json"}
    try:
        reponse = requests.post(config.URL_GROQ, json=corps, headers=entetes,
                                timeout=config.DELAI_LLM_SECONDES)
    except requests.Timeout as erreur:
        raise ErreurLLM("Groq n'a pas répondu dans le délai prévu. Réessayez.") from erreur
    except requests.ConnectionError as erreur:
        raise ErreurLLM("Impossible de joindre Groq. Vérifiez la connexion internet.") from erreur
    except requests.RequestException as erreur:
        raise ErreurLLM("Erreur réseau lors de l'appel à Groq. Réessayez.") from erreur

    if reponse.status_code != 200:
        raise ErreurLLM(_message_erreur_http(reponse.status_code, reponse))
    try:
        texte = reponse.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as erreur:
        raise ErreurLLM("Réponse inattendue de Groq.") from erreur
    texte = texte.strip()
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte
