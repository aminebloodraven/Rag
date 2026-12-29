"""
Génération de la réponse avec Groq (en ligne) ou Ollama (local), selon config.FOURNISSEUR_LLM.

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


def _verifier_groq():
    """
    Vérifie la configuration SANS appeler l'API (pour ne pas consommer le quota gratuit).
    Renvoie (ok, message). La validité réelle de la clé n'est connue qu'au premier appel.
    """
    if not lire_cle_api():
        return False, (f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                       "(relancez LANCER.bat et choisissez 1).")
    return True, f"Groq configuré (modèle {config.MODELE_GROQ}). Clé présente."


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


def _generer_groq(question, passages):
    cle = lire_cle_api()
    if not cle:
        raise ErreurLLM(f"Clé API absente. Définissez la variable {config.VARIABLE_CLE_API} "
                        "puis relancez l'application.")
    corps = {
        "model": config.MODELE_GROQ,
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


def _verifier_ollama():
    """Ollama est-il démarré et le modèle installé ?"""
    try:
        reponse = requests.get(config.URL_OLLAMA + "/api/tags", timeout=3)
        reponse.raise_for_status()
    except requests.RequestException:
        return False, "Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez."
    modele = config.MODELE_OLLAMA
    noms = [m.get("name", "") for m in reponse.json().get("models", [])]
    if not any(n.startswith(modele) for n in noms):
        return False, f"Le modèle {modele} n'est pas installé. Commande : ollama pull {modele}"
    return True, f"Ollama et le modèle {modele} sont disponibles."


def _generer_ollama(question, passages):
    modele = config.MODELE_OLLAMA
    corps = {
        "model": modele,
        "messages": construire_messages(question, passages),
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": config.MAX_TOKENS_REPONSE},
    }
    try:
        reponse = requests.post(config.URL_OLLAMA + "/api/chat", json=corps,
                                timeout=config.DELAI_OLLAMA_SECONDES)
    except requests.ConnectionError as erreur:
        raise ErreurLLM("Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez.") from erreur
    except requests.Timeout as erreur:
        raise ErreurLLM("La génération a dépassé le délai. Le modèle est peut-être trop lent "
                        "sur cette machine.") from erreur
    except requests.RequestException as erreur:
        raise ErreurLLM("Erreur lors de l'appel à Ollama. Réessayez.") from erreur
    if reponse.status_code == 404:
        raise ErreurLLM(f"Le modèle {modele} n'est pas installé. Commande : ollama pull {modele}")
    if reponse.status_code != 200:
        raise ErreurLLM(f"Ollama a répondu avec une erreur (code {reponse.status_code}).")
    try:
        texte = (reponse.json()["message"]["content"] or "").strip()
    except (ValueError, KeyError, TypeError) as erreur:
        raise ErreurLLM("Réponse inattendue d'Ollama.") from erreur
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte


def nom_fournisseur():
    return "Ollama (local)" if config.FOURNISSEUR_LLM == "ollama" else "Groq (en ligne)"


def verifier_llm():
    """Renvoie (ok, message) pour le modèle choisi au lancement."""
    if config.FOURNISSEUR_LLM == "ollama":
        return _verifier_ollama()
    return _verifier_groq()


def generer_reponse(question, passages):
    """Renvoie le texte généré. Lève ErreurLLM en cas de problème."""
    if not passages:
        raise ErreurLLM(config.PHRASE_REFUS)
    if config.FOURNISSEUR_LLM == "ollama":
        return _generer_ollama(question, passages)
    return _generer_groq(question, passages)
