"""
Génération de la réponse avec Ollama (modèle local).

Le modèle reçoit uniquement les passages retrouvés par le RAG.
Si Ollama est arrêté ou le modèle absent, une ErreurLLM explicite est levée :
aucune réponse n'est inventée.
"""
import requests

import config


class ErreurLLM(Exception):
    """Ollama ou le modèle ne peut pas répondre. Le message est destiné à l'utilisateur."""


SYSTEME = (
    "Tu es l'assistant de la CMC. Tu réponds en français. "
    "Tu réponds UNIQUEMENT à partir des extraits fournis. "
    "Si les extraits ne contiennent pas la réponse, réponds exactement : "
    f"« {config.PHRASE_REFUS} » "
    "N'invente rien et n'utilise aucune connaissance extérieure. "
    "Réponds de façon claire et concise."
)


def verifier_ollama():
    """Renvoie (ok, message) : Ollama est-il démarré et le modèle installé ?"""
    try:
        reponse = requests.get(config.URL_OLLAMA + "/api/tags", timeout=3)
        reponse.raise_for_status()
    except requests.RequestException:
        return False, "Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez."
    noms = [m.get("name", "") for m in reponse.json().get("models", [])]
    if not any(n == config.MODELE_LLM or n.startswith(config.MODELE_LLM) for n in noms):
        return False, f"Le modèle {config.MODELE_LLM} n'est pas installé. Commande : ollama pull {config.MODELE_LLM}"
    return True, f"Ollama et le modèle {config.MODELE_LLM} sont disponibles."


def construire_messages(question, passages):
    extraits = []
    for i, p in enumerate(passages, start=1):
        source = p["fichier"] + (f", page {p['page']}" if p.get("page", -1) > 0 else "")
        extraits.append(f"[{i}] ({source}) {p['texte']}")
    contenu = "Extraits des documents CMC :\n" + "\n\n".join(extraits)
    contenu += f"\n\nQuestion : {question}"
    return [{"role": "system", "content": SYSTEME}, {"role": "user", "content": contenu}]


def generer_reponse(question, passages, modele=config.MODELE_LLM):
    """Renvoie le texte généré. Lève ErreurLLM en cas de problème."""
    if not passages:
        raise ErreurLLM(config.PHRASE_REFUS)
    corps = {
        "model": modele,
        "messages": construire_messages(question, passages),
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 350},
    }
    try:
        reponse = requests.post(config.URL_OLLAMA + "/api/chat", json=corps,
                                timeout=config.DELAI_OLLAMA_SECONDES)
    except requests.ConnectionError as erreur:
        raise ErreurLLM("Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez.") from erreur
    except requests.Timeout as erreur:
        raise ErreurLLM("La génération a dépassé le délai. Le modèle est peut-être trop lent sur cette machine.") from erreur
    if reponse.status_code == 404:
        raise ErreurLLM(f"Le modèle {modele} n'est pas installé. Commande : ollama pull {modele}")
    if reponse.status_code != 200:
        raise ErreurLLM(f"Ollama a répondu avec une erreur (code {reponse.status_code}).")
    texte = reponse.json().get("message", {}).get("content", "").strip()
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte
