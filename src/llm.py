"""
Génération de la réponse : modèle local (mode 0, Ollama) ou API en ligne (mode 1).

- La clé API est saisie dans l'interface (ou lue dans une variable d'environnement).
  Elle reste en mémoire : jamais écrite sur disque, affichée ou journalisée.
- Le modèle ne reçoit que les passages retrouvés par le RAG.
- Toute erreur lève une ErreurLLM avec un message clair : aucune réponse n'est inventée.
"""
import os
from dataclasses import dataclass, field

import requests

import config


class ErreurLLM(Exception):
    """Le modèle ne peut pas répondre. Le message est destiné à l'utilisateur (sans clé)."""


SYSTEME = (
    "Tu es l'assistant de la CMC. Tu réponds en français. "
    "Tu réponds UNIQUEMENT à partir des extraits fournis. "
    "Si les extraits ne contiennent pas la réponse, réponds exactement : "
    f"« {config.PHRASE_REFUS} » "
    "N'invente rien et n'utilise aucune connaissance extérieure. "
    "Commence directement par la réponse. Utilise une liste à puces pour les énumérations "
    "et sois complet sans répéter la question."
)


@dataclass
class Reglages:
    mode: int = config.MODE_LOCAL              # 0 = local, 1 = API
    fournisseur: str = "groq"
    modele: str = ""
    url: str = ""                              # seulement pour « Autre (compatible OpenAI) »
    cle: str = field(default="", repr=False)   # jamais affichée


def reglages_par_defaut():
    """Utilisés par les scripts : mode lu dans CMC_MODE, clé dans la variable du fournisseur."""
    mode = config.MODE_API if os.environ.get("CMC_MODE", "").strip() == "1" else config.MODE_LOCAL
    modele = config.MODELE_LOCAL if mode == config.MODE_LOCAL else config.FOURNISSEURS["groq"]["modele"]
    return Reglages(mode=mode, modele=modele, cle=cle_environnement("groq"))


def cle_environnement(fournisseur):
    variable = config.FOURNISSEURS[fournisseur]["variable"]
    return os.environ.get(variable, "").strip() if variable else ""


def construire_messages(question, passages):
    extraits = []
    for i, p in enumerate(passages, start=1):
        source = p["fichier"] + (f", page {p['page']}" if p.get("page", -1) > 0 else "")
        contexte = " | ".join(c for c in [p.get("pole_origine"), p.get("filiere")] if c)
        extraits.append(f"[{i}] ({source}{' ; ' + contexte if contexte else ''}) {p['texte']}")
    contenu = "Extraits des documents CMC :\n" + "\n\n".join(extraits)
    contenu += f"\n\nQuestion : {question}"
    return [{"role": "system", "content": SYSTEME}, {"role": "user", "content": contenu}]


def _base_et_entetes(r):
    infos = config.FOURNISSEURS[r.fournisseur]
    base = (r.url if r.fournisseur == "autre" else infos["url"]).strip().rstrip("/")
    if not base:
        raise ErreurLLM("Indiquez l'adresse (URL de base) de l'API.")
    if not r.cle:
        raise ErreurLLM(f"Clé API absente. Saisissez votre clé {infos['nom']} dans le panneau de gauche.")
    if infos["format"] == "anthropic":
        return base, {"x-api-key": r.cle, "anthropic-version": "2023-06-01"}
    return base, {"Authorization": f"Bearer {r.cle}"}


def _appeler(methode, url, nom, delai, **kwargs):
    try:
        reponse = methode(url, timeout=delai, allow_redirects=False, **kwargs)
    except requests.Timeout as erreur:
        raise ErreurLLM(f"{nom} n'a pas répondu dans le délai prévu. Réessayez.") from erreur
    except requests.ConnectionError as erreur:
        if nom == "Ollama":
            raise ErreurLLM("Ollama n'est pas démarré. Lancez l'application Ollama puis réessayez.") from erreur
        raise ErreurLLM(f"Impossible de joindre {nom}. Vérifiez la connexion internet.") from erreur
    except (requests.RequestException, ValueError) as erreur:
        raise ErreurLLM(f"Erreur réseau lors de l'appel à {nom}.") from erreur
    if reponse.status_code != 200:
        raise ErreurLLM(_message_erreur_http(reponse.status_code, reponse, nom))
    try:
        return reponse.json()
    except ValueError as erreur:
        raise ErreurLLM(f"Réponse inattendue de {nom}.") from erreur


def _message_erreur_http(code, reponse, nom):
    """Messages clairs par code HTTP. Le corps de la réponse n'est pas affiché."""
    if code in (401, 403):
        return f"Clé API refusée par {nom} (invalide, révoquée ou sans accès à ce modèle)."
    if code == 402:
        return f"Crédit insuffisant sur votre compte {nom}."
    if code == 404:
        return f"Modèle ou adresse introuvable chez {nom}. Choisissez un autre modèle."
    if code == 429:
        attente = reponse.headers.get("retry-after")
        precision = f" Réessayez dans environ {attente} seconde(s)." if attente else ""
        return f"Limite ou quota de {nom} atteint." + precision
    if code == 400:
        return f"{nom} a refusé la requête (clé, modèle ou paramètre non accepté)."
    if code >= 500:
        return f"Le service {nom} est temporairement indisponible. Réessayez plus tard."
    return f"{nom} a répondu avec une erreur (code {code})."


def lister_modeles(r):
    """Modèles disponibles : installés dans Ollama (mode 0) ou proposés par l'API (mode 1)."""
    try:
        if r.mode == config.MODE_LOCAL:
            data = _appeler(requests.get, config.URL_OLLAMA + "/api/tags", "Ollama", 5)
            return sorted(m["name"] for m in data.get("models", []))
        base, entetes = _base_et_entetes(r)
        nom = config.FOURNISSEURS[r.fournisseur]["nom"]
        data = _appeler(requests.get, base + "/models", nom, 15, headers=entetes)
        return sorted(m["id"].removeprefix("models/") for m in data["data"])
    except (KeyError, TypeError, AttributeError) as erreur:
        raise ErreurLLM("La liste des modèles est illisible. Saisissez le nom du modèle.") from erreur


def generer_reponse(question, passages, reglages=None):
    """Renvoie le texte généré. Lève ErreurLLM en cas de problème."""
    r = reglages or reglages_par_defaut()
    if not passages:
        raise ErreurLLM(config.PHRASE_REFUS)
    if not r.modele:
        raise ErreurLLM("Choisissez un modèle dans le panneau de gauche.")
    messages = construire_messages(question, passages)
    try:
        if r.mode == config.MODE_LOCAL:
            corps = {"model": r.modele, "messages": messages, "stream": False,
                     "options": {"temperature": 0.1, "num_ctx": 4096,
                                 "num_predict": config.MAX_TOKENS_REPONSE}}
            data = _appeler(requests.post, config.URL_OLLAMA + "/api/chat", "Ollama",
                            config.DELAI_OLLAMA_SECONDES, json=corps)
            texte = data["message"]["content"]
        else:
            base, entetes = _base_et_entetes(r)
            infos = config.FOURNISSEURS[r.fournisseur]
            if infos["format"] == "anthropic":
                corps = {"model": r.modele, "system": messages[0]["content"],
                         "messages": messages[1:], "max_tokens": config.MAX_TOKENS_API}
                data = _appeler(requests.post, base + "/messages", infos["nom"],
                                config.DELAI_LLM_SECONDES, json=corps, headers=entetes)
                texte = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            else:
                # Corps minimal : certains modèles refusent temperature ou max_tokens
                corps = {"model": r.modele, "messages": messages}
                data = _appeler(requests.post, base + "/chat/completions", infos["nom"],
                                config.DELAI_LLM_SECONDES, json=corps, headers=entetes)
                texte = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError) as erreur:
        raise ErreurLLM("Réponse inattendue du modèle.") from erreur
    texte = (texte or "").strip()
    if not texte:
        raise ErreurLLM("Le modèle n'a renvoyé aucune réponse.")
    return texte
