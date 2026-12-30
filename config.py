"""
Configuration du projet : chemins, modèles et seuils.
Toutes les valeurs modifiables sont ici, nulle part ailleurs.
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_BASE = RACINE / "database" / "chroma_db"
FICHIER_MANIFESTE = RACINE / "database" / "manifeste_index.json"
NOM_COLLECTION = "cmc"
VERSION_INDEX = "2"          # à incrémenter si la façon d'indexer change

MODELE_EMBEDDING = "intfloat/multilingual-e5-small"

# Modèle de langage : 0 = local (Ollama, gratuit, hors ligne) ; 1 = API en ligne (votre clé)
MODE_LOCAL, MODE_API = 0, 1
MODELE_LOCAL = "qwen2.5:3b-instruct-q4_K_M"
URL_OLLAMA = "http://localhost:11434"
DELAI_OLLAMA_SECONDES = 180
DELAI_LLM_SECONDES = 90
MAX_TOKENS_REPONSE = 600          # mode local
MAX_TOKENS_API = 2000             # requis par Anthropic


def _api(nom, url, variable, modele="", format_="openai"):
    return {"nom": nom, "url": url, "variable": variable, "modele": modele, "format": format_}


FOURNISSEURS = {
    "groq": _api("Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-20b"),
    "openai": _api("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": _api("Anthropic (Claude)", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY",
                      format_="anthropic"),
    "gemini": _api("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                   "GEMINI_API_KEY"),
    "mistral": _api("Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openrouter": _api("OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": _api("DeepSeek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "autre": _api("Autre (compatible OpenAI)", "", ""),
}

# Pôle unique attribué à tous les documents (décision du projet)
POLE_UNIQUE = "Digital et Intelligence Artificielle"

# Fichiers présents dans data/ mais exclus de l'indexation
FICHIERS_EXCLUS = {"test_long.txt"}

# Découpage des documents
TAILLE_CHUNK = 800
CHEVAUCHEMENT = 120

# Recherche et refus
SEUIL_SIMILARITE = 0.83      # PROVISOIRE : similarité minimale (= 1 - distance cosinus)
NB_PASSAGES = 4
NB_CANDIDATS = 15           # candidats avant la fusion recherche sémantique + mots-clés
MARGE_SIMILARITE = 0.03     # un passage secondaire peut être un peu sous le seuil
PHRASE_REFUS = "Je ne trouve pas cette information dans les documents CMC."
