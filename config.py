"""
Configuration du projet : chemins, modèles et seuils.
Toutes les valeurs modifiables sont ici, nulle part ailleurs.
"""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_BASE = RACINE / "database" / "chroma_db"
FICHIER_MANIFESTE = RACINE / "database" / "manifeste_index.json"
NOM_COLLECTION = "cmc"
VERSION_INDEX = "2"          # à incrémenter si la façon d'indexer change

MODELE_EMBEDDING = "intfloat/multilingual-e5-small"

# Modèle de langage : "ollama" (local) ou "groq" (en ligne).
# La valeur vient de la variable CMC_MODE, définie par LANCER.bat (0 = ollama, 1 = groq).
FOURNISSEUR_LLM = os.environ.get("CMC_MODE", "groq").strip().lower()
MAX_TOKENS_REPONSE = 400

# Groq (en ligne), clé lue dans la variable d'environnement GROQ_API_KEY
MODELE_GROQ = "openai/gpt-oss-20b"
URL_GROQ = "https://api.groq.com/openai/v1/chat/completions"
VARIABLE_CLE_API = "GROQ_API_KEY"
DELAI_LLM_SECONDES = 60

# Ollama (local)
MODELE_OLLAMA = "qwen2.5:3b-instruct-q4_K_M"   # si trop lent : qwen2.5:1.5b-instruct-q4_K_M
URL_OLLAMA = "http://localhost:11434"
DELAI_OLLAMA_SECONDES = 180

# Pôle unique attribué à tous les documents (décision du projet)
POLE_UNIQUE = "Digital et Intelligence Artificielle"

# Fichiers présents dans data/ mais exclus de l'indexation
FICHIERS_EXCLUS = {"test_long.txt"}

# Découpage des documents
TAILLE_CHUNK = 800
CHEVAUCHEMENT = 120

# Recherche et refus
SEUIL_SIMILARITE = 0.83      # PROVISOIRE : similarité minimale (= 1 - distance cosinus)
NB_PASSAGES = 3
PHRASE_REFUS = "Je ne trouve pas cette information dans les documents CMC."
