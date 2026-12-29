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

# Modèle de langage : Groq API (Free Tier), clé lue dans la variable d'environnement GROQ_API_KEY
MODELE_EMBEDDING = "intfloat/multilingual-e5-small"
FOURNISSEUR_LLM = "groq"
MODELE_LLM = "openai/gpt-oss-20b"          # en production, inclus dans le Free Tier Groq
URL_GROQ = "https://api.groq.com/openai/v1/chat/completions"
VARIABLE_CLE_API = "GROQ_API_KEY"
DELAI_LLM_SECONDES = 60
MAX_TOKENS_REPONSE = 400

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
