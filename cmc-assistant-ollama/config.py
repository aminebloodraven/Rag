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

# Modèles
MODELE_EMBEDDING = "intfloat/multilingual-e5-small"
MODELE_LLM = "qwen2.5:3b-instruct-q4_K_M"
MODELE_LLM_LEGER = "qwen2.5:1.5b-instruct-q4_K_M"   # alternative si le 3B est trop lent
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
