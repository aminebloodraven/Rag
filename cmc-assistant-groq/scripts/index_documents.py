"""
Indexation des documents CMC dans ChromaDB.

Usage (depuis le dossier du projet) :
    python scripts/index_documents.py            -> réindexe seulement si les documents ont changé
    python scripts/index_documents.py --forcer   -> réindexe tout

Les embeddings ne sont calculés qu'à l'indexation, puis relus depuis ChromaDB.
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

# Permet de lancer ce fichier directement depuis le dossier du projet
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src import rag  # noqa: E402


def empreinte_documents():
    """Empreinte des documents : si un fichier change, l'index est reconstruit."""
    md5 = hashlib.md5(config.VERSION_INDEX.encode())
    for fichier in rag.lister_documents():
        md5.update(fichier.name.encode())
        md5.update(fichier.read_bytes())
    return md5.hexdigest()


def statut_index():
    """Statut affiché dans l'interface."""
    if not config.FICHIER_MANIFESTE.exists():
        return {"a_jour": False, "nb_passages": 0, "date": None, "message": "Aucun index construit."}
    manifeste = json.loads(config.FICHIER_MANIFESTE.read_text(encoding="utf-8"))
    return {
        "a_jour": manifeste["empreinte"] == empreinte_documents(),
        "nb_passages": manifeste["nb_passages"],
        "date": manifeste["date"],
        "message": "Index à jour." if manifeste["empreinte"] == empreinte_documents()
        else "Des documents ont changé : réindexation nécessaire.",
    }


def indexer(forcer=False):
    """Construit l'index. Renvoie un message lisible."""
    if not forcer and statut_index()["a_jour"]:
        return "L'index est déjà à jour."
    import chromadb
    passages = rag.construire_passages()
    modele = rag.charger_modele_embedding()
    vecteurs = modele.encode([rag.texte_pour_embedding(p) for p in passages],
                             batch_size=16, show_progress_bar=False)
    config.DOSSIER_BASE.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.DOSSIER_BASE))
    try:
        client.delete_collection(config.NOM_COLLECTION)
    except Exception:
        pass                                   # la collection n'existait pas encore
    collection = client.create_collection(config.NOM_COLLECTION, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[str(i) for i in range(len(passages))],
        documents=[p["texte"] for p in passages],
        embeddings=vecteurs.tolist(),
        metadatas=[{"fichier": p["fichier"], "page": p["page"], "pole": p["pole"],
                    "pole_origine": p["pole_origine"], "filiere": p["filiere"],
                    "section": p["section"]} for p in passages],
    )
    config.FICHIER_MANIFESTE.write_text(json.dumps({
        "empreinte": empreinte_documents(),
        "nb_passages": len(passages),
        "date": datetime.now().isoformat(timespec="minutes"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"{len(passages)} passages indexés."


if __name__ == "__main__":
    print(indexer(forcer="--forcer" in sys.argv))
