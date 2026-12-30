"""
RAG : lecture des documents, découpage, recherche dans ChromaDB
et contrôle de couverture (la réponse est-elle vraiment dans les passages ?).
"""
import json
import math
import re
from collections import Counter
from functools import lru_cache

from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
from src.texte import nom_propre, sans_accent


class ErreurIndex(Exception):
    """L'index ChromaDB est absent ou vide."""


class ErreurEmbedding(Exception):
    """Le modèle d'embeddings n'a pas pu être chargé."""


EXTENSIONS = {".txt", ".pdf", ".docx", ".json"}

DECOUPEUR = RecursiveCharacterTextSplitter(
    chunk_size=config.TAILLE_CHUNK,
    chunk_overlap=config.CHEVAUCHEMENT,
    separators=["\n\n", "\n", ". ", "؟ ", "! ", "? ", " ", ""],
)

# Mots ignorés lors du contrôle de couverture : mots grammaticaux et verbes génériques
MOTS_IGNORES = {
    "quel", "quels", "quelle", "quelles", "sont", "est", "dans", "avec", "pour",
    "entre", "leur", "leurs", "cette", "celui", "celle", "peut", "peuvent", "faire",
    "fait", "comment", "tout", "tous", "toute", "aux", "des", "les", "une", "pas",
    "plus", "apres", "exercer", "afin", "chez", "sur", "sous", "vers", "autre",
    "meilleur", "tous", "temps", "demain", "faire", "donne", "dire", "savoir",
    "enseignees", "enseignes", "enseigne", "enseigner", "enseignent",   # verbes génériques
}


# ---------------------------------------------------------------------
# 1. LECTURE DES DOCUMENTS
# Chaque lecteur renvoie une liste de (numéro_de_page, texte).
# PDF : vrai numéro de page. Autres formats : None (pas de pagination fiable).
# ---------------------------------------------------------------------
def lister_documents():
    """Tous les documents du dossier data, exclus compris."""
    return [f for f in sorted(config.DOSSIER_DATA.iterdir()) if f.suffix.lower() in EXTENSIONS]


def est_exclu(fichier):
    return fichier.name in config.FICHIERS_EXCLUS


def texte_depuis_json(fichier):
    """Transforme le JSON d'un pôle en texte (présentation du pôle incluse)."""
    data = json.loads(fichier.read_text(encoding="utf-8"))
    texte = f"POLE : {data['pole']}\n\n"
    texte += f"Présentation du pôle :\n{data['presentation']}\n\n"
    for f in data["filieres"]:
        texte += f"FILIERE : {f['nom']}\n\nPrésentation :\n{f['presentation']}\n\n"
        texte += "Compétences développées :\n" + "\n".join("- " + c for c in f["competences"]) + "\n\n"
        texte += "Débouchés professionnels :\n" + "\n".join("- " + d for d in f["debouches"]) + "\n\n"
        for m in f["programme"]:
            texte += f"Module : {m['module']}\nObjectif : {m['objectif']}\n\n"
        for m in f["metiers"]:
            texte += f"{m['metier']} :\n{m['description']}\n\n"
    return texte


def lire_fichier(fichier):
    """Renvoie [(page, texte), ...] ou None si le format n'est pas géré."""
    if fichier.suffix.lower() == ".txt":
        return [(None, fichier.read_text(encoding="utf-8"))]
    if fichier.suffix.lower() == ".pdf":
        pages = PdfReader(fichier).pages
        return [(numero, page.extract_text() or "") for numero, page in enumerate(pages, start=1)]
    if fichier.suffix.lower() == ".docx":
        return [(None, "\n".join(p.text for p in Document(fichier).paragraphs))]
    if fichier.suffix.lower() == ".json":
        return [(None, texte_depuis_json(fichier))]
    return None


# ---------------------------------------------------------------------
# 2. DÉCOUPAGE EN PASSAGES
# 'etat' retient le pôle, la filière et la section en cours. Il est partagé
# entre les pages d'un même fichier (une filière peut traverser plusieurs pages).
# ---------------------------------------------------------------------
def decouper_texte(texte, nom_fichier, page, etat):
    passages = []
    texte = "\n".join(ligne.strip() for ligne in texte.splitlines())
    for bloc in texte.split("\n\n"):
        bloc = bloc.strip()
        if not bloc or bloc.startswith("AVERTISSEMENT"):
            continue
        if bloc.upper().startswith("POLE :"):
            etat["pole_origine"] = nom_propre(bloc.split(":", 1)[1])
            etat["filiere"] = ""
            etat["section"] = etat["pole_origine"]
            continue
        if bloc.upper().startswith("FILIERE :"):
            etat["filiere"] = nom_propre(bloc.split(":", 1)[1])
            etat["section"] = etat["filiere"]
            continue
        if bloc.isupper():                      # autre titre : retenu comme section
            etat["section"] = nom_propre(bloc)
            continue
        for morceau in DECOUPEUR.split_text(bloc):
            passages.append({
                "texte": " ".join(morceau.split()),
                "fichier": nom_fichier,
                "page": page if page is not None else -1,       # -1 = non applicable
                "pole": config.POLE_UNIQUE,
                "pole_origine": etat["pole_origine"],
                "filiere": etat["filiere"],
                "section": etat["section"],
            })
    return passages


def construire_passages():
    """Lit tous les documents non exclus et renvoie la liste des passages."""
    tous = []
    for fichier in lister_documents():
        if est_exclu(fichier):
            continue
        pages = lire_fichier(fichier)
        if pages is None:
            continue
        etat = {"pole_origine": "", "filiere": "", "section": ""}
        for numero, texte in pages:
            tous += decouper_texte(texte, fichier.name, numero, etat)
    return tous


def texte_pour_embedding(passage):
    """Format E5 : 'passage:' + pôle d'origine + filière. Le contexte aide la recherche."""
    contexte = " | ".join(c for c in [passage["pole_origine"], passage["filiere"]] if c)
    return "passage: " + (contexte + " : " if contexte else "") + passage["texte"]


# ---------------------------------------------------------------------
# 3. MODÈLE ET RECHERCHE
# ---------------------------------------------------------------------
@lru_cache(maxsize=1)
def charger_modele_embedding():
    """Charge le modèle une seule fois. Erreur explicite si le chargement échoue."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(config.MODELE_EMBEDDING)
    except Exception as erreur:
        raise ErreurEmbedding(
            "Le modèle d'embeddings n'a pas pu être chargé. Vérifiez la connexion "
            "internet au premier lancement, puis réessayez."
        ) from erreur


def ouvrir_collection(creer=False):
    import chromadb
    client = chromadb.PersistentClient(path=str(config.DOSSIER_BASE))
    if creer:
        return client.get_or_create_collection(config.NOM_COLLECTION, metadata={"hnsw:space": "cosine"})
    try:
        collection = client.get_collection(config.NOM_COLLECTION)
    except Exception as erreur:
        raise ErreurIndex("L'index n'existe pas encore. Lancez l'indexation des documents.") from erreur
    if collection.count() == 0:
        raise ErreurIndex("L'index est vide. Lancez l'indexation des documents.")
    return collection


def rechercher(question, nb=config.NB_PASSAGES, filieres=None):
    """
    Renvoie les passages les plus proches, avec leur similarité (1 - distance).
    Si 'filieres' est fourni, la recherche se limite à ces filières.
    """
    modele = charger_modele_embedding()
    collection = ouvrir_collection()
    vecteur = modele.encode("query: " + question).tolist()
    ou = None
    if filieres:
        ou = ({"filiere": filieres[0]} if len(filieres) == 1
              else {"filiere": {"$in": list(filieres)}})
    total = collection.count()
    resultat = collection.query(query_embeddings=[vecteur], n_results=total, where=ou)
    candidats = [{**meta, "texte": texte, "similarite": round(1 - distance, 4)}
                 for texte, meta, distance in zip(resultat["documents"][0], resultat["metadatas"][0],
                                                  resultat["distances"][0])]
    return fusionner(question, candidats, nb)


def _mots(texte):
    """Mots utiles, ramenés à leurs 6 premières lettres (tolère pluriels et conjugaisons)."""
    return [m[:6] for m in re.findall(r"[a-z0-9]+", sans_accent(texte))
            if len(m) >= 3 and m not in MOTS_IGNORES]


def scores_mots_cles(question, textes):
    """Score BM25 de chaque texte pour les mots de la question."""
    documents = [Counter(_mots(t)) for t in textes]
    moyenne = sum(sum(d.values()) for d in documents) / max(len(documents), 1) or 1
    scores = [0.0] * len(documents)
    for mot in set(_mots(question)):
        presents = sum(1 for d in documents if mot in d)
        if not presents:
            continue
        rarete = math.log(1 + (len(documents) - presents + 0.5) / (presents + 0.5))
        for i, d in enumerate(documents):
            f = d[mot]
            scores[i] += rarete * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * sum(d.values()) / moyenne))
    return scores


def fusionner(question, candidats, nb):
    """
    Recherche hybride : combine le classement sémantique (l'ordre reçu) et le classement
    par mots-clés (Reciprocal Rank Fusion). Le meilleur passage sémantique reste en tête.
    """
    if not candidats:
        return []
    scores = scores_mots_cles(question, [texte_pour_embedding(c) for c in candidats])
    par_mots = sorted((i for i in range(len(candidats)) if scores[i] > 0), key=lambda i: -scores[i])
    total = {i: 1 / (60 + i) for i in range(min(config.NB_CANDIDATS, len(candidats)))}
    for rang, i in enumerate(par_mots[:config.NB_CANDIDATS]):
        total[i] = total.get(i, 0) + 1 / (60 + rang)
    ordre = sorted(total, key=lambda i: -total[i])
    ordre.remove(0)
    return [candidats[i] for i in [0] + ordre][:nb]


def lister_filieres():
    """Filières présentes dans l'index (utilisé par le NLU et les messages)."""
    collection = ouvrir_collection()
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["filiere"] for m in metas if m.get("filiere")})


# ---------------------------------------------------------------------
# 4. CONTRÔLE DE COUVERTURE
# Si un mot important de la question n'apparaît dans aucun passage retrouvé,
# le chatbot ne répond pas : il évite d'inventer une information absente.
# ---------------------------------------------------------------------
def termes_importants(question):
    mots = re.findall(r"[a-z0-9]+", sans_accent(question))
    return [m for m in mots if len(m) >= 4 and m not in MOTS_IGNORES]


def termes_absents(question, passages):
    """Liste des termes importants absents de tous les passages retrouvés."""
    texte_passages = sans_accent(" ".join(p["texte"] for p in passages))
    # On compare les 5 premières lettres pour tolérer les pluriels et conjugaisons
    return [t for t in termes_importants(question) if t[:5] not in texte_passages]
