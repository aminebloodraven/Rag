# CMC Intelligent Assistant

Assistant local qui répond aux questions sur les formations de la CMC à partir des documents
officiels du projet, avec les sources (fichier, page, section) affichées sous chaque réponse.

Il combine trois briques simples :
- **NLU par règles et lexique** : il reconnaît l'intention du message (salutation, question,
  orientation, hors sujet) et les filières citées.
- **RAG** : il retrouve les passages pertinents dans les documents (ChromaDB + embeddings).
- **LLM local (Ollama)** : il formule la réponse, uniquement à partir des passages trouvés.

Le chatbot refuse de répondre quand l'information n'est pas dans les documents.

---

## Démarrage rapide (depuis GitHub)

Prérequis : Windows, **Python 3.12**, Git et une connexion internet.

```bat
git clone https://github.com/aminebloodraven/Rag.git
cd Rag\cmc-assistant-ollama
INSTALLER.bat
ollama pull qwen2.5:3b-instruct-q4_K_M   (Ollama installé depuis ollama.com)
LANCER.bat
```

L'application s'ouvre sur http://localhost:8501. Les sections suivantes détaillent chaque étape.

---

## 1. Installation sous Windows

Ouvrez le dossier du projet, puis double-cliquez sur **`INSTALLER.bat`** (une seule fois).
Il crée l'environnement Python `.venv` et installe les dépendances.

Équivalent en ligne de commande :
```bat
cd "C:\chemin\vers\cmc-intelligent-assistant"
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Python 3.12 est requis (ni 3.13, ni 3.15). Téléchargez-le sur python.org ; l installeur le détecte automatiquement.

## 2. Installer Ollama et le modèle

1. Installez Ollama depuis <https://ollama.com> (version Windows).
2. Ouvrez une invite de commandes et téléchargez le modèle (environ 2 Go) :
```bat
ollama pull qwen2.5:3b-instruct-q4_K_M
```
3. Vérifiez qu'Ollama tourne (il démarre en arrière-plan après installation).

Si le modèle est trop lent sur votre machine, changez `MODELE_LLM` dans `config.py` pour
`qwen2.5:1.5b-instruct-q4_K_M` (valeur déjà prévue dans `MODELE_LLM_LEGER`).

## 3. Lancer l'application

Double-cliquez sur **`LANCER.bat`**. Il :
1. vérifie l'index et le réindexe si les documents ont changé ;
2. ouvre l'interface dans le navigateur (adresse affichée dans la fenêtre, généralement http://localhost:8501).

Équivalent en ligne de commande :
```bat
cd "C:\chemin\vers\cmc-intelligent-assistant"
.venv\Scripts\python.exe scripts\index_documents.py
.venv\Scripts\python.exe -m streamlit run app.py
```

Le premier lancement télécharge le modèle d'embeddings (environ 470 Mo) : une connexion internet est nécessaire.

---

## 4. Structure du projet

```text
cmc-intelligent-assistant/
├── app.py                    Interface Streamlit (chat, sources, statut, réinitialisation)
├── config.py                 Toutes les constantes (modèles, seuil, pôle, fichiers exclus)
├── requirements.txt          Dépendances Python
├── INSTALLER.bat / LANCER.bat
├── data/                     Documents CMC (PDF, DOCX, TXT, JSON)
├── database/chroma_db/       Index vectoriel (créé à l'indexation)
├── src/
│   ├── texte.py              Accents, majuscules, noms propres
│   ├── nlu.py                Intentions, filières, « passer » (règles + lexique)
│   ├── dialogue.py           Dialogue d'orientation en 4 questions
│   ├── rag.py                Lecture, découpage, ChromaDB, recherche, contrôle de couverture
│   ├── llm.py                Appel à Ollama et prompt
│   └── assistant.py          Relie NLU, dialogue, RAG et LLM
├── scripts/
│   └── index_documents.py    Indexation (automatique au lancement si nécessaire)
└── tests/                    Tests unitaires, pipeline et tests réels
```

## 5. Fonctionnement : le parcours d'une question

Exemple : « Quelles compétences sont développées en filière Développement Mobile ? »

1. **Interface** (`app.py`) : le message est transmis à l'assistant.
2. **NLU** (`nlu.py`) : le texte est mis en minuscules sans accents. Le mot « filière » et
   « développement » appartiennent au domaine CMC : c'est une **question**.
3. **Recherche** (`rag.py`) : la question est transformée en vecteur (préfixe `query:`), comparée
   aux vecteurs des passages déjà stockés dans ChromaDB (préfixe `passage:` à l'indexation).
   Les 3 passages les plus proches sont retenus, avec leur **similarité** (1 - distance).
4. **Contrôle de pertinence** :
   - si la meilleure similarité est inférieure à 0,83 : refus ;
   - si un mot important de la question (ex. « salaire ») n'apparaît dans aucun passage : refus.
5. **LLM** (`llm.py`) : Ollama reçoit les passages et la question, avec la consigne de répondre
   uniquement à partir d'eux. S'il ne trouve pas la réponse, il doit écrire la phrase de refus.
6. **Affichage** : la réponse est affichée avec ses sources (fichier, page PDF, pôle, filière,
   section).

Pour l'orientation (« Peux-tu me conseiller une formation ? »), le chatbot pose 4 questions
(intérêt, compétences, niveau, objectif). Chaque question peut être passée. La recommandation
indique les informations qui manquent.

## 6. Tests

Lancez tous les tests depuis le dossier du projet :
```bat
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

| Fichier | Ce qu'il vérifie | Modèle réel nécessaire |
|---|---|---|
| `test_indexation.py` | 86 passages, pôle unique, filières, pages PDF, sections, exclusion | Non |
| `test_nlu_dialogue.py` | Intentions, filières, dialogue en 4 questions, « passer » | Non |
| `test_refus.py` | 12 questions avec réponse acceptées, 5 questions absentes bloquées | Non |
| `test_assistant_llm.py` | Orchestration, refus, erreurs Ollama et modèle (simulées) | Non |
| `test_pipeline_stub.py` | Indexation, ChromaDB, recherche, statut (faux modèle) | Non |
| `test_recherche_reelle.py` | Bonne filière, bonne page, questions absentes sous le seuil | **Oui** (ignoré sinon) |

Un test ignoré est signalé comme tel : il n'a pas été réussi.

## 7. Limites connues

- **Seuil 0,83 provisoire** : il ne sépare pas les questions proches des réponses réelles. C'est
  pourquoi le contrôle de couverture des termes est aussi appliqué. À valider avec
  `test_recherche_reelle.py` sur la machine cible.
- **Contrôle de couverture heuristique** : une formulation très différente du texte des documents
  peut être refusée à tort. Les verbes génériques sont listés dans `MOTS_IGNORES` (`rag.py`).
- **Pôle unique** : tous les documents sont rattachés au pôle « Digital et Intelligence Artificielle ».
  Le pôle d'origine de chaque passage est conservé dans les métadonnées (`pole_origine`).
- **Qualité du LLM** : la vitesse et la mémoire de `qwen2.5:3b` dépendent de la machine ;
  à mesurer avant usage régulier.
- **NLU** : règles et lexique, sans lemmatisation ni correction orthographique.
- **Dialogue** : l'orientation s'appuie sur la recherche de passages ; la recommandation est
  seulement aussi bonne que les documents disponibles.

## 8. Pour l'exposé

- Les **embeddings** transforment chaque passage et chaque question en vecteur de 384 nombres ;
  deux textes au même sens ont des vecteurs proches.
- **ChromaDB** stocke ces vecteurs et les métadonnées (fichier, page, filière) sur le disque.
- **Ollama** exécute le modèle de langage localement, sans internet.
- Le **refus** est un choix de conception : mieux vaut dire « je ne sais pas » que d'inventer.
