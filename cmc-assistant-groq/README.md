# CMC Intelligent Assistant

Assistant local qui répond aux questions sur les formations de la CMC à partir des documents
officiels du projet, avec les sources (fichier, page, section) affichées sous chaque réponse.

Il combine trois briques simples :
- **NLU par règles et lexique** : il reconnaît l'intention du message (salutation, question,
  orientation, hors sujet) et les filières citées.
- **RAG** : il retrouve les passages pertinents dans les documents (ChromaDB + embeddings).
- **LLM en ligne (Groq API, Free Tier)** : il formule la réponse, uniquement à partir des passages trouvés.

Le chatbot refuse de répondre quand l'information n'est pas dans les documents.

---

## Démarrage rapide (depuis GitHub)

Prérequis : Windows, **Python 3.12**, Git et une connexion internet.

```bat
git clone https://github.com/aminebloodraven/Rag.git
cd Rag\cmc-assistant-groq
INSTALLER.bat
setx GROQ_API_KEY "votre_cle_groq"   (puis fermer et rouvrir le terminal)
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

## 2. Configurer la clé Groq (GROQ_API_KEY)

1. Créez un compte gratuit sur https://console.groq.com et générez une clé API (menu **API Keys**). La clé commence par `gsk_`.
2. **Ne mettez jamais la clé dans le code ni dans un fichier partagé.** Définissez-la comme variable d'environnement Windows :

Dans une invite de commandes (valable pour les nouvelles fenêtres) :
```bat
setx GROQ_API_KEY "gsk_votre_cle_ici"
```
Fermez puis rouvrez l'invite de commandes, puis vérifiez :
```bat
echo %GROQ_API_KEY%
```
Si la variable est affichée, elle est bien définie. Ne partagez jamais cette sortie.

Alternative graphique : Paramètres Windows → Système → Informations système → Paramètres avancés → Variables d'environnement → Nouvelle (variable utilisateur `GROQ_API_KEY`).

`.env.example` montre le nom de la variable, mais l'application ne lit pas de fichier `.env` : la variable doit être définie dans Windows. `.env` est déjà exclu par `.gitignore`.

**Limites du Free Tier** (à vérifier sur https://console.groq.com/docs/rate-limits) : pour `openai/gpt-oss-20b`, environ 10 requêtes par minute, 100 requêtes par jour, 8 000 tokens par minute. Au-delà, l'assistant affiche un message clair et ne répond pas. Le quota se réinitialise chaque jour.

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
│   ├── llm.py                Appel à Groq API (clé dans GROQ_API_KEY)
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
5. **LLM** (`llm.py`) : Groq reçoit les passages et la question, avec la consigne de répondre
   uniquement à partir d'eux. S'il ne trouve pas la réponse, il doit écrire la phrase de refus.
6. **Affichage** : la réponse est affichée avec ses sources (fichier, page PDF, pôle, filière,
   section).

Pour l'orientation (« Peux-tu me conseiller une formation ? »), le chatbot pose 4 questions
(intérêt, compétences, niveau, objectif). Chaque question peut être passée. La recommandation
indique les informations qui manquent.


## 5 bis. Classification d'intention

Les intentions sont reconnues par règles et lexique (`src/nlu.py`), sans modèle entraîné :
salutation, politesse, remerciement, réinitialisation, orientation, secrétariat (inscriptions, tarifs,
bourses, admission, contacts, durée), question, hors sujet.

- **Filière** : si la question cite une filière (« Développement Mobile »), la recherche se limite
  à cette filière ; sans résultat pertinent, elle repasse sur tout le corpus.
- **Fautes de frappe** : « bonjuor » devient « bonjour » (mots de 4 lettres ou plus, ratio ≥ 0,8).

Mesurer le classificateur :
```bat
.venv\Scripts\python.exe scripts\evaluer_intentions.py
```
Le jeu fourni (`tests/donnees/jeu_intentions.csv`) a été écrit par le développeur qui a écrit les règles :
le score est donc **optimiste**. Ajoutez vos propres messages au CSV pour une mesure réelle.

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
| `test_assistant_llm.py` | Orchestration, refus, erreurs Groq (clé absente, 401, 429, timeout, réseau, simulées) | Non |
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
- **Confidentialité** : les questions, les extraits des documents CMC et vos réponses d'orientation
  sont envoyés à Groq. Vérifiez la politique de données de Groq avant tout usage réel.
- **Quota gratuit** : 100 requêtes par jour pour le modèle choisi ; au-delà, l'assistant ne répond plus
  jusqu'au lendemain (ou jusqu'à un plan payant).
- **Modèle en ligne** : pas de fonctionnement hors connexion pour les réponses.
- **NLU** : règles et lexique, sans lemmatisation ; seules les petites fautes de frappe sont corrigées.
- **Dialogue** : l'orientation s'appuie sur la recherche de passages ; la recommandation est
  seulement aussi bonne que les documents disponibles.

## 8. Pour l'exposé

- Les **embeddings** transforment chaque passage et chaque question en vecteur de 384 nombres ;
  deux textes au même sens ont des vecteurs proches.
- **ChromaDB** stocke ces vecteurs et les métadonnées (fichier, page, filière) sur le disque.
- **Groq API** exécute le modèle de langage à distance. Les questions et les extraits de documents sont envoyés à Groq.
- Le **refus** est un choix de conception : mieux vaut dire « je ne sais pas » que d'inventer.

## 9. Comparer le temps d'exécution : Ollama (local) contre Groq (API)

Le script `scripts/comparer_llm.py` envoie les mêmes 10 questions, avec le même contexte, aux deux modèles.
Il mesure le temps de chaque réponse avec la bibliothèque standard `time` (`time.perf_counter`).

Prérequis : index créé, Ollama lancé avec `qwen2.5:3b-instruct-q4_K_M` installé, et `GROQ_API_KEY` définie.

```bat
.venv\Scripts\python.exe scripts\comparer_llm.py
```

Résultats : affichage du résumé (moyenne, médiane, min, max) et fichier `resultats_comparaison_llm.csv`.
Une pause de 7 secondes entre deux appels Groq évite de dépasser la limite gratuite par minute.
Le premier appel Ollama est plus lent (chargement du modèle) : la médiane est plus représentative.

Note : Ollama n'est utilisé que par ce script de comparaison. L'application elle-même reste sur Groq.
