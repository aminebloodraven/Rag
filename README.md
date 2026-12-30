# CMC Intelligent Assistant

Chatbot RAG en français sur les pôles, filières, métiers et programmes de la CMC.
Il répond uniquement à partir des documents du dossier `data/` et affiche ses sources.

## Démarrage rapide (Windows)

Prérequis : **Python 3.12**, Git et une connexion internet au premier lancement.

```bat
git clone https://github.com/aminebloodraven/Rag.git
cd Rag
LANCER.bat
```

Il suffit toujours de lancer `LANCER.bat` : `INSTALLER.bat` est appelé automatiquement
la première fois, puis plus jamais.

Au premier lancement, `LANCER.bat` installe les dépendances. Il demande ensuite le mode, puis ouvre http://localhost:8501.

| Choix | Mode | Ce qu'il faut |
|---|---|---|
| `0` | Local (Ollama) : gratuit, hors ligne après installation | [Ollama](https://ollama.com), puis `ollama pull qwen2.5:3b-instruct-q4_K_M` |
| `1` | API en ligne | votre clé API, saisie dans l'interface |

Le mode peut aussi être changé à tout moment dans le panneau de gauche.

## Fournisseurs d'API

Groq, OpenAI, Anthropic (Claude), Google Gemini, Mistral, OpenRouter, DeepSeek et
« Autre » (toute API compatible OpenAI : indiquez son URL de base).
La liste des modèles se charge automatiquement avec votre clé. Les limites et les
prix dépendent de votre compte chez le fournisseur.

La clé reste en mémoire : elle n'est ni enregistrée ni affichée. On peut aussi la
définir dans une variable d'environnement (`GROQ_API_KEY`, `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`,
`DEEPSEEK_API_KEY`). Ne la mettez jamais dans le code ni sur GitHub.
En mode `1`, la question et les extraits trouvés sont envoyés au fournisseur choisi.

## Interface

- **Discussion** : poser une question, voir les sources.
- **Filières** : parcourir les filières par pôle, puis demander les compétences ou les débouchés.
- Panneau de gauche : choix du mode, **Tester la connexion**, documents et téléchargement de la conversation.

## Fonctionnement

1. Détection de l'intention (salutation, orientation, question, hors sujet…).
2. Recherche hybride : sémantique (`multilingual-e5-small` + ChromaDB) et par mots-clés (BM25).
3. Contrôle de pertinence : sans information suffisante, le chatbot refuse de répondre.
4. Rédaction de la réponse par le modèle choisi, avec les sources et les extraits.

Il comprend aussi les questions de suivi (« Et ses débouchés ? ») et propose une
orientation en 4 questions.

## Organisation

```
app.py               interface Streamlit
config.py            modèles, fournisseurs et seuils
src/                 nlu, dialogue, rag (recherche), llm (local et API), assistant
scripts/             indexation, évaluation, comparaison local / API
data/                documents CMC
tests/               tests automatiques
```

## Tests et scripts

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -t .
.venv\Scripts\python.exe scripts\evaluer_intentions.py
.venv\Scripts\python.exe scripts\comparer_llm.py
```

## Problèmes fréquents

- **Python 3.12 introuvable** : les versions 3.13 et plus récentes ne sont pas prises en charge.
- **Ollama n'est pas démarré** : ouvrez l'application Ollama, puis « Réessayer ».
- **Clé API refusée** : vérifiez la clé et le fournisseur sélectionné.
- **Document ajouté mais ignoré** : cliquez sur « Réindexer les documents ».

## Limites

Le seuil de similarité (`SEUIL_SIMILARITE` dans `config.py`) est provisoire : à ajuster
si le chatbot refuse trop souvent. La compréhension des intentions repose sur des règles,
en français.
