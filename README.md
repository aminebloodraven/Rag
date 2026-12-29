# CMC Intelligent Assistant (RAG)

Chatbot qui répond aux questions sur les formations de la CMC à partir des documents du projet, avec les sources affichées sous chaque réponse.

Un seul projet, un seul lanceur, deux modèles au choix.

| Choix | Modèle | Il faut | Internet |
|---|---|---|---|
| `0` | Ollama en local (`qwen2.5:3b`) | Ollama + environ 2 Go | installation et premier lancement |
| `1` | Groq en ligne (`openai/gpt-oss-20b`) | une clé API Groq gratuite | toujours |

## Démarrage (Windows)

1. Installer **Python 3.12** (pas 3.13) : <https://www.python.org/downloads/release/python-3120/>
2. Pour le mode local seulement : installer Ollama (<https://ollama.com>).
3. Télécharger le projet (**Code → Download ZIP**) et l'extraire.
4. Double-cliquer sur **`LANCER.bat`**, puis taper `0` ou `1`.

Le premier lancement installe les dépendances et télécharge le modèle d'embeddings (environ 470 Mo). En mode `0`, le modèle Ollama est téléchargé s'il manque. En mode `1`, la clé est demandée si elle manque (<https://console.groq.com>) et enregistrée dans la variable `GROQ_API_KEY`.

Pour changer de mode, fermer la fenêtre et relancer `LANCER.bat`. Limites gratuites de Groq : environ 10 questions par minute et 100 par jour.

## Réglages

Tout est dans `config.py`. Si le modèle local est trop lent, mettre `qwen2.5:1.5b-instruct-q4_K_M` dans `MODELE_OLLAMA` **et** dans la ligne `MODELE=` de `LANCER.bat`.

## Tests

Après l'installation :

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```
