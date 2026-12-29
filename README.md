# CMC Intelligent Assistant (RAG)

Chatbot qui répond aux questions sur les formations de la CMC à partir des documents du projet, avec les sources affichées sous chaque réponse. Il existe en deux versions :

| Dossier | Modèle de langage | Il faut | Internet |
|---|---|---|---|
| `cmc-assistant-groq` | Groq API (`openai/gpt-oss-20b`) | une clé API Groq gratuite | oui, toujours |
| `cmc-assistant-ollama` | Ollama en local (`qwen2.5:3b`) | Ollama + environ 2 Go pour le modèle | seulement pour l'installation et le premier lancement |

Les deux projets sont indépendants : on peut n'en installer qu'un. La version Groq est la plus légère à faire tourner.

## 1. Prérequis (Windows)

- **Python 3.12** obligatoire (pas 3.13) : <https://www.python.org/downloads/release/python-3120/>. Garder le « py launcher » activé et cocher « Add python.exe to PATH ».
- Une connexion internet et plusieurs Go d'espace disque libre.

## 2. Télécharger le projet

Sur GitHub : bouton **Code → Download ZIP**, puis extraire le ZIP. Ou avec Git :

```bat
git clone https://github.com/aminebloodraven/Rag.git
```

## 3. Version Groq

1. Créer une clé sur <https://console.groq.com> (menu **API Keys**).
2. Ouvrir l'invite de commandes et taper, avec votre clé :
   ```bat
   setx GROQ_API_KEY "gsk_votre_cle"
   ```
   Fermer ensuite cette fenêtre.
3. Dans le dossier `cmc-assistant-groq`, double-cliquer sur **`INSTALLER.bat`** (une seule fois).
4. Double-cliquer sur **`LANCER.bat`**.

Limites gratuites de Groq : environ 10 questions par minute et 100 par jour.

## 4. Version Ollama

1. Installer Ollama : <https://ollama.com>.
2. Dans l'invite de commandes :
   ```bat
   ollama pull qwen2.5:3b-instruct-q4_K_M
   ```
3. Dans le dossier `cmc-assistant-ollama`, double-cliquer sur **`INSTALLER.bat`** (une seule fois).
4. Double-cliquer sur **`LANCER.bat`**.

## 5. Utilisation

L'application s'ouvre dans le navigateur (en général <http://localhost:8501>). Le premier lancement télécharge le modèle d'embeddings (environ 470 Mo), il faut donc patienter. Pour arrêter, fermer la fenêtre noire.

Exemples de questions :

- « Quelles compétences sont développées en filière Développement Mobile ? »
- « Peux-tu me conseiller une formation ? »

## 6. En cas de problème

| Message ou symptôme | Solution |
|---|---|
| `Python 3.12 est introuvable` | Installer Python 3.12, puis relancer `INSTALLER.bat` |
| `Clé API absente` | Refaire `setx`, fermer l'application et relancer `LANCER.bat` |
| `Ollama n'est pas démarré` | Ouvrir l'application Ollama |
| Modèle non installé | Refaire `ollama pull` (section 4) |
| Réponses Ollama très lentes | Faire `ollama pull qwen2.5:1.5b-instruct-q4_K_M` et mettre ce nom dans `MODELE_LLM` (`config.py`) |

## 7. Tests

Dans le dossier d'un projet, après l'installation :

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Les détails techniques sont dans le `README.md` de chaque dossier.
