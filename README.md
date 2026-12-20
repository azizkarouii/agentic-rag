# ⚽ Foot Data & IA : assistant Agentic RAG multi-sources

Assistant en français sur la data et l'IA dans le football. Un agent construit avec **LangChain** et **LangGraph** choisit, interroge et combine trois sources : des articles scientifiques, une base SQL et le Web. Chaque réponse cite ses sources et chaque étape est tracée.

Mini-projet Agentic IA du module *Prompt Engineering & Agentic IA*, 5ᵉ année Génie Informatique DS, 2026/2027. Il prolonge le [mini-projet RAG](https://github.com/azizkarouii/mini-projet-rag).

**Rapport : [rapport/rapport_agentic.pdf](rapport/rapport_agentic.pdf)**

## Installation

Prérequis : Python 3.13 et une clé API [Groq](https://console.groq.com/keys).

```powershell
git clone https://github.com/azizkarouii/agentic-rag.git
cd agentic-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Linux ou macOS, l'activation se fait avec `source .venv/bin/activate`.

À la racine du projet, créez un fichier `.env` contenant votre clé :

```
GROQ_API_KEY=votre_cle_groq
```

Créez ensuite la base SQL (téléchargement d'environ 325 Mo, une seule fois) :

```bash
python sql/creer_base.py
```

## Lancement

```bash
streamlit run app.py
```

Au premier lancement, l'application télécharge le modèle d'embedding (environ 500 Mo) et construit l'index documentaire.

Le quota gratuit de Groq est limité par modèle : s'il est atteint, choisissez un autre modèle dans la barre latérale.

| Commande | Rôle |
|---|---|
| `python -m pytest` | Tests hors ligne, avec un LLM simulé (sans clé) |
| `python -m evaluation.tests_fonctionnels` | Tests fonctionnels réels |
| `python -m evaluation.evaluer documents` | Mesure d'une campagne (`documents`, `sources` ou `architectures`) |
| `python -m evaluation.noter` | Notation et synthèse des mesures |
| `python rapport/chiffres.py` | Tableaux et graphiques du rapport, à partir des résultats |
| `python mcp_demo.py` | Démonstration du serveur MCP |

## Architecture

```
question → garde-fous → agent ⇄ outils → vérification → réponse sourcée
                          ↑                    │
                          └──── correction ────┘
```

- **Agent unique** (par défaut) : un agent dispose des outils Documents, SQL, Web et de l'agent graphique.
- **Multi-agent** : un orchestrateur délègue aux agents Documents, SQL, Web et Graphique.

| Exigence | Fichier | Élément |
|---|---|---|
| Graphe LangGraph, limites d'itération | `agentic/graphe.py` | `construire_graphe` |
| Deux architectures | `agentic/agents.py` | `agent_unique`, `multi_agent` |
| Outils Documents, SQL, Web | `agentic/outils.py` | `chercher_documents`, `interroger_sql`, `rechercher_web` |
| SQL en lecture seule | `agentic/base_sql.py` | `executer`, `autoriser` |
| Reflection | `agentic/graphe.py` | nœud `verifier` |
| État et mémoire | `agentic/etat.py`, `agentic/graphe.py` | `Etat`, `InMemorySaver` |
| Garde-fous | `agentic/garde_fous.py` | `controler_question`, `nettoyer_reponse` |
| Erreurs, quotas, mesure des tokens | `agentic/llm.py` | `appeler` |
| Comparaison | `evaluation/` | `evaluer.py`, `noter.py` |
| Bonus : serveur MCP | `mcp_server.py` | trois outils et une ressource |
| Bonus : agent graphique | `agentic/graphique.py`, `agentic/agents.py` | `tracer`, `agent_graphique` |

Le dossier `src/` contient la chaîne documentaire reprise du mini-projet précédent.

## Base SQL

Trois tables reliées par des clés étrangères : `equipes` (51), `matchs` (116) et `tirs` (2 637), plus une vue `resultats_equipe`. Elles couvrent la Coupe du monde 2022 et la CAN 2023. Schéma : [sql/schema.sql](sql/schema.sql), création et alimentation : [sql/creer_base.py](sql/creer_base.py).

**Le fichier de la base n'est pas dans le dépôt** : la licence de StatsBomb interdit de redistribuer ses données. Le script la reconstruit à l'identique depuis la source officielle.

## Serveur MCP

`mcp_server.py` expose les outils à tout client MCP, en stdio. Exemple de configuration :

```json
{
  "mcpServers": {
    "foot-data-ia": {
      "command": "C:/chemin/agentic-rag/.venv/Scripts/python.exe",
      "args": ["C:/chemin/agentic-rag/mcp_server.py"]
    }
  }
}
```

## Sources et licences

- **Articles** (`corpus/`) : quatre articles arXiv sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), inclus sans modification. Titres, auteurs et liens dans [corpus/sources.json](corpus/sources.json).
- **Données de matchs** : [StatsBomb Open Data](https://github.com/statsbomb/open-data), usage non commercial.

<img src="rapport/captures/statsbomb.png" alt="StatsBomb" width="220">
