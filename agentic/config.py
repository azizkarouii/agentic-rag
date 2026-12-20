"""Paramètres du système agentique."""
from src.config import RACINE

BASE_SQL = RACINE / "sql" / "football.db"
SCHEMA_SQL = RACINE / "sql" / "schema.sql"
DOSSIER_GRAPHIQUES = RACINE / "graphiques"

# Chaque modèle a son propre quota gratuit chez Groq : en changer permet de continuer.
MODELES = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

MAX_ITERATIONS = 6        # décisions de l'agent par question
MAX_ITERATIONS_SPECIALISTE = 3
MAX_CORRECTIONS = 1       # retours imposés par la vérification
MEMOIRE_TOURS = 4         # échanges précédents transmis au LLM
MAX_TOKENS_REPONSE = 1200
MAX_CARACTERES_CONTEXTE = 20_000  # environ 5 500 tokens, sous la limite de 8 000 par minute
ATTENTE_MAX = 90          # secondes d'attente acceptées si la limite par minute est atteinte

LIGNES_SQL_MAX = 30
DUREE_SQL_MAX = 5         # secondes
RESULTATS_WEB = 5
LONGUEUR_QUESTION_MAX = 1000

REFUS = "Je ne trouve pas cette information dans les sources disponibles."
HORS_PERIMETRE = (
    "Cette demande sort de mon périmètre : je réponds aux questions sur le football, "
    "ses statistiques et l'usage de la data et de l'IA dans ce sport."
)
