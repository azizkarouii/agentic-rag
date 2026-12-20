"""Paramètres du projet, regroupés en un seul endroit."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_CORPUS = RACINE / "corpus"
FICHIER_SOURCES = DOSSIER_CORPUS / "sources.json"
DOSSIER_INDEX = RACINE / "chroma_db"

# Chunking (en caractères)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Modèle multilingue : questions en français, documents en anglais
MODELE_EMBEDDING = "intfloat/multilingual-e5-small"

NOM_COLLECTION = "foot_data_ia"
TOP_K = 8

MESSAGE_REFUS = "Je ne trouve pas cette information dans le corpus."
