"""Étapes 1 à 5 : construction de l'index documentaire."""
from src.chunking import creer_chunks
from src.loading import charger_documents
from src.vector_store import indexer_chunks, infos_index


def construire_index() -> dict:
    indexer_chunks(creer_chunks(charger_documents()))
    return infos_index()
