"""Étape 5 - Indexing & Storage : stocker les vecteurs dans ChromaDB (index HNSW, cosinus)."""
from functools import lru_cache

import chromadb

from src.chunking import Chunk
from src.config import DOSSIER_INDEX, NOM_COLLECTION
from src.embeddings import vectoriser_chunks


@lru_cache(maxsize=1)
def client_chroma():
    return chromadb.PersistentClient(path=str(DOSSIER_INDEX))


def ouvrir_collection():
    return client_chroma().get_or_create_collection(
        NOM_COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,  # les vecteurs sont calculés dans embeddings.py
    )


def indexer_chunks(chunks: list[Chunk]):
    """Reconstruit l'index à partir de zéro."""
    # Le titre de l'article situe le passage : il est vectorisé avec le texte du chunk.
    vecteurs = vectoriser_chunks([f"{c.metadata['titre']}. {c.texte}" for c in chunks])
    if NOM_COLLECTION in [c.name for c in client_chroma().list_collections()]:
        client_chroma().delete_collection(NOM_COLLECTION)
    collection = ouvrir_collection()
    collection.add(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.texte for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
        embeddings=vecteurs,
    )
    return collection


def infos_index() -> dict:
    """Nombre de vecteurs stockés et dimension réelle."""
    collection = ouvrir_collection()
    extrait = collection.get(limit=1, include=["embeddings"])["embeddings"]
    return {
        "vecteurs": collection.count(),
        "dimension": len(extrait[0]) if len(extrait) else 0,
    }
