"""Étape 6 - Retrieval : retrouver les Top-k chunks les plus proches de la question."""
from src.config import TOP_K
from src.embeddings import vectoriser_question
from src.vector_store import ouvrir_collection

CONSIGNE_TRADUCTION = (
    "Translate the user's question into English for a search in scientific papers. "
    "Do not answer it. Return only the translation."
)


def rechercher(question: str, k: int = TOP_K) -> list[dict]:
    """Recherche sémantique par similarité cosinus (la question doit être en anglais)."""
    resultat = ouvrir_collection().query(
        query_embeddings=[vectoriser_question(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    lignes = zip(
        resultat["ids"][0], resultat["documents"][0],
        resultat["metadatas"][0], resultat["distances"][0],
    )
    return [
        {"rang": rang, "id": id_, "texte": texte, "metadata": meta, "score": round(1 - distance, 3)}
        for rang, (id_, texte, meta, distance) in enumerate(lignes, start=1)
    ]
