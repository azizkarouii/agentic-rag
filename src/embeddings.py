"""Étape 4 - Embeddings : transformer les textes en vecteurs."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import MODELE_EMBEDDING


@lru_cache(maxsize=1)
def charger_modele() -> SentenceTransformer:
    return SentenceTransformer(MODELE_EMBEDDING, device="cpu")


# Les modèles E5 exigent les préfixes « passage: » et « query: ».
def vectoriser_chunks(textes: list[str]) -> list[list[float]]:
    return charger_modele().encode(
        [f"passage: {texte}" for texte in textes], normalize_embeddings=True
    ).tolist()


def vectoriser_question(question: str) -> list[float]:
    return charger_modele().encode(f"query: {question}", normalize_embeddings=True).tolist()
