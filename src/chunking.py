"""Étape 3 - Chunking & Metadata : découper le texte et garder sa provenance."""
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.loading import Document
from src.preprocessing import nettoyer_pages


@dataclass
class Chunk:
    id: str
    texte: str
    metadata: dict


def creer_chunks(documents: list[Document]) -> list[Chunk]:
    """Découpe page par page, pour que chaque chunk ait un numéro de page exact."""
    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks = []
    for document in documents:
        for numero, page in enumerate(nettoyer_pages(document.pages), start=1):
            for position, texte in enumerate(decoupeur.split_text(page), start=1):
                identifiant = f"{document.fichier.removesuffix('.pdf')}_p{numero}_c{position}"
                metadata = {
                    "source": document.fichier,
                    "titre": document.titre,
                    "page": numero,
                    "chunk": position,
                    "url": document.url,
                }
                chunks.append(Chunk(identifiant, texte, metadata))
    return chunks
