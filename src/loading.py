"""Étape 1 - Loading : charger les fichiers PDF du corpus."""
import json
from dataclasses import dataclass

import pymupdf

from src.config import DOSSIER_CORPUS, FICHIER_SOURCES


@dataclass
class Document:
    fichier: str
    titre: str
    url: str
    licence: str
    taille_ko: int
    pages: list[str]  # texte brut de chaque page


def est_suite(precedent, bloc) -> bool:
    """Indique si un bloc prolonge la phrase du bloc précédent.

    Certains PDF renvoient chaque ligne comme un bloc séparé, et une phrase peut
    aussi continuer dans la colonne suivante.
    """
    texte_precedent, texte = precedent[4].strip(), bloc[4].strip()
    if not texte_precedent or not texte or texte_precedent[-1] in ".:!?":
        return False
    hauteur_ligne = (precedent[3] - precedent[1]) / (texte_precedent.count("\n") + 1)
    ecart = (bloc[1] - precedent[3]) / hauteur_ligne
    ligne_suivante = -0.3 < ecart <= 0.55 and -16 < bloc[0] - precedent[0] < 5
    colonne_suivante = ecart < -5 and texte[0].islower()
    return ligne_suivante or colonne_suivante


def extraire_pages(chemin) -> list[str]:
    """Extrait le texte page par page ; une ligne vide sépare deux paragraphes."""
    pages = []
    with pymupdf.open(chemin) as pdf:
        for page in pdf:
            texte, precedent = "", None
            for bloc in page.get_text("blocks"):
                if bloc[6] != 0 or not bloc[4].strip():
                    continue  # image ou bloc vide
                if precedent:
                    texte += "\n" if est_suite(precedent, bloc) else "\n\n"
                texte += bloc[4].strip()
                precedent = bloc
            pages.append(texte)
    return pages


def charger_documents() -> list[Document]:
    """Charge tous les documents décrits dans corpus/sources.json."""
    documents = []
    for source in json.loads(FICHIER_SOURCES.read_text(encoding="utf-8")):
        chemin = DOSSIER_CORPUS / source["fichier"]
        documents.append(
            Document(
                fichier=source["fichier"],
                titre=source["titre"],
                url=source["url"],
                licence=source["licence"],
                taille_ko=round(chemin.stat().st_size / 1024),
                pages=extraire_pages(chemin),
            )
        )
    return documents
