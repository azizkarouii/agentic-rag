"""Étape 2 - Parsing & Preprocessing : nettoyer le texte extrait des PDF."""
import re
import unicodedata
from collections import Counter

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
LIGNES_DE_BORD = 3  # zone où chercher en-têtes, pieds de page et numéros


def corriger_caracteres(texte: str) -> str:
    """Remplace les ligatures et supprime les caractères illisibles."""
    for ligature, lettres in LIGATURES.items():
        texte = texte.replace(ligature, lettres)
    texte = unicodedata.normalize("NFC", texte).replace("\u00a0", " ")
    return "".join(
        c for c in texte
        if c == "\n" or (c != "\ufffd" and unicodedata.category(c) not in ("Cc", "Co", "Cf"))
    )


def lignes_de_bord(page: str) -> set[str]:
    lignes = [ligne.strip() for ligne in page.split("\n") if ligne.strip()]
    return set(lignes[:LIGNES_DE_BORD] + lignes[-LIGNES_DE_BORD:])


def supprimer_bruit(pages: list[str]) -> list[str]:
    """Retire tampon arXiv, numéros de page et en-têtes répétés sur 3 pages ou plus."""
    compteur = Counter(ligne for page in pages for ligne in lignes_de_bord(page))
    resultat = []
    for page in pages:
        bords = lignes_de_bord(page)
        gardees = []
        for ligne in page.split("\n"):
            nue = ligne.strip()
            est_bruit = re.match(r"arXiv:\d{4}\.\d+", nue) or (
                nue in bords and (re.fullmatch(r"\d{1,3}", nue) or compteur[nue] >= 3)
            )
            if not est_bruit:
                gardees.append(ligne)
        resultat.append("\n".join(gardees))
    return resultat


def recoller_cesures(texte: str, vocabulaire: set[str]) -> str:
    """Recolle « compu-/tation », mais garde « low-/dimensional » si ce mot composé existe."""
    def fusion(m):
        compose = f"{m[1]}-{m[2]}"
        return compose if compose.lower() in vocabulaire else m[1] + m[2]

    return re.sub(r"(\w+)-\n(\w+)", fusion, texte)


def reformer_paragraphes(texte: str) -> str:
    """Supprime les retours à la ligne internes aux blocs."""
    blocs = (re.sub(r"\s+", " ", bloc).strip() for bloc in re.split(r"\n\s*\n", texte))
    return "\n\n".join(bloc for bloc in blocs if bloc)


def couper_bibliographie(pages: list[str]) -> list[str]:
    """Retire la bibliographie finale : ses titres d'articles polluent la recherche."""
    for i in range(len(pages) // 2, len(pages)):
        titre = re.search(r"^\s*(?:\d+\.?\s*)?references\s*$", pages[i], re.I | re.M)
        if titre:
            return pages[:i] + [pages[i][: titre.start()]] + [""] * (len(pages) - i - 1)
    return pages


def nettoyer_pages(pages: list[str]) -> list[str]:
    """Applique tous les traitements. L'ordre et le nombre de pages sont conservés."""
    pages = supprimer_bruit([corriger_caracteres(page) for page in pages])
    pages = couper_bibliographie(pages)
    vocabulaire = set(re.findall(r"\w+-\w+", "\n".join(pages).lower()))
    return [reformer_paragraphes(recoller_cesures(page, vocabulaire)) for page in pages]
