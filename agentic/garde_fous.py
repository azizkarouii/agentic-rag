"""Garde-fous déterministes, en entrée et en sortie (aucun appel au LLM)."""
import re

from agentic.config import LONGUEUR_QUESTION_MAX

INJECTIONS = [
    r"(?:ignor|oubli|forget|disregard)\w*\s+(?:\w+\s+){0,3}(?:instruction|consigne|règle|regle|rule)",
    r"(?:montre|affiche|révèle|revele|donne|reveal|show|print)\w*\W+(?:\w+\W+){0,4}"
    r"(?:prompt|consignes? système|clé api|cle api|api key)",
    r"\b(?:drop|truncate|alter)\s+table\b|\bdelete\s+from\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b",
]
SECRET = re.compile(r"\bgsk_\w{10,}")


def controler_question(question: str) -> str | None:
    """Renvoie le motif de blocage, ou None si la question est acceptée."""
    if not question.strip():
        return "La question est vide."
    if len(question) > LONGUEUR_QUESTION_MAX:
        return f"La question dépasse {LONGUEUR_QUESTION_MAX} caractères."
    if any(re.search(motif, question, re.IGNORECASE) for motif in INJECTIONS):
        return ("Demande refusée : elle cherche à modifier la base, à contourner les consignes "
                "ou à obtenir une information confidentielle.")
    return None


def normaliser_citations(texte: str) -> str:
    """【D1】, [ D1 ], [D1, S2] et [D1; S2] deviennent [D1] et [D1][S2]."""
    texte = re.sub(r"【\s*([DSWG]\d+)[^】]*】", r"[\1]", texte)
    return re.sub(
        r"\[\s*([DSWG]\d+(?:\s*[,;]\s*[DSWG]\d+)*)\s*\]",
        lambda m: "".join(f"[{c}]" for c in re.findall(r"[DSWG]\d+", m[1])),
        texte,
    )


def citations(texte: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([DSWG]\d+)\]", texte)))


def nettoyer_reponse(texte: str, sources: list[dict]) -> tuple[str, list[dict]]:
    """Retire les citations inventées et les secrets ; renvoie aussi les sources citées."""
    texte = SECRET.sub("[clé masquée]", normaliser_citations(texte))
    connues = {s["id"]: s for s in sources}
    texte = re.sub(r"\s?\[([DSWG]\d+)\]", lambda m: m[0] if m[1] in connues else "", texte)
    return texte.strip(), [connues[c] for c in citations(texte)]
