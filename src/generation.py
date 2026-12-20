"""Étape 8 - Answer Generation : relier la réponse du LLM à ses sources."""
import re

from src.config import MESSAGE_REFUS


def extraire_sources(reponse: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """Garde les chunks réellement cités et retire les numéros qui n'existent pas."""
    reponse = re.sub(r"【(\d+)[^】]*】", r"[\1]", reponse)
    reponse = re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")),
        reponse,
    )
    if MESSAGE_REFUS in reponse and not re.search(r"\[\d+\]", reponse):
        return MESSAGE_REFUS, []
    par_rang = {chunk["rang"]: chunk for chunk in chunks}
    reponse = re.sub(
        r"\[(\d+)\]", lambda m: m[0] if int(m[1]) in par_rang else "", reponse
    )
    cites = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reponse)})
    return reponse, [par_rang[n] for n in cites]
