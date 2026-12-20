"""État partagé par les nœuds des graphes."""
from typing import TypedDict


class Etat(TypedDict, total=False):
    question: str
    historique: list[dict]   # mémoire : échanges précédents, conservés par le checkpointer
    messages: list           # messages de la question en cours
    sources: list[dict]      # tout ce que les outils ont renvoyé, numéroté D1, S1, W1...
    journal: list[dict]      # trace : décisions, observations, vérifications
    appels: list[dict]       # relevé de chaque appel au LLM
    iterations: int
    corrections: int
    reponse: str
    citees: list[dict]       # sources réellement citées dans la réponse
    statut: str              # "ok", "refus", "hors_perimetre" ou "bloque"


def nouvelle_question(question: str) -> Etat:
    """Remet à zéro tout ce qui concerne la question ; l'historique n'est pas touché."""
    return Etat(question=question.strip(), messages=[], sources=[], journal=[], appels=[],
                iterations=0, corrections=0, reponse="", citees=[], statut="")
