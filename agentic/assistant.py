"""Point d'entrée commun aux trois systèmes, avec la mesure des performances."""
import time
import uuid

from agentic import rag_classique
from agentic.agents import agent_unique, multi_agent
from agentic.config import MODELES
from agentic.etat import nouvelle_question

ARCHITECTURES = {
    "unique": "Agent unique",
    "multi": "Multi-agent",
    "classique": "RAG classique",
}


class Assistant:
    def __init__(self, architecture: str = "unique", modele: str = MODELES[0], documents_seuls: bool = False):
        self.architecture, self.modele = architecture, modele
        self.fil = uuid.uuid4().hex  # identifiant de la conversation, pour la mémoire
        if architecture == "unique":
            self.graphe = agent_unique(modele, documents_seuls)
        elif architecture == "multi":
            self.graphe = multi_agent(modele)

    def demander(self, question: str, sur_etape=None) -> dict:
        """sur_etape(etape_du_journal) est appelé au fil de l'exécution."""
        debut = time.perf_counter()
        if self.architecture == "classique":
            resultat = rag_classique.repondre(question, self.modele)
        else:
            config = {"configurable": {"thread_id": self.fil}, "recursion_limit": 40}
            vues, resultat = 0, {}
            for resultat in self.graphe.stream(nouvelle_question(question), config, stream_mode="values"):
                journal = resultat.get("journal", [])
                if sur_etape:
                    for etape in journal[vues:]:
                        sur_etape(etape)
                vues = len(journal)
        total = time.perf_counter() - debut
        appels = resultat["appels"]
        attente = sum(a["attente"] for a in appels)
        return {
            "question": question, "reponse": resultat["reponse"], "citees": resultat["citees"],
            "statut": resultat["statut"], "journal": resultat["journal"], "appels": appels,
            "mesures": {
                # L'attente imposée par le quota gratuit est retirée du temps de réponse.
                "duree": round(total - attente, 2), "attente": round(attente, 2),
                "appels_llm": len(appels), "tokens_entree": sum(a["entree"] for a in appels),
                "tokens_sortie": sum(a["sortie"] for a in appels),
            },
        }
