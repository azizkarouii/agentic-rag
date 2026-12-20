"""RAG classique du mini-projet précédent, mesuré dans les mêmes conditions que les agents."""
from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import appeler
from src.config import MESSAGE_REFUS
from src.generation import extraire_sources
from src.prompting import construire_messages
from src.retrieval import CONSIGNE_TRADUCTION, rechercher


def repondre(question: str, modele: str) -> dict:
    """Enchaînement fixe : traduction, recherche, réponse."""
    traduction, appel1 = appeler([SystemMessage(CONSIGNE_TRADUCTION), HumanMessage(question)],
                                 "traduction", modele, max_tokens=500)
    requete = str(traduction.content).strip() or question
    chunks = rechercher(requete)
    message, appel2 = appeler(construire_messages(question, chunks), "réponse", modele)
    texte, citees = extraire_sources(str(message.content).strip() or MESSAGE_REFUS, chunks)
    sources = [
        {"id": str(c["rang"]), "type": "document", "titre": c["metadata"]["titre"],
         "fichier": c["metadata"]["source"], "page": c["metadata"]["page"],
         "url": c["metadata"]["url"], "texte": c["texte"]}
        for c in citees
    ]
    return {
        "question": question, "reponse": texte, "citees": sources, "appels": [appel1, appel2],
        "statut": "refus" if texte == MESSAGE_REFUS else "ok",
        "journal": [
            {"agent": "RAG classique", "type": "décision", "outil": "chercher_documents", "detail": requete},
            {"agent": "RAG classique", "type": "observation", "outil": "chercher_documents", "ok": True,
             "detail": f"{len(chunks)} chunks récupérés"},
        ],
    }
