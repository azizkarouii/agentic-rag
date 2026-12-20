"""Accès unique au LLM : limites de débit, erreurs et mesure des coûts."""
import os
import time
from functools import lru_cache

import groq
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from agentic.config import ATTENTE_MAX, MAX_TOKENS_REPONSE
from src.config import RACINE


class ErreurLLM(RuntimeError):
    """Erreur à montrer telle quelle à l'utilisateur."""


class QuotaEpuise(ErreurLLM):
    """Limite journalière atteinte."""


@lru_cache(maxsize=None)
def client(modele: str, max_tokens: int) -> ChatGroq:
    load_dotenv(RACINE / ".env")
    if not os.getenv("GROQ_API_KEY"):
        raise ErreurLLM("Clé absente : créez un fichier .env contenant GROQ_API_KEY=votre_cle_groq.")
    options = {"reasoning_effort": "low"} if "gpt-oss" in modele else {}
    # Les nouvelles tentatives sont gérées ici, pour mesurer l'attente à part.
    return ChatGroq(model=modele, temperature=0, max_retries=0, max_tokens=max_tokens, **options)


def delai_avant_reprise(erreur: groq.RateLimitError) -> float:
    try:
        return float(erreur.response.headers.get("retry-after", 20))
    except ValueError:
        return 20.0


def appeler(messages, role: str, modele: str, outils=None, choix_outil: str | None = None,
            json_mode: bool = False, max_tokens: int = MAX_TOKENS_REPONSE) -> tuple[AIMessage, dict]:
    """Appelle le LLM et renvoie sa réponse avec le relevé de l'appel (tokens, durées)."""
    llm = client(modele, max_tokens)
    if outils:
        llm = llm.bind_tools(outils, tool_choice=choix_outil)
    if json_mode:
        llm = llm.bind(response_format={"type": "json_object"})
    attente, echecs = 0.0, 0
    while True:
        debut = time.perf_counter()
        try:
            reponse = llm.invoke(messages)
            break
        except groq.RateLimitError as erreur:
            delai = delai_avant_reprise(erreur) + 0.5
            if delai > ATTENTE_MAX:
                raise QuotaEpuise(
                    f"Quota Groq atteint pour {modele} (nouvel essai possible dans "
                    f"{delai / 60:.0f} min). Choisissez un autre modèle."
                ) from erreur
            time.sleep(delai)
            attente += time.perf_counter() - debut
        except groq.APIConnectionError as erreur:
            echecs += 1
            if echecs > 2:
                raise ErreurLLM("Connexion à Groq impossible. Vérifiez Internet.") from erreur
            time.sleep(2 * echecs)
        except groq.AuthenticationError as erreur:
            raise ErreurLLM("Clé Groq refusée. Vérifiez GROQ_API_KEY dans .env.") from erreur
        except groq.APIStatusError as erreur:
            # Le modèle produit parfois un appel d'outil ou un JSON mal formé : on réessaie.
            echecs += 1
            if echecs > 2:
                raise ErreurLLM(f"Erreur du service Groq ({erreur.status_code}).") from erreur
            time.sleep(1)
    usage = reponse.usage_metadata or {}
    return reponse, {
        "role": role,
        "modele": modele,
        "entree": usage.get("input_tokens", 0),
        "sortie": usage.get("output_tokens", 0),
        "duree": round(time.perf_counter() - debut, 3),
        "attente": round(attente, 3),
        "echecs": echecs,
    }
