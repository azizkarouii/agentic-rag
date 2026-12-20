"""Construction d'un agent LangGraph.

entrée → agent ⇄ outils → vérification (Reflection) → sortie

Le même constructeur sert à l'agent unique, à l'orchestrateur et aux agents spécialisés :
seuls changent les outils, les consignes et les options.
"""
import json
import re
import time
from collections import Counter

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agentic.config import (HORS_PERIMETRE, MAX_CARACTERES_CONTEXTE, MAX_CORRECTIONS,
                            MAX_ITERATIONS, MEMOIRE_TOURS, REFUS)
from agentic.etat import Etat
from agentic.garde_fous import citations, controler_question, nettoyer_reponse, normaliser_citations
from agentic.llm import appeler

CONSIGNE_VERIFICATION = """Tu vérifies la réponse d'un assistant à partir de ses seules sources.
Contrôle : 1) chaque fait et chaque chiffre est présent dans la source citée, et aucune déduction (victoire, défaite, record, cause) ne va au-delà de ce qu'elle montre ; 2) la réponse traite toute la question ; 3) pour une source SQL, la requête correspond bien à la question.
Ne critique ni le style, ni une information que l'assistant signale lui-même comme introuvable.
Réponds uniquement en JSON : {"valide": true ou false, "probleme": "une phrase, vide si valide", "conseil": "correction ou nouvelle recherche à faire, vide si valide"}"""


def renumeroter(texte: str, nouvelles: list[dict], existantes: list[dict]) -> tuple[str, list[dict]]:
    """Donne aux sources d'un outil des numéros uniques pour toute la question."""
    compteur = Counter(s["id"][0] for s in existantes)
    table = {}
    for source in nouvelles:
        lettre = source["id"][0]
        compteur[lettre] += 1
        table[source["id"]] = f"{lettre}{compteur[lettre]}"
    texte = re.sub(r"\[([DSWG]\d+)\]", lambda m: f"[{table.get(m[1], m[1])}]", texte)
    return texte, [{**s, "id": table[s["id"]]} for s in nouvelles]


def alleger(messages: list) -> list:
    """Raccourcit les plus anciens résultats d'outils si le contexte devient trop long."""
    messages = list(messages)
    for i, message in enumerate(messages):
        if sum(len(str(m.content)) for m in messages) <= MAX_CARACTERES_CONTEXTE:
            break
        if isinstance(message, ToolMessage) and len(message.content) > 1500:
            court = message.content[:1500] + "\n(suite retirée)"
            messages[i] = message.model_copy(update={"content": court})
    return messages


def lire_verdict(texte: str) -> dict:
    """Un verdict illisible vaut « valide » : la vérification ne doit jamais bloquer la réponse."""
    trouve = re.search(r"\{.*\}", texte, re.DOTALL)
    try:
        verdict = json.loads(trouve[0]) if trouve else {}
    except ValueError:
        verdict = {}
    return verdict if isinstance(verdict.get("valide"), bool) else {"valide": True, "illisible": True}


def construire_graphe(nom: str, outils: list, consignes: str, modele: str, *, principal: bool = True,
                      max_iterations: int = MAX_ITERATIONS, arret_direct: bool = False, memoire=None):
    """principal : active garde-fous, mémoire et vérification (inutiles pour un spécialiste).
    arret_direct : termine dès qu'un outil a réussi, sans nouvel appel au LLM."""
    par_nom = {outil.name: outil for outil in outils}

    def noter(type_: str, detail: str, **extra) -> dict:
        return {"agent": nom, "type": type_, "detail": detail, **extra}

    # ---- nœuds
    def entree(etat: Etat) -> dict:
        motif = controler_question(etat["question"]) if principal else None
        if motif:
            return {"reponse": motif, "statut": "bloque",
                    "journal": etat["journal"] + [noter("garde-fou", motif, ok=False)]}
        return {"messages": [HumanMessage(etat["question"])]}

    def agent(etat: Etat) -> dict:
        passe = []
        if principal:
            for echange in etat.get("historique", [])[-MEMOIRE_TOURS:]:
                passe += [HumanMessage(echange["question"]), AIMessage(echange["reponse"])]
        messages = [SystemMessage(consignes), *passe, *alleger(etat["messages"])]
        derniere = etat["iterations"] >= max_iterations - 1
        if derniere:
            messages.append(HumanMessage(
                "Limite de recherches atteinte : réponds maintenant avec les informations obtenues, "
                "et signale ce qui manque."))
        reponse, appel = appeler(messages, nom, modele, outils, choix_outil="none" if derniere else "auto")
        journal = list(etat["journal"])
        if derniere:
            reponse = AIMessage(reponse.content)  # ignore un éventuel appel d'outil
            journal.append(noter("limite", f"{max_iterations} itérations atteintes", ok=False))
        for a in reponse.tool_calls:
            journal.append(noter("décision", " ".join(str(v) for v in a["args"].values()), outil=a["name"]))
        if not reponse.tool_calls:
            journal.append(noter("rédaction", "Réponse proposée"))
        return {
            "messages": etat["messages"] + [reponse], "appels": etat["appels"] + [appel],
            "iterations": etat["iterations"] + 1, "journal": journal,
            "reponse": "" if reponse.tool_calls else normaliser_citations(str(reponse.content).strip()),
        }

    def executer_outils(etat: Etat) -> dict:
        messages, sources = list(etat["messages"]), list(etat["sources"])
        journal, appels, reponse = list(etat["journal"]), list(etat["appels"]), ""
        deja_vus = {(a["name"], json.dumps(a["args"], sort_keys=True))
                    for m in messages[:-1] if isinstance(m, AIMessage) for a in m.tool_calls}
        for demande in messages[-1].tool_calls:
            debut = time.perf_counter()
            cle = (demande["name"], json.dumps(demande["args"], sort_keys=True))
            artefact = {}
            if demande["name"] not in par_nom:
                texte = f"ÉCHEC : l'outil {demande['name']} n'existe pas."
            elif cle in deja_vus:
                texte = ("ÉCHEC : recherche déjà faite, son résultat figure plus haut dans la conversation. "
                         "S'il suffit, réponds maintenant en le citant.")
            else:
                try:
                    resultat = par_nom[demande["name"]].invoke({**demande, "type": "tool_call"})
                    texte, artefact = str(resultat.content), resultat.artifact or {}
                except (ValueError, TypeError) as erreur:  # arguments invalides
                    texte = f"ÉCHEC : arguments invalides ({str(erreur)[:200]})."
            deja_vus.add(cle)
            texte, nouvelles = renumeroter(texte, artefact.get("sources", []), sources)
            sources += nouvelles
            appels += artefact.get("appels", [])
            journal += artefact.get("journal", [])
            insuffisant = artefact.get("insuffisant", True)
            apercu = texte if insuffisant else (
                f"{len(nouvelles)} source(s) : {', '.join(s['id'] for s in nouvelles)}")
            if insuffisant:
                texte += "\nRésultat insuffisant : reformule la requête ou essaie une autre source."
            journal.append(noter("observation", apercu[:400], outil=demande["name"], ok=not insuffisant,
                                 duree=round(time.perf_counter() - debut, 2)))
            messages.append(ToolMessage(texte, tool_call_id=demande["id"], name=demande["name"]))
            if arret_direct and not insuffisant:
                reponse = texte
        return {"messages": messages, "sources": sources, "journal": journal, "appels": appels,
                "reponse": reponse}

    def verifier(etat: Etat) -> dict:
        citees = [s for s in etat["sources"] if s["id"] in citations(etat["reponse"])]
        appels = etat["appels"]
        if not citees:  # contrôle gratuit : inutile d'appeler le LLM
            verdict = {"valide": False, "probleme": "aucune source n'est citée",
                       "conseil": "cite les numéros des sources utilisées, ou cherche l'information"}
        else:
            extraits = "\n\n".join(
                f"[{s['id']}] {s['titre']}\n" + (f"Requête : {s['requete']}\n" if "requete" in s else "")
                + s["texte"][:1200] for s in citees)
            message, appel = appeler(
                [SystemMessage(CONSIGNE_VERIFICATION),
                 HumanMessage(f"Question : {etat['question']}\n\nRéponse : {etat['reponse']}\n\n"
                              f"Sources :\n{extraits}")],
                "vérificateur", modele, json_mode=True, max_tokens=700)
            verdict, appels = lire_verdict(str(message.content)), appels + [appel]
        if verdict["valide"]:
            detail = "Verdict illisible, ignoré" if verdict.get("illisible") else "Réponse validée"
            return {"appels": appels, "journal": etat["journal"] + [noter("vérification", detail, ok=True)]}
        probleme, conseil = verdict.get("probleme", ""), verdict.get("conseil", "")
        retour = HumanMessage(
            f"Vérification automatique : {probleme}. Conseil : {conseil}. "
            "Corrige ta réponse ou fais une nouvelle recherche, puis donne la réponse complète, "
            "sans mentionner cette vérification.")
        return {"messages": etat["messages"] + [retour], "appels": appels, "reponse": "",
                "corrections": etat["corrections"] + 1,
                "journal": etat["journal"] + [noter("vérification", f"À corriger : {probleme}", ok=False)]}

    def sortie(etat: Etat) -> dict:
        if etat["statut"] == "bloque":
            return {}
        reponse, citees = nettoyer_reponse(etat["reponse"] or REFUS, etat["sources"])
        if HORS_PERIMETRE[:40] in reponse:
            reponse, citees, statut = HORS_PERIMETRE, [], "hors_perimetre"
        elif REFUS in reponse and not citees:
            reponse, statut = REFUS, "refus"
        else:
            statut = "ok"
        # Un graphique produit est toujours montré, même si le texte oublie de le citer.
        citees += [s for s in etat["sources"] if s["type"] == "graphique" and s not in citees]
        resultat = {"reponse": reponse, "citees": citees, "statut": statut}
        if principal:
            sans_citation = re.sub(r"\s?\[[DSWG]\d+\]", "", reponse)
            resultat["historique"] = (etat.get("historique", []) + [
                {"question": etat["question"], "reponse": sans_citation}])[-MEMOIRE_TOURS:]
        return resultat

    # ---- transitions
    def apres_entree(etat: Etat) -> str:
        return "sortie" if etat["statut"] == "bloque" else "agent"

    def apres_agent(etat: Etat) -> str:
        if etat["messages"][-1].tool_calls:
            return "outils"
        refus = REFUS in etat["reponse"] or HORS_PERIMETRE[:40] in etat["reponse"]
        a_verifier = (principal and etat["sources"] and not refus
                      and etat["corrections"] < MAX_CORRECTIONS and etat["iterations"] < max_iterations)
        return "verification" if a_verifier else "sortie"

    def si_reponse_prete(etat: Etat) -> str:
        return "sortie" if etat["reponse"] else "agent"

    graphe = StateGraph(Etat)
    graphe.add_node("entree", entree)
    graphe.add_node("agent", agent)
    graphe.add_node("outils", executer_outils)
    graphe.add_node("sortie", sortie)
    graphe.add_edge(START, "entree")
    graphe.add_conditional_edges("entree", apres_entree, ["agent", "sortie"])
    destinations = ["outils", "sortie"]
    if principal:
        graphe.add_node("verification", verifier)
        graphe.add_conditional_edges("verification", si_reponse_prete, ["agent", "sortie"])
        destinations.append("verification")
    graphe.add_conditional_edges("agent", apres_agent, destinations)
    graphe.add_conditional_edges("outils", si_reponse_prete, ["agent", "sortie"])
    graphe.add_edge("sortie", END)
    return graphe.compile(checkpointer=memoire)
