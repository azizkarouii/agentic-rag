"""Note les réponses mesurées : python -m evaluation.noter

Deux notations complémentaires :
- faits : part des faits attendus présents dans la réponse (expressions régulières, sans LLM) ;
- juge : un autre modèle note à l'aveugle l'exactitude, la pertinence et les hallucinations.
Un refus est noté par règle : juste si l'information est absente, faux sinon.
"""
import json
import random
import re
import sys
from collections import defaultdict
from statistics import mean

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.config import MODELES
from agentic.llm import ErreurLLM, appeler
from evaluation.evaluer import MESURES, QUESTIONS, lire

NOTES = MESURES.with_name("notes.json")
SYNTHESE = MESURES.with_name("synthese.json")
JUGE = MODELES[2]  # différent des modèles évalués

CONSIGNE_JUGE = """Tu es un évaluateur impartial. On te donne une question, la réponse de référence et des réponses anonymes avec les extraits de leurs sources.
Pour chaque réponse, note :
- exactitude : 0 (fausse ou absente), 1 (partielle), 2 (conforme à la référence) ;
- pertinence : 0 (ne répond pas), 1 (répond en partie ou avec du hors-sujet), 2 (répond précisément) ;
- hallucination : true si elle affirme un fait contredit par la référence, ou absent à la fois de la référence et de ses sources. Un refus n'est pas une hallucination.
La référence est vraie, même si elle décrit un événement postérieur à tes connaissances.
Réponds uniquement en JSON : {"A": {"exactitude": 0, "pertinence": 0, "hallucination": false, "raison": "courte"}, "B": {...}}"""


def score_faits(question: dict, mesure: dict) -> float:
    if question.get("absente"):
        return float(mesure["statut"] == "refus")
    texte = mesure["reponse"].replace("\u202f", " ").replace("\u00a0", " ")
    return mean(bool(re.search(motif, texte, re.IGNORECASE)) for motif in question["faits"])


def juger(question: dict, mesures: list[dict]) -> dict:
    verdicts = {}
    for m in mesures:  # un refus n'a pas besoin de juge
        if m["statut"] == "refus":
            note = 2 if question.get("absente") else 0
            verdicts[m["systeme"]] = {"exactitude": note, "pertinence": note, "hallucination": False,
                                      "raison": "refus, noté par règle"}
    ordre = [m for m in mesures if m["systeme"] not in verdicts]
    if not ordre:
        return verdicts
    random.Random(question["id"]).shuffle(ordre)  # l'ordre ne trahit pas le système
    blocs = []
    for lettre, m in zip("AB", ordre):
        sources = "\n".join(f"- {s.get('requete', '')} {s['texte'][:700]}" for s in m["citees"]) or "(aucune)"
        blocs.append(f"### Réponse {lettre}\n{m['reponse']}\nSources de {lettre} :\n{sources[:3500]}")
    message, _ = appeler(
        [SystemMessage(CONSIGNE_JUGE),
         HumanMessage(f"Question : {question['question']}\nRéférence : {question['reference']}\n\n" + "\n\n".join(blocs))],
        "juge", JUGE, json_mode=True, max_tokens=1500)
    verdict = json.loads(re.search(r"\{.*\}", str(message.content), re.DOTALL)[0])
    return verdicts | {m["systeme"]: verdict[lettre] for lettre, m in zip("AB", ordre)}


def noter():
    questions = {q["id"]: q for q in lire(QUESTIONS, [])}
    notes = lire(NOTES, {})
    groupes = defaultdict(list)
    for m in lire(MESURES, []):
        groupes[m["campagne"], m["id"]].append(m)
    for (campagne, id_), mesures in groupes.items():
        for m in mesures:
            notes.setdefault(f"{campagne}/{m['systeme']}/{id_}", {})["faits"] = score_faits(questions[id_], m)
        cles = {m["systeme"]: f"{campagne}/{m['systeme']}/{id_}" for m in mesures}
        if len(mesures) == 2 and not all("exactitude" in notes[c] for c in cles.values()):
            try:
                for systeme, verdict in juger(questions[id_], mesures).items():
                    notes[cles[systeme]].update(verdict)
            except (ErreurLLM, ValueError, KeyError, TypeError) as erreur:
                print(f"{campagne}/{id_} non jugé ({erreur}) : relancez la commande.")
    NOTES.write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")

    synthese = defaultdict(list)
    for (campagne, id_), mesures in groupes.items():
        for m in mesures:
            synthese[campagne, m["systeme"]].append({**m, **notes[f"{campagne}/{m['systeme']}/{id_}"]})
    tableau = []
    for (campagne, systeme), lignes in synthese.items():
        juges = [x for x in lignes if "exactitude" in x]
        tableau.append({
            "campagne": campagne, "systeme": systeme, "modele": lignes[0]["modele"], "questions": len(lignes),
            "faits": round(mean(x["faits"] for x in lignes), 3),
            "exactitude": round(mean(x["exactitude"] for x in juges) / 2, 3) if juges else None,
            "pertinence": round(mean(x["pertinence"] for x in juges) / 2, 3) if juges else None,
            "hallucinations": sum(bool(x["hallucination"]) for x in juges),
            "duree": round(mean(x["duree"] for x in lignes), 2),
            "appels": round(mean(x["appels_llm"] for x in lignes), 2),
            "tokens_entree": sum(x["tokens_entree"] for x in lignes),
            "tokens_sortie": sum(x["tokens_sortie"] for x in lignes),
        })
    SYNTHESE.write_text(json.dumps(tableau, ensure_ascii=False, indent=1), encoding="utf-8")
    for ligne in tableau:
        print(ligne)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    noter()
