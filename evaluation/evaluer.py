"""Mesure les systèmes sur les mêmes questions. Reprenable : ce qui est déjà mesuré n'est pas refait.

python -m evaluation.evaluer documents        RAG classique / agent, documents seuls
python -m evaluation.evaluer sources          RAG classique / agent avec SQL et Web
python -m evaluation.evaluer architectures    agent unique / multi-agent
"""
import json
import sys
from pathlib import Path

from agentic.assistant import Assistant
from agentic.config import MODELES
from agentic.llm import ErreurLLM, QuotaEpuise
from src.retrieval import rechercher

ICI = Path(__file__).resolve().parent
QUESTIONS = ICI / "questions.json"
MESURES = ICI.parent / "resultats" / "mesures.json"

# campagne : (modèle, systèmes comparés). Un seul modèle par campagne, pour une comparaison équitable.
CAMPAGNES = {
    "documents": (MODELES[0], ["classique", "unique_documents"]),
    "sources": (MODELES[0], ["classique", "unique"]),
    "architectures": (MODELES[1], ["unique", "multi"]),
}


def lire(chemin: Path, defaut):
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else defaut


def creer(systeme: str, modele: str) -> Assistant:
    if systeme == "unique_documents":
        return Assistant("unique", modele, documents_seuls=True)
    return Assistant(systeme, modele)


def mesurer(campagne: str):
    modele, systemes = CAMPAGNES[campagne]
    mesures = lire(MESURES, [])
    faites = {(m["campagne"], m["systeme"], m["id"]) for m in mesures}
    rechercher("warm up")  # charge le modèle d'embedding avant de chronométrer
    for question in lire(QUESTIONS, []):
        if campagne not in question["campagnes"]:
            continue
        for systeme in systemes:  # les systèmes alternent sur chaque question
            if (campagne, systeme, question["id"]) in faites:
                continue
            try:
                # Un assistant neuf par question : pas de mémoire d'une question à l'autre.
                r = creer(systeme, modele).demander(question["question"])
            except QuotaEpuise as erreur:
                print(f"\nArrêt : {erreur}\nRelancez la même commande plus tard, la mesure reprendra ici.")
                return
            except ErreurLLM as erreur:
                print(f"{question['id']} {systeme} : {erreur} (sera repris)")
                continue
            mesures.append({
                "campagne": campagne, "systeme": systeme, "modele": modele, "id": question["id"],
                "question": question["question"], "reponse": r["reponse"], "statut": r["statut"],
                "citees": [{k: v for k, v in s.items() if k != "chemin"} for s in r["citees"]],
                "outils": [e["outil"] for e in r["journal"] if e["type"] == "décision"],
                "journal": r["journal"], "appels": r["appels"], **r["mesures"],
            })
            MESURES.parent.mkdir(exist_ok=True)
            MESURES.write_text(json.dumps(mesures, ensure_ascii=False, indent=1), encoding="utf-8")
            m = r["mesures"]
            print(f"{question['id']:4} {systeme:17} {m['duree']:6.1f} s  {m['appels_llm']:2} appels  "
                  f"{m['tokens_entree'] + m['tokens_sortie']:6} tokens  {r['statut']:8} {r['reponse'][:110]!r}",
                  flush=True)
    print("Campagne terminée.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2 or sys.argv[1] not in CAMPAGNES:
        sys.exit(__doc__)
    mesurer(sys.argv[1])
