"""Écrit rapport/chiffres.tex (tableaux et graphiques) à partir des mesures : python rapport/chiffres.py"""
import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
NOMS = {"classique": "RAG classique", "unique_documents": "Agent (documents)",
        "unique": "Agent unique", "multi": "Multi-agent"}
COULEURS = {"classique": "serieorange", "unique_documents": "seriebleue", "unique": "seriebleue",
            "multi": "serieverte"}
JUGEMENT = {0: "fausse", 1: "partielle", 2: "juste"}


def fr(valeur, decimales=0) -> str:
    return f"\\num{{{valeur:.{decimales}f}}}"


def pct(valeur) -> str:
    return f"{100 * valeur:.0f}~\\%"


def tableau(lignes: list[dict]) -> str:
    total = lambda l: l["tokens_entree"] + l["tokens_sortie"]
    rangs = [
        ("Faits attendus trouvés", lambda l: pct(l["faits"])),
        ("Exactitude (juge)", lambda l: pct(l["exactitude"])),
        ("Pertinence (juge)", lambda l: pct(l["pertinence"])),
        ("Réponses avec hallucination (juge)", lambda l: f"{l['hallucinations']} sur {l['questions']}"),
        ("Temps moyen par question", lambda l: fr(l["duree"], 1) + "~s"),
        ("Appels au LLM par question", lambda l: fr(l["appels"], 1)),
        ("Tokens en entrée, total", lambda l: fr(l["tokens_entree"])),
        ("Tokens en sortie, total", lambda l: fr(l["tokens_sortie"])),
        ("Tokens par question", lambda l: fr(total(l) / l["questions"])),
    ]
    corps = "\n".join(f"{nom} & " + " & ".join(f(l) for l in lignes) + r" \\" for nom, f in rangs)
    entete = " & ".join(rf"\textbf{{{NOMS[l['systeme']]}}}" for l in lignes)
    return (r"\begin{tabular}{@{}l" + "r" * len(lignes) + "@{}}\n\\toprule\n\\textbf{Mesure} & " + entete
            + " \\\\\n\\midrule\n" + corps + "\n\\bottomrule\n\\end{tabular}")


def barres_qualite(lignes: list[dict]) -> str:
    series = ""
    for l in lignes:
        points = " ".join(f"({nom},{100 * l[cle]:.0f})" for nom, cle in
                          [("Faits", "faits"), ("Exactitude", "exactitude"), ("Pertinence", "pertinence")])
        series += (rf"\addplot[fill={COULEURS[l['systeme']]}, draw=none] coordinates {{{points}}};"
                   rf"\addlegendentry{{{NOMS[l['systeme']]}}}" + "\n")
    return (r"\begin{tikzpicture}\begin{axis}[graphe, ybar=2pt, bar width=20pt, width=0.8\linewidth, height=5.2cm,"
            "\nsymbolic x coords={Faits,Exactitude,Pertinence}, xtick=data, enlarge x limits=0.25, ymin=0, ymax=118,"
            "\nytick=\\empty, nodes near coords={\\pgfmathprintnumber{\\pgfplotspointmeta}~\\%}]\n" + series
            + r"\end{axis}\end{tikzpicture}")


def barres_cout(lignes: list[dict]) -> str:
    panneaux = [
        ("Temps moyen (s)", lambda l: l["duree"], 1),
        ("Tokens par question", lambda l: (l["tokens_entree"] + l["tokens_sortie"]) / l["questions"], 0),
        ("Appels au LLM par question", lambda l: l["appels"], 1),
    ]
    blocs = []
    for titre, f, decimales in panneaux:
        maxi = max(f(l) for l in lignes)
        noms = ",".join(NOMS[l["systeme"]] for l in lignes)
        plots = "\n".join(
            rf"\addplot[fill={COULEURS[l['systeme']]}, draw=none, bar shift=0pt] coordinates "
            rf"{{({NOMS[l['systeme']]},{f(l):.2f})}};" for l in lignes)
        blocs.append(
            r"\begin{tikzpicture}\begin{axis}[graphe, ybar, bar width=24pt, width=0.36\linewidth, height=4.4cm,"
            f"\ntitle={{{titre}}}, symbolic x coords={{{noms}}}, xtick={{{noms}}}, enlarge x limits=0.6,"
            f"\nxticklabel style={{align=center, text width=2.1cm}}, ymin=0, ymax={maxi * 1.25:.2f}, ytick=\\empty,"
            f"\nnodes near coords={{\\pgfmathprintnumber[fixed, precision={decimales}]{{\\pgfplotspointmeta}}}}]\n"
            + plots + "\n" + r"\end{axis}\end{tikzpicture}")
    return "\\hfill\n".join(blocs)


def detail(mesures: list[dict], notes: dict, campagne: str, systemes: list[str], types: dict) -> str:
    entete = " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{NOMS[s]}}}}}" for s in systemes)
    sous = " & ".join(["réponse & temps & tokens"] * len(systemes))
    regles = "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(systemes)))
    lignes = []
    ids = list(dict.fromkeys(m["id"] for m in mesures if m["campagne"] == campagne))
    par_cle = {(m["systeme"], m["id"]): m for m in mesures if m["campagne"] == campagne}
    for id_ in sorted(ids, key=list(types).index):
        cellules = []
        for s in systemes:
            m, note = par_cle[s, id_], notes[f"{campagne}/{s}/{id_}"]
            jugement = JUGEMENT[note["exactitude"]]
            if m["statut"] == "refus":
                jugement = "refus, juste" if note["exactitude"] == 2 else "refus"
            elif m["statut"] == "hors_perimetre":
                jugement = "hors périmètre"
            if note["hallucination"]:
                jugement += r"\,$^{*}$"
            cellules.append(f"{jugement} & {fr(m['duree'], 1)}~s & {fr(m['tokens_entree'] + m['tokens_sortie'])}")
        lignes.append(f"{id_} & {types[id_]} & " + " & ".join(cellules) + r" \\")
    return (r"\begin{tabular}{@{}ll" + "lrr" * len(systemes) + "@{}}\n\\toprule\n & & " + entete + " \\\\\n" + regles
            + "\n & \\textbf{Type} & " + sous + " \\\\\n\\midrule\n" + "\n".join(lignes)
            + "\n\\bottomrule\n\\end{tabular}")


def main(dossier: Path, sortie: Path):
    lire = lambda nom: json.loads((dossier / nom).read_text(encoding="utf-8"))
    mesures, notes, synthese = lire("mesures.json"), lire("notes.json"), lire("synthese.json")
    questions = json.loads((ICI.parent / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    types = {q["id"]: q["type"] for q in questions}
    ordre = list(NOMS)
    texte = "% Généré par chiffres.py : ne pas modifier à la main.\n"
    for campagne in ("documents", "sources", "architectures"):
        lignes = sorted((l for l in synthese if l["campagne"] == campagne), key=lambda l: ordre.index(l["systeme"]))
        if not lignes:
            continue
        for nom, contenu in {
            "tableau": tableau(lignes), "qualite": barres_qualite(lignes), "cout": barres_cout(lignes),
            "detail": detail(mesures, notes, campagne, [l["systeme"] for l in lignes], types),
        }.items():
            texte += f"\\newcommand{{\\{nom}{campagne}}}{{%\n{contenu}}}\n"
    sortie.write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ICI.parent / "resultats",
         Path(sys.argv[2]) if len(sys.argv) > 2 else ICI / "chiffres.tex")
