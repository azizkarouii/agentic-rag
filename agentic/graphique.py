"""Outil de l'agent graphique (agent supplémentaire) : trace le résultat d'une requête SQL."""
import uuid
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : l'image est enregistrée
import matplotlib.pyplot as plt
from langchain_core.tools import tool
from matplotlib.patches import Arc, Rectangle

from agentic.base_sql import RequeteRefusee, executer
from agentic.config import DOSSIER_GRAPHIQUES
from agentic.outils import echec, formater_table

ENCRE, GRIS, GRILLE, TERRAIN = "#191919", "#666666", "#E5E5E5", "#9A9A9A"
BLEU, ORANGE = "#257de0", "#f47230"


def preparer(titre: str, taille: tuple):
    figure, axe = plt.subplots(figsize=taille, dpi=160)
    axe.set_title(titre, loc="left", fontsize=12, color=ENCRE, pad=14)
    axe.spines[:].set_visible(False)
    axe.tick_params(colors=GRIS, length=0, labelsize=9)
    return figure, axe


def format_nombre(valeur: float) -> str:
    return f"{valeur:.0f}" if float(valeur).is_integer() else f"{valeur:.2f}".replace(".", ",")


def dessiner_barres(lignes, titre, axe_x, axe_y):
    lignes = lignes[:15]
    figure, axe = preparer(titre, (8, 1.4 + 0.38 * len(lignes)))
    noms, valeurs = [str(l[0]) for l in lignes], [float(l[1]) for l in lignes]
    axe.barh(noms, valeurs, color=BLEU, height=0.62)
    axe.invert_yaxis()
    axe.set_xticks([])
    axe.set_xlabel(axe_y, color=GRIS, fontsize=9)
    marge = max(map(abs, valeurs)) * 0.01 or 0.01
    for i, valeur in enumerate(valeurs):
        axe.text(max(valeur, 0) + marge, i, format_nombre(valeur), va="center", fontsize=9, color=ENCRE)
    return figure


def dessiner_courbe(lignes, titre, axe_x, axe_y):
    figure, axe = preparer(titre, (8, 4.2))
    axe.plot([l[0] for l in lignes], [float(l[1]) for l in lignes], color=BLEU, linewidth=2,
             marker="o", markersize=5)
    axe.grid(axis="y", color=GRILLE)
    axe.set_xlabel(axe_x, color=GRIS, fontsize=9)
    axe.set_ylabel(axe_y, color=GRIS, fontsize=9)
    return figure


def dessiner_nuage(lignes, titre, axe_x, axe_y):
    figure, axe = preparer(titre, (8, 5))
    xs, ys = [float(l[1]) for l in lignes], [float(l[2]) for l in lignes]
    axe.scatter(xs, ys, color=BLEU, s=45, edgecolor="white", linewidth=1.5, zorder=3)
    axe.grid(color=GRILLE)
    axe.set_xlabel(axe_x, color=GRIS, fontsize=9)
    axe.set_ylabel(axe_y, color=GRIS, fontsize=9)
    for i in sorted(range(len(xs)), key=lambda i: -(xs[i] + ys[i]))[:6]:  # les plus marquants
        axe.annotate(str(lignes[i][0]), (xs[i], ys[i]), xytext=(6, 4), textcoords="offset points",
                     fontsize=8, color=ENCRE)
    return figure


def dessiner_carte(lignes, titre, axe_x, axe_y):
    """Demi-terrain StatsBomb : but adverse en haut, taille du point proportionnelle au xG."""
    figure, axe = preparer(titre, (7, 6))
    trait = {"fill": False, "edgecolor": TERRAIN, "linewidth": 1.2}
    axe.add_patch(Rectangle((0, 60), 80, 60, **trait))
    axe.add_patch(Rectangle((18, 102), 44, 18, **trait))
    axe.add_patch(Rectangle((30, 114), 20, 6, **trait))
    axe.add_patch(Rectangle((36, 120), 8, 1.5, **trait))
    axe.add_patch(Arc((40, 108), 20, 20, theta1=217, theta2=323, color=TERRAIN, linewidth=1.2))
    for est_but, couleur, nom in ((0, BLEU, "Tir sans but"), (1, ORANGE, "But")):
        groupe = [l for l in lignes if int(l[3]) == est_but]
        axe.scatter([float(l[1]) for l in groupe], [float(l[0]) for l in groupe],
                    s=[40 + 600 * float(l[2]) for l in groupe], color=couleur, alpha=0.8,
                    marker="*" if est_but else "o", edgecolor="white", linewidth=1,
                    label=f"{nom} ({len(groupe)})", zorder=3 + est_but)
    axe.set(xlim=(-2, 82), ylim=(58, 123), aspect="equal", xticks=[], yticks=[])
    legende = axe.legend(loc="lower left", frameon=False, fontsize=9, title="Taille = xG", labelcolor=ENCRE)
    for repere in legende.legend_handles:
        repere.set_sizes([70])
    return figure


FORMES = {  # nombre de colonnes attendues, fonction de dessin
    "barres": (2, dessiner_barres),
    "courbe": (2, dessiner_courbe),
    "nuage": (3, dessiner_nuage),
    "carte_tirs": (4, dessiner_carte),
}


@tool(response_format="content_and_artifact")
def tracer(forme: Literal["barres", "courbe", "nuage", "carte_tirs"], requete_sql: str, titre: str,
           axe_x: str, axe_y: str) -> tuple[str, dict]:
    """Exécute une requête SELECT puis trace son résultat.

    Args:
        forme: barres (colonnes : nom, valeur ; trier et limiter à 15), courbe (x, y),
            nuage (nom, x, y), carte_tirs (exactement x, y, xg, but de la table tirs).
        requete_sql: requête SELECT SQLite renvoyant ces colonnes dans cet ordre.
        titre: titre court en français, avec la compétition.
        axe_x: légende de l'axe horizontal.
        axe_y: légende de la valeur, avec son unité.
    """
    attendues, dessiner = FORMES[forme]
    try:
        colonnes, lignes, _ = executer(requete_sql, lignes_max=400)
        if not lignes:
            return echec("aucune ligne à tracer. Vérifie les filtres.")
        if len(colonnes) != attendues:
            return echec(f"{forme} attend {attendues} colonnes, la requête en renvoie {len(colonnes)}.")
        figure = dessiner(lignes, titre, axe_x, axe_y)
    except RequeteRefusee as erreur:
        return echec(f"{erreur}. Corrige la requête SQL.")
    except (TypeError, ValueError):
        plt.close("all")
        return echec(f"les colonnes ne conviennent pas à la forme {forme}.")
    DOSSIER_GRAPHIQUES.mkdir(exist_ok=True)
    chemin = DOSSIER_GRAPHIQUES / f"{uuid.uuid4().hex[:12]}.png"
    figure.text(0.99, 0.005, "Données : StatsBomb", ha="right", fontsize=7, color=GRIS)
    figure.savefig(chemin, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    if forme == "carte_tirs":
        buts = sum(int(l[3]) for l in lignes)
        texte = f"{len(lignes)} tirs, {buts} buts, xG total {sum(float(l[2]) for l in lignes):.2f}"
    else:
        texte = formater_table(colonnes, lignes[:15])
    source = {"id": "G1", "type": "graphique", "titre": titre, "chemin": str(chemin),
              "requete": requete_sql.strip(), "texte": texte}
    return f"Graphique affiché à l'utilisateur : « {titre} » [G1]\nDonnées tracées :\n{texte}", {
        "sources": [source], "insuffisant": False}
