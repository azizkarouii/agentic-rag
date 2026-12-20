"""Crée et alimente la base SQLite à partir de StatsBomb Open Data.

Usage : python sql/creer_base.py
Les données sont téléchargées depuis le dépôt officiel (leur licence interdit de les
redistribuer, elles ne sont donc pas dans ce dépôt). Les fichiers sont mis en cache.
"""
import json
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ICI = Path(__file__).resolve().parent
BASE = ICI / "football.db"
CACHE = ICI / "cache"
URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITIONS = {"Coupe du monde 2022": (43, 106), "CAN 2023": (1267, 107)}

EQUIPES = {
    "Algeria": "Algérie", "Argentina": "Argentine", "Australia": "Australie", "Belgium": "Belgique",
    "Brazil": "Brésil", "Cameroon": "Cameroun", "Cape Verde Islands": "Cap-Vert",
    "Congo DR": "RD Congo", "Croatia": "Croatie", "Denmark": "Danemark", "Ecuador": "Équateur",
    "Egypt": "Égypte", "England": "Angleterre", "Equatorial Guinea": "Guinée équatoriale",
    "Gambia": "Gambie", "Germany": "Allemagne", "Guinea": "Guinée", "Guinea-Bissau": "Guinée-Bissau",
    "Japan": "Japon", "Mauritania": "Mauritanie", "Mexico": "Mexique", "Morocco": "Maroc",
    "Namibia": "Namibie", "Netherlands": "Pays-Bas", "Nigeria": "Nigeria", "Poland": "Pologne",
    "Saudi Arabia": "Arabie saoudite", "Senegal": "Sénégal", "Serbia": "Serbie",
    "South Africa": "Afrique du Sud", "South Korea": "Corée du Sud", "Spain": "Espagne",
    "Switzerland": "Suisse", "Tanzania": "Tanzanie", "Tunisia": "Tunisie",
    "United States": "États-Unis", "Wales": "Pays de Galles", "Zambia": "Zambie",
}
PHASES = {
    "Group Stage": "Phase de groupes", "Round of 16": "Huitièmes de finale",
    "Quarter-finals": "Quarts de finale", "Semi-finals": "Demi-finales",
    "3rd Place Final": "Match pour la 3e place", "Final": "Finale",
}
RESULTATS = {
    "Goal": "But", "Saved": "Arrêté", "Saved to Post": "Arrêté", "Saved Off Target": "Arrêté",
    "Blocked": "Bloqué", "Off T": "Non cadré", "Wayward": "Non cadré", "Post": "Poteau",
}
TYPES = {"Open Play": "Jeu", "Penalty": "Penalty", "Free Kick": "Coup franc", "Corner": "Corner",
         "Kick Off": "Jeu"}
CORPS = {"Right Foot": "Pied droit", "Left Foot": "Pied gauche", "Head": "Tête", "Other": "Autre"}
SEANCE_TIRS_AU_BUT = 5  # période StatsBomb, exclue : ces tirs ne comptent pas dans le score


def telecharger(chemin: str):
    """Lit un fichier JSON depuis le cache, ou le télécharge (3 essais)."""
    fichier = CACHE / chemin.replace("/", "_")
    if not fichier.exists():
        CACHE.mkdir(exist_ok=True)
        for essai in range(3):
            try:
                with urllib.request.urlopen(f"{URL}/{chemin}", timeout=120) as reponse:
                    contenu = reponse.read()
                json.loads(contenu)  # un fichier tronqué ne doit pas entrer dans le cache
                fichier.write_bytes(contenu)
                break
            except (OSError, ValueError):
                if essai == 2:
                    raise
                time.sleep(3)
    return json.loads(fichier.read_text(encoding="utf-8"))


def charger_tirs(match_id: int) -> list[tuple]:
    tirs = []
    for e in telecharger(f"events/{match_id}.json"):
        if e["type"]["name"] != "Shot" or e["period"] == SEANCE_TIRS_AU_BUT:
            continue
        tir, resultat = e["shot"], RESULTATS[e["shot"]["outcome"]["name"]]
        tirs.append((
            match_id, e["team"]["id"], e["player"]["name"], e["minute"],
            round(tir["statsbomb_xg"], 4), int(resultat == "But"), resultat,
            TYPES[tir["type"]["name"]], CORPS[tir["body_part"]["name"]],
            int(e.get("under_pressure", False)), e["location"][0], e["location"][1],
        ))
    return tirs


def creer_base(chemin: Path = BASE) -> dict:
    matchs = [
        (competition, match)
        for competition, (c, s) in COMPETITIONS.items()
        for match in telecharger(f"matches/{c}/{s}.json")
    ]
    print(f"{len(matchs)} matchs : téléchargement des événements...", flush=True)
    with ThreadPoolExecutor(4) as pool:
        tirs = list(pool.map(lambda m: charger_tirs(m[1]["match_id"]), matchs))

    equipes = {}
    for _, m in matchs:
        for cote in ("home", "away"):
            equipe = m[f"{cote}_team"]
            nom = equipe[f"{cote}_team_name"]
            equipes[equipe[f"{cote}_team_id"]] = EQUIPES.get(nom, nom)

    chemin.unlink(missing_ok=True)
    connexion = sqlite3.connect(chemin)
    with connexion:
        connexion.executescript((ICI / "schema.sql").read_text(encoding="utf-8"))
        connexion.executemany("INSERT INTO equipes VALUES (?, ?)", equipes.items())
        connexion.executemany(
            "INSERT INTO matchs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(
                m["match_id"], competition, m["match_date"], PHASES[m["competition_stage"]["name"]],
                m.get("stadium", {}).get("name"), m["home_team"]["home_team_id"],
                m["away_team"]["away_team_id"], m["home_score"], m["away_score"],
            ) for competition, m in matchs],
        )
        connexion.executemany(
            "INSERT INTO tirs (match_id, equipe_id, joueur, minute, xg, but, resultat, type, "
            "partie_corps, sous_pression, x, y) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [tir for tirs_match in tirs for tir in tirs_match],
        )
    if connexion.execute("PRAGMA foreign_key_check").fetchall():
        raise RuntimeError("Clés étrangères incohérentes.")
    bilan = {t: connexion.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
             for t in ("equipes", "matchs", "tirs")}
    connexion.close()
    return bilan


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("Base créée :", BASE.name, creer_base())
