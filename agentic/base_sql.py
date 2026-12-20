"""Accès SQL en lecture seule."""
import sqlite3
import time

from agentic.config import BASE_SQL, DUREE_SQL_MAX, LIGNES_SQL_MAX, SCHEMA_SQL

TABLES = {"equipes", "matchs", "tirs", "resultats_equipe"}
ACTIONS_PERMISES = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class RequeteRefusee(ValueError):
    pass


def autoriser(action, argument1, _argument2, _base, _declencheur):
    """Contrôle fait par SQLite lui-même, plus sûr qu'un filtre de mots-clés."""
    if action in ACTIONS_PERMISES:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and argument1 in TABLES | {""}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def executer(requete: str, lignes_max: int = LIGNES_SQL_MAX) -> tuple[list[str], list[tuple], bool]:
    """Renvoie (colonnes, lignes, résultat tronqué ?)."""
    if not BASE_SQL.exists():
        raise RequeteRefusee("Base absente : lancez python sql/creer_base.py.")
    # Trois protections : fichier ouvert en lecture seule, actions filtrées, durée limitée.
    connexion = sqlite3.connect(f"{BASE_SQL.as_uri()}?mode=ro", uri=True)
    try:
        connexion.set_authorizer(autoriser)
        limite = time.monotonic() + DUREE_SQL_MAX
        connexion.set_progress_handler(lambda: time.monotonic() > limite, 10_000)
        curseur = connexion.execute(requete.strip().rstrip(";"))
        if curseur.description is None:
            raise RequeteRefusee("Seules les requêtes SELECT sont autorisées.")
        lignes = curseur.fetchmany(lignes_max + 1)
        return [c[0] for c in curseur.description], lignes[:lignes_max], len(lignes) > lignes_max
    except sqlite3.DatabaseError as erreur:
        message = str(erreur)
        if "not authorized" in message or "prohibited" in message:
            message = "opération interdite : lecture seule sur equipes, matchs et tirs"
        elif "interrupted" in message:
            message = f"requête trop longue (plus de {DUREE_SQL_MAX} s)"
        raise RequeteRefusee(message) from erreur
    finally:
        connexion.close()


def schema() -> str:
    """Schéma transmis au LLM, avec ses commentaires."""
    texte = SCHEMA_SQL.read_text(encoding="utf-8")
    tables = texte[texte.index("CREATE TABLE"): texte.index("-- Vue")].strip()
    return (f"{tables}\n\n-- Vue : une ligne par équipe et par match\n"
            "resultats_equipe(match_id, competition, date, phase, equipe, adversaire, buts_pour, buts_contre)")
