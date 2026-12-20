"""Serveur MCP (bonus) : expose les trois outils à tout client compatible.

Lancement par le client, en stdio : python mcp_server.py
Démonstration : python mcp_demo.py
"""
from mcp.server import MCPServer

from agentic import outils
from agentic.base_sql import schema

serveur = MCPServer("foot-data-ia")


@serveur.tool()
def chercher_documents(requete_anglais: str) -> str:
    """Cherche dans quatre articles scientifiques sur la data et l'IA dans le football.
    La requête doit être en anglais. Renvoie les passages avec leur fichier et leur page."""
    return outils.chercher_documents.func(requete_anglais)[0]


@serveur.tool()
def interroger_sql(requete_sql: str) -> str:
    """Exécute une requête SELECT en lecture seule sur la base StatsBomb
    (Coupe du monde 2022 et CAN 2023). Lire d'abord la ressource schema://football."""
    return outils.interroger_sql.func(requete_sql)[0]


@serveur.tool()
def rechercher_web(requete: str) -> str:
    """Cherche sur le Web et renvoie des extraits avec leurs adresses."""
    return outils.rechercher_web.func(requete)[0]


@serveur.resource("schema://football")
def schema_sql() -> str:
    """Schéma de la base SQL."""
    return schema()


if __name__ == "__main__":
    serveur.run()
