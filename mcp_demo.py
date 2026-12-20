"""Client MCP de démonstration : lance le serveur et appelle ses outils, sans LLM."""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

RACINE = Path(__file__).resolve().parent


async def main():
    parametres = StdioServerParameters(
        command=sys.executable, args=[str(RACINE / "mcp_server.py")], cwd=str(RACINE),
        env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    async with stdio_client(parametres) as (lecture, ecriture), ClientSession(lecture, ecriture) as session:
        await session.initialize()
        print("Outils exposés :", [o.name for o in (await session.list_tools()).tools])
        print("Ressources     :", [str(r.uri) for r in (await session.list_resources()).resources])
        for titre, requete in {
            "Lecture": "SELECT e.nom, ROUND(SUM(t.xg), 2) AS xg FROM tirs t JOIN equipes e ON e.id = t.equipe_id "
                       "GROUP BY e.nom ORDER BY xg DESC LIMIT 3",
            "Écriture refusée": "DELETE FROM tirs",
        }.items():
            resultat = await session.call_tool("interroger_sql", {"requete_sql": requete})
            print(f"\n{titre} : {requete}\n{resultat.content[0].text}")
        resultat = await session.call_tool("chercher_documents", {"requete_anglais": "penalty xG value"})
        print("\nDocuments :", resultat.content[0].text[:300].replace("\n", " "), "...")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
