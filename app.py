"""Interface Streamlit : streamlit run app.py"""
import json

import matplotlib.pyplot as plt
import streamlit as st

from agentic.assistant import ARCHITECTURES, Assistant
from agentic.base_sql import RequeteRefusee, executer, schema
from agentic.config import BASE_SQL, MODELES
from agentic.llm import ErreurLLM
from src.config import RACINE
from src.pipeline import construire_index
from src.vector_store import infos_index

st.set_page_config(page_title="Foot Data & IA : assistant agentique", page_icon="⚽", layout="wide")

EXEMPLES = {
    "Documents": "Qu'est-ce que le xG ?",
    "SQL": "Top 5 des xG à la CAN 2023",
    "Web": "Qui entraîne la Tunisie ?",
    "Graphique": "Carte des tirs de Messi",
}
ICONES = {"document": "📄", "sql": "🗄️", "web": "🌐", "graphique": "📊"}
ETAPES = {"décision": "🧭", "observation": "👁️", "vérification": "✅", "rédaction": "✍️",
          "garde-fou": "🛡️", "limite": "⏱️"}
DESCRIPTIONS = {
    "unique": "Un seul agent choisit et combine les outils.",
    "multi": "Un orchestrateur délègue à des agents spécialisés.",
    "classique": "Le système précédent : documents seulement, sans agent.",
}


@st.cache_resource(show_spinner="Préparation de l'index documentaire...")
def preparer_index():
    infos = infos_index()
    return infos if infos["vecteurs"] else construire_index()


def ligne_etape(etape: dict) -> str:
    icone = "⚠️" if etape.get("ok") is False else ETAPES.get(etape["type"], "•")
    outil = f" `{etape['outil']}`" if etape.get("outil") else ""
    duree = f" ({etape['duree']:.1f} s)" if etape.get("duree") else ""
    detail = etape["detail"].replace("\n", " ").replace("`", "'")
    return f"{icone} **{etape['agent']}** · {etape['type']}{outil}{duree} : {detail[:300]}"


def afficher_sources(sources: list[dict]):
    st.markdown("**Sources**")
    for s in sources:
        icone = ICONES[s["type"]]
        if s["type"] == "document":
            st.markdown(f"- {icone} [{s['id']}] [{s['titre']}]({s['url']}), page {s['page']}")
        elif s["type"] == "web":
            st.markdown(f"- {icone} [{s['id']}] [{s['titre']}]({s['url']})")
        else:
            st.markdown(f"- {icone} [{s['id']}] {s['titre']}")
            st.code(s["requete"], language="sql", wrap_lines=True)


def afficher_echange(echange: dict):
    with st.chat_message("user"):
        st.write(echange["question"])
    with st.chat_message("assistant"):
        st.caption(f"{ARCHITECTURES[echange['architecture']]} · {echange['modele']}")
        if echange["statut"] == "ok":
            st.markdown(echange["reponse"])
            if not echange["citees"]:
                st.caption("Réponse tirée de la conversation, sans nouvelle source.")
        else:
            st.warning(echange["reponse"])
        for s in echange["citees"]:
            if s["type"] == "graphique":
                st.image(s["chemin"], width=620)
        if echange["citees"]:
            afficher_sources(echange["citees"])
        m = echange["mesures"]
        with st.expander(f"Trace : {len(echange['journal'])} étapes · {m['appels_llm']} appels au LLM · "
                         f"{m['tokens_entree'] + m['tokens_sortie']} tokens · {m['duree']:.1f} s"):
            for etape in echange["journal"]:
                st.markdown(ligne_etape(etape))


def graphique_barres(titre: str, lignes: list[dict], cle: str, unite: str = ""):
    """Barres horizontales : une mesure, un axe, valeurs écrites au bout."""
    noms, valeurs = [NOMS[l["systeme"]] for l in lignes], [l[cle] or 0 for l in lignes]
    figure, axe = plt.subplots(figsize=(4.6, 1.5), dpi=150)
    axe.barh(noms, valeurs, height=0.5, color=[COULEURS[l["systeme"]] for l in lignes])
    axe.invert_yaxis()
    axe.spines[:].set_visible(False)
    axe.set_xticks([])
    axe.tick_params(length=0, colors="#666666", labelsize=9)
    axe.set_title(titre, loc="left", fontsize=10, color="#191919")
    for i, v in enumerate(valeurs):
        axe.text(v + (max(valeurs) or 1) * 0.02, i, f"{v:g}{unite}".replace(".", ","), va="center", fontsize=9)
    axe.set_xlim(0, (max(valeurs) or 1) * 1.25)
    st.pyplot(figure, width="stretch")
    plt.close(figure)


NOMS = {"classique": "RAG classique", "unique_documents": "Agent (documents)",
        "unique": "Agent unique", "multi": "Multi-agent"}
COULEURS = {"classique": "#f47230", "unique_documents": "#257de0", "unique": "#257de0", "multi": "#00b894"}

infos = preparer_index()
historique = st.session_state.setdefault("historique", [])

with st.sidebar:
    st.title("⚽ Foot Data & IA")
    st.caption("Assistant agentique : documents, base SQL et Web.")
    architecture = st.radio("Architecture", list(ARCHITECTURES), format_func=ARCHITECTURES.get,
                            captions=[DESCRIPTIONS[a] for a in ARCHITECTURES])
    modele = st.selectbox("Modèle (Groq)", MODELES, help="Chaque modèle a son propre quota journalier.")
    if st.button("Nouvelle conversation", disabled=not historique, width="stretch"):
        historique.clear()
        st.session_state.pop("assistant", None)
        st.rerun()
    st.caption("Données de matchs : StatsBomb Open Data.")
    st.image(str(RACINE / "rapport" / "captures" / "statsbomb.png"), width=150)

# Changer d'architecture ou de modèle ouvre une nouvelle conversation pour l'agent.
assistant = st.session_state.get("assistant")
if assistant is None or (assistant.architecture, assistant.modele) != (architecture, modele):
    assistant = st.session_state["assistant"] = Assistant(architecture, modele)

onglet_chat, onglet_sql, onglet_comparaison = st.tabs(["Assistant", "Base SQL", "Comparaison"])

with onglet_chat:
    choix = None
    if not historique:
        st.subheader("Posez une question sur le football, ses statistiques et l'IA")
        for colonne, (nom, exemple) in zip(st.columns(len(EXEMPLES)), EXEMPLES.items()):
            with colonne:
                st.caption(nom)
                if st.button(exemple, width="stretch"):
                    choix = exemple
    for echange in historique:
        afficher_echange(echange)
    zone = st.container()

question = st.chat_input("Votre question") or choix
if question and question.strip():
    with zone:
        with st.chat_message("user"):
            st.write(question)
        with st.status("L'assistant travaille...", expanded=True) as statut:
            try:
                r = assistant.demander(question, lambda etape: st.markdown(ligne_etape(etape)))
                historique.append({**r, "architecture": architecture, "modele": modele})
            except ErreurLLM as erreur:
                statut.update(label="Réponse impossible", state="error")
                st.error(str(erreur))
                r = None
    if r:
        st.rerun()

with onglet_sql:
    if not BASE_SQL.exists():
        st.error("Base absente. Lancez : python sql/creer_base.py")
    else:
        _, lignes, _ = executer("SELECT (SELECT COUNT(*) FROM equipes), (SELECT COUNT(*) FROM matchs), "
                                "(SELECT COUNT(*) FROM tirs)")
        valeurs = [*zip(("Équipes", "Matchs", "Tirs"), lignes[0]), ("Passages d'articles", infos["vecteurs"])]
        for colonne, (nom, valeur) in zip(st.columns(4), valeurs):
            colonne.metric(nom, f"{valeur:,}".replace(",", " "))
        requete = st.text_area("Requête SELECT (lecture seule)", height=150, value=(
            "SELECT t.joueur, SUM(t.but) AS buts, ROUND(SUM(t.xg), 2) AS xg\nFROM tirs t\n"
            "JOIN matchs m ON m.id = t.match_id\nWHERE m.competition = 'Coupe du monde 2022'\n"
            "GROUP BY t.joueur\nORDER BY buts DESC, xg DESC\nLIMIT 8"))
        try:
            colonnes, lignes, _ = executer(requete)
            st.dataframe([dict(zip(colonnes, l)) for l in lignes], hide_index=True)
        except RequeteRefusee as erreur:
            st.error(f"Requête refusée : {erreur}")
        with st.expander("Schéma de la base"):
            st.code(schema(), language="sql")

with onglet_comparaison:
    fichier = RACINE / "resultats" / "synthese.json"
    if not fichier.exists():
        st.info("Aucune mesure. Lancez evaluation.evaluer puis evaluation.noter.")
    else:
        synthese = json.loads(fichier.read_text(encoding="utf-8"))
        titres = {
            "documents": "Documents seuls : RAG classique et agent",
            "sources": "Apport des sources SQL et Web",
            "architectures": "Agent unique et multi-agent",
        }
        for campagne, titre in titres.items():
            lignes = [l for l in synthese if l["campagne"] == campagne]
            if not lignes:
                continue
            st.subheader(titre)
            st.caption(f"{lignes[0]['questions']} questions identiques · {lignes[0]['modele']}")
            for ligne in lignes:
                ligne["tokens"] = round((ligne["tokens_entree"] + ligne["tokens_sortie"]) / ligne["questions"])
                ligne["faits_pct"] = round(100 * ligne["faits"])
            colonnes = st.columns(4)
            for colonne, args in zip(colonnes, [
                ("Faits attendus trouvés", lignes, "faits_pct", " %"), ("Temps moyen", lignes, "duree", " s"),
                ("Tokens par question", lignes, "tokens"), ("Appels au LLM par question", lignes, "appels")]):
                with colonne:
                    graphique_barres(*args)
            with st.expander("Tableau complet"):
                st.dataframe([{NOMS.get(v, v) if k == "systeme" else k: v for k, v in l.items()} | {
                    "systeme": NOMS[l["systeme"]]} for l in lignes], hide_index=True)
