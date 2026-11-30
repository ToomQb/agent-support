"""Démo Streamlit de l'assistant de support : streamlit run app.py

L'interface n'appelle qu'une fonction, demo.run_assistant (le graphe LangGraph en
mode assistant) ; toute la logique de présentation est dans agent_support/demo.py (testée).
Les clients LLM, le retriever et les agents sont créés une seule fois (cache).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent_support import demo

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVAL_DIR = ROOT / "eval"
DEV_CANDIDATES = EVAL_DIR / "dev_candidates.jsonl"
SPLIT = DATA / "processed" / "split.json"

logging.basicConfig(level=logging.WARNING)  # l'avertissement ChromaDB reste visible
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Assistant de support", layout="wide")


@st.cache_resource(show_spinner=False)
def llms():
    return demo.create_llms()


@st.cache_resource(show_spinner=False)
def retriever():
    return demo.open_index(DATA / "chroma", DATA / "models")


@st.cache_resource(show_spinner=False)
def agents(rewrite: bool) -> demo.Agents:
    triage_llm, llm = llms()
    return demo.build_agents(triage_llm, llm, retriever(), rewrite=rewrite)


def eval_numbers() -> set[int]:
    if not SPLIT.exists():
        return set()
    return set(json.loads(SPLIT.read_text(encoding="utf-8"))["eval_numbers"])


# --- barre latérale ---------------------------------------------------------------------------

triage_model, pipeline_model = demo.models()
with st.sidebar:
    st.header("Configuration")
    st.markdown(f"- Triage : `{triage_model}`\n- Recherche, rédaction, avis : `{pipeline_model}`")
    rewrite = st.toggle("Réécriture des requêtes de recherche", value=True)
    st.header("Limites")
    for limit in demo.LIMITS:
        st.caption(limit)

# --- entrée -----------------------------------------------------------------------------------

st.title("Assistant de support — ollama/ollama")
st.info(demo.BANNER, icon="👤")

source = st.radio("Ticket", ["Exemple inventé", "Ticket du jeu de développement",
                             "Saisie libre"], horizontal=True)
ticket_number: int | None = None
default_title = default_body = ""
if source == "Exemple inventé":
    label = st.selectbox("Exemple", list(demo.EXAMPLES))
    default_title, default_body = demo.EXAMPLES[label].title, demo.EXAMPLES[label].body
    key = f"ex-{label}"
elif source == "Ticket du jeu de développement":
    number = st.number_input("Numéro du ticket", min_value=1, step=1, value=None)
    key = f"dev-{number}"
    if number:
        loaded = demo.load_dev_ticket(int(number), DEV_CANDIDATES, EVAL_DIR, eval_numbers())
        if isinstance(loaded, str):
            st.warning(loaded)
        else:
            ticket_number = loaded.number
            default_title, default_body = loaded.title, loaded.body
            st.caption("Ce ticket est exclu de la recherche dans les anciens tickets.")
else:
    key = "free"

title = st.text_input("Titre", value=default_title, key=f"title-{key}")
body = st.text_area("Corps du ticket", value=default_body, height=180, key=f"body-{key}")
submitted = st.button("Traiter le ticket", type="primary",
                      disabled=not (title.strip() or body.strip()))

# --- traitement -------------------------------------------------------------------------------

if submitted:
    st.session_state.pop("view", None)
    problem = demo.ollama_problem(demo.list_models(), [triage_model, pipeline_model])
    if problem:
        st.error(problem)
    else:
        try:
            ready = agents(rewrite)
        except FileNotFoundError as exc:
            st.error(str(exc))
        else:
            with st.status("Traitement en cours…", expanded=False) as status:
                result = demo.run_assistant(
                    demo.Ticket(ticket_number, title, body), ready,
                    exclude_issues={ticket_number} if ticket_number else (),
                    on_step=lambda label: status.update(label=label))
                status.update(label="Traitement terminé", state="complete")
            st.session_state["view"] = demo.build_view(result)

# --- sortie -----------------------------------------------------------------------------------

view: demo.DemoView | None = st.session_state.get("view")
if view is not None:
    if view.no_draft:
        st.warning(view.no_draft)
    if view.error:
        st.error(view.error)
    if view.triage:
        st.subheader("Triage")
        col1, col2 = st.columns(2)
        col1.metric("Type", view.triage["type"])
        col2.metric("Priorité", view.triage["priority"])
        st.caption(view.triage["justification"])
    if view.sources:
        st.subheader("Sources")
        for s in view.sources:
            title_md = s.title.replace("[", "\\[").replace("]", "\\]")
            st.markdown(f"**{s.sid}** · {s.source_type} · score {s.score:.2f} — "
                        f"[{title_md}]({s.url})")
    if view.draft is not None:
        st.subheader("Brouillon")
        with st.container(border=True):
            st.markdown(view.draft)
        st.subheader("Alertes des contrôles en code")
        if not view.alerts:
            st.caption("Aucune alerte des contrôles en code.")
        for a in view.alerts:
            if a.level == "error":
                st.error(f"{a.label} : `{a.detail}`")
            else:
                st.caption(f"Note — {a.label}" + (f" : `{a.detail}`" if a.detail else ""))
    if view.sufficiency or view.verifier:
        with st.expander(view.opinions_title):
            for line in [*view.sufficiency, *view.verifier]:
                st.markdown(f"- {line}")
    if view.steps:
        st.subheader("Temps et tokens par étape")
        st.dataframe(view.steps, hide_index=True)
        total = sum(s["durée (s)"] for s in view.steps)
        st.caption(f"Total : {total:.1f} s")
