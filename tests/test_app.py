"""Test de l'interface Streamlit (AppTest), sans réseau : les fabriques de demo sont
remplacées par des faux (FakeLLMClient, faux ChromaDB derrière le vrai Retriever)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import streamlit as st
from conftest import doc_chunk
from streamlit.testing.v1 import AppTest

from agent_support import demo
from agent_support.agents import TriageResult
from agent_support.agents.research import SearchQueries
from agent_support.llm import FakeLLMClient
from agent_support.retrieval import Retriever, get_collection, index_chunks

APP = str(Path(__file__).resolve().parent.parent / "app.py")
FORBIDDEN = re.compile(r"validé|prêt à envoyer|(?<!peu )fiables?\b", re.IGNORECASE)


@pytest.fixture
def fakes(monkeypatch, fake_client, embedding):
    index_chunks(get_collection(fake_client, "doc", embedding),
                 [doc_chunk(1, "Set OLLAMA_MODELS to change the models directory.")])
    get_collection(fake_client, "issue", embedding)
    triage = TriageResult(justification="J", type="question", priority="P3")
    pipeline_out = [
        SearchQueries(queries=["models directory"]),
        json.dumps({"missing_information": [], "sufficient": True, "reason": "R"}),
        json.dumps({"answer": "Set OLLAMA_MODELS [S1].", "cited_source_ids": ["S1"]}),
        json.dumps({"claims": [{"claim": "c", "source_id": "S1", "supported": True}],
                    "reason": "R"}),
    ]
    monkeypatch.setattr(demo, "create_llms", lambda: (FakeLLMClient([triage], model="tri"),
                                                       FakeLLMClient(pipeline_out, model="p")))
    monkeypatch.setattr(demo, "open_index", lambda *a: Retriever(fake_client, embedding))
    monkeypatch.setattr(demo, "list_models", lambda: {"qwen2.5:3b", "qwen2.5:7b"})
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def all_text(at: AppTest) -> str:
    parts = [e.value for kind in ("markdown", "caption", "info", "warning", "error",
                                  "subheader", "title") for e in getattr(at, kind)]
    return "\n".join(str(p) for p in parts)


def test_initial_page(fakes):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.info[0].value == "Brouillon à relire par un humain"
    assert at.text_input[0].value == demo.EXAMPLES[demo.FEATURED_EXAMPLE].title
    sidebar = "\n".join(str(e.value) for e in [*at.sidebar.markdown, *at.sidebar.caption])
    assert "qwen2.5:3b" in sidebar and "qwen2.5:7b" in sidebar
    assert not FORBIDDEN.search(all_text(at))


def test_featured_example_is_processed(fakes):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button[0].click().run()
    assert not at.exception
    text = all_text(at)
    for part in ("Triage", "Sources", "Brouillon", "Alertes des contrôles en code",
                 "Set OLLAMA_MODELS [S1].", "Temps et tokens par étape"):
        assert part in text, part
    assert at.expander[0].label == demo.OPINIONS_TITLE
    assert at.info[0].value == "Brouillon à relire par un humain"  # toujours visible
    assert not FORBIDDEN.search(text)


def test_ollama_not_running_explains_the_command(fakes, monkeypatch):
    monkeypatch.setattr(demo, "list_models", lambda: None)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button[0].click().run()
    assert "ollama serve" in at.error[0].value
