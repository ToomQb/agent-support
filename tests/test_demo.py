"""Tests de la logique de la démo (sans réseau) : vrai process_ticket, FakeLLMClient et
faux ChromaDB derrière le vrai Retriever."""

from __future__ import annotations

import json
import re

import pytest
from chromadb.errors import InternalError
from conftest import doc_chunk, issue_chunk

from agent_support import demo
from agent_support.agents import Ticket, TriageResult
from agent_support.agents.research import SearchQueries
from agent_support.llm import FakeLLMClient
from agent_support.retrieval import Retriever, get_collection, index_chunks

TICKET = Ticket(None, "Models fill my drive", "Where are models stored?")
QUERIES = SearchQueries(queries=["models directory"])
DOCS = [doc_chunk(1, "Set OLLAMA_MODELS to change the models directory.")]
ISSUES = [issue_chunk(100, 0, "Moved my models with OLLAMA_MODELS."),
          issue_chunk(200, 0, "Unrelated GPU problem.")]


def triage(type_="question", priority="P3") -> TriageResult:
    return TriageResult(justification="JUSTIFICATION", type=type_, priority=priority)


def draft(answer: str) -> str:
    return json.dumps({"answer": answer, "cited_source_ids": ["S1"]})


def enough(sufficient=True) -> str:
    return json.dumps({"missing_information": [] if sufficient else ["the OS"],
                       "sufficient": sufficient, "reason": "SUFF-REASON"})


def verdict(supported=True) -> str:
    return json.dumps({"claims": [{"claim": "Set OLLAMA_MODELS.", "source_id": "S1",
                                   "supported": supported}], "reason": "VERIF-REASON"})


@pytest.fixture
def retriever(fake_client, embedding):
    index_chunks(get_collection(fake_client, "doc", embedding), DOCS)
    index_chunks(get_collection(fake_client, "issue", embedding), ISSUES)
    return Retriever(fake_client, embedding)


def run(retriever, triage_out, pipeline_out, exclude=(), on_step=None):
    agents = demo.build_agents(FakeLLMClient(triage_out, model="tri"),
                               FakeLLMClient(pipeline_out, model="pipe"), retriever)
    return demo.run_assistant(TICKET, agents, exclude, on_step=on_step)


FORBIDDEN = re.compile(r"validé|prêt à envoyer|(?<!peu )fiables?\b", re.IGNORECASE)


def assert_vocabulary(view: demo.DemoView) -> None:
    for text in view.texts():
        assert not FORBIDDEN.search(text), text


def test_full_view_in_order(retriever):
    steps = []
    result = run(retriever, [triage()],
                 [QUERIES, enough(), draft("Set OLLAMA_MODELS [S1]."), verdict()],
                 on_step=steps.append)
    view = demo.build_view(result)

    assert view.sections() == ["banner", "triage", "sources", "draft", "alerts", "opinions",
                               "steps"]
    assert view.banner == "Brouillon à relire par un humain"
    assert view.triage == {"type": "question", "priority": "P3",
                           "justification": "JUSTIFICATION"}
    assert view.sources[0].sid == "S1" and view.sources[0].url.startswith("https://")
    assert view.draft == "Set OLLAMA_MODELS [S1]." and view.alerts == []
    assert any("suffisent" in line for line in view.sufficiency)
    assert any("soutenue" in line for line in view.verifier)
    assert [s["étape"] for s in view.steps] == ["triage", "réécriture des requêtes",
                                                "recherche", "avis : suffisance", "rédaction",
                                                "avis : vérificateur"]
    assert steps == list(demo.STEP_PROGRESS.values())[:2] + [
        demo.STEP_PROGRESS["assess"], demo.STEP_PROGRESS["answer"], demo.STEP_PROGRESS["verify"]]
    assert_vocabulary(view)


def test_llm_opinions_never_block_and_stay_in_the_collapsible_section(retriever):
    result = run(retriever, [triage()],
                 [QUERIES, enough(False), draft("Set OLLAMA_MODELS [S1]."), verdict(False)])
    view = demo.build_view(result)
    assert view.draft is not None and "opinions" in view.sections()
    assert all("SUFF-REASON" not in t for t in [view.banner, view.draft or ""])
    assert any("NON soutenue" in line for line in view.verifier)
    assert any("ne suffisent pas" in line for line in view.sufficiency)


def test_red_and_grey_alerts(retriever):
    answer = "Set OLLAMA_FAKE_VAR and run `ollama magic`, see 0.3.1."  # sans citation
    result = run(retriever, [triage()], [QUERIES, enough(), draft(answer), verdict()])
    alerts = {(a.level, a.reason, a.detail) for a in demo.build_view(result).alerts}
    assert ("error", "ungrounded_env_var", "OLLAMA_FAKE_VAR") in alerts
    assert ("error", "ungrounded_code", "ollama magic") in alerts
    assert ("note", "uncited_technical_claim", "") in alerts


@pytest.mark.parametrize(("type_", "priority", "words"),
                         [("bug", "P0", "P0"), ("feature", "P3", "fonctionnalité")])
def test_p0_and_feature_show_no_draft(retriever, type_, priority, words):
    view = demo.build_view(run(retriever, [triage(type_, priority)], []))
    assert view.no_draft.startswith("Pas de brouillon : à traiter par un humain.")
    assert words in view.no_draft and view.draft is None
    assert view.sections()[:3] == ["banner", "no_draft", "triage"]


def test_technical_errors_give_clear_messages_without_trace(fake_client, embedding):
    view = demo.build_view(run(None, ["not json"], []))
    assert "« triage »" in view.error and "Traceback" not in view.error
    assert "not json" not in view.error

    class Broken:
        def search(self, *args, **kwargs):
            raise InternalError("Error creating hnsw segment reader: Nothing found on disk")

    view = demo.build_view(run(Broken(), [triage()], [QUERIES]))
    assert "ChromaDB" in view.error and "hnsw" not in view.error
    assert view.draft is None and view.banner


def test_unavailable_opinions(retriever):
    result = run(retriever, [triage()], [QUERIES, "not json", draft("Hello [S1]."),
                                         "not json"])
    view = demo.build_view(result)
    assert view.draft == "Hello [S1]." and view.error is None
    assert any("indisponible" in line for line in view.sufficiency)
    assert any("indisponible" in line for line in view.verifier)


def test_dev_ticket_is_excluded_from_issue_search(retriever):
    result = run(retriever, [triage()], [QUERIES, enough(), draft("Hi [S1]."), verdict()],
                 exclude={100})
    assert all("issues/100" not in s["url"] for s in result.sources)


def test_static_texts_vocabulary_and_examples():
    texts = [demo.BANNER, demo.NO_DRAFT, demo.OPINIONS_TITLE, *demo.LIMITS,
             *demo.CHECK_LABELS.values(), *demo.ERROR_MESSAGES.values(),
             *demo.STEP_PROGRESS.values()]
    for text in texts:
        assert not FORBIDDEN.search(text), text
    assert demo.FEATURED_EXAMPLE in demo.EXAMPLES and 3 <= len(demo.EXAMPLES) <= 4
    for t in demo.EXAMPLES.values():
        assert t.number is None and not re.search(r"#\d", t.title + t.body)
    assert len(demo.LIMITS) == 3


def test_ollama_problem():
    needed = ["qwen2.5:3b", "qwen2.5:7b"]
    assert "ollama serve" in demo.ollama_problem(None, needed)
    msg = demo.ollama_problem({"qwen2.5:3b"}, needed)
    assert "ollama pull qwen2.5:7b" in msg and "3b" not in msg.replace("qwen2.5:7b", "")
    assert demo.ollama_problem({"qwen2.5:3b", "qwen2.5:7b", "other:latest"}, needed) is None
    assert demo.ollama_problem({"m:latest"}, ["m"]) is None


def write_candidates(path, numbers):
    path.write_text("\n".join(json.dumps({"number": n, "title": f"T{n}", "body": "B"})
                              for n in numbers), encoding="utf-8")


def test_load_dev_ticket(tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    dev = eval_dir / "dev_candidates.jsonl"
    write_candidates(dev, [1, 2])

    assert demo.load_dev_ticket(1, dev, eval_dir, eval_numbers={9}).title == "T1"
    assert "évaluation" in demo.load_dev_ticket(9, dev, eval_dir, eval_numbers={9})
    assert "pas dans le jeu" in demo.load_dev_ticket(3, dev, eval_dir, eval_numbers={9})
    evil = eval_dir / "candidates.jsonl"  # le fichier d'évaluation est refusé avant lecture
    assert "évaluation" in demo.load_dev_ticket(1, evil, eval_dir, eval_numbers=set())
    assert not evil.exists()
