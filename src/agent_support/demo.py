"""Logique de la démo Streamlit (app.py), sans Streamlit : testable sans réseau.

- Point d'entrée unique : run_assistant() exécute le graphe LangGraph (graph.py) en mode
  assistant ; l'interface ne connaît que cette fonction.
- Indicateur d'étape : chaque agent est entouré d'une fine enveloppe qui signale l'étape
  avant de déléguer l'appel ; ni les agents ni le pipeline ne changent.
- build_view() transforme un PipelineResult en blocs d'affichage (fonction pure). Les
  avis du LLM (suffisance, vérificateur) restent à part, dans une section repliable.
- Tickets du jeu de développement : mêmes garde-fous que les scripts (fichier et
  numéros d'évaluation refusés) ; leur texte n'est jamais écrit sur disque.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_support.agents import AnswerAgent, ResearchAgent, Ticket, TriageAgent
from agent_support.agents.sufficiency import SufficiencyAgent
from agent_support.agents.verifier import VerifierAgent
from agent_support.graph import build_graph, run_graph
from agent_support.llm import DEFAULT_MODEL, LLMClient, OllamaClient, resolve_model
from agent_support.pipeline import PipelineResult
from agent_support.triage_eval import EvalDataError, EvalGuardError, check_paths, load_tickets

# --- textes de l'interface --------------------------------------------------------------------

BANNER = "Brouillon à relire par un humain"
NO_DRAFT = "Pas de brouillon : à traiter par un humain."
OPINIONS_TITLE = "Avis du LLM (peu fiables avec un modèle de 7 milliards de paramètres)"
LIMITS = (
    "Modèle local de 7 milliards de paramètres : les avis du LLM sont peu fiables.",
    "Corpus figé : documentation et anciens tickets d'ollama/ollama à une date donnée.",
    "Sur 20 brouillons de développement, les alertes en code n'ont pas séparé les bons "
    "brouillons des dangereux.",
)

NO_DRAFT_REASONS = {
    "p0_priority": "priorité P0 (incident critique)",
    "feature_request": "demande de fonctionnalité (décision de produit)",
}
ERROR_MESSAGES = {
    "llm_error": "Le modèle n'a pas produit de sortie exploitable à l'étape « {step} ». "
                 "Relancez le traitement ; si le problème persiste, vérifiez qu'Ollama tourne.",
    "retrieval_error": "Erreur de la base de recherche (ChromaDB). Ce défaut intermittent "
                       "est connu et journalisé dans la console : relancez le traitement.",
}
STEP_NAMES = {
    "triage": "triage", "rewrite": "réécriture des requêtes", "search": "recherche",
    "sufficiency": "avis : suffisance", "draft_1": "rédaction", "verify_1": "avis : vérificateur",
    "research": "recherche",
}
CHECK_LABELS = {
    "empty_answer": "réponse vide",
    "invalid_citation": "citation d'une source qui n'existe pas",
    "ungrounded_code": "code absent des sources et du ticket",
    "ungrounded_env_var": "variable d'environnement absente des sources et du ticket",
    "unknown_ticket_number": "numéro de ticket qui n'est pas une source",
    "uncited_technical_claim": "affirmation technique sans citation",
}
RED_ALERTS = frozenset({"ungrounded_code", "ungrounded_env_var"})

# --- exemples inventés (génériques, sans numéro de ticket) -------------------------------------

FEATURED_EXAMPLE = "Déplacer le dossier des modèles (vedette)"
EXAMPLES: dict[str, Ticket] = {
    FEATURED_EXAMPLE: Ticket(
        None, "Models fill my system disk, can I store them elsewhere?",
        "I'm on Linux and my root partition is almost full because of the models I "
        "downloaded. Is there a way to keep the models on another drive?"),
    "Accès à l'API depuis une autre machine": Ticket(
        None, "API unreachable from another machine on my network",
        "Ollama answers with curl on the server itself, but requests from my laptop to port "
        "11434 are refused. How can I make it reachable on my local network?"),
    "Début des longs prompts ignoré": Ticket(
        None, "The model ignores the beginning of long prompts",
        "When I paste a long document, the answer only takes the end of it into account. "
        "Is there a context size setting I should change?"),
    "GPU non utilisé après une mise à jour": Ticket(
        None, "GPU not used after upgrading on Linux",
        "Since I upgraded Ollama, models run on the CPU only. The NVIDIA driver is "
        "installed. How can I find out why the GPU is not used?"),
}

# --- configuration, Ollama, index ---------------------------------------------------------------


def models() -> tuple[str, str]:
    """(modèle du triage, modèle du pipeline), lus depuis la configuration."""
    return DEFAULT_MODEL, resolve_model()


def list_models(host: str | None = None) -> set[str] | None:
    """Modèles installés dans Ollama, ou None si Ollama ne répond pas."""
    import ollama

    try:
        listed = ollama.Client(host=host).list()
    except Exception:  # noqa: BLE001 — connexion refusée, délai, réponse invalide
        return None
    return {m.model for m in listed.models if m.model}


def ollama_problem(available: set[str] | None, needed: Iterable[str]) -> str | None:
    """Message expliquant la commande à lancer, ou None si tout est prêt."""
    if available is None:
        return "Ollama ne répond pas. Lancez-le avec : `ollama serve`"
    names = available | {m.removesuffix(":latest") for m in available}
    missing = [m for m in dict.fromkeys(needed) if m not in names]
    if missing:
        commands = " puis ".join(f"`ollama pull {m}`" for m in missing)
        return f"Modèle absent d'Ollama : lancez {commands}"
    return None


def create_llms(num_ctx: int | None = None) -> tuple[LLMClient, LLMClient]:
    """(client du triage, client du pipeline) : à créer une seule fois (cache de l'app)."""
    triage_model, pipeline_model = models()
    kwargs = {"num_ctx": num_ctx} if num_ctx else {}
    return OllamaClient(model=triage_model, **kwargs), OllamaClient(model=pipeline_model,
                                                                    **kwargs)


def open_index(chroma_dir: Path, models_dir: Path) -> Any:
    """Retriever sur l'index persistant ; le chemin est fourni par l'app."""
    from agent_support.retrieval import ProjectMiniLM, Retriever, open_client

    if not chroma_dir.exists():
        raise FileNotFoundError(
            "Index absent : lancez d'abord `python scripts/build_index.py`.")
    return Retriever(open_client(chroma_dir), ProjectMiniLM(models_dir))


@dataclass(frozen=True)
class Agents:
    triage_agent: Any
    research_agent: Any
    answer_agent: Any
    sufficiency_agent: Any
    verifier: Any

    def as_kwargs(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def build_agents(triage_llm: LLMClient, llm: LLMClient, retriever: Any,
                 rewrite: bool = True) -> Agents:
    return Agents(TriageAgent(triage_llm), ResearchAgent(llm, retriever, rewrite=rewrite),
                  AnswerAgent(llm), SufficiencyAgent(llm), VerifierAgent(llm))


# --- tickets du jeu de développement ------------------------------------------------------------


def load_dev_ticket(number: int, candidates: Path, eval_dir: Path,
                    eval_numbers: Collection[int]) -> Ticket | str:
    """Ticket du jeu de dev, ou message de refus (jeu d'évaluation, numéro absent)."""
    if number in set(eval_numbers):
        return f"#{number} appartient au jeu d'évaluation : refusé."
    try:
        check_paths([candidates], eval_dir, final=False)  # refuse candidates.jsonl
        if not candidates.exists():
            raise EvalDataError(f"Fichier absent : {candidates.name}")
        tickets = load_tickets(candidates)
    except (EvalGuardError, EvalDataError) as exc:
        return f"Refusé : {exc}"
    return tickets.get(number) or f"#{number} n'est pas dans le jeu de développement."


# --- point d'entrée unique et indicateur d'étape ------------------------------------------------

STEP_PROGRESS = {
    "triage": "Triage du ticket…",
    "research": "Recherche dans la documentation et les anciens tickets…",
    "assess": "Avis du LLM : les sources suffisent-elles ?",
    "answer": "Rédaction du brouillon…",
    "verify": "Avis du LLM : vérification des affirmations…",
}


class _Notifying:
    """Enveloppe d'agent : signale l'étape, puis délègue tout à l'agent (inchangé)."""

    def __init__(self, agent: Any, notify: Callable[[str], None]) -> None:
        self._agent = agent
        self._notify = notify

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._agent, name)
        if name not in STEP_PROGRESS or not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            self._notify(STEP_PROGRESS[name])
            return attr(*args, **kwargs)

        return call


def run_assistant(ticket: Ticket, agents: Agents, exclude_issues: Collection[int] = (),
                  on_step: Callable[[str], None] | None = None) -> PipelineResult:
    """La seule fonction appelée par l'interface : le graphe, en mode assistant."""
    kwargs = agents.as_kwargs()
    if on_step is not None:  # enveloppes : les nœuds du graphe signalent leur étape
        kwargs = {k: _Notifying(v, on_step) for k, v in kwargs.items()}
    return run_graph(build_graph(**kwargs), ticket, exclude_issues=exclude_issues,
                     mode="assistant")


# --- présentation (fonction pure) ---------------------------------------------------------------


@dataclass(frozen=True)
class SourceRow:
    sid: str
    source_type: str
    title: str
    score: float
    url: str


@dataclass(frozen=True)
class Alert:
    level: str  # "error" (rouge) ou "note" (gris)
    reason: str
    label: str
    detail: str


@dataclass
class DemoView:
    banner: str = BANNER
    no_draft: str | None = None
    error: str | None = None
    triage: dict[str, str] | None = None
    sources: list[SourceRow] = field(default_factory=list)
    draft: str | None = None
    alerts: list[Alert] = field(default_factory=list)
    opinions_title: str = OPINIONS_TITLE
    sufficiency: list[str] = field(default_factory=list)
    verifier: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def sections(self) -> list[str]:
        """Sections présentes, dans l'ordre d'affichage."""
        names = ["banner"]
        names += ["no_draft"] if self.no_draft else []
        names += ["error"] if self.error else []
        names += ["triage"] if self.triage else []
        names += ["sources"] if self.sources else []
        names += ["draft", "alerts"] if self.draft is not None else []
        names += ["opinions"] if self.sufficiency or self.verifier else []
        names += ["steps"] if self.steps else []
        return names

    def texts(self) -> list[str]:
        """Tous les libellés affichés (pour vérifier le vocabulaire)."""
        out = [self.banner, self.opinions_title, *self.sufficiency, *self.verifier]
        out += [x for x in (self.no_draft, self.error, self.draft) if x]
        out += [a.label for a in self.alerts]
        return out


def _sufficiency_lines(s: dict[str, Any] | None) -> list[str]:
    if not s:
        return []
    if s.get("unavailable"):
        return ["Suffisance des sources : avis indisponible (erreur du modèle)."]
    verdict = "suffisent" if s["sufficient"] else "ne suffisent pas"
    lines = [f"Suffisance des sources : selon le modèle, les sources {verdict}."]
    lines += [f"Information manquante : {m}" for m in s["missing_information"]]
    return lines + [f"Raison donnée : {s['reason']}"]


def _verifier_lines(verifications: Sequence[dict[str, Any]]) -> list[str]:
    lines = []
    for v in verifications:
        if v.get("unavailable"):
            lines.append("Vérificateur : avis indisponible (erreur du modèle).")
            continue
        if not v["called"]:
            lines.append("Vérificateur : aucune affirmation à vérifier (demandes "
                         "d'informations seulement).")
        for c in v["claims"]:
            mark = "soutenue" if c["supported"] else "NON soutenue"
            lines.append(f"[{c['source_id'] or 'aucune source'}] {mark} : {c['claim']}")
        if v["excluded_requests"]:
            lines.append(f"Demandes d'informations non vérifiées : {len(v['excluded_requests'])}")
        if v["called"]:
            lines.append(f"Raison donnée : {v['reason']}")
    return lines


def build_view(result: PipelineResult) -> DemoView:
    view = DemoView()
    if result.triage:
        view.triage = {"type": result.triage["type"], "priority": result.triage["priority"],
                       "justification": result.triage.get("justification", "")}
    if result.status == "no_draft":
        if result.reason in NO_DRAFT_REASONS:
            view.no_draft = f"{NO_DRAFT} Raison : {NO_DRAFT_REASONS[result.reason]}."
        else:
            step = (result.error or {}).get("step", "")
            view.error = ERROR_MESSAGES.get(result.reason, "Erreur technique : relancez le "
                                            "traitement.").format(step=STEP_NAMES.get(step, step))
    view.sources = [SourceRow(s["sid"], s["source_type"], s["title"], s["score"], s["url"])
                    for s in result.sources]
    if result.drafts:
        draft = result.drafts[-1]
        view.draft = draft["answer"]
        view.alerts = [
            Alert("error" if p["reason"] in RED_ALERTS else "note", p["reason"],
                  CHECK_LABELS.get(p["reason"], p["reason"]), p["detail"])
            for p in draft["problems"]
        ]
    view.sufficiency = _sufficiency_lines(result.sufficiency)
    view.verifier = _verifier_lines(result.verifications)
    view.steps = [{"étape": STEP_NAMES.get(s.name, s.name), "modèle": s.model or "—",
                   "durée (s)": round(s.latency_s, 2), "tokens en entrée": s.input_tokens,
                   "tokens en sortie": s.output_tokens} for s in result.steps]
    return view
