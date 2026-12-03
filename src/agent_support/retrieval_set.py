"""Jeu de mesure de la recherche dans la documentation (tickets annotés par page de doc).

- Tirage : 40 tickets parmi les issues INDEXÉES, hors jeu de développement ; jamais
  d'issue d'évaluation (même règle que sample_dev_issues).
- Annotation : pour chaque ticket, les pages de data/raw/docs qui contiennent la
  réponse, avec un niveau « c » (toute la réponse) ou « p » (partielle), ou « aucune ».
  L'aide à l'annotation est une recherche en TEXTE BRUT (grep_docs), jamais le
  retriever : l'annotateur ne voit aucun résultat du système.
- Mesure : plafond (part des tickets que la doc peut résoudre) et rang de la première
  page attendue dans le top 5 des docs seules, avec et sans réécriture des requêtes.
  Une page entière est une cible large : les hit@k sont optimistes.
- Aucun texte d'issue dans les annotations ni dans les résultats (numéros seulement).
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_support.agents.triage import Ticket
from agent_support.ingestion.chunking import strip_frontmatter
from agent_support.ingestion.corpus import Split, load_docs, write_jsonl
from agent_support.retrieval.metrics import first_relevant_rank, hit_counts
from agent_support.triage_eval import Score

LEVELS = {"c": "complète", "p": "partielle"}
MAX_PAGES_WARNING = 3
NOTE_MAX_CHARS = 200
BODY_PREVIEW_CHARS = 2000
GREP_LIMIT = 30
K = 5

# --- tirage -------------------------------------------------------------------------------------


def sample_retrieval_issues(split: Split, n: int, seed: int,
                            exclude: Iterable[int]) -> list[dict[str, Any]]:
    """n issues tirées PARMI LES ISSUES INDEXÉES, hors numéros exclus (jeu de dev)."""
    excluded = set(exclude)
    population = sorted((i for i in split.index if i["number"] not in excluded),
                        key=lambda i: i["number"])
    if not 0 < n <= len(population):
        raise ValueError(f"n={n} invalide pour {len(population)} issues disponibles")
    sample = random.Random(seed).sample(population, n)
    eval_numbers = {i["number"] for i in split.eval}
    assert eval_numbers.isdisjoint(i["number"] for i in sample)
    assert excluded.isdisjoint(i["number"] for i in sample)
    return sample


# --- catalogue des pages et recherche en texte brut ---------------------------------------------

_HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class DocEntry:
    index: int  # numéro affiché, à partir de 1
    path: str  # « docs/faq.mdx » : même forme que retrieval.metrics.doc_path
    title: str
    text: str = field(repr=False)


def doc_title(path: str, text: str) -> str:
    title, body, _ = strip_frontmatter(text)
    if title:
        return title
    heading = _HEADING.search(body)
    return heading.group(1) if heading else Path(path).stem


def doc_catalog(docs_dir: Path) -> list[DocEntry]:
    """Toutes les pages de doc (mêmes fichiers que l'index), numérotées à partir de 1."""
    return [DocEntry(i, d.path, doc_title(d.path, d.text), d.text)
            for i, d in enumerate(load_docs(docs_dir), 1)]


@dataclass(frozen=True)
class GrepHit:
    index: int
    path: str
    line: int
    excerpt: str


def grep_docs(catalog: Sequence[DocEntry], word: str, limit: int = GREP_LIMIT) -> list[GrepHit]:
    """Recherche en texte brut, insensible à la casse, dans les fichiers de doc (sans retriever)."""
    needle = word.strip().lower()
    if not needle:
        return []
    hits = []
    for entry in catalog:
        for lineno, line in enumerate(entry.text.splitlines(), 1):
            if needle in line.lower():
                hits.append(GrepHit(entry.index, entry.path, lineno, line.strip()[:120]))
                if len(hits) >= limit:
                    return hits
    return hits


# --- annotations --------------------------------------------------------------------------------


class RetrievalAnnotationError(Exception):
    """Fichier d'annotations illisible ou annotation incohérente."""


@dataclass(frozen=True)
class PageRef:
    page: str
    level: str  # « c » (complète) ou « p » (partielle)


@dataclass(frozen=True)
class RetrievalAnnotation:
    number: int
    pages: tuple[PageRef, ...] = ()
    none: bool = False  # « aucune page de la doc » (la réponse peut être ailleurs)
    note: str = ""

    def __post_init__(self) -> None:
        if self.none == bool(self.pages):
            raise ValueError("soit des pages, soit « aucune », jamais les deux ni aucun des deux")
        if any(p.level not in LEVELS for p in self.pages):
            raise ValueError(f"niveau inconnu (attendu : {'/'.join(LEVELS)})")
        if len({p.page for p in self.pages}) != len(self.pages):
            raise ValueError("page en double")
        if len(self.note) > NOTE_MAX_CHARS:
            raise ValueError(f"note de plus de {NOTE_MAX_CHARS} caractères")

    @property
    def has_complete(self) -> bool:
        return any(p.level == "c" for p in self.pages)

    def paths(self, complete_only: bool = False) -> list[str]:
        return [p.page for p in self.pages if not complete_only or p.level == "c"]

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number,
                "pages": [{"page": p.page, "level": p.level} for p in self.pages],
                "none": self.none, "note": self.note}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetrievalAnnotation:
        pages = tuple(PageRef(str(p["page"]), str(p["level"])) for p in data["pages"])
        return cls(int(data["number"]), pages, bool(data["none"]), str(data.get("note", "")))

    def describe(self) -> str:
        if self.none:
            what = "aucune page de la doc"
        else:
            what = ", ".join(f"{p.page} ({LEVELS[p.level]})" for p in self.pages)
        return what + (f" ; note : {self.note}" if self.note else "")


def load_retrieval_annotations(path: Path) -> dict[int, RetrievalAnnotation]:
    if not path.exists():
        return {}
    out: dict[int, RetrievalAnnotation] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            annotation = RetrievalAnnotation.from_dict(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RetrievalAnnotationError(
                f"{path.name}, ligne {lineno} invalide : {exc}") from None
        if annotation.number in out:
            raise RetrievalAnnotationError(f"{path.name}, ligne {lineno} : #{annotation.number} "
                                           f"en double")
        out[annotation.number] = annotation
    return out


def save_retrieval_annotations(path: Path, annotations: Mapping[int, RetrievalAnnotation]) -> None:
    """Réécrit tout le fichier, trié par numéro, de façon atomique (write_jsonl)."""
    write_jsonl(path, [annotations[n].to_dict() for n in sorted(annotations)], overwrite=True)


_PAGE_TOKEN = re.compile(r"^(\d+)([a-z]?)$")


def parse_pages(answer: str, catalog: Sequence[DocEntry]) -> tuple[PageRef, ...]:
    """« 3c 17p » ou « 3c,17p » -> pages avec niveau. ValueError avec un message clair."""
    by_index = {e.index: e for e in catalog}
    pages: list[PageRef] = []
    for token in re.split(r"[\s,;]+", answer.strip().lower()):
        if not token:
            continue
        match = _PAGE_TOKEN.match(token)
        if not match:
            raise ValueError(f"« {token} » illisible : numéro de page suivi de c ou p (ex. 3c)")
        index, level = int(match.group(1)), match.group(2)
        if index not in by_index:
            raise ValueError(f"page {index} inconnue (1 à {len(catalog)})")
        if level not in LEVELS:
            raise ValueError(f"niveau manquant pour la page {index} : ajoute c (complète) ou "
                             f"p (partielle), ex. {index}c")
        if any(p.page == by_index[index].path for p in pages):
            raise ValueError(f"page {index} saisie deux fois")
        pages.append(PageRef(by_index[index].path, level))
    if not pages:
        raise ValueError("aucune page saisie")
    return tuple(pages)


# --- session et boucle d'annotation -------------------------------------------------------------


@dataclass
class RetrievalSession:
    """Position dans les candidats ; reprise au premier ticket non annoté."""

    candidates: list[dict[str, Any]]
    annotations: dict[int, RetrievalAnnotation]
    out_path: Path
    skipped: set[int] = field(default_factory=set)
    index: int = field(init=False)

    def __post_init__(self) -> None:
        self.index = self._next_pending(0)

    def _next_pending(self, start: int) -> int:
        for i in range(start, len(self.candidates)):
            number = self.candidates[i]["number"]
            if number not in self.annotations and number not in self.skipped:
                return i
        return len(self.candidates)

    def current(self) -> dict[str, Any] | None:
        return self.candidates[self.index] if self.index < len(self.candidates) else None

    def record(self, annotation: RetrievalAnnotation) -> None:
        number = self.candidates[self.index]["number"]
        if annotation.number != number:
            raise ValueError(f"annotation #{annotation.number} pour le ticket courant #{number}")
        self.annotations[number] = annotation
        self.skipped.discard(number)
        save_retrieval_annotations(self.out_path, self.annotations)  # après chaque ticket
        self.index = self._next_pending(self.index + 1)

    def skip(self) -> None:
        number = self.candidates[self.index]["number"]
        if number not in self.annotations:
            self.skipped.add(number)
        self.index = self._next_pending(self.index + 1)

    def back(self) -> bool:
        if self.index == 0:
            return False
        self.index -= 1
        return True

    def progress(self) -> tuple[int, int]:
        numbers = {c["number"] for c in self.candidates}
        return len(numbers & self.annotations.keys()), len(self.candidates)


Ask = Callable[[str], str]
Show = Callable[[str], None]

HELP = ("Pages : numéros + niveau, ex. « 3c 17p » (c = toute la réponse, p = partielle) ; "
        "n = aucune page de la doc ; g mot = chercher dans la doc (texte brut) ; "
        "l = liste des pages ; v = tout le corps ; r = commentaires et clôture ; "
        "s = passer ; u = précédent ; quit = quitter")


def format_catalog(catalog: Sequence[DocEntry]) -> str:
    return "\n".join(f"{e.index:>3}. {e.path} — {e.title}" for e in catalog)


def format_body(candidate: Mapping[str, Any], full: bool) -> str:
    body = candidate.get("body") or "(corps vide)"
    if full or len(body) <= BODY_PREVIEW_CHARS:
        return body
    hidden = len(body) - BODY_PREVIEW_CHARS
    return f"{body[:BODY_PREVIEW_CHARS]}\n… ({hidden} caractères masqués, « v » pour tout voir)"


def format_resolution(candidate: Mapping[str, Any]) -> str:
    lines = [f"--- Clôture : state_reason = {candidate.get('state_reason')} ---"]
    comments = candidate.get("comments") or []
    if not comments:
        lines.append("(aucun commentaire)")
    for i, c in enumerate(comments, 1):
        lines.append(f"[{i}/{len(comments)}] {c.get('author')} "
                     f"({c.get('author_association') or '?'})\n{c.get('body') or ''}")
    return "\n\n".join(lines)


def annotate_one(session: RetrievalSession, catalog: Sequence[DocEntry], ask: Ask,
                 show: Show) -> str:
    """Annote le ticket courant. Renvoie « done », « skip », « back » ou « quit »."""
    candidate = session.current()
    assert candidate is not None
    number = candidate["number"]
    done, total = session.progress()
    show(f"\n{'=' * 72}\n[{done}/{total} annotés] Ticket #{number}")
    if number in session.annotations:
        show(f"Annotation actuelle : {session.annotations[number].describe()} "
             f"(une nouvelle saisie la remplace)")
    show(f"Titre : {candidate.get('title')}\n")
    show(format_body(candidate, full=False))
    show(f"\n{HELP}")

    while True:
        answer = ask("Pages : ").strip()
        low = answer.lower()
        if low in ("quit", "q"):
            return "quit"
        if low == "s":
            return "skip"
        if low == "u":
            return "back"
        if low == "v":
            show(format_body(candidate, full=True))
            continue
        if low == "r":
            show(format_resolution(candidate))
            continue
        if low == "l":
            show(format_catalog(catalog))
            continue
        if low.startswith("g "):
            hits = grep_docs(catalog, answer[2:])
            show("\n".join(f"  {h.index:>3}. {h.path}:{h.line}: {h.excerpt}" for h in hits)
                 or "  aucun résultat")
            if len(hits) >= GREP_LIMIT:
                show(f"  (limité à {GREP_LIMIT} résultats)")
            continue
        if low == "n":
            pages: tuple[PageRef, ...] = ()
            break
        try:
            pages = parse_pages(answer, catalog)
        except ValueError as exc:
            show(f"  {exc}")
            continue
        if len(pages) > MAX_PAGES_WARNING:
            show(f"  Attention : {len(pages)} pages (plus de {MAX_PAGES_WARNING}). "
                 f"Une page qui ne contient qu'un mot-clé n'est pas une réponse.")
            if ask("  Confirmer [o/n] : ").strip().lower() != "o":
                continue
        break

    note = ask(f"Note courte (facultative, {NOTE_MAX_CHARS} caractères au plus) : ").strip()
    if note.lower() == "quit":
        return "quit"
    annotation = RetrievalAnnotation(number, pages, none=not pages, note=note[:NOTE_MAX_CHARS])
    session.record(annotation)
    show(f"  Enregistré : #{number} -> {annotation.describe()}")
    return "done"


def run_annotation(session: RetrievalSession, catalog: Sequence[DocEntry], ask: Ask,
                   show: Show) -> None:
    show(format_catalog(catalog))
    while session.current() is not None:
        try:
            action = annotate_one(session, catalog, ask, show)
        except (KeyboardInterrupt, EOFError):
            action = "quit"
        if action == "skip":
            session.skip()
        elif action == "back" and not session.back():
            show("  Déjà au premier ticket.")
        elif action == "quit":
            break
    done, total = session.progress()
    show(f"\n{done}/{total} tickets annotés ; fichier : {session.out_path}")


# --- mesure -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrieverConfig:
    """Configuration du retriever mesuré : nom, modèle d'embedding, fabrique."""

    name: str
    embedding_model: str
    factory: Callable[[], Any]


@dataclass(frozen=True)
class TicketRanks:
    number: int
    has_complete: bool
    direct_any: int | None
    direct_complete: int | None
    rewrite_any: int | None = None
    rewrite_complete: int | None = None


def _ranks(agent: Any, ticket: Ticket,
           annotation: RetrievalAnnotation) -> tuple[Any, Any, float | None]:
    """(rang toutes pages, rang pages complètes, score du premier résultat)."""
    found = agent.research(ticket)  # docs seules (n_issues=0) : aucune issue interrogée
    sources = [s.source for s in found.sources]
    top = sources[0].score if sources else None
    if annotation.none:
        return None, None, top
    complete = (first_relevant_rank(sources, annotation.paths(complete_only=True))
                if annotation.has_complete else None)
    return first_relevant_rank(sources, annotation.paths()), complete, top


def score_stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"n": len(values), "median": round(statistics.median(values), 3),
            "min": round(min(values), 3), "max": round(max(values), 3)}


@dataclass
class RetrievalMeasure:
    annotated: int  # candidats annotés (pages ou « aucune »)
    with_page: int
    with_complete: int
    none: int
    not_annotated: int
    tickets: list[TicketRanks]
    rewrite: bool
    # score du premier résultat (recherche directe, sans modèle) : avec page / sans page
    top_scores: dict[str, list[float]] = field(default_factory=dict)

    def ceiling(self) -> dict[str, Score]:
        return {"complete_page": Score(self.with_complete, self.annotated),
                "any_page": Score(self.with_page, self.annotated),
                "no_page": Score(self.none, self.annotated)}

    def top_score_stats(self) -> dict[str, dict[str, float] | None]:
        return {k: score_stats(v) for k, v in self.top_scores.items()}

    def hits(self) -> dict[str, dict[str, dict[int, int]]]:
        complete = [t for t in self.tickets if t.has_complete]
        out = {"all_pages": {"direct": hit_counts([t.direct_any for t in self.tickets])},
               "complete_only": {"direct": hit_counts([t.direct_complete for t in complete])}}
        if self.rewrite:
            out["all_pages"]["rewrite"] = hit_counts([t.rewrite_any for t in self.tickets])
            out["complete_only"]["rewrite"] = hit_counts([t.rewrite_complete for t in complete])
        return out

    def misses(self, variant: str = "direct") -> list[int]:
        """Tickets dont aucune page attendue n'est dans le top 5 (tous les tickets avec page)."""
        return [t.number for t in self.tickets if getattr(t, f"{variant}_any") is None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotated": self.annotated, "with_page": self.with_page,
            "with_complete_page": self.with_complete, "none": self.none,
            "not_annotated": self.not_annotated,
            "ceiling": {k: v.to_dict() for k, v in self.ceiling().items()},
            "sets": {"all_pages": self.with_page, "complete_only": self.with_complete},
            "hits": {s: {v: {f"hit@{k}": n for k, n in c.items()} for v, c in d.items()}
                     for s, d in self.hits().items()},
            "top_score_direct": self.top_score_stats(),
            "tickets": [vars(t) for t in self.tickets],
        }


def measure(tickets: Mapping[int, Ticket], annotations: Mapping[int, RetrievalAnnotation],
            direct_agent: Any, rewrite_agent: Any | None = None) -> RetrievalMeasure:
    """Rangs dans le top K des docs seules, pour chaque ticket annoté avec au moins une page."""
    annotated = [n for n in tickets if n in annotations]
    rows = []
    top_scores: dict[str, list[float]] = {"with_page": [], "none": []}
    for n in annotated:
        a = annotations[n]
        ticket = Ticket(n, tickets[n].title, tickets[n].body)
        any_rank, complete_rank, top = _ranks(direct_agent, ticket, a)  # sans modèle
        if top is not None:
            top_scores["none" if a.none else "with_page"].append(top)
        if a.none:
            continue  # pas de réécriture pour les tickets sans page : aucun rang à mesurer
        rewrite = _ranks(rewrite_agent, ticket, a)[:2] if rewrite_agent else (None, None)
        rows.append(TicketRanks(n, a.has_complete, any_rank, complete_rank, *rewrite))
    return RetrievalMeasure(
        annotated=len(annotated), with_page=len(rows),
        with_complete=sum(r.has_complete for r in rows),
        none=sum(annotations[n].none for n in annotated),
        not_annotated=len(tickets) - len(annotated), tickets=rows,
        rewrite=rewrite_agent is not None, top_scores=top_scores)


REPORT_CAVEATS = (
    "La cible est une page entière : un résultat de la bonne page compte même si le passage "
    "remonté ne contient pas la réponse. Les hit@k sont donc optimistes.",
    "« Aucune page » ne signifie pas « aucune réponse » : la réponse peut se trouver dans une "
    "ancienne issue ou une note de version, qui ne sont pas mesurées ici.",
    f"hit@k compte les k premiers CHUNKS (pas les k premières pages distinctes), comme "
    f"check_retrieval.py : avec k = {K}, deux chunks d'une même page occupent deux places.",
    "Sans réécriture, la requête est le titre seul : une requête pauvre, en particulier pour "
    "BM25 (peu de mots exacts à apparier).",
)


# --- règle de décision (fixée avant les résultats) ----------------------------------------------

RULE = ("un changement est gardé si hit@5 regroupé (tickets avec au moins une page + "
        "questions de retrieval_questions.jsonl) gagne au moins 3 éléments par rapport à la "
        "référence, et si aucun des deux ensembles ne perd plus d'un élément (sans réécriture)")
RULE_CAVEAT = ("filtre de bon sens et non preuve : l'effectif est faible (une vingtaine "
               "d'éléments), un écart de quelques éléments peut venir du hasard")
MIN_POOLED_GAIN = 3
MAX_SET_LOSS = 1


def apply_rule(reference: Mapping[str, int], candidate: Mapping[str, int]) -> dict[str, Any]:
    """reference / candidate : hit@5 par ensemble, ex. {"tickets": 8, "questions": 12}."""
    if set(reference) != set(candidate):
        raise ValueError("ensembles différents entre référence et changement")
    deltas = {name: candidate[name] - reference[name] for name in reference}
    pooled = sum(deltas.values())
    kept = pooled >= MIN_POOLED_GAIN and all(d >= -MAX_SET_LOSS for d in deltas.values())
    return {"deltas": deltas, "pooled_delta": pooled,
            "pooled": {"reference": sum(reference.values()),
                       "candidate": sum(candidate.values())},
            "kept": kept}
