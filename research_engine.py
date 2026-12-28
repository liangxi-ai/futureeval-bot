"""Plans focused searches, runs them in parallel and renders a cited evidence brief."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

from config import Config
from http_util import HttpError, Transport, request_json
from metaculus_client import QuestionSpec

MAX_BRIEF_CHARS = 10_000
MAX_QUERY_CHARS = 300
RESULTS_PER_QUERY = 5
SNIPPET_CHARS = 700
ANGLES = ("base_rate", "recent_developments", "resolution_source", "contrarian")

TAVILY_URL = "https://api.tavily.com/search"
EXA_URL = "https://api.exa.ai/search"
# The documented path; https://api.keenable.ai/api/search answers 404.
KEENABLE_URL = "https://api.keenable.ai/v1/search"

_TRACKING_PARAMS = {"fbclid", "gclid", "msclkid", "mc_cid", "mc_eid", "igshid", "ref_src"}
_STOPWORDS = set(
    "a an and any are as at be been before after between by does do for from has have how if in "
    "into is it its many more most much of on or per than that the their there these this to "
    "was were what when where which who will with would question resolve resolves".split()
)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    published: str
    provider: str
    angle: str


@dataclass(frozen=True)
class Research:
    brief: str
    queries: dict[str, str]
    results: list[SearchResult]
    errors: list[str] = field(default_factory=list)

    @property
    def brief_hash(self) -> str:
        return hashlib.sha256(self.brief.encode("utf-8")).hexdigest()


def canonical_url(url: str) -> str:
    """Key that treats scheme, www, tracking parameters and trailing slashes as noise."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.")
    port = f":{parts.port}" if parts.port not in (None, 80, 443) else ""
    query = sorted(
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAMS
    )
    suffix = f"?{urlencode(query)}" if query else ""
    return f"{host}{port}{parts.path.rstrip('/')}{suffix}"


# --------------------------------------------------------------------------- queries


def keyword_queries(spec: QuestionSpec, now: datetime | None = None) -> dict[str, str]:
    now = now or datetime.now(timezone.utc)
    words = re.findall(r"[\w$%&'.-]*\w[\w$%]*", re.sub(r"\[PRACTICE\]", "", spec["title"]))
    keywords = " ".join([w for w in words if w.lower() not in _STOPWORDS][:14]) or spec["title"]
    criteria = f"{spec['resolution_criteria']} {spec['fine_print']}"
    hosts = [
        (urlsplit(url).hostname or "").removeprefix("www.")
        for url in re.findall(r"https?://[^\s)\]>\"']+", criteria)
    ]
    source = next((host for host in hosts if host and "metaculus.com" not in host), "official data")
    queries = {
        "base_rate": f"{keywords} historical data frequency past years",
        "recent_developments": f"{keywords} latest news {now:%B %Y}",
        "resolution_source": f"{keywords} {source}",
        "contrarian": f"{keywords} unlikely risks obstacles skeptics",
    }
    return {angle: query[:MAX_QUERY_CHARS] for angle, query in queries.items()}


def market_prior_query(spec: QuestionSpec) -> str:
    """Focused public prediction-market prior query (Polymarket / Manifold)."""
    words = re.findall(r"[\w$%&'.-]*\w[\w$%]*", re.sub(r"\[PRACTICE\]", "", spec["title"]))
    keywords = " ".join([w for w in words if w.lower() not in _STOPWORDS][:10]) or spec["title"]
    return f"site:polymarket.com OR site:manifold.markets {keywords}"[:MAX_QUERY_CHARS]


def plan_queries(
    spec: QuestionSpec,
    ask_llm: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, str], str | None]:
    """Return ({angle: query}, error); LLM queries override the keyword fallback."""
    now = now or datetime.now(timezone.utc)
    queries = keyword_queries(spec, now)
    if ask_llm is None:
        return queries, None
    prompt = (
        "You plan web searches for a superforecaster. Write one short search-engine query "
        "(under 15 words, no operators) for each angle.\n"
        f"Today: {now:%Y-%m-%d}\nQuestion: {spec['title']}\n"
        f"Resolution criteria: {spec['resolution_criteria'][:1500]}\n\n"
        "Angles: base_rate = how often this happened historically; recent_developments = newest "
        "news; resolution_source = the exact source that decides the outcome; contrarian = "
        "evidence against the obvious answer.\n"
        'Reply with JSON only: {"base_rate": "...", "recent_developments": "...", '
        '"resolution_source": "...", "contrarian": "..."}'
    )
    try:
        reply = ask_llm(prompt)
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        planned = json.loads(match.group(0)) if match else {}
    except (HttpError, ValueError) as exc:
        return queries, f"query planner: {exc}"
    usable = {
        angle: " ".join(planned[angle].split())[:MAX_QUERY_CHARS]
        for angle in ANGLES
        if isinstance(planned.get(angle), str) and planned[angle].strip()
    }
    if not usable:
        return queries, "query planner: reply had no usable queries"
    return {**queries, **usable}, None


# ------------------------------------------------------------------------- providers


class ResearchEngine:
    def __init__(
        self,
        config: Config,
        *,
        ask_llm: Callable[[str], str] | None = None,
        timeout: float = 25.0,
        retries: int = 1,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._ask_llm = ask_llm
        self._timeout = timeout
        self._retries = retries
        self._transport = transport
        self._sleep = sleep
        self._market_prior_enabled = bool(getattr(config, "market_prior_enabled", False))
        searches = {
            "tavily": (config.tavily_api_key, self._tavily),
            "exa": (config.exa_api_key, self._exa),
            "keenable": (config.keenable_api_key, self._keenable),
        }
        self._providers = {name: pair for name, pair in searches.items() if pair[0]}

    @property
    def providers(self) -> list[str]:
        return list(self._providers)

    def _post(self, url: str, headers: dict[str, str], payload: dict) -> list[dict]:
        data = request_json(
            "POST",
            url,
            headers=headers,
            payload=payload,
            timeout=self._timeout,
            retries=self._retries,
            transport=self._transport,
            sleep=self._sleep,
        )
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise HttpError("response has no results list")
        return [item for item in results if isinstance(item, dict)]

    def _tavily(self, key: str, query: str) -> list[dict[str, Any]]:
        payload = {"query": query, "max_results": RESULTS_PER_QUERY, "search_depth": "advanced"}
        rows = self._post(TAVILY_URL, {"Authorization": f"Bearer {key}"}, payload)
        return [{**row, "text": row.get("content"), "date": row.get("published_date")} for row in rows]

    def _exa(self, key: str, query: str) -> list[dict[str, Any]]:
        payload = {
            "query": query,
            "numResults": RESULTS_PER_QUERY,
            "contents": {"text": {"maxCharacters": SNIPPET_CHARS}},
        }
        rows = self._post(EXA_URL, {"x-api-key": key}, payload)
        return [{**row, "date": row.get("publishedDate")} for row in rows]

    def _keenable(self, key: str, query: str) -> list[dict[str, Any]]:
        payload = {"query": query, "max_results": RESULTS_PER_QUERY}
        rows = self._post(KEENABLE_URL, {"X-API-Key": key}, payload)
        return [{**row, "text": row.get("snippet"), "date": row.get("published_at")} for row in rows]

    def search(self, queries: dict[str, str]) -> tuple[list[SearchResult], list[str]]:
        """Query every provider in parallel; one failing never affects the others."""
        jobs = [(angle, name) for angle in queries for name in self._providers]
        if not jobs:
            return [], []

        def run(job: tuple[str, str]) -> list[SearchResult] | str:
            angle, name = job
            key, search = self._providers[name]
            try:
                return [
                    SearchResult(
                        title=" ".join(str(row.get("title") or "Untitled").split())[:200],
                        url=str(row["url"]),
                        snippet=" ".join(str(row.get("text") or "").split())[:SNIPPET_CHARS],
                        published=str(row.get("date") or "")[:10],
                        provider=name,
                        angle=angle,
                    )
                    for row in search(key, queries[angle])
                    if str(row.get("url") or "").startswith(("http://", "https://"))
                ]
            except Exception as exc:  # provider isolation boundary
                return f"{name} ({angle}): {exc}"

        with ThreadPoolExecutor(max_workers=min(12, len(jobs))) as pool:
            outcomes = list(pool.map(run, jobs))
        errors = [outcome for outcome in outcomes if isinstance(outcome, str)]
        batches = [outcome for outcome in outcomes if not isinstance(outcome, str)]

        # Interleave so the size limit trims every angle and provider evenly.
        unique: dict[str, SearchResult] = {}
        for rank in range(max(map(len, batches), default=0)):
            for batch in batches:
                if rank < len(batch):
                    unique.setdefault(canonical_url(batch[rank].url), batch[rank])
        return list(unique.values()), errors

    def research(self, spec: QuestionSpec, now: datetime | None = None) -> Research:
        now = now or datetime.now(timezone.utc)
        if not self._providers:
            return Research(render_brief([], now)[0], {}, [], ["no search provider configured"])
        queries, plan_error = plan_queries(spec, self._ask_llm, now)
        if self._market_prior_enabled:
            queries = {**queries, "prediction_markets": market_prior_query(spec)}
        results, errors = self.search(queries)
        brief, cited = render_brief(results, now)
        return Research(brief, queries, cited, ([plan_error] if plan_error else []) + errors)


_ODDS_RX = re.compile(r"\b\d{1,3}(?:\.\d+)?%|\b\d{1,2}¢")


def _extract_odds_hint(text: str) -> str:
    hits = list(dict.fromkeys(_ODDS_RX.findall(text or "")))[:3]
    return f" [observed figures: {', '.join(hits)}]" if hits else ""


def render_brief(
    results: Sequence[SearchResult], now: datetime, max_chars: int = MAX_BRIEF_CHARS
) -> tuple[str, list[SearchResult]]:
    """Return the brief and the results it cites; result i is citation [i + 1]."""
    brief = f"# Evidence brief (searched {now:%Y-%m-%d %H:%M} UTC)\n"
    if not results:
        return brief + "\nNo search evidence is available. Rely on base rates.\n", []
    cited: list[SearchResult] = []
    market_notes: list[str] = []
    for result in results:
        idx = len(cited) + 1
        entry = (
            f"\n[{idx}] {result.title}\n"
            f"Date: {result.published or 'unknown'} | Angle: {result.angle} | {result.url}\n"
            f"{result.snippet}\n"
        )
        if len(brief) + len(entry) <= max_chars:
            brief += entry
            cited.append(result)
            if result.angle == "prediction_markets":
                hint = _extract_odds_hint(f"{result.title} {result.snippet}")
                market_notes.append(f"- [{idx}] {result.title}{hint} ({result.url})")
    if market_notes:
        section = (
            "\n## External Prediction Market Priors (Polymarket / Manifold)\n"
            + "\n".join(market_notes[:5])
            + "\n"
        )
        if len(brief) + len(section) <= max_chars:
            brief += section
    return brief, cited
