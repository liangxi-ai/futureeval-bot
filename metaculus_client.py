"""Metaculus REST API client. Every write is a dry run unless dry_run=False."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, TypedDict
from urllib.parse import urlencode, urlsplit

import calibration
from http_util import HttpError, Transport, request_json

SUPPORTED_TYPES = ("binary", "numeric", "discrete", "multiple_choice")
MAX_PAGES = 40


class QuestionSpec(TypedDict):
    post_id: int
    question_id: int
    title: str
    question_type: str
    description: str
    resolution_criteria: str
    fine_print: str
    open_time: str | None
    close_time: str | None
    status: str
    unit: str
    scaling: dict[str, Any]
    options: list[str]
    already_forecasted: bool
    last_forecast_at: float | None
    author_ids: list[int]
    tournament: str


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def resolve_tournament(slug: str, now: datetime | None = None) -> str:
    """Expand `market-pulse`, which only exists per quarter (e.g. `market-pulse-26q4`)."""
    if slug != "market-pulse":
        return slug
    now = now or datetime.now(timezone.utc)
    return f"market-pulse-{now:%y}q{(now.month - 1) // 3 + 1}"


def _scaling(question: Mapping[str, Any]) -> dict[str, Any]:
    raw = question.get("scaling") or {}

    def pick(key: str) -> Any:
        value = raw.get(key)
        return question.get(key) if value is None else value

    scaling = {key: pick(key) for key in ("range_min", "range_max", "zero_point")}
    scaling["open_lower_bound"] = bool(pick("open_lower_bound"))
    scaling["open_upper_bound"] = bool(pick("open_upper_bound"))
    scaling["inbound_outcome_count"] = pick("inbound_outcome_count")
    scaling["nominal_min"] = raw.get("nominal_min")
    scaling["nominal_max"] = raw.get("nominal_max")
    return scaling


def _active_forecast_time(question: Mapping[str, Any]) -> tuple[bool, float | None]:
    latest = (question.get("my_forecasts") or {}).get("latest")
    if not latest:
        return False, None
    end_time = latest.get("end_time")
    return end_time is None or end_time > time.time(), latest.get("start_time")


def extract_questions(post: Mapping[str, Any], tournament: str = "") -> list[QuestionSpec]:
    """Normalize a post's single question or group subquestions into QuestionSpecs."""
    group = post.get("group_of_questions") or {}
    if post.get("question"):
        questions = [post["question"]]
    else:
        questions = group.get("questions") or []

    authors = [post.get("author_id"), *(c.get("id") for c in post.get("coauthors") or [])]
    specs: list[QuestionSpec] = []
    for question in questions:
        if question.get("type") not in SUPPORTED_TYPES:
            continue

        def text(key: str) -> str:
            return question.get(key) or group.get(key) or post.get(key) or ""

        title = question.get("title") or post.get("title") or ""
        label = question.get("label") or ""
        if group and label and label.lower() not in title.lower():
            title = f"{title} ({label})"
        forecasted, forecast_time = _active_forecast_time(question)
        specs.append(
            QuestionSpec(
                post_id=int(post["id"]),
                question_id=int(question["id"]),
                title=title,
                question_type=question["type"],
                description=text("description"),
                resolution_criteria=text("resolution_criteria"),
                fine_print=text("fine_print"),
                open_time=question.get("open_time") or post.get("open_time"),
                close_time=question.get("scheduled_close_time") or post.get("scheduled_close_time"),
                status=question.get("status") or post.get("status") or "",
                unit=question.get("unit") or "",
                scaling=_scaling(question),
                options=list(question.get("options") or []),
                already_forecasted=forecasted,
                last_forecast_at=forecast_time,
                author_ids=[author for author in authors if author is not None],
                tournament=tournament,
            )
        )
    return specs


def is_open(spec: QuestionSpec, now: datetime | None = None) -> bool:
    close_time = parse_time(spec["close_time"])
    now = now or datetime.now(timezone.utc)
    return spec["status"] == "open" and (close_time is None or close_time > now)


def prepare_forecast(payload: Mapping[str, Any], spec: QuestionSpec | None = None) -> dict:
    """Validate a forecast payload and clamp binary probabilities to [0.01, 0.99]."""
    given = {key: value for key, value in payload.items() if value is not None}
    if len(given) != 1:
        raise ValueError("payload must contain exactly one forecast field")
    key, value = next(iter(given.items()))
    expected = {
        "binary": "probability_yes",
        "multiple_choice": "probability_yes_per_category",
        "numeric": "continuous_cdf",
        "discrete": "continuous_cdf",
    }
    if key not in expected.values():
        raise ValueError(f"unknown forecast field {key!r}")
    if spec is not None and key != expected[spec["question_type"]]:
        raise ValueError(f"{key} does not fit a {spec['question_type']} question")

    if key == "probability_yes":
        if not math.isfinite(value):
            raise ValueError("probability_yes must be finite")
        return {key: min(0.99, max(0.01, float(value)))}

    if key == "continuous_cdf":
        cdf = [float(point) for point in value]
        if spec is not None:
            problems = calibration.validate_cdf(cdf, spec["scaling"])
            if problems:
                raise ValueError("invalid continuous_cdf: " + "; ".join(problems))
        elif not 2 <= len(cdf) <= 201 or any(not b > a for a, b in zip(cdf, cdf[1:])):
            raise ValueError("continuous_cdf must have 2-201 strictly increasing points")
        return {key: cdf}

    probabilities = {str(option): float(p) for option, p in value.items()}
    if spec is not None and set(probabilities) != set(spec["options"]):
        raise ValueError("multiple choice labels must match the question options exactly")
    if any(not 0.001 <= p <= 0.999 for p in probabilities.values()):
        raise ValueError("multiple choice probabilities must be within [0.001, 0.999]")
    if not math.isclose(math.fsum(probabilities.values()), 1.0, abs_tol=1e-9):
        raise ValueError("multiple choice probabilities must sum to 1.0")
    return {key: probabilities}


class MetaculusClient:
    def __init__(
        self,
        token: str,
        base_url: str = "https://www.metaculus.com/api",
        *,
        timeout: float = 30.0,
        retries: int = 4,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        parts = urlsplit(base_url)
        if parts.scheme != "https" and parts.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("METACULUS_BASE_URL must use https")
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._retries = retries
        self._transport = transport
        self._sleep = sleep

    def _request(self, method: str, path: str, payload: Any = None, **options: Any) -> Any:
        if not self._token:
            raise HttpError("METACULUS_TOKEN is not configured")
        return request_json(
            method,
            self._base_url + path,
            headers={"Authorization": f"Token {self._token}", "Accept-Language": "en"},
            payload=payload,
            timeout=self._timeout,
            retries=self._retries,
            transport=self._transport,
            sleep=self._sleep,
            **options,
        )

    def whoami(self) -> dict:
        return self._request("GET", "/users/me/")

    def list_open_posts(self, tournament: str, limit: int = 50) -> list[QuestionSpec]:
        """Return every open, supported question in a tournament."""
        slug = resolve_tournament(tournament)
        query = urlencode({"tournaments": slug, "statuses": "open", "limit": limit})
        found: dict[int, QuestionSpec] = {}
        for _ in range(MAX_PAGES):
            page = self._request("GET", f"/posts/?{query}")
            results = page.get("results") or []
            for post in results:
                for spec in extract_questions(post, slug):
                    if is_open(spec):
                        found.setdefault(spec["question_id"], spec)
            # The live API returns a `next` link forever, so an empty page is the real end.
            # Only its query string is used, which keeps the token on the configured host.
            next_query = urlsplit(page.get("next") or "").query
            if not results or not next_query or next_query == query:
                break
            query = next_query
        return list(found.values())

    def get_post(self, post_id: int) -> dict:
        return self._request("GET", f"/posts/{int(post_id)}/")

    def get_staff_comments(
        self, post_id: int, limit: int = 20, author_ids: Iterable[int] = ()
    ) -> list[dict]:
        """Return recent comments by Metaculus staff or the question's own authors."""
        query = urlencode({"post": int(post_id), "limit": limit, "author_is_staff": "true"})
        page = self._request("GET", f"/comments/?{query}")
        authors = set(author_ids)
        comments = []
        for comment in page.get("results") or []:
            author = comment.get("author") or {}
            is_staff, is_author = bool(author.get("is_staff")), author.get("id") in authors
            text = (comment.get("text") or "").strip()
            if text and (is_staff or is_author) and not comment.get("is_soft_deleted"):
                comments.append(
                    {
                        "author": author.get("username") or "",
                        "role": "staff" if is_staff else "question author",
                        "created_at": comment.get("created_at") or "",
                        "text": text,
                    }
                )
        return comments

    def submit_forecast(
        self,
        question_id: int,
        payload: Mapping[str, Any],
        dry_run: bool = True,
        spec: QuestionSpec | None = None,
    ) -> dict:
        body = [
            {"question": int(question_id), "source": "api", **prepare_forecast(payload, spec)}
        ]
        if dry_run:
            return {"dry_run": True, "request": body}
        return {"dry_run": False, "response": self._request("POST", "/questions/forecast/", body)}

    def post_private_comment(
        self, post_id: int, text: str, included_forecast: bool = True, dry_run: bool = True
    ) -> dict:
        if not text.strip():
            raise ValueError("comment text is empty")
        body = {
            "on_post": int(post_id),
            "text": text,
            "is_private": True,
            "included_forecast": included_forecast,
        }
        if dry_run:
            return {"dry_run": True, "request": body}
        # A lost response may still mean the comment was created, so do not resend blindly.
        response = self._request("POST", "/comments/create/", body, retry_network_errors=False)
        return {"dry_run": False, "response": response}
