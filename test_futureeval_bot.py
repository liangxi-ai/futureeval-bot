"""Offline tests: real code paths over a fake HTTP transport, never the network."""

import contextlib
import io
import json
import math
import random
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import calibration
import futureeval_bot
import http_util
from config import Config, ConfigError, load_config, mask
from forecaster import (
    ForecastError,
    Forecaster,
    LLMClient,
    build_prompt,
    format_comment,
    parse_forecast,
    parse_number,
)
from http_util import HttpError
from metaculus_client import (
    MetaculusClient,
    extract_questions,
    prepare_forecast,
    resolve_tournament,
)
from research_engine import (
    MAX_BRIEF_CHARS,
    Research,
    ResearchEngine,
    SearchResult,
    canonical_url,
    plan_queries,
    render_brief,
)
from storage import Storage


def dummy(name):
    return "-".join(("dummy", name, "value"))


CREDENTIALS = {
    "METACULUS_TOKEN": dummy("metaculus"),
    "LLM_API_KEY": dummy("llm"),
    "TAVILY_API_KEY": dummy("tavily"),
    "EXA_API_KEY": dummy("exa"),
    "KEENABLE_API_KEY": dummy("keenable"),
}
NOW = datetime.now(timezone.utc)
FUTURE = (NOW + timedelta(days=5)).isoformat().replace("+00:00", "Z")
PAST = (NOW - timedelta(days=1)).isoformat().replace("+00:00", "Z")


def scaling(lo=0.0, hi=100.0, zero=None, open_lower=False, open_upper=False, count=200):
    return {
        "range_min": lo,
        "range_max": hi,
        "zero_point": zero,
        "open_lower_bound": open_lower,
        "open_upper_bound": open_upper,
        "inbound_outcome_count": count,
        "nominal_min": None,
        "nominal_max": None,
    }


def question(question_id, kind="binary", **extra):
    return {
        "id": question_id,
        "title": f"Will event {question_id} happen?",
        "type": kind,
        "status": "open",
        "scheduled_close_time": FUTURE,
        "description": "Background",
        "resolution_criteria": "Resolves per https://example.gov/data.",
        "fine_print": "",
        "options": None,
        "scaling": scaling(),
        "my_forecasts": {"latest": None},
        **extra,
    }


def post(post_id, single=None, group=None):
    return {
        "id": post_id,
        "title": f"Post {post_id}",
        "author_id": 7,
        "coauthors": [],
        "status": "open",
        "scheduled_close_time": FUTURE,
        **({"question": single} if single else {"group_of_questions": group}),
    }


def spec_for(kind="binary", **extra):
    return extract_questions(post(1, question(11, kind, **extra)))[0]


def fenced(data):
    return f"Reasoning first.\n```json\n{json.dumps(data)}\n```"


BINARY_REPLY = fenced(
    {
        "base_rate": "Happens 3 times in 10.",
        "key_evidence": ["Officials confirmed the plan [1]"],
        "edge_cases": "The deadline is in UTC.",
        "probability": 0.3,
    }
)


class FakeHttp:
    """Transport double: routes requests to handlers by URL substring and logs them."""

    def __init__(self, **routes):
        self.calls = []
        self.llm_reply = BINARY_REPLY
        self.posts = {}
        self.overrides = routes

    def __call__(self, method, url, headers, body, timeout):
        payload = json.loads(body) if body else None
        self.calls.append((method, url, dict(headers), payload))
        for name, handler in self.overrides.items():
            if name in url.replace("/", "_"):
                result = handler(payload, url) if callable(handler) else handler
                break
        else:
            result = self.default(url, payload)
        if isinstance(result, Exception):
            raise result
        status, data = result if isinstance(result, tuple) else (200, result)
        return status, {}, json.dumps(data).encode()

    def default(self, url, payload):
        path = urlsplit(url).path
        if path.endswith("/chat/completions"):
            reply = self.llm_reply
            reply = reply(payload) if callable(reply) else reply
            return {"choices": [{"message": {"content": reply}}]}
        if path.endswith("/posts/"):
            return {"next": None, "results": list(self.posts.values())}
        if "/posts/" in path:
            return self.posts[int(path.rstrip("/").rsplit("/", 1)[1])]
        if path.endswith("/comments/"):
            return {"results": []}
        if path.endswith("/search"):
            return {"results": [{"title": "Report", "url": "https://news.example/a"}]}
        if path.endswith("/users/me/"):
            return {"username": "test-bot"}
        return {}

    def sent(self, fragment, method="POST"):
        return [call for call in self.calls if fragment in call[1] and call[0] == method]


def client(http, sleep=lambda _: None, **options):
    return MetaculusClient(CREDENTIALS["METACULUS_TOKEN"], transport=http, sleep=sleep, **options)


class HttpUtilTests(unittest.TestCase):
    def test_retries_server_errors_with_growing_backoff(self):
        replies, delays = [(503, {}), (500, {}), {"ok": 1}], []
        http = FakeHttp(api=lambda *_: replies.pop(0))
        with mock.patch("random.uniform", return_value=0):
            data = http_util.request_json(
                "GET", "https://h/api", transport=http, sleep=delays.append
            )
        self.assertEqual(data, {"ok": 1})
        self.assertEqual(delays, [1.0, 2.0])

    def test_client_errors_are_not_retried(self):
        http = FakeHttp(api=(400, {"detail": "bad"}))
        with self.assertRaises(HttpError) as caught:
            http_util.request_json("GET", "https://h/api", transport=http)
        self.assertEqual((caught.exception.status, len(http.calls)), (400, 1))

    def test_retry_after_is_honoured_and_capped(self):
        self.assertEqual(http_util._retry_delay(0, 1.0, {"Retry-After": "7"}), 7)
        self.assertEqual(http_util._retry_delay(0, 1.0, {"retry-after": "9999"}), 60)

    def test_cross_origin_redirect_is_refused(self):
        request = http_util.urllib.request.Request("https://www.metaculus.com/api/")
        with self.assertRaises(HttpError):
            http_util._SameHostRedirects().redirect_request(
                request, io.BytesIO(), 302, "Found", {}, "https://evil.example/"
            )


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = load_config(env={})
        self.assertEqual(config.metaculus_base_url, "https://www.metaculus.com/api")
        self.assertEqual(config.db_path, "./futureeval.db")
        self.assertEqual(
            config.tournaments, ("minibench", "spring-futureeval-2027", "market-pulse")
        )
        self.assertEqual(config.key_source("METACULUS_TOKEN"), "missing")

    def test_env_wins_over_secret_files(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "metaculus.json").write_text(json.dumps({"token": dummy("file")}))
            Path(folder, "llm.json").write_text(
                json.dumps({"base_url": "https://llm.example/v1/", "models": ["a", "b"]})
            )
            from_file = load_config(folder, env={})
            from_env = load_config(folder, env=CREDENTIALS)
        self.assertEqual(from_file.metaculus_token, dummy("file"))
        self.assertEqual(from_file.key_source("METACULUS_TOKEN"), "file:metaculus.json")
        self.assertEqual(from_file.llm_models, ("a", "b"))
        self.assertEqual(from_file.llm_base_url, "https://llm.example/v1")
        self.assertEqual(from_env.metaculus_token, CREDENTIALS["METACULUS_TOKEN"])
        self.assertEqual(from_env.key_source("METACULUS_TOKEN"), "env")

    def test_secrets_never_leak_from_mask_repr_or_errors(self):
        config = load_config(env=CREDENTIALS)
        for value in CREDENTIALS.values():
            self.assertNotIn(value, repr(config))
            self.assertNotIn(value, config.redact(f"failed with {value}"))
            self.assertNotIn(value[:4], mask(value))
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "exa.json").write_text(dummy("broken"))
            with self.assertRaises(ConfigError) as caught:
                load_config(folder, env={})
        self.assertNotIn(dummy("broken"), str(caught.exception))

    def test_rejects_secret_with_embedded_newline(self):
        with self.assertRaises(ConfigError):
            load_config(env={"EXA_API_KEY": "one\ntwo"})


class CalibrationTests(unittest.TestCase):
    def assert_valid(self, cdf, scale):
        """Independent check: the spec's limits plus the live server's validation rules."""
        count = scale["inbound_outcome_count"]
        self.assertEqual(len(cdf), count + 1)
        self.assertTrue(all(math.isfinite(v) and round(v, 6) == v for v in cdf))
        steps = [round(b - a, 9) for a, b in zip(cdf, cdf[1:])]
        self.assertGreaterEqual(min(steps), round(max(5e-5, 0.01 / count), 9))
        self.assertLessEqual(max(steps), 0.2 * 200 / count)
        if count > 1:
            self.assertLessEqual(max(steps), 0.59)
        if scale["open_lower_bound"]:
            self.assertGreaterEqual(cdf[0], 0.001)
        else:
            self.assertEqual(cdf[0], 0.0)
        if scale["open_upper_bound"]:
            self.assertLessEqual(cdf[-1], 0.999)
        else:
            self.assertEqual(cdf[-1], 1.0)
        self.assertEqual(calibration.validate_cdf(cdf, scale), [])

    def test_binary_pooling(self):
        self.assertAlmostEqual(calibration.aggregate_binary([0.2, 0.8]), 0.5)
        self.assertAlmostEqual(calibration.aggregate_binary([0.3, 0.4, 0.99]), 0.4)
        self.assertGreater(calibration.aggregate_binary([0.7], extremize_alpha=1.5), 0.7)
        self.assertLess(calibration.aggregate_binary([0.3], extremize_alpha=1.5), 0.3)

    def test_binary_clamps_and_rejects_empty(self):
        self.assertEqual(calibration.aggregate_binary([1.0, 1.0]), 0.99)
        self.assertEqual(calibration.aggregate_binary([0.0]), 0.01)
        with self.assertRaises(ValueError):
            calibration.aggregate_binary([math.nan])

    def test_linear_cdf_reproduces_quantiles_for_every_bound_type(self):
        quantiles = {0.1: 20, 0.2: 30, 0.4: 42, 0.5: 48, 0.6: 55, 0.8: 70, 0.9: 80}
        for open_lower in (False, True):
            for open_upper in (False, True):
                with self.subTest(open_lower=open_lower, open_upper=open_upper):
                    scale = scaling(open_lower=open_lower, open_upper=open_upper)
                    cdf = calibration.build_numeric_cdf(quantiles, scale)
                    self.assert_valid(cdf, scale)
                    for p, value in quantiles.items():
                        self.assertAlmostEqual(
                            calibration.cdf_quantile(cdf, p, scale), value, delta=0.6
                        )

    def test_log_scale_mapping_and_cdf(self):
        scale = scaling(1, 1000, zero=0)
        for value, location in ((1, 0), (10, 1 / 3), (100, 2 / 3), (1000, 1)):
            self.assertAlmostEqual(calibration.value_to_location(value, scale), location)
            self.assertAlmostEqual(calibration.location_to_value(location, scale), value)
        cdf = calibration.build_numeric_cdf({0.1: 3, 0.5: 30, 0.9: 300}, scale)
        self.assert_valid(cdf, scale)
        self.assertAlmostEqual(calibration.cdf_quantile(cdf, 0.5, scale), 30, delta=1)

    def test_unsorted_and_collapsed_quantiles_recover(self):
        scale = scaling(open_upper=True)
        crossed = calibration.build_numeric_cdf({0.9: 20, 0.1: 80, 0.5: 50}, scale)
        ordered = calibration.build_numeric_cdf({0.1: 20, 0.5: 50, 0.9: 80}, scale)
        self.assertEqual(crossed, ordered)
        for value in (-1e9, 0, 50, 100, 1e9):
            for levels in ((0.5,), (0.1, 0.5, 0.9)):
                with self.subTest(value=value, levels=levels):
                    cdf = calibration.build_numeric_cdf(dict.fromkeys(levels, value), scale)
                    self.assert_valid(cdf, scale)

    def test_out_of_range_quantiles_put_mass_outside_open_bound(self):
        scale = scaling(open_upper=True)
        cdf = calibration.build_numeric_cdf({0.1: 90, 0.5: 120, 0.9: 150}, scale)
        self.assert_valid(cdf, scale)
        self.assertLess(cdf[-1], 0.5)

    def test_random_inputs_always_satisfy_invariants(self):
        rng = random.Random(7)
        for _ in range(500):
            low = rng.uniform(-50, 50)
            high = low + 10 ** rng.uniform(-2, 5)
            zero = low - 10 ** rng.uniform(-2, 2) if rng.random() < 0.4 else None
            count = rng.choice((1, 2, 5, 91, 200))
            scale = scaling(low, high, zero, rng.random() < 0.5, rng.random() < 0.5, count)
            levels = rng.sample((0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9), rng.randint(1, 7))
            quantiles = {p: rng.gauss(low, high - low) for p in levels}
            self.assert_valid(calibration.build_numeric_cdf(quantiles, scale, count + 1), scale)

    def test_aggregate_cdfs_takes_median_and_stays_valid(self):
        scale = scaling(open_lower=True, open_upper=True)
        members = [
            calibration.build_numeric_cdf({0.1: m - 5, 0.5: m, 0.9: m + 5}, scale)
            for m in (20, 50, 90)
        ]
        pooled = calibration.aggregate_cdfs(members, scale)
        self.assert_valid(pooled, scale)
        self.assertAlmostEqual(calibration.cdf_quantile(pooled, 0.5, scale), 50, delta=1)
        with self.assertRaises(ValueError):
            calibration.aggregate_cdfs([[0, 1], [0, 0.5, 1]], scale)

    def test_multiple_choice_sums_to_exactly_one(self):
        options = ["Alpha", "Beta", "Gamma"]
        pooled = calibration.aggregate_multiple_choice(
            [{"Alpha": 0.7, "Beta": 0.3}, {"Alpha": 60, "Beta": 39, "Gamma": 1}], options
        )
        self.assertEqual(list(pooled), options)
        self.assertEqual(sum(pooled.values()), 1.0)
        self.assertGreaterEqual(min(pooled.values()), 0.005)
        rng = random.Random(3)
        for _ in range(300):
            names = [str(i) for i in range(rng.randint(2, 30))]
            pooled = calibration.aggregate_multiple_choice(
                [{n: rng.random() ** 6 for n in names} for _ in range(3)], names
            )
            self.assertEqual(sum(pooled.values()), 1.0)
            self.assertGreaterEqual(min(pooled.values()), 0.0049)

    def test_scores(self):
        self.assertAlmostEqual(calibration.brier_score(0.8, 1), 0.04)
        self.assertAlmostEqual(calibration.brier_score(0.8, 0), 0.64)
        self.assertAlmostEqual(calibration.log_score(0.5, 1), math.log(0.5))
        self.assertTrue(math.isfinite(calibration.log_score(0.0, 1)))


class MetaculusClientTests(unittest.TestCase):
    def test_pagination_headers_and_query(self):
        def pages(_payload, url):
            offset = parse_qs(urlsplit(url).query).get("offset", ["0"])[0]
            following = {"0": "50", "50": "100"}.get(offset, "150")
            results = {"0": [post(1, question(11))], "50": [post(2, question(22))]}
            link = f"http://other.example/api/posts/?tournaments=minibench&offset={following}"
            return {"next": link, "results": results.get(offset, [])}

        http = FakeHttp(_posts_=pages)
        specs = client(http).list_open_posts("minibench")
        self.assertEqual([s["question_id"] for s in specs], [11, 22])
        self.assertEqual(len(http.calls), 3)
        for _, url, headers, _ in http.calls:
            self.assertTrue(url.startswith("https://www.metaculus.com/api/posts/?"))
            self.assertEqual(headers["Authorization"], f"Token {CREDENTIALS['METACULUS_TOKEN']}")
            self.assertEqual(headers["Accept-Language"], "en")
            self.assertEqual(headers["User-Agent"], "futureeval-bot/1.0")
        self.assertEqual(
            parse_qs(urlsplit(http.calls[0][1]).query),
            {"tournaments": ["minibench"], "statuses": ["open"], "limit": ["50"]},
        )

    def test_group_subquestions_inherit_group_text(self):
        blank = {"description": "", "resolution_criteria": "", "fine_print": ""}
        group = {
            "description": "Group background",
            "resolution_criteria": "Group criteria",
            "fine_print": "Group fine print",
            "questions": [
                question(31, title="Which state?", label="Ohio", **blank),
                question(32, "date"),
                question(33, status="closed"),
                question(34, scheduled_close_time=PAST),
            ],
        }
        http = FakeHttp()
        http.posts = {3: post(3, group=group)}
        specs = client(http).list_open_posts("minibench")
        self.assertEqual([s["question_id"] for s in specs], [31])
        self.assertEqual(specs[0]["title"], "Which state? (Ohio)")
        self.assertEqual(specs[0]["resolution_criteria"], "Group criteria")
        self.assertEqual(specs[0]["post_id"], 3)

    def test_already_forecasted_ignores_withdrawn_forecasts(self):
        active = {"latest": {"start_time": 5.0, "end_time": None}}
        withdrawn = {"latest": {"start_time": 5.0, "end_time": time.time() - 60}}
        self.assertTrue(spec_for(my_forecasts=active)["already_forecasted"])
        self.assertFalse(spec_for(my_forecasts=withdrawn)["already_forecasted"])

    def test_market_pulse_resolves_to_current_quarter(self):
        day = datetime(2027, 2, 1, tzinfo=timezone.utc)
        self.assertEqual(resolve_tournament("market-pulse", day), "market-pulse-27q1")
        self.assertEqual(resolve_tournament("minibench", day), "minibench")

    def test_retries_on_429(self):
        replies, delays = [(429, {}), post(1, question(11))], []
        http = FakeHttp(_posts_1_=lambda *_: replies.pop(0))
        self.assertEqual(client(http, delays.append).get_post(1)["id"], 1)
        self.assertEqual((len(http.calls), len(delays)), (2, 1))

    def test_staff_and_author_comments_only(self):
        def comment(user_id, staff, text):
            return {"author": {"id": user_id, "username": "u", "is_staff": staff}, "text": text}

        rows = [comment(1, True, "Staff"), comment(7, False, "Author"), comment(9, False, "Other")]
        found = client(FakeHttp(_comments_={"results": rows})).get_staff_comments(1, author_ids=[7])
        self.assertEqual([c["text"] for c in found], ["Staff", "Author"])

    def test_writes_default_to_dry_run(self):
        http = FakeHttp()
        self.assertTrue(client(http).submit_forecast(11, {"probability_yes": 0.4})["dry_run"])
        self.assertTrue(client(http).post_private_comment(1, "note")["dry_run"])
        self.assertEqual(http.calls, [])

    def test_live_payloads_for_every_question_type(self):
        cdf = calibration.build_numeric_cdf({0.5: 40}, scaling())
        discrete = calibration.build_numeric_cdf({0.5: 40}, scaling(count=10), 11)
        cases = [
            (spec_for(), {"probability_yes": 0.4}),
            (spec_for("numeric"), {"continuous_cdf": cdf}),
            (spec_for("discrete", scaling=scaling(count=10)), {"continuous_cdf": discrete}),
            (
                spec_for("multiple_choice", options=["A", "B"]),
                {"probability_yes_per_category": {"A": 0.25, "B": 0.75}},
            ),
        ]
        for spec, payload in cases:
            with self.subTest(kind=spec["question_type"]):
                http = FakeHttp()
                client(http).submit_forecast(11, payload, dry_run=False, spec=spec)
                method, url, _, body = http.calls[0]
                self.assertEqual(method, "POST")
                self.assertEqual(url, "https://www.metaculus.com/api/questions/forecast/")
                self.assertEqual(body, [{"question": 11, "source": "api", **payload}])

    def test_live_private_comment_payload(self):
        http = FakeHttp()
        client(http).post_private_comment(5, "note", dry_run=False)
        self.assertEqual(http.calls[0][1], "https://www.metaculus.com/api/comments/create/")
        self.assertEqual(
            http.calls[0][3],
            {"on_post": 5, "text": "note", "is_private": True, "included_forecast": True},
        )

    def test_payload_validation(self):
        self.assertEqual(prepare_forecast({"probability_yes": 1}), {"probability_yes": 0.99})
        self.assertEqual(prepare_forecast({"probability_yes": 0}), {"probability_yes": 0.01})
        choice = spec_for("multiple_choice", options=["A", "B"])
        bad = [
            ({"probability_yes": math.nan}, None),
            ({"continuous_cdf": [0.0, 1.0]}, spec_for("numeric")),
            ({"probability_yes": 0.5}, spec_for("numeric")),
            ({"probability_yes_per_category": {"A": 0.5, "C": 0.5}}, choice),
            ({"probability_yes_per_category": {"A": 0.5, "B": 0.6}}, choice),
        ]
        for payload, spec in bad:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                prepare_forecast(payload, spec)

    def test_plain_http_base_url_is_rejected(self):
        with self.assertRaises(ValueError):
            client(FakeHttp(), base_url="http://metaculus.example/api")


class ResearchTests(unittest.TestCase):
    config = Config(tavily_api_key="t", exa_api_key="e", keenable_api_key="k")

    def engine(self, http, config=None, **options):
        return ResearchEngine(config or self.config, transport=http, sleep=lambda _: None, **options)

    def test_all_providers_are_called_with_their_own_auth(self):
        http = FakeHttp()
        research = self.engine(http).research(spec_for())
        headers = {urlsplit(call[1]).netloc: call[2] for call in http.calls}
        self.assertEqual(len(http.calls), 12)
        self.assertEqual(headers["api.tavily.com"]["Authorization"], "Bearer t")
        self.assertEqual(headers["api.exa.ai"]["x-api-key"], "e")
        self.assertEqual(headers["api.keenable.ai"]["X-API-Key"], "k")
        self.assertEqual(len(research.results), 1)
        self.assertEqual(research.errors, [])
        self.assertIn("[1] Report", research.brief)

    def test_provider_failure_is_isolated(self):
        http = FakeHttp(tavily=(500, {}), exa=OSError("connection reset"))
        research = self.engine(http).research(spec_for())
        self.assertEqual([r.provider for r in research.results], ["keenable"])
        self.assertEqual(len(research.errors), 8)

    def test_unconfigured_providers_are_skipped(self):
        http = FakeHttp()
        self.engine(http, Config(exa_api_key="e")).research(spec_for())
        self.assertEqual({urlsplit(c[1]).netloc for c in http.calls}, {"api.exa.ai"})
        research = self.engine(http, Config()).research(spec_for())
        self.assertIn("No search evidence", research.brief)

    def test_canonical_url_deduplicates(self):
        same = [
            "https://www.example.com/a/?utm_source=x&b=2&a=1#top",
            "http://example.com/a?a=1&b=2",
        ]
        self.assertEqual(canonical_url(same[0]), canonical_url(same[1]))
        self.assertNotEqual(canonical_url(same[1]), canonical_url("https://example.com/a?a=2"))

    def test_brief_is_bounded_dated_and_numbered(self):
        rows = [
            SearchResult(f"Title {i}", f"https://e.example/{i}", "x" * 700, "2026-12-01", "exa", "a")
            for i in range(40)
        ]
        brief, cited = render_brief(rows, NOW)
        self.assertLessEqual(len(brief), MAX_BRIEF_CHARS)
        self.assertIn("[2] Title 1", brief)
        self.assertIn("Date: 2026-12-01", brief)
        self.assertIn(f"[{len(cited)}]", brief)
        self.assertNotIn(f"[{len(cited) + 1}]", brief)

    def test_query_planner_with_fallback(self):
        planned, error = plan_queries(spec_for(), lambda _: '{"base_rate": "custom query"}')
        self.assertEqual((planned["base_rate"], error), ("custom query", None))
        self.assertEqual(len(planned), 4)
        for reply in ("no json", "{broken}", '{"base_rate": 5}'):
            fallback, error = plan_queries(spec_for(), lambda _, reply=reply: reply)
            self.assertEqual(len(fallback), 4)
            self.assertIn("example.gov", fallback["resolution_source"])
            self.assertIsNotNone(error)


class ForecasterTests(unittest.TestCase):
    def forecaster(self, http, models=("m1",)):
        llm = LLMClient("https://llm.example", "k", transport=http, sleep=lambda _: None)
        return Forecaster(llm, models)

    def test_endpoint_url_variants(self):
        for base in ("https://h", "https://h/v1", "https://h/v1/chat/completions"):
            self.assertEqual(LLMClient(base, "").url, "https://h/v1/chat/completions")

    def test_one_model_runs_three_personas(self):
        http = FakeHttp()
        result = self.forecaster(http).forecast(spec_for(), "brief")
        self.assertEqual(len({m.persona for m in result.members}), 3)
        self.assertEqual(len(http.calls), 3)
        self.assertAlmostEqual(result.payload["probability_yes"], 0.3)

    def test_three_models_each_run_once(self):
        http = FakeHttp()
        self.forecaster(http, ("a", "b", "c")).forecast(spec_for(), "brief")
        self.assertEqual(sorted(call[3]["model"] for call in http.calls), ["a", "b", "c"])

    def test_survives_failing_members(self):
        http = FakeHttp()
        http.llm_reply = lambda p: BINARY_REPLY if p["model"] == "a" else "I cannot say."
        result = self.forecaster(http, ("a", "b", "c")).forecast(spec_for(), "brief")
        self.assertEqual(len(result.valid_members), 1)
        http.llm_reply = "I cannot say."
        with self.assertRaises(ForecastError):
            self.forecaster(http).forecast(spec_for(), "brief")

    def test_numeric_discrete_and_choice_payloads_are_submittable(self):
        percentiles = fenced({"percentiles": {"10": 20, "50": 45, "90": 80}})
        cases = [
            (spec_for("numeric"), percentiles),
            (spec_for("discrete", scaling=scaling(count=10)), percentiles),
            (
                spec_for("multiple_choice", options=["A", "B"]),
                fenced({"probabilities": {"A": 0.6, "B": 0.4}}),
            ),
        ]
        for spec, reply in cases:
            with self.subTest(kind=spec["question_type"]):
                http = FakeHttp()
                http.llm_reply = reply
                result = self.forecaster(http).forecast(spec, "brief")
                self.assertEqual(prepare_forecast(result.payload, spec), result.payload)

    def test_malformed_binary_replies_recover(self):
        for reply, expected in (
            ('```json\n{"probability": 0.35, "base_rate": "cut o', 0.35),
            ("Probability: 42%", 0.42),
            ("**Probability**: 0.7", 0.7),
            ("The probability is 12.5%.", 0.125),
            ("First guess Probability: 20%\nFinal Probability: 65%", 0.65),
            ('{"probability": "15%"}', 0.15),
            ('<think>{"probability": 0.9}</think>{"probability": 0.2}', 0.2),
        ):
            with self.subTest(reply=reply):
                self.assertAlmostEqual(parse_forecast(reply, spec_for())[0], expected)

    def test_malformed_numeric_and_choice_replies_recover(self):
        numeric = spec_for("numeric")
        for reply in (
            '{"percentiles": {"10": 1000, "50": "2,500", "90": 4000',
            "Percentile 10: 1,000\nPercentile 50: 2,500\nPercentile 90: 4,000",
            "P10: 1k\nP50: 2.5k\nP90: 4k",
        ):
            with self.subTest(reply=reply):
                self.assertEqual(
                    parse_forecast(reply, numeric)[0], {0.1: 1000, 0.5: 2500, 0.9: 4000}
                )
        choice = spec_for("multiple_choice", options=["Red", "Dark Blue"])
        for reply in ("Red: 30%\nDark Blue: 70%", '{"probabilities": {"red": 30, "dark blue": 70}}'):
            with self.subTest(reply=reply):
                self.assertEqual(parse_forecast(reply, choice)[0], {"Red": 30, "Dark Blue": 70})
        for spec in (numeric, choice, spec_for()):
            with self.assertRaises(ValueError):
                parse_forecast("nothing useful", spec)

    def test_parse_number(self):
        self.assertEqual(parse_number("$3.5 million"), 3_500_000)
        self.assertEqual(parse_number("-1,250"), -1250)
        self.assertIsNone(parse_number(True))
        self.assertIsNone(parse_number("n/a"))

    def test_prompt_contains_clarifications_and_bounds(self):
        note = {"created_at": "2026-12-20", "author": "admin", "role": "staff", "text": "Use UTC"}
        spec = spec_for("numeric", scaling=scaling(5, 95, open_upper=True))
        prompt = build_prompt(spec, "the brief", "red_team_skeptic", [note])
        self.assertIn("Use UTC", prompt)
        self.assertIn("cannot be lower than 5 and can be higher than 95", prompt)
        self.assertIn("the brief", prompt)

    def test_comment_has_every_section_and_cited_source(self):
        result = self.forecaster(FakeHttp()).forecast(spec_for(), "brief")
        source = SearchResult("Report | A", "https://n.example/a", "", "2026-12-01", "exa", "a")
        comment = format_comment(result, Research("brief", {}, [source]))
        for text in (
            "## Forecast: 30.0% Yes",
            "### Ensemble (3 of 3 members)",
            "| m1 | base_rate_analyst | 30.0% Yes |",
            "### Base rates",
            "### Key evidence",
            "### Resolution edge cases",
            "[1] Report \\| A (2026-12-01): https://n.example/a",
        ):
            self.assertIn(text, comment)


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.storage = Storage(str(Path(folder.name, "test.db")))
        self.addCleanup(self.storage.close)
        self.storage.upsert_question(spec_for())
        self.run_id = self.storage.start_run("tick", False)

    def add(self, dry_run=False, **fields):
        fields.setdefault("forecast", {"probability_yes": 0.3})
        return self.storage.add_forecast(self.run_id, spec_for(), dry_run=dry_run, **fields)

    def test_wal_mode_and_schema(self):
        self.assertEqual(self.storage.journal_mode, "wal")
        self.assertEqual(self.storage.get_meta("schema_version"), "1")

    def test_only_submitted_forecasts_block_live_runs(self):
        self.add(dry_run=True)
        self.assertIsNone(self.storage.last_forecast_at(11))
        self.assertIsNotNone(self.storage.last_forecast_at(11, include_dry_runs=True))
        self.storage.mark_submitted(self.add())
        self.assertIsNotNone(self.storage.last_forecast_at(11))

    def test_audit_trail_round_trip(self):
        self.add(research_hash="abc", members=[{"model": "m"}], comment_text="note")
        row = self.storage.list_forecasts()[0]
        self.assertEqual(row["members"], [{"model": "m"}])
        self.assertEqual(row["forecast"], {"probability_yes": 0.3})
        self.assertEqual((row["research_hash"], row["comment_text"]), ("abc", "note"))

    def test_pending_comment_lifecycle(self):
        forecast_id = self.add(comment_text="note")
        self.assertEqual(self.storage.pending_comments(), [])
        self.storage.mark_submitted(forecast_id)
        self.storage.record_comment(forecast_id, "timeout")
        self.assertEqual(len(self.storage.pending_comments()), 1)
        self.storage.record_comment(forecast_id)
        self.assertEqual(self.storage.missing_comment_count(), 0)

    def test_reconcile_lost_submission_reply(self):
        self.add(error="timeout")
        self.storage.reconcile_submission(11, time.time() - 3600)
        self.assertIsNone(self.storage.last_forecast_at(11))
        self.storage.reconcile_submission(11, time.time() + 1)
        self.assertIsNotNone(self.storage.last_forecast_at(11))


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = str(Path(folder.name, "bot.db"))
        self.http = FakeHttp()
        self.http.posts = {1: post(1, question(11)), 2: post(2, question(22))}
        self.env = {
            **CREDENTIALS,
            "LLM_BASE_URL": "https://llm.example/v1",
            "LLM_MODELS": "m1",
            "FUTUREEVAL_DB": self.db,
            "FUTUREEVAL_TOURNAMENTS": "minibench",
        }

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = futureeval_bot.main(
                args, env=self.env, transport=self.http, sleep=lambda _: None
            )
        for value in CREDENTIALS.values():
            self.assertNotIn(value, out.getvalue() + err.getvalue())
        return code, out.getvalue()

    def run_json(self, *args):
        code, out = self.run_cli(*args, "--json")
        return code, json.loads(out)

    def writes(self):
        return self.http.sent("/questions/forecast/") + self.http.sent("/comments/create/")

    def test_tick_is_dry_run_by_default(self):
        code, report = self.run_json("tick")
        self.assertEqual((code, report["status"], report["dry_run"]), (0, "ok", True))
        self.assertEqual(len(report["outcomes"]), 2)
        self.assertEqual(self.writes(), [])

    def test_confirmed_tick_submits_once_with_comments(self):
        self.run_json("tick")
        code, report = self.run_json("tick", "--confirm")
        self.assertEqual(code, 0)
        self.assertTrue(all(o["submitted"] and o["comment_posted"] for o in report["outcomes"]))
        self.assertEqual(len(self.http.sent("/questions/forecast/")), 2)
        comments = [call[3] for call in self.http.sent("/comments/create/")]
        self.assertEqual([c["on_post"] for c in comments], [1, 2])
        self.assertTrue(all(c["is_private"] and c["included_forecast"] for c in comments))

        _, second = self.run_json("tick", "--confirm")
        self.assertEqual(second["outcomes"], [])
        self.assertEqual({s["reason"] for s in second["skipped"]}, {"already forecasted"})
        self.assertEqual(len(self.writes()), 4)

    def test_tick_skips_questions_already_forecasted_on_metaculus(self):
        done = {"latest": {"start_time": time.time() - 7200, "end_time": None}}
        self.http.posts = {1: post(1, question(11, my_forecasts=done))}
        _, report = self.run_json("tick", "--confirm")
        self.assertEqual(report["outcomes"], [])
        _, report = self.run_json("tick", "--confirm", "--recheck-hours", "1")
        self.assertEqual(len(report["outcomes"]), 1)

    def test_max_questions(self):
        _, report = self.run_json("tick", "--max-questions", "1")
        self.assertEqual(len(report["outcomes"]), 1)
        self.assertEqual(report["skipped"][0]["reason"], "over --max-questions")

    def test_failed_comment_is_retried_without_reforecasting(self):
        self.http.posts.pop(2)
        self.http.overrides["comments_create"] = (400, {"detail": "nope"})
        code, report = self.run_json("tick", "--confirm")
        self.assertEqual((code, report["outcomes"][0]["submitted"]), (1, True))
        self.assertEqual(self.run_cli("health")[0], 1)
        self.http.overrides.clear()
        self.assertEqual(self.run_json("tick", "--confirm")[0], 0)
        self.assertEqual(len(self.http.sent("/questions/forecast/")), 1)
        self.assertEqual(len(self.http.sent("/comments/create/")), 2)
        self.assertEqual(self.run_cli("health")[0], 0)

    def test_failed_submission_posts_no_comment(self):
        self.http.overrides["questions_forecast"] = (400, {"detail": "bad"})
        code, report = self.run_json("tick", "--confirm")
        self.assertEqual((code, report["status"]), (1, "error"))
        self.assertEqual(self.http.sent("/comments/create/"), [])

    def test_one_bad_question_does_not_stop_the_tick(self):
        self.http.llm_reply = lambda p: (
            "no idea" if "event 11 " in p["messages"][1]["content"] else BINARY_REPLY
        )
        code, report = self.run_json("tick", "--confirm")
        self.assertEqual((code, report["status"]), (0, "partial"))
        self.assertEqual([o["submitted"] for o in report["outcomes"]], [False, True])

    def test_forecast_command_and_force(self):
        code, out = self.run_cli("forecast", "1")
        self.assertEqual(code, 0)
        self.assertIn("## Forecast: 30.0% Yes", out)
        self.assertEqual(self.writes(), [])
        self.run_cli("forecast", "1", "--confirm")
        self.run_cli("forecast", "1", "--confirm")
        self.assertEqual(len(self.http.sent("/questions/forecast/")), 1)
        self.run_cli("forecast", "1", "--confirm", "--force")
        self.assertEqual(len(self.http.sent("/questions/forecast/")), 2)

    def test_scan_reports_questions_and_errors(self):
        code, report = self.run_json("scan", "--tournaments", "minibench,other")
        self.assertEqual((code, len(report["questions"])), (0, 2))
        self.http.overrides["_posts_"] = (400, {"detail": "unknown slug"})
        code, report = self.run_json("scan")
        self.assertEqual((code, len(report["errors"])), (1, 1))

    def test_doctor_never_prints_secrets(self):
        code, report = self.run_json("doctor")
        self.assertEqual((code, report["ready"]), (0, True))
        self.assertEqual(report["credentials"]["METACULUS_TOKEN"]["source"], "env")
        self.assertIn("Ready.", self.run_cli("doctor")[1])
        # A server that echoes credentials back must not cause a leak either.
        self.http.overrides["users_me"] = (403, {"detail": " ".join(CREDENTIALS.values())})
        code, out = self.run_cli("doctor")
        self.assertEqual(code, 1)
        self.assertIn("[REDACTED]", out)

    def test_stored_audit_trail_is_redacted(self):
        self.http.overrides["_comments_"] = (400, {"detail": CREDENTIALS["METACULUS_TOKEN"]})
        self.http.llm_reply = f"{CREDENTIALS['LLM_API_KEY']}\n{BINARY_REPLY}"
        self.run_json("tick", "--confirm")
        for path in Path(self.db).parent.iterdir():
            for value in CREDENTIALS.values():
                self.assertNotIn(value.encode(), path.read_bytes())

    def test_missing_configuration_fails_and_is_recorded(self):
        self.env.pop("LLM_MODELS")
        code, report = self.run_json("tick")
        self.assertEqual(code, 1)
        self.assertIn("LLM_MODELS", report["error"])
        self.assertEqual(self.run_cli("health")[0], 1)

    def test_status_and_health(self):
        self.assertEqual(self.run_cli("health")[0], 1)
        self.run_cli("tick")
        _, status = self.run_json("status")
        self.assertEqual(status["counts"]["dry_runs"], 2)
        self.assertEqual(self.run_json("health")[1]["healthy"], True)
        with mock.patch("time.time", return_value=time.time() + 7 * 3600):
            self.assertEqual(self.run_cli("health")[0], 1)
            self.assertEqual(self.run_cli("health", "--max-age-hours", "8")[0], 0)

    def test_concurrent_run_is_refused(self):
        with futureeval_bot.exclusive_lock(self.db):
            code, report = self.run_json("tick", "--confirm")
        self.assertEqual(code, 1)
        self.assertIn("already running", report["error"])
        self.assertEqual(self.http.calls, [])

    def test_parser_defaults_and_validation(self):
        parser = futureeval_bot.build_parser()
        args = parser.parse_args(["tick"])
        self.assertEqual((args.max_questions, args.recheck_hours, args.confirm), (10, 0, False))
        self.assertEqual(parser.parse_args(["health"]).max_age_hours, 6)
        for bad in (["forecast"], ["forecast", "x"], ["tick", "--max-questions", "0"], []):
            with self.subTest(args=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(bad)


if __name__ == "__main__":
    unittest.main()
