"""Offline unit tests for FutureEval v1.1 dynamic re-forecasting and market priors."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import futureeval_bot
from config import Config, load_config
from research_engine import ResearchEngine, market_prior_query
from storage import Storage
from test_futureeval_bot import CREDENTIALS, FakeHttp, fenced, post, question, spec_for


class ReforecastUpgradeTests(unittest.TestCase):
    def test_config_loads_reforecast_and_market_prior_defaults(self):
        cfg = load_config(env={})
        self.assertTrue(cfg.reforecast_enabled)
        self.assertAlmostEqual(cfg.reforecast_min_shift, 0.05)
        self.assertTrue(cfg.market_prior_enabled)

        custom = load_config(env={
            "REFORECAST_ENABLED": "false",
            "REFORECAST_MIN_SHIFT": "0.08",
            "FUTUREEVAL_MARKET_PRIOR": "0",
        })
        self.assertFalse(custom.reforecast_enabled)
        self.assertAlmostEqual(custom.reforecast_min_shift, 0.08)
        self.assertFalse(custom.market_prior_enabled)

    def test_should_reforecast_windows(self):
        now = datetime(2027, 1, 10, 12, 0, tzinfo=timezone.utc)

        def q_closing_in(hours: float):
            close = (now + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")
            return {"close_time": close, "already_forecasted": True, "last_forecast_at": None}

        # Initial forecast when never forecasted
        self.assertEqual(
            futureeval_bot.should_reforecast({"close_time": None, "already_forecasted": False}, None, now),
            (True, "initial"),
        )
        # final_12h window: rem <= 12h and age >= 4h
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(10), {"created_at": (now - timedelta(hours=5)).timestamp()}, now),
            (True, "final_12h"),
        )
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(10), {"created_at": (now - timedelta(hours=2)).timestamp()}, now),
            (False, "already forecasted"),
        )
        # closing_48h window: rem <= 48h and age >= 12h
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(36), {"created_at": (now - timedelta(hours=13)).timestamp()}, now),
            (True, "closing_48h"),
        )
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(36), {"created_at": (now - timedelta(hours=8)).timestamp()}, now),
            (False, "already forecasted"),
        )
        # periodic_72h window: age >= 72h and rem > 4h
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(200), {"created_at": (now - timedelta(hours=73)).timestamp()}, now),
            (True, "periodic_72h"),
        )
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(200), {"created_at": (now - timedelta(hours=40)).timestamp()}, now),
            (False, "already forecasted"),
        )
        # Closed question never re-forecasts
        self.assertEqual(
            futureeval_bot.should_reforecast(q_closing_in(-1), {"created_at": (now - timedelta(hours=90)).timestamp()}, now),
            (False, "question closed"),
        )

    def test_forecast_shift_all_question_types(self):
        self.assertAlmostEqual(
            futureeval_bot.forecast_shift({"probability_yes": 0.30}, {"probability_yes": 0.34}),
            0.04,
        )
        self.assertAlmostEqual(
            futureeval_bot.forecast_shift(
                {"probability_yes_per_category": {"A": 0.2, "B": 0.8}},
                {"probability_yes_per_category": {"A": 0.35, "B": 0.65}},
            ),
            0.15,
        )
        self.assertAlmostEqual(
            futureeval_bot.forecast_shift(
                {"continuous_cdf": [0.0, 0.2, 0.5, 0.8, 1.0]},
                {"continuous_cdf": [0.0, 0.22, 0.57, 0.81, 1.0]},
            ),
            0.07,
        )

    def test_market_prior_query_and_engine_angle(self):
        spec = spec_for()
        q = market_prior_query(spec)
        self.assertIn("site:polymarket.com OR site:manifold.markets", q)
        self.assertIn("event", q.lower())

        http = FakeHttp()
        cfg = Config(tavily_api_key="t", market_prior_enabled=True)
        res = ResearchEngine(cfg, transport=http, sleep=lambda _: None).research(spec)
        self.assertIn("prediction_markets", res.queries)
        self.assertEqual(len(http.calls), 5)

    def test_tick_skips_small_shift_and_submits_large_shift(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder, "bot.db"))
            now = datetime.now(timezone.utc)
            close_soon = (now + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
            spec = spec_for(scheduled_close_time=close_soon)

            # Seed an old live forecast (20h ago, p=0.30) inside closing_48h window
            with Storage(db) as storage:
                storage.upsert_question(spec)
                rid = storage.start_run("tick", False)
                fid = storage.add_forecast(
                    rid, spec, dry_run=False, forecast={"probability_yes": 0.30}, comment_text="initial"
                )
                storage.mark_submitted(fid)
                storage.record_comment(fid)
                storage._db.execute(
                    "UPDATE forecasts SET created_at = ? WHERE forecast_id = ?",
                    ((now - timedelta(hours=20)).timestamp(), fid),
                )
                latest = storage.latest_forecast(spec["question_id"])
                self.assertEqual(latest["forecast"], {"probability_yes": 0.30})

            http = FakeHttp()
            http.posts = {1: post(1, question(11, scheduled_close_time=close_soon))}
            cfg = load_config(env={
                **CREDENTIALS,
                "LLM_BASE_URL": "https://llm.example/v1",
                "LLM_MODELS": "m1",
                "FUTUREEVAL_DB": db,
                "FUTUREEVAL_TOURNAMENTS": "minibench",
                "REFORECAST_ENABLED": "true",
                "REFORECAST_MIN_SHIFT": "0.05",
            })
            bot = futureeval_bot.Bot(cfg, transport=http, sleep=lambda _: None)

            # Small shift: 0.30 -> 0.32 (shift 0.02 < 0.05) => skipped, no submit, no duplicate comment
            http.llm_reply = fenced({
                "base_rate": "30%", "key_evidence": ["x"], "edge_cases": "utc", "probability": 0.32
            })
            small_rep = bot.tick(["minibench"], confirm=True)
            self.assertEqual(small_rep["outcomes"], [])
            self.assertEqual(small_rep["skipped"][0]["reason"], "reforecast shift below threshold")
            self.assertEqual(http.sent("/questions/forecast/"), [])
            self.assertEqual(http.sent("/comments/create/"), [])

            # Advance cooldown past closing_48h 12h window -> large shift 0.30 -> 0.55 submits + comment posted
            with Storage(db) as storage:
                storage.record_reforecast_check(
                    spec["question_id"],
                    checked_at=(now - timedelta(hours=13)).timestamp(),
                    shift=0.02,
                    reason="closing_48h",
                )
            http.llm_reply = fenced({
                "base_rate": "55%", "key_evidence": ["y"], "edge_cases": "utc", "probability": 0.55
            })
            big_rep = bot.tick(["minibench"], confirm=True)
            self.assertEqual(len(big_rep["outcomes"]), 1)
            self.assertTrue(big_rep["outcomes"][0]["submitted"])
            self.assertIn("### Update Summary", big_rep["outcomes"][0]["comment"])
            self.assertEqual(len(http.sent("/questions/forecast/")), 1)
            self.assertEqual(len(http.sent("/comments/create/")), 1)


if __name__ == "__main__":
    unittest.main()
