"""Offline tests for FutureEval v1.2 cooldown anti-burn, market priors and delta comments."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import futureeval_bot
from config import load_config
from forecaster import Forecaster, LLMClient, build_prompt, format_comment
from research_engine import Research, SearchResult, render_brief
from storage import Storage
from test_futureeval_bot import CREDENTIALS, FakeHttp, fenced, post, question, spec_for


class FutureEvalV12PolishTests(unittest.TestCase):
    def test_reforecast_cooldown_prevents_repeated_llm_burn_on_next_tick(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder, "bot.db"))
            now = datetime.now(timezone.utc)
            close_soon = (now + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
            spec = spec_for(scheduled_close_time=close_soon)

            with Storage(db) as storage:
                storage.upsert_question(spec)
                rid = storage.start_run("tick", False)
                fid = storage.add_forecast(
                    rid, spec, dry_run=False, forecast={"probability_yes": 0.30}, comment_text="init"
                )
                storage.mark_submitted(fid)
                storage.record_comment(fid)
                storage._db.execute(
                    "UPDATE forecasts SET created_at = ? WHERE forecast_id = ?",
                    ((now - timedelta(hours=20)).timestamp(), fid),
                )

            http = FakeHttp()
            http.posts = {1: post(1, question(11, scheduled_close_time=close_soon))}
            http.llm_reply = fenced({
                "base_rate": "31%", "key_evidence": ["x"], "edge_cases": "utc", "probability": 0.31
            })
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

            # Tick 1: inside closing_48h, runs research+LLM, shift 0.01 < 0.05 -> skips & records cooldown
            rep1 = bot.tick(["minibench"], confirm=True)
            self.assertEqual(rep1["outcomes"], [])
            self.assertEqual(rep1["skipped"][0]["reason"], "reforecast shift below threshold")
            llm_calls_after_tick1 = len(http.sent("/chat/completions"))
            self.assertGreater(llm_calls_after_tick1, 0)

            # Tick 2 immediately after: cooldown blocks re-running research/LLM!
            rep2 = bot.tick(["minibench"], confirm=True)
            self.assertEqual(rep2["outcomes"], [])
            self.assertEqual(rep2["skipped"][0]["reason"], "already forecasted")
            self.assertEqual(len(http.sent("/chat/completions")), llm_calls_after_tick1)

    def test_existing_v1_database_migrates_seamlessly(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder, "legacy.db"))
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
            conn.commit()
            conn.close()

            with Storage(db) as storage:
                self.assertIsNone(storage.last_reforecast_check_at(42))
                storage.record_reforecast_check(42, checked_at=12345.0, shift=0.02, reason="closing_48h")
                self.assertEqual(storage.last_reforecast_check_at(42), 12345.0)

    def test_market_priors_section_and_prompt_guidance(self):
        now = datetime(2027, 1, 10, 12, 0, tzinfo=timezone.utc)
        rows = [
            SearchResult("News Report", "https://news.example/1", "Analyst report", "2027-01-09", "exa", "recent_developments"),
            SearchResult("Polymarket: Event 11 at 64%", "https://polymarket.com/event/11", "Trading at 64% Yes (64¢)", "2027-01-10", "tavily", "prediction_markets"),
        ]
        brief, cited = render_brief(rows, now)
        self.assertEqual(len(cited), 2)
        self.assertIn("## External Prediction Market Priors (Polymarket / Manifold)", brief)
        self.assertIn("[2] Polymarket: Event 11 at 64%", brief)
        self.assertIn("64%", brief)

        prompt = build_prompt(spec_for(), brief, "base_rate_analyst")
        self.assertIn("External Prediction Market Priors", prompt)
        self.assertIn("resolution criteria", prompt)

    def test_delta_aware_reforecast_comment_formatting(self):
        http = FakeHttp()
        http.llm_reply = fenced({
            "base_rate": "55%", "key_evidence": ["New data [1]"], "edge_cases": "utc", "probability": 0.55
        })
        llm = LLMClient("https://llm.example", "k", transport=http, sleep=lambda _: None)
        result = Forecaster(llm, ("m1",)).forecast(spec_for(), "brief")
        comment = format_comment(
            result,
            Research("brief", {}, []),
            previous_summary="30.0% Yes",
            reforecast_reason="closing_48h",
            shift=0.25,
        )
        self.assertIn("### Update Summary", comment)
        self.assertIn("`closing_48h` (Δ=0.2500)", comment)
        self.assertIn("Previous forecast: 30.0% Yes", comment)
        self.assertIn("Updated forecast: 55.0% Yes", comment)


if __name__ == "__main__":
    unittest.main()
