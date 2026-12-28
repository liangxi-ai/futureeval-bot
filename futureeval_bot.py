#!/usr/bin/env python3
"""Command line entry point for the FutureEval forecasting bot."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import SECRET_SETTINGS, Config, ConfigError, load_config, mask, split_csv
from forecaster import Forecaster, LLMClient, describe_forecast, format_comment
from http_util import HttpError, Transport
from metaculus_client import MetaculusClient, QuestionSpec, extract_questions, is_open
from research_engine import ResearchEngine
from storage import Storage

# Bounds spend on a question that keeps failing while still riding out a long outage.
MAX_DAILY_FAILURES = 12


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def should_reforecast(
    question: Mapping[str, Any],
    prev_forecast: Mapping[str, Any] | None,
    now_utc: datetime | None = None,
    *,
    last_checked_at: float | None = None,
) -> tuple[bool, str]:
    """Decide whether a question is due for an initial or scheduled re-forecast."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    last_ts = None
    if isinstance(prev_forecast, Mapping) and prev_forecast.get("created_at") is not None:
        try:
            last_ts = float(prev_forecast["created_at"])
        except (TypeError, ValueError):
            last_ts = None
    if last_ts is None and question.get("already_forecasted") and question.get("last_forecast_at") is not None:
        try:
            last_ts = float(question["last_forecast_at"])
        except (TypeError, ValueError):
            last_ts = None

    if last_ts is None:
        if question.get("already_forecasted"):
            return False, "already forecasted"
        return True, "initial"

    effective_ts = last_ts
    if last_checked_at is not None:
        try:
            effective_ts = max(effective_ts, float(last_checked_at))
        except (TypeError, ValueError):
            pass

    age_h = (now.timestamp() - effective_ts) / 3600.0
    close_dt = _parse_iso_utc(question.get("close_time"))
    rem_h = (close_dt.timestamp() - now.timestamp()) / 3600.0 if close_dt is not None else None
    if rem_h is not None and rem_h <= 0:
        return False, "question closed"
    if rem_h is not None and rem_h <= 12.0 and age_h >= 4.0:
        return True, "final_12h"
    if rem_h is not None and rem_h <= 48.0 and age_h >= 12.0:
        return True, "closing_48h"
    if age_h >= 72.0 and (rem_h is None or rem_h > 4.0):
        return True, "periodic_72h"
    return False, "already forecasted"


def forecast_shift(
    old_payload: Mapping[str, Any] | None,
    new_payload: Mapping[str, Any] | None,
) -> float:
    """Measure probability shift on [0, 1] between an existing and candidate forecast."""
    if not isinstance(old_payload, Mapping) or not isinstance(new_payload, Mapping):
        return 1.0
    if "probability_yes" in old_payload and "probability_yes" in new_payload:
        return abs(float(new_payload["probability_yes"]) - float(old_payload["probability_yes"]))
    if "probability_yes_per_category" in old_payload and "probability_yes_per_category" in new_payload:
        old_m = old_payload["probability_yes_per_category"]
        new_m = new_payload["probability_yes_per_category"]
        if isinstance(old_m, Mapping) and isinstance(new_m, Mapping):
            keys = set(old_m) | set(new_m)
            return max((abs(float(new_m.get(k, 0.0)) - float(old_m.get(k, 0.0))) for k in keys), default=0.0)
    if "continuous_cdf" in old_payload and "continuous_cdf" in new_payload:
        old_c = old_payload["continuous_cdf"]
        new_c = new_payload["continuous_cdf"]
        if isinstance(old_c, Sequence) and isinstance(new_c, Sequence) and len(old_c) == len(new_c) and old_c:
            return max(abs(float(b) - float(a)) for a, b in zip(old_c, new_c))
    return 1.0


@contextmanager
def exclusive_lock(db_path: str) -> Iterator[None]:
    """Stop two processes forecasting at once; the OS releases it if a process dies."""
    path = Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(f"{path}.lock.sqlite", timeout=0, isolation_level=None)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise ConfigError("another futureeval-bot process is already running") from None
        yield
    finally:
        lock.close()


class Bot:
    def __init__(
        self,
        config: Config,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.config = config
        self._transport = transport
        self._sleep = sleep
        self.metaculus = MetaculusClient(
            config.metaculus_token, config.metaculus_base_url, transport=transport, sleep=sleep
        )

    def _llm(self, **options: Any) -> LLMClient:
        return LLMClient(
            self.config.llm_base_url,
            self.config.llm_api_key,
            transport=self._transport,
            sleep=self._sleep,
            **options,
        )

    def _pipeline(self) -> tuple[Forecaster, ResearchEngine]:
        required = {
            "METACULUS_TOKEN": self.config.metaculus_token,
            "LLM_BASE_URL": self.config.llm_base_url,
            "LLM_MODELS": self.config.llm_models,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ConfigError(f"missing configuration: {', '.join(missing)}")
        forecaster = Forecaster(self._llm(), self.config.llm_models)
        engine = ResearchEngine(
            self.config, ask_llm=forecaster.ask, transport=self._transport, sleep=self._sleep
        )
        return forecaster, engine

    # ------------------------------------------------------------------------- doctor

    def doctor(self) -> dict:
        checks: dict[str, dict] = {}

        def check(name: str, probe: Callable[[], str], required: bool = True) -> None:
            try:
                ok, detail = True, probe()
            except (HttpError, ConfigError, ValueError, OSError, sqlite3.Error) as exc:
                ok, detail = False, self.config.redact(str(exc))
            checks[name] = {"ok": ok, "required": required, "detail": detail}

        def metaculus() -> str:
            return f"authenticated as {self.metaculus.whoami().get('username', 'unknown')}"

        def llm() -> str:
            if not self.config.llm_models:
                raise ConfigError("LLM_MODELS is not configured")
            client = self._llm(timeout=60, retries=1)
            for model in self.config.llm_models:
                client.complete(model, "Reply with the single word OK.")
            return f"models answered: {', '.join(self.config.llm_models)}"

        def search() -> str:
            providers = ResearchEngine(self.config).providers
            if not providers:
                raise ConfigError("no search provider configured; forecasts will lack evidence")
            return f"configured (not called): {', '.join(providers)}"

        def database() -> str:
            with Storage(self.config.db_path) as storage:
                return f"{self.config.db_path} ({storage.journal_mode} mode)"

        check("metaculus", metaculus)
        check("llm", llm)
        check("search", search, required=False)
        check("database", database)
        credentials = {
            name: {
                "value": mask(getattr(self.config, name.lower())),
                "source": self.config.key_source(name),
            }
            for name in SECRET_SETTINGS
        }
        ready = all(item["ok"] for item in checks.values() if item["required"])
        return {"ready": ready, "checks": checks, "credentials": credentials}

    # --------------------------------------------------------------------------- scan

    def scan(self, tournaments: Sequence[str]) -> tuple[list[QuestionSpec], list[str]]:
        """List open questions, soonest close first; a failing tournament is reported."""
        found: dict[int, QuestionSpec] = {}
        errors = []
        for tournament in tournaments:
            try:
                for spec in self.metaculus.list_open_posts(tournament):
                    found.setdefault(spec["question_id"], spec)
            except HttpError as exc:
                errors.append(self.config.redact(f"{tournament}: {exc}"))
        return sorted(found.values(), key=lambda s: s["close_time"] or "9999"), errors

    # ----------------------------------------------------------------------- forecast

    def _skip_reason(
        self, storage: Storage, spec: QuestionSpec, recheck_hours: float, dry_run: bool
    ) -> str | None:
        times = [
            storage.last_forecast_at(spec["question_id"], include_dry_runs=dry_run),
            spec["last_forecast_at"] if spec["already_forecasted"] else None,
        ]
        known = [moment for moment in times if moment is not None]
        if not known and not spec["already_forecasted"]:
            return None
        if recheck_hours > 0 and known and time.time() - max(known) >= recheck_hours * 3600:
            return None
        if self.config.reforecast_enabled:
            prev = storage.latest_forecast(spec["question_id"])
            if prev is None and known:
                prev = {"created_at": max(known)}
            checked_at = None if dry_run else storage.last_reforecast_check_at(spec["question_id"])
            due, reason = should_reforecast(spec, prev, last_checked_at=checked_at)
            if due:
                return None
            return reason
        return "already forecasted"

    def _post_comment(self, storage: Storage, forecast_id: int, post_id: int, text: str) -> str:
        try:
            self.metaculus.post_private_comment(post_id, text, dry_run=False)
        except (HttpError, ValueError) as exc:
            error = self.config.redact(f"private comment failed: {exc}")
        else:
            error = ""
        storage.record_comment(forecast_id, error)
        return error

    def _retry_comments(self, storage: Storage, question_ids: set[int] | None = None) -> list[str]:
        errors = []
        for row in storage.pending_comments():
            if question_ids is None or row["question_id"] in question_ids:
                error = self._post_comment(
                    storage, row["forecast_id"], row["post_id"], row["comment_text"]
                )
                if error:
                    errors.append(f"question {row['question_id']}: {error}")
        return errors

    def _forecast_question(
        self,
        storage: Storage,
        run_id: int,
        spec: QuestionSpec,
        forecaster: Forecaster,
        engine: ResearchEngine,
        dry_run: bool,
        *,
        prev_forecast: Mapping[str, Any] | None = None,
        check_shift: bool = False,
        reforecast_reason: str | None = None,
    ) -> dict:
        outcome: dict[str, Any] = {
            "post_id": spec["post_id"],
            "question_id": spec["question_id"],
            "title": spec["title"],
            "dry_run": dry_run,
            "submitted": False,
            "comment_posted": False,
            "warnings": [],
            "error": "",
        }
        forecast_id = None
        try:
            staff_comments: list[dict] = []
            try:
                staff_comments = self.metaculus.get_staff_comments(
                    spec["post_id"], author_ids=spec["author_ids"]
                )
            except HttpError as exc:
                outcome["warnings"].append(self.config.redact(f"staff comments: {exc}"))
            research = engine.research(spec)
            outcome["warnings"] += [self.config.redact(error) for error in research.errors]

            result = forecaster.forecast(spec, research.brief, staff_comments)
            outcome["warnings"] += [
                self.config.redact(f"{m.model}/{m.persona}: {m.error}")
                for m in result.members
                if m.error
            ]
            shift_val: float | None = None
            previous_summary: str | None = None
            if isinstance(prev_forecast, Mapping) and prev_forecast.get("forecast") is not None:
                shift_val = forecast_shift(prev_forecast["forecast"], result.payload)
                outcome["shift"] = round(shift_val, 4)
                previous_summary = describe_forecast(prev_forecast["forecast"], spec)
                if check_shift and shift_val < self.config.reforecast_min_shift:
                    if not dry_run:
                        storage.record_reforecast_check(
                            spec["question_id"],
                            shift=shift_val,
                            reason=reforecast_reason or "below_threshold",
                        )
                    outcome["skipped_reforecast"] = True
                    outcome["skip_reason"] = "reforecast shift below threshold"
                    return outcome

            comment = self.config.redact(
                format_comment(
                    result,
                    research,
                    previous_summary=previous_summary,
                    reforecast_reason=reforecast_reason,
                    shift=shift_val,
                )
            )
            outcome["forecast"] = result.payload
            outcome["summary"] = describe_forecast(result.payload, spec)
            outcome["comment"] = comment

            # Saved before submitting, so a crash cannot lose the audit trail or comment.
            forecast_id = storage.add_forecast(
                run_id,
                spec,
                dry_run=dry_run,
                research_hash=research.brief_hash,
                research_brief=self.config.redact(research.brief),
                members=json.loads(
                    self.config.redact(json.dumps([m.record() for m in result.members]))
                ),
                forecast=result.payload,
                comment_text=comment,
            )
            if not dry_run and not is_open(spec):
                raise ValueError("question closed before the forecast was ready")
            self.metaculus.submit_forecast(
                spec["question_id"], result.payload, dry_run=dry_run, spec=spec
            )
            if not dry_run:
                storage.mark_submitted(forecast_id)
                outcome["submitted"] = True
                outcome["error"] = self._post_comment(
                    storage, forecast_id, spec["post_id"], comment
                )
                outcome["comment_posted"] = not outcome["error"]
        except Exception as exc:  # one bad question must not stop the cycle
            outcome["error"] = self.config.redact(f"{type(exc).__name__}: {exc}")
            if forecast_id is None:
                storage.add_forecast(run_id, spec, dry_run=dry_run, error=outcome["error"])
            else:
                storage.record_error(forecast_id, outcome["error"])
        return outcome

    def _run(
        self, storage: Storage, command: str, dry_run: bool, body: Callable[[int], dict]
    ) -> dict:
        """Record a run around body, which returns scan, outcome, skip and error details."""
        run_id = storage.start_run(command, dry_run)
        try:
            report = body(run_id)
        except BaseException as exc:
            message = self.config.redact(f"{type(exc).__name__}: {exc}")
            storage.finish_run(run_id, "error", errors=[message])
            raise
        outcomes, errors = report["outcomes"], report["errors"]
        failed = [o for o in outcomes if o["error"]]
        messages = errors + [f"question {o['question_id']}: {o['error']}" for o in failed]
        fatal = report.pop("fatal", False) or (outcomes and len(failed) == len(outcomes))
        status = "error" if fatal else "partial" if messages else "ok"
        storage.finish_run(
            run_id,
            status,
            scanned=report["scanned"],
            forecasted=len(outcomes) - len(failed),
            skipped=len(report["skipped"]),
            failed=len(failed),
            errors=messages,
        )
        return {"run_id": run_id, "status": status, "dry_run": dry_run, **report}

    def forecast(self, post_id: int, *, confirm: bool, force: bool) -> dict:
        dry_run = not confirm

        def body(run_id: int) -> dict:
            forecaster, engine = self._pipeline()
            specs = [s for s in extract_questions(self.metaculus.get_post(post_id)) if is_open(s)]
            if not specs:
                raise ValueError(f"post {post_id} has no open question of a supported type")
            for spec in specs:
                storage.upsert_question(spec)
                storage.reconcile_submission(spec["question_id"], spec["last_forecast_at"])
            errors = []
            if confirm:
                errors = self._retry_comments(storage, {s["question_id"] for s in specs})
            outcomes, skipped = [], []
            for spec in specs:
                submitted = storage.last_forecast_at(spec["question_id"]) is not None
                if confirm and not force and (submitted or spec["already_forecasted"]):
                    reason = "already forecasted (use --force to update)"
                    skipped.append({"question_id": spec["question_id"], "reason": reason})
                else:
                    outcomes.append(
                        self._forecast_question(storage, run_id, spec, forecaster, engine, dry_run)
                    )
            return {
                "scanned": len(specs),
                "outcomes": outcomes,
                "skipped": skipped,
                "errors": errors,
            }

        with exclusive_lock(self.config.db_path), Storage(self.config.db_path) as storage:
            return self._run(storage, "forecast", dry_run, body)

    # --------------------------------------------------------------------------- tick

    def tick(
        self,
        tournaments: Sequence[str],
        *,
        max_questions: int = 10,
        recheck_hours: float = 0,
        confirm: bool = False,
    ) -> dict:
        dry_run = not confirm

        def body(run_id: int) -> dict:
            forecaster, engine = self._pipeline()
            specs, errors = self.scan(tournaments)
            fatal = len(errors) == len(tournaments)
            for spec in specs:
                storage.upsert_question(spec)
                storage.reconcile_submission(spec["question_id"], spec["last_forecast_at"])
            if confirm:
                errors = errors + self._retry_comments(storage)

            eligible, skipped = [], []
            for spec in specs:
                failures = storage.recent_failures(spec["question_id"], dry_run)
                reason = self._skip_reason(storage, spec, recheck_hours, dry_run)
                if reason is None and failures >= MAX_DAILY_FAILURES:
                    reason = f"failed {failures} times in 24 hours"
                if reason:
                    skipped.append({"question_id": spec["question_id"], "reason": reason})
                else:
                    eligible.append((failures, spec))
            # Stable sort: soonest close first, but failing questions cannot starve the rest.
            queue = [spec for _, spec in sorted(eligible, key=lambda item: item[0])]
            skipped += [
                {"question_id": spec["question_id"], "reason": "over --max-questions"}
                for spec in queue[max_questions:]
            ]
            outcomes = []
            for spec in queue[:max_questions]:
                prev = storage.latest_forecast(spec["question_id"]) if not dry_run else None
                due_reason = None
                if prev is not None and self.config.reforecast_enabled:
                    checked_at = storage.last_reforecast_check_at(spec["question_id"])
                    _, due_reason = should_reforecast(spec, prev, last_checked_at=checked_at)
                check_shift = bool(
                    not dry_run and self.config.reforecast_enabled and recheck_hours <= 0 and prev is not None
                )
                outcome = self._forecast_question(
                    storage,
                    run_id,
                    spec,
                    forecaster,
                    engine,
                    dry_run,
                    prev_forecast=prev,
                    check_shift=check_shift,
                    reforecast_reason=due_reason if prev is not None else None,
                )
                if outcome.get("skipped_reforecast"):
                    skipped.append({
                        "question_id": spec["question_id"],
                        "reason": outcome.get("skip_reason") or "reforecast shift below threshold",
                        "shift": outcome.get("shift"),
                    })
                else:
                    if not dry_run and outcome.get("submitted"):
                        storage.record_reforecast_check(
                            spec["question_id"],
                            shift=float(outcome.get("shift") or 0.0),
                            reason=due_reason or "submitted",
                        )
                    outcomes.append(outcome)
            return {
                "scanned": len(specs),
                "outcomes": outcomes,
                "skipped": skipped,
                "errors": errors,
                "fatal": fatal,
            }

        with exclusive_lock(self.config.db_path), Storage(self.config.db_path) as storage:
            return self._run(storage, "tick", dry_run, body)

    # --------------------------------------------------------------- status and health

    def status(self) -> dict:
        fields = (
            "question_id",
            "post_id",
            "title",
            "created_at",
            "dry_run",
            "submitted",
            "comment_posted",
            "error",
        )
        with Storage(self.config.db_path) as storage:
            return {
                "counts": storage.counts(),
                "missing_comments": storage.missing_comment_count(),
                "last_tick": storage.last_finished_run(),
                "recent_forecasts": [
                    {key: row[key] for key in fields} for row in storage.list_forecasts()
                ],
            }

    def health(self, max_age_hours: float) -> dict:
        with Storage(self.config.db_path) as storage:
            last = storage.last_finished_run()
            missing = storage.missing_comment_count()
        problems = []
        age = None
        if last is None:
            problems.append("no tick has finished yet")
        else:
            age = (time.time() - last["finished_at"]) / 3600
            if age > max_age_hours:
                problems.append(f"last tick finished {age:.1f} hours ago")
            if last["status"] == "error":
                problems.append("last tick failed: " + "; ".join(last["errors"]))
        if missing:
            problems.append(f"{missing} submitted forecasts lack the mandatory private comment")
        return {
            "healthy": not problems,
            "problems": problems,
            "last_tick_age_hours": None if age is None else round(age, 2),
            "last_tick_status": last["status"] if last else None,
        }


# -------------------------------------------------------------------------- text output


def _when(timestamp: float) -> str:
    return f"{datetime.fromtimestamp(timestamp, timezone.utc):%Y-%m-%d %H:%M} UTC"


def render_doctor(report: dict) -> str:
    lines = []
    for name, item in report["checks"].items():
        state = "OK" if item["ok"] else "FAIL" if item["required"] else "WARN"
        lines.append(f"[{state}] {name}: {item['detail']}")
    lines += [f"{n}: {c['value']} ({c['source']})" for n, c in report["credentials"].items()]
    return "\n".join([*lines, "Ready." if report["ready"] else "Not ready."])


def render_scan(report: dict) -> str:
    lines = [
        f"{q['post_id']}\t{q['question_id']}\t{q['question_type']}\t{q['close_time'] or '-'}\t"
        f"{'forecasted' if q['already_forecasted'] else 'open'}\t{q['title']}"
        for q in report["questions"]
    ]
    lines.append(f"{len(report['questions'])} open questions")
    return "\n".join([*lines, *(f"Error: {error}" for error in report["errors"])])


def render_run(report: dict, detailed: bool) -> str:
    lines = []
    for outcome in report["outcomes"]:
        if outcome["submitted"]:
            comment = "comment posted" if outcome["comment_posted"] else "comment pending"
            state = f"submitted, {comment}"
        else:
            state = "failed" if outcome["error"] else "dry run"
        lines.append(f"{outcome['question_id']} [{state}] {outcome['title']}")
        if "summary" in outcome:
            lines.append(f"  Forecast: {outcome['summary']}")
        if outcome["error"]:
            lines.append(f"  Error: {outcome['error']}")
        lines += [f"  Warning: {warning}" for warning in outcome["warnings"]]
        if detailed and "comment" in outcome:
            lines += ["", outcome["comment"], ""]
    if detailed:
        lines += [f"{item['question_id']} skipped: {item['reason']}" for item in report["skipped"]]
    lines += [f"Error: {error}" for error in report["errors"]]
    lines.append(
        f"Run {report['run_id']} {report['status']}: {report['scanned']} scanned, "
        f"{len(report['outcomes'])} attempted, {len(report['skipped'])} skipped"
    )
    if report["dry_run"]:
        lines.append("Dry run: nothing was sent to Metaculus. Pass --confirm to submit.")
    return "\n".join(lines)


def render_status(report: dict) -> str:
    lines = [f"{name}: {value}" for name, value in report["counts"].items()]
    lines.append(f"missing comments: {report['missing_comments']}")
    last = report["last_tick"]
    if last:
        lines.append(f"last tick: {last['status']} at {_when(last['finished_at'])}")
    else:
        lines.append("last tick: never")
    for row in report["recent_forecasts"]:
        state = "submitted" if row["submitted"] else "failed" if row["error"] else "dry run"
        lines.append(f"  {_when(row['created_at'])} {row['question_id']} [{state}] {row['title']}")
    return "\n".join(lines)


def render_health(report: dict) -> str:
    return "healthy" if report["healthy"] else "unhealthy: " + "; ".join(report["problems"])


# ---------------------------------------------------------------------------------- CLI


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("must be zero or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--secret-dir", help="directory with metaculus.json, llm.json, etc.")
    common.add_argument("--json", action="store_true", help="print machine-readable JSON")

    parser = argparse.ArgumentParser(prog="futureeval_bot.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, description: str) -> argparse.ArgumentParser:
        return commands.add_parser(
            name, parents=[common], help=description, description=description
        )

    add("doctor", "check credentials, endpoints and the database")
    scan = add("scan", "list open tournament questions")
    forecast = add("forecast", "forecast one post (dry run by default)")
    tick = add("tick", "run one full autonomous cycle (dry run by default)")
    add("status", "summarize stored runs and forecasts")
    health = add("health", "exit 0 when the last tick is recent and good, otherwise 1")

    for command in (scan, tick):
        command.add_argument("--tournaments", type=split_csv, help="comma-separated slugs")
    for command in (forecast, tick):
        command.add_argument(
            "--confirm", action="store_true", help="really submit forecasts and comments"
        )
    forecast.add_argument("post_id", type=_positive_int)
    forecast.add_argument("--force", action="store_true", help="update an existing forecast")
    tick.add_argument("--max-questions", type=_positive_int, default=10)
    tick.add_argument(
        "--recheck-hours",
        type=_non_negative_float,
        default=0,
        help="re-forecast open questions after this many hours (0 = never)",
    )
    health.add_argument("--max-age-hours", type=_non_negative_float, default=6)
    return parser


def _dispatch(args: argparse.Namespace, bot: Bot) -> tuple[dict, str, int]:
    """Run a command and return its report, text rendering and exit code."""
    if args.command == "doctor":
        report = bot.doctor()
        return report, render_doctor(report), 0 if report["ready"] else 1
    if args.command == "status":
        report = bot.status()
        return report, render_status(report), 0
    if args.command == "health":
        report = bot.health(args.max_age_hours)
        return report, render_health(report), 0 if report["healthy"] else 1
    if args.command == "forecast":
        report = bot.forecast(args.post_id, confirm=args.confirm, force=args.force)
        return report, render_run(report, True), 1 if report["status"] == "error" else 0

    tournaments = args.tournaments or list(bot.config.tournaments)
    if args.command == "scan":
        questions, errors = bot.scan(tournaments)
        report = {"questions": questions, "errors": errors}
        return report, render_scan(report), 1 if errors else 0
    report = bot.tick(
        tournaments,
        max_questions=args.max_questions,
        recheck_hours=args.recheck_hours,
        confirm=args.confirm,
    )
    return report, render_run(report, False), 1 if report["status"] == "error" else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    args = build_parser().parse_args(argv)
    config = Config()
    try:
        config = load_config(args.secret_dir, env)
        report, text, code = _dispatch(args, Bot(config, transport=transport, sleep=sleep))
    except (ConfigError, HttpError, ValueError, OSError, sqlite3.Error) as exc:
        message = config.redact(str(exc))
        if args.json:
            print(json.dumps({"error": message}))
        print(f"error: {message}", file=sys.stderr)
        return 1
    print(config.redact(json.dumps(report, indent=2, ensure_ascii=False) if args.json else text))
    return code


if __name__ == "__main__":
    sys.exit(main())
