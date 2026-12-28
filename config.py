"""Configuration and credential loading (environment first, then --secret-dir JSON)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_METACULUS_BASE_URL = "https://www.metaculus.com/api"
DEFAULT_DB = "./futureeval.db"
DEFAULT_TOURNAMENTS = "minibench,spring-futureeval-2027,market-pulse"
DEFAULT_REFORECAST_ENABLED = True
DEFAULT_REFORECAST_MIN_SHIFT = 0.05
DEFAULT_MARKET_PRIOR_ENABLED = True

# setting -> (secret file, accepted JSON keys besides the setting name itself)
_SECRET_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "METACULUS_TOKEN": ("metaculus.json", ("token", "api_key", "key")),
    "METACULUS_BASE_URL": ("metaculus.json", ("base_url",)),
    "LLM_BASE_URL": ("llm.json", ("base_url",)),
    "LLM_API_KEY": ("llm.json", ("api_key", "token", "key")),
    "LLM_MODELS": ("llm.json", ("models", "model")),
    "TAVILY_API_KEY": ("tavily.json", ("api_key", "token", "key")),
    "EXA_API_KEY": ("exa.json", ("api_key", "token", "key")),
    "KEENABLE_API_KEY": ("keenable.json", ("api_key", "token", "key")),
}
SECRET_SETTINGS = (
    "METACULUS_TOKEN",
    "LLM_API_KEY",
    "TAVILY_API_KEY",
    "EXA_API_KEY",
    "KEENABLE_API_KEY",
)


class ConfigError(Exception):
    """Invalid or missing configuration. Messages never contain secret values."""


def mask(value: str | None) -> str:
    """Describe a secret without revealing any of its characters or its length."""
    return "********" if value else "(not set)"


def split_csv(value: str) -> list[str]:
    return list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))


def _parse_bool(value: str, default: bool) -> bool:
    cleaned = value.strip().lower()
    if not cleaned:
        return default
    if cleaned in ("1", "true", "yes", "on"):
        return True
    if cleaned in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"invalid boolean setting: {value!r}")


def _parse_float(value: str, default: float, name: str) -> float:
    cleaned = value.strip()
    if not cleaned:
        return default
    try:
        parsed = float(cleaned)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not 0.0 <= parsed <= 1.0:
        raise ConfigError(f"{name} must be between 0 and 1")
    return parsed


@dataclass(frozen=True)
class Config:
    metaculus_token: str = field(default="", repr=False)
    metaculus_base_url: str = DEFAULT_METACULUS_BASE_URL
    llm_base_url: str = ""
    llm_api_key: str = field(default="", repr=False)
    llm_models: tuple[str, ...] = ()
    tavily_api_key: str = field(default="", repr=False)
    exa_api_key: str = field(default="", repr=False)
    keenable_api_key: str = field(default="", repr=False)
    db_path: str = DEFAULT_DB
    tournaments: tuple[str, ...] = tuple(split_csv(DEFAULT_TOURNAMENTS))
    reforecast_enabled: bool = DEFAULT_REFORECAST_ENABLED
    reforecast_min_shift: float = DEFAULT_REFORECAST_MIN_SHIFT
    market_prior_enabled: bool = False
    sources: Mapping[str, str] = field(default_factory=dict)

    def key_source(self, name: str) -> str:
        """Where a setting came from: `env`, `file:<name>.json`, `default` or `missing`."""
        return self.sources.get(name, "missing")

    def secret_values(self) -> list[str]:
        values = [getattr(self, name.lower()) for name in SECRET_SETTINGS]
        return sorted((v for v in values if v), key=len, reverse=True)

    def redact(self, text: str) -> str:
        """Remove every configured secret from text before it is shown or stored."""
        for secret in self.secret_values():
            text = text.replace(secret, "[REDACTED]")
        return text


def _read_secret_file(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # The parser error is dropped on purpose: it can quote file contents.
        raise ConfigError(f"could not read {path.name} as JSON") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must contain a JSON object")
    return data


def _lookup(data: Mapping, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            value = ",".join(str(item) for item in value)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def load_config(
    secret_dir: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    env = os.environ if env is None else env
    if secret_dir is not None and not Path(secret_dir).is_dir():
        raise ConfigError("--secret-dir is not a directory")

    values: dict[str, str] = {}
    sources: dict[str, str] = {}
    files: dict[str, dict] = {}
    for name, (filename, aliases) in _SECRET_FILES.items():
        value = env.get(name, "").strip()
        if value:
            sources[name] = "env"
        elif secret_dir is not None:
            if filename not in files:
                files[filename] = _read_secret_file(Path(secret_dir) / filename)
            value = _lookup(files[filename], (name, *aliases))
            if value:
                sources[name] = f"file:{filename}"
        values[name] = value

    defaults = {
        "METACULUS_BASE_URL": DEFAULT_METACULUS_BASE_URL,
        "FUTUREEVAL_DB": DEFAULT_DB,
        "FUTUREEVAL_TOURNAMENTS": DEFAULT_TOURNAMENTS,
    }
    for name, default in defaults.items():
        value = values.get(name) or env.get(name, "").strip()
        sources.setdefault(name, "env" if value else "default")
        values[name] = value or default

    for name in SECRET_SETTINGS:
        # A stray newline would otherwise surface inside an http.client error message.
        if any(ch.isspace() or not ch.isprintable() for ch in values[name]):
            raise ConfigError(f"{name} contains whitespace or control characters")

    reforecast_raw = env.get("REFORECAST_ENABLED", "").strip()
    sources["REFORECAST_ENABLED"] = "env" if reforecast_raw else "default"
    reforecast_enabled = _parse_bool(reforecast_raw, DEFAULT_REFORECAST_ENABLED)

    shift_raw = env.get("REFORECAST_MIN_SHIFT", "").strip()
    sources["REFORECAST_MIN_SHIFT"] = "env" if shift_raw else "default"
    reforecast_min_shift = _parse_float(
        shift_raw, DEFAULT_REFORECAST_MIN_SHIFT, "REFORECAST_MIN_SHIFT"
    )

    market_prior_raw = env.get("FUTUREEVAL_MARKET_PRIOR", "").strip()
    sources["FUTUREEVAL_MARKET_PRIOR"] = "env" if market_prior_raw else "default"
    market_prior_enabled = _parse_bool(market_prior_raw, DEFAULT_MARKET_PRIOR_ENABLED)

    return Config(
        metaculus_token=values["METACULUS_TOKEN"],
        metaculus_base_url=values["METACULUS_BASE_URL"].rstrip("/"),
        llm_base_url=values["LLM_BASE_URL"].rstrip("/"),
        llm_api_key=values["LLM_API_KEY"],
        llm_models=tuple(split_csv(values["LLM_MODELS"])),
        tavily_api_key=values["TAVILY_API_KEY"],
        exa_api_key=values["EXA_API_KEY"],
        keenable_api_key=values["KEENABLE_API_KEY"],
        db_path=values["FUTUREEVAL_DB"],
        tournaments=tuple(split_csv(values["FUTUREEVAL_TOURNAMENTS"])),
        reforecast_enabled=reforecast_enabled,
        reforecast_min_shift=reforecast_min_shift,
        market_prior_enabled=market_prior_enabled,
        sources=sources,
    )
