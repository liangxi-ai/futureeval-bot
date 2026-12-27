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
        sources=sources,
    )
