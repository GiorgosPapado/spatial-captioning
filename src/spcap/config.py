"""Central configuration. Nothing is read at import time: call get_settings() / load_config()."""

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .constants import DATA_ROOT_ENV, DEFAULT_DATA_ROOT_NAME

ROOT = Path(__file__).resolve().parents[2]
_ENV_REF = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def default_data_root() -> Path:
    return Path.home() / DEFAULT_DATA_ROOT_NAME


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SPCAP_", extra="ignore", populate_by_name=True)

    data_root: Path = Field(
        default_factory=default_data_root,
        validation_alias=AliasChoices(DATA_ROOT_ENV, "SPCAP_DATA_ROOT"),
    )
    config_file: Path = ROOT / "configs" / "default.yaml"
    seed: int = 42


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def expand_env(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} in strings, recursively. Unset VAR with no default -> empty string."""
    if isinstance(value, str):
        value = _ENV_REF.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
        return os.path.expanduser(value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the YAML config with env references expanded. Missing file -> empty dict."""
    path = Path(path) if path else get_settings().config_file
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return expand_env(yaml.safe_load(fh) or {})
