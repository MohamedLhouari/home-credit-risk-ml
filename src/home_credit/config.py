"""Load project settings without accessing applicant data or creating directories."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    """Resolved project paths and the seed shared by reproducible experiments."""

    data_dir: Path
    artifacts_dir: Path
    random_seed: int
    threads: int = 2
    memory_mb: int = 512

    @property
    def raw_dir(self) -> Path:
        """Return the directory reserved for immutable source files."""
        return self.data_dir / "raw"


def _resolve_dir(base: Path, key: str, value: object) -> Path:
    """Resolve an absolute or config-relative directory without requiring it to exist."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty path string")
    return (base / value).resolve()


def load_settings(path: Path) -> Settings:
    """Read a TOML file and reject invalid seeds or overlapping input/output trees."""
    path = path.resolve()
    with path.open("rb") as stream:
        values = tomllib.load(stream)

    seed = values.get("random_seed")
    # TOML booleans are Python int subclasses, but are invalid as experiment seeds.
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("random_seed must be an integer between 0 and 4294967295")

    data = _resolve_dir(path.parent, "data_dir", values.get("data_dir"))
    artifacts = _resolve_dir(path.parent, "artifacts_dir", values.get("artifacts_dir"))
    if data.is_relative_to(artifacts) or artifacts.is_relative_to(data):
        raise ValueError("data_dir and artifacts_dir must be separate directory trees")
    engine = values.get("duckdb", {})
    if not isinstance(engine, dict):
        raise ValueError("duckdb must be a TOML table")
    threads = engine.get("threads", 2)
    memory = engine.get("memory_mb", 512)
    if type(threads) is not int or threads < 1:
        raise ValueError("duckdb.threads must be a positive integer")
    if type(memory) is not int or memory < 1:
        raise ValueError("duckdb.memory_mb must be a positive integer")
    return Settings(data, artifacts, seed, threads, memory)
