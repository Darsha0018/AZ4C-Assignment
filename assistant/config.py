from __future__ import annotations

import os
import re
from pathlib import Path


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def load_local_env(path: Path | None = None) -> None:
    """Load simple KEY=VALUE settings from the project .env without overriding the process environment."""
    env_path = path or Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return

    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        name, separator, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if not separator or not _ENV_NAME.fullmatch(name):
            raise ValueError(f"Invalid .env entry at {env_path}:{line_number}")

        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Unmatched quote in .env entry at {env_path}:{line_number}")
            value = value[1:-1]

        os.environ.setdefault(name, value)
