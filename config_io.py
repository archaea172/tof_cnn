from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_pipeline_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def configured_path(
    config: dict[str, Any], key: str, command_line: Path | None, default: str
) -> Path:
    if command_line is not None:
        return command_line
    return Path(config.get("paths", {}).get(key, default))
