"""Metadata-only discovery of implemented algorithms within this family."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import re

HEURISTICS_ROOT = Path(__file__).resolve().parents[1]
RESERVED_NAMES = {"common", "runner", "api", "mnist_adapter", "batch", "algorithm_template", "experiments", "tmp", "__pycache__"}


def discover_algorithms() -> dict[str, dict]:
    """Only algorithm.json registers an implementation; examples stay invisible."""
    algorithms = {}
    for manifest in sorted(HEURISTICS_ROOT.glob("*/algorithm.json")):
        name = manifest.parent.name
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in RESERVED_NAMES:
            raise ValueError(f"Invalid algorithm name: {name}")
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if (not isinstance(metadata, dict)
                or not isinstance(metadata.get("description"), str)
                or not metadata["description"].strip()):
            raise ValueError(f"{manifest}: expected a nonempty description string")
        if not all((manifest.parent / file).is_file() for file in ("__init__.py", "optimizer.py")):
            raise ValueError(f"{name}: algorithm.json requires __init__.py and optimizer.py")
        algorithms[name] = metadata
    return algorithms


def load_optimizer(name: str):
    algorithms = discover_algorithms()
    if name not in algorithms:
        raise ValueError(f"Unregistered heuristic algorithm: {name}")
    if algorithms[name].get("interface", "vector") != "vector":
        raise ValueError(f"{name} uses the {algorithms[name]['interface']} interface; use shared.heuristics.{name}.api "
                         f"instead of WeightSearch")
    module = importlib.import_module(f"shared.heuristics.{name}.optimizer")
    for function in ("validate_config", "optimize"):
        if not callable(getattr(module, function, None)):
            raise ValueError(f"{name}: optimizer.py must define {function}()")
    return module
