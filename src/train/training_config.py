"""Small JSON-config helper shared by the three fine-tuning scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "artifacts" / "config"


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Load JSON defaults first, then let explicit CLI arguments override them."""

    parser.add_argument(
        "--config",
        default=None,
        help=(
            "JSON config path. Relative paths are resolved below artifacts/config/ "
            "(example: h100/lora_extractor.json)."
        ),
    )
    known, _ = parser.parse_known_args()
    if known.config:
        path = Path(known.config).expanduser()
        if not path.is_absolute() and not path.is_file():
            path = CONFIG_ROOT / path
        if not path.suffix:
            path = path.with_suffix(".json")
        if not path.is_file():
            raise FileNotFoundError(f"Training config not found: {path}")
        with path.open(encoding="utf-8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError(f"Training config must be a JSON object: {path}")

        valid = {action.dest for action in parser._actions}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"Unknown option(s) in {path}: {', '.join(unknown)}")
        parser.set_defaults(**values)

    return parser.parse_args()

