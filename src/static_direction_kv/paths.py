"""Bundled resources and external inputs. Commands run from the repository root."""

from pathlib import Path

RESOURCES = Path(__file__).resolve().parent / "resources"
INPUTS = Path("inputs")
QWEN = INPUTS / "qwen3"
WIKI = INPUTS / "wiki/wikitext-103-raw-v1"
CPYTHON = INPUTS / "cpython-v3.13.0.tar.gz"
