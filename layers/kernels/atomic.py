from pathlib import Path


def atomic_source():
    return Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
