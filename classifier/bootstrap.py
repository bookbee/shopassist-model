#!/usr/bin/env python3
"""Downloads every model listed in config/classifiers.yaml into the shared
Hugging Face cache volume.

Run automatically by docker-compose's `classifier-bootstrap` service,
before `classifier` starts. Safe to re-run any time — Hugging Face's local
cache skips a model it already has, so restarts after the first one are
fast. Mirrors generative/bootstrap.py's role for the Ollama models.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CLASSIFIERS_CONFIG = Path(os.environ.get("CLASSIFIERS_CONFIG", "/app/config/classifiers.yaml"))


def load_config() -> dict:
    return yaml.safe_load(CLASSIFIERS_CONFIG.read_text())


def download_model(name: str, repo: str) -> None:
    print(f"==> Downloading {name} ({repo}) ...")
    AutoTokenizer.from_pretrained(repo)
    AutoModelForSequenceClassification.from_pretrained(repo)
    print(f"==> {name} ready")


def main() -> None:
    config = load_config()
    for name, entry in config.items():
        download_model(name, entry["model"])
    print("All configured classifier models are downloaded and cached.")


if __name__ == "__main__":
    main()
