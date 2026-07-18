#!/usr/bin/env python3
"""Smoke-test the Ollama service: server reachable, chat model responds,
embedding model returns a real vector.

Run after `docker compose up -d`:

    python generative/healthcheck.py

Against a non-default host/port:

    OLLAMA_HOST=http://localhost:11434 python generative/healthcheck.py

This is deliberately a plain script, not a pytest suite — it's meant to be
run by a human (or a deploy pipeline) right after standing the service up,
not as part of a unit test run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import yaml

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def _default_generative_config() -> Path:
    # Inside the bootstrap container, config/ is mounted at /app/config
    # (see docker-compose.yml). Run from the host instead, it's a sibling
    # of generative/. Check both rather than assuming which one this is.
    container_path = Path("/app/config/generative.yaml")
    if container_path.exists():
        return container_path
    return Path(__file__).resolve().parent.parent / "config" / "generative.yaml"


GENERATIVE_CONFIG = Path(os.environ.get("GENERATIVE_CONFIG", str(_default_generative_config())))


def load_config() -> dict:
    return yaml.safe_load(GENERATIVE_CONFIG.read_text())


def check_server() -> list[str]:
    resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
    resp.raise_for_status()
    installed = [m["name"] for m in resp.json().get("models", [])]
    print(f"[ok] server reachable at {OLLAMA_HOST} — {len(installed)} model(s) installed: {', '.join(installed) or '(none yet)'}")
    return installed


def check_chat(model: str) -> None:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": "Reply with just the word OK."}], "stream": False},
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "")
    print(f"[ok] chat model '{model}' responded: {content.strip()[:60]!r}")


def check_embedding(model: str) -> None:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": model, "prompt": "hello world"},
        timeout=60,
    )
    resp.raise_for_status()
    embedding = resp.json().get("embedding", [])
    if not embedding:
        raise RuntimeError(f"embedding model '{model}' returned an empty vector")
    print(f"[ok] embedding model '{model}' responded: vector of length {len(embedding)}")


def main() -> int:
    config = load_config()
    chat_model = config["router"]
    embed_model = config["embedding"]

    try:
        installed = check_server()
        for wanted in {chat_model, embed_model}:
            if not any(wanted in name for name in installed):
                print(f"[warn] '{wanted}' isn't in the installed list yet — bootstrap may still be pulling it")
        check_chat(chat_model)
        check_embedding(embed_model)
    except Exception as exc:  # noqa: BLE001 — this is a top-level CLI, report and exit non-zero
        print(f"[fail] {exc}")
        return 1

    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
