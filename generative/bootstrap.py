#!/usr/bin/env python3
"""Pulls every model listed in config/generative.yaml into the Ollama server.

This implementation targets Ollama's REST API specifically (`/api/pull`,
`/api/tags`) — it's this project's current generative-model engine, not
the only one this folder could ever hold. See ../vllm/ for the reference
architecture for the alternative (GPU-scheduled, production-scale) engine.

Run automatically by docker-compose's `ollama-bootstrap` service after the
`ollama` service reports healthy. Safe to re-run any time (Ollama skips a
model it already has locally, so restarts after the first one are fast) —
this is what runs on every `docker compose up`, not just the first.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
import yaml

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
GENERATIVE_CONFIG = Path(os.environ.get("GENERATIVE_CONFIG", "/app/config/generative.yaml"))


def wait_for_server(timeout: int = 120) -> None:
    print(f"==> Waiting for Ollama at {OLLAMA_HOST} ...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5).ok:
                print("==> Ollama is up")
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(2)
    raise SystemExit(f"Ollama at {OLLAMA_HOST} never became reachable within {timeout}s")


def load_model_tags() -> list[str]:
    config = yaml.safe_load(GENERATIVE_CONFIG.read_text())
    # De-duplicate while preserving order — several roles share one tag by
    # default (see config/generative.yaml's YAML anchor), no need to pull twice.
    seen = dict.fromkeys(config.values())
    return list(seen)


def pull_model(tag: str) -> None:
    print(f"==> Pulling {tag} ...")
    with requests.post(f"{OLLAMA_HOST}/api/pull", json={"name": tag}, stream=True, timeout=None) as resp:
        resp.raise_for_status()
        last_status = None
        for line in resp.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(f"Failed to pull {tag}: {event['error']}")
            status = event.get("status")
            if status and status != last_status:
                print(f"    {tag}: {status}")
                last_status = status
    print(f"==> {tag} ready")


def main() -> None:
    wait_for_server()
    tags = load_model_tags()
    print(f"Models to ensure present: {', '.join(tags)}")
    for tag in tags:
        pull_model(tag)
    print("All configured models are pulled and ready.")


if __name__ == "__main__":
    main()
