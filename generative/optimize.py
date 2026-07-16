#!/usr/bin/env python3
"""Model optimization hooks — placeholders for the production upgrade path.

Nothing in this file runs automatically, and nothing here is required for
the capstone to work. The capstone deployment uses the base instruct
models pulled straight from the Ollama library (see config/generative.yaml)
completely unmodified. Each function below is a stub for work that
becomes worth doing once this moves past a capstone demo onto real
hardware with real traffic:

  - build_custom_model : bake a Modelfile (system prompt, sampling
    parameters) into a stable named model.
  - quantize_model      : trade precision for memory/speed on a specific
    deployment target.
  - benchmark_model     : measure latency/throughput so a change to either
    of the above can be justified with numbers, not vibes.

Fill these in when there's an actual reason to — a specific latency
complaint, a specific memory budget, a specific quality regression. Until
then the base models are the right amount of engineering for a capstone.

These hooks are all Ollama-specific (ollama create, GGUF re-quantization,
Ollama's own eval_count/eval_duration fields) — this implementation
targets Ollama, this project's current generative-model engine, not the
only one this folder could ever hold. See ../vllm/ for the reference
architecture for a GPU-scheduled, production-scale alternative.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

MODELFILES_DIR = Path(__file__).resolve().parent


def build_custom_model(role: str, modelfile: Path | None = None) -> None:
    """Bake generative/Modelfile.<role> into a named model via `ollama create`,
    so shopassist can point OLLAMA_<ROLE>_MODEL at e.g. "shopassist-router"
    instead of a raw upstream tag. Worth doing once a role needs its own
    system prompt or sampling parameters permanently applied rather than
    re-specified by the caller on every request.

    TODO: not implemented yet. Sketch:

        modelfile = modelfile or MODELFILES_DIR / f"Modelfile.{role}"
        subprocess.run(
            ["ollama", "create", f"shopassist-{role}", "-f", str(modelfile)],
            check=True,
        )
    """
    raise NotImplementedError("Wire this up when a role actually needs a baked-in system prompt.")


def quantize_model(source_tag: str, target_quantization: str) -> None:
    """Produce a lower- or higher-precision variant of a model (e.g. trade
    q8_0 for q4_0 to fit tighter memory, or the reverse for more headroom
    on beefier production hardware).

    TODO: not implemented for the capstone — the Ollama library's default
    tags already ship a reasonable quantization for a laptop-class deploy.
    Revisit if profiling (see benchmark_model) shows the default is the
    wrong size/quality tradeoff for wherever this actually ends up running.
    Likely approaches: `ollama create <target> -f <Modelfile pointing FROM
    a differently-quantized base tag>`, or drop to llama.cpp's own
    quantize tool directly for finer-grained control than Ollama exposes.
    """
    raise NotImplementedError("Not needed until a specific hardware target requires re-tuning.")


def benchmark_model(
    model_tag: str,
    prompt: str = "Summarize the following in one sentence: Ollama serves local LLMs over a REST API.",
    ollama_host: str = "http://localhost:11434",
) -> dict[str, Any]:
    """Measure latency and tokens/sec for a model — the numbers that would
    justify (or rule out) quantize_model()/build_custom_model() changes,
    or a decision to move to a bigger model in production.

    TODO: not implemented. Sketch: POST to /api/generate with stream=False,
    time the round trip, and read eval_count / eval_duration (nanoseconds)
    from Ollama's own response to compute tokens/sec without guessing:

        import requests
        started = time.perf_counter()
        resp = requests.post(f"{ollama_host}/api/generate",
                              json={"model": model_tag, "prompt": prompt, "stream": False})
        elapsed = time.perf_counter() - started
        data = resp.json()
        tokens_per_sec = data["eval_count"] / (data["eval_duration"] / 1e9)
        return {"elapsed_s": elapsed, "tokens_per_sec": tokens_per_sec}
    """
    raise NotImplementedError("Add real timing once there's a second model/config to compare against.")


if __name__ == "__main__":
    print(__doc__)
