"""Placeholders for classifier optimization — not needed at capstone scale,
worth doing before real production traffic. Mirrors generative/optimize.py's
philosophy for the Ollama models, kept as a separate file since the
underlying tooling doesn't overlap at all: torch/transformers quantization
and wall-clock timing here, vs. Ollama's own GGUF re-quantization and
eval_count/eval_duration fields there.

None of this runs today — these are stubs for when there's an actual
latency complaint or memory budget to respond to, not before.
"""
from __future__ import annotations


def quantize_classifier(model_name: str) -> None:
    """Dynamic INT8 quantization (via torch.quantization or the `optimum`
    library) to cut memory/latency once there's a specific hardware target
    to tune for. Trades a little accuracy for a smaller, faster model —
    only worth doing once that trade is actually justified by a number
    (see benchmark_classifier below), not a guess.
    """
    raise NotImplementedError


def benchmark_classifier(model_name: str, text: str = "This product is great!") -> None:
    """Measure latency/throughput so a quantization change is justified by
    a number, not a guess. Would time N calls through the already-loaded
    pipeline and report mean/p95 latency — transformers pipelines don't
    expose Ollama-style eval_count/eval_duration fields, so this is a
    wall-clock wrapper, not a port of generative/optimize.py's
    benchmark_model.
    """
    raise NotImplementedError
