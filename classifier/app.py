"""FastAPI server exposing the encoder-family (BERT-style) classification
models this project hosts alongside Ollama's decoder-family generative
models. Ollama (llama.cpp) has no path to load an arbitrary
AutoModelForSequenceClassification checkpoint — it only serves GGUF
decoder checkpoints — so these general-purpose, off-the-shelf models get
their own, purpose-built serving path. See the README's "Encoder models"
section for the full explanation.

Models are loaded once at startup (module-level singletons, built in the
lifespan handler) from the shared Hugging Face cache volume that
classifier-bootstrap already populated, so startup here is fast — no
network — as long as bootstrap ran first (docker-compose.yml enforces
that ordering via `depends_on: condition: service_completed_successfully`).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from transformers import pipeline

from schemas import FeedbackRequest, FeedbackResponse, SentimentRequest, SentimentResponse

CLASSIFIERS_CONFIG = Path(os.environ.get("CLASSIFIERS_CONFIG", "/app/config/classifiers.yaml"))

pipelines: dict = {}
config: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global config
    config = yaml.safe_load(CLASSIFIERS_CONFIG.read_text())
    for name, entry in config.items():
        print(f"==> Loading {name} ({entry['model']}) ...")
        pipelines[name] = pipeline(task=entry["task"], model=entry["model"])
        print(f"==> {name} ready")
    yield
    pipelines.clear()


app = FastAPI(title="shopassist-classifier", lifespan=lifespan)

# GET /metrics — request count/latency histograms by method/path/status,
# scraped by shopassist-devops's optional Prometheus overlay (see that
# repo's observability/ directory).
Instrumentator().instrument(app).expose(app, include_in_schema=False)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_loaded": list(pipelines.keys())}


def _stars_to_label(stars: int) -> str:
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


@app.post("/v1/classify/sentiment", response_model=SentimentResponse)
def classify_sentiment(req: SentimentRequest) -> SentimentResponse:
    result = pipelines["sentiment"](req.text)[0]
    # nlptown's labels are "1 star", "2 stars", ..., "5 stars".
    stars = int(result["label"][0])
    return SentimentResponse(
        label=_stars_to_label(stars),
        stars=stars,
        score=result["score"],
        raw_label=result["label"],
    )


@app.post("/v1/classify/feedback", response_model=FeedbackResponse)
def classify_feedback(req: FeedbackRequest) -> FeedbackResponse:
    labels = req.labels or config["feedback_topic"]["default_labels"]
    result = pipelines["feedback_topic"](req.text, candidate_labels=labels)
    all_scores = dict(zip(result["labels"], result["scores"]))
    return FeedbackResponse(
        label=result["labels"][0],
        score=result["scores"][0],
        all_scores=all_scores,
    )
