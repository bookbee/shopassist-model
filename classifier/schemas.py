"""Request/response shapes for the classifier service's HTTP API."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


class SentimentRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    label: str  # "negative" | "neutral" | "positive"
    stars: int  # 1-5, from the underlying star-rating model
    score: float  # confidence in `raw_label`, 0-1
    raw_label: str  # e.g. "4 stars" — the model's own output, before bucketing


class FeedbackRequest(BaseModel):
    text: str
    # Candidate labels for this classification. Omit to use
    # config/classifiers.yaml's feedback_topic.default_labels.
    labels: Optional[List[str]] = None


class FeedbackResponse(BaseModel):
    label: str  # highest-scoring candidate label
    score: float  # that label's score, 0-1
    all_scores: Dict[str, float]  # every candidate label's score, for callers that want the full distribution
