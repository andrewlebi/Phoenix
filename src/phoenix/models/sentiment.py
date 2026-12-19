from functools import cache
from typing import TypedDict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "ProsusAI/finbert"


class Prediction(TypedDict):
    label: str
    positive: float
    negative: float
    neutral: float
    score: float
    model: str


@cache
def load_finbert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, use_safetensors=True
    )
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def predict_sentiment(headlines: list[str], batch_size: int = 16) -> list[Prediction]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not headlines:
        return []
    if any(not text.strip() for text in headlines):
        raise ValueError("Headlines cannot be blank")

    tokenizer, model = load_finbert()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if sorted(labels) != ["negative", "neutral", "positive"]:
        raise ValueError("Unexpected FinBERT labels")

    predictions: list[Prediction] = []
    for start in range(0, len(headlines), batch_size):
        inputs = tokenizer(
            headlines[start:start + batch_size],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)
        if not torch.isfinite(probabilities).all():
            raise ValueError("FinBERT returned non-finite probabilities")
        for row in probabilities.tolist():
            values = dict(zip(labels, row, strict=True))
            predictions.append(Prediction(
                label=labels[row.index(max(row))],
                positive=values["positive"],
                negative=values["negative"],
                neutral=values["neutral"],
                score=values["positive"] - values["negative"],
                model=MODEL_NAME,
            ))
    return predictions
