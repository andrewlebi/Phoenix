from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


SIMILARITY_THRESHOLD = 0.85
TIME_WINDOW = timedelta(hours=48)


@dataclass(frozen=True, eq=False)
class Article:
    id: int
    published_at: datetime | None
    embedding: np.ndarray


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(denominator) or denominator == 0:
        raise ValueError("Expected finite, nonzero embeddings")
    return float(np.dot(a, b) / denominator)


def _match_score(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
    published_a: datetime | None,
    published_b: datetime | None,
) -> float | None:
    if published_a is None or published_b is None:
        return None
    if abs(published_a - published_b) > TIME_WINDOW:
        return None
    score = cosine_similarity(embedding_a, embedding_b)
    return score if score >= SIMILARITY_THRESHOLD else None


def is_same_story(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
    published_a: datetime | None,
    published_b: datetime | None,
) -> bool:
    return _match_score(embedding_a, embedding_b, published_a, published_b) is not None


def cluster_articles(articles: list[Article]) -> list[list[Article]]:
    ordered = sorted(articles, key=lambda a: (a.published_at is None, a.published_at, a.id))
    stories: list[list[Article]] = []
    for article in ordered:
        best_story = None
        best_score = -1.0
        for story in stories:
            representative = story[0]
            score = _match_score(
                article.embedding, representative.embedding,
                article.published_at, representative.published_at,
            )
            if score is not None and score > best_score:
                best_score = score
                best_story = story
        if best_story is None:
            stories.append([article])
        else:
            best_story.append(article)
    return stories
