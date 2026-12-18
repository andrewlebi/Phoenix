from statistics import median
from time import perf_counter

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"

model = TextEmbedding(model_name=MODEL_NAME)

headlines = [
    "NVIDIA announces a new AI chip partnership with Microsoft.",
    "Microsoft and NVIDIA collaborate on artificial intelligence processors.",
    "NVIDIA reports record quarterly revenue.",
    "JPMorgan raises its quarterly dividend.",
    "The Federal Reserve increases interest rates by 25 basis points.",
    "The Fed announces a quarter-point interest rate hike."
]

embeddings = list(model.embed(headlines))

print("Embeddings")
print(len(embeddings))
print(len(embeddings[0]))
print(embeddings[0][:10])

vectors = np.array(embeddings)

print("\n\nVectors")
print(vectors.shape)
print(vectors.dtype)
print(vectors.nbytes)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    )

print("\n\nCosine Similarity")
print(cosine_similarity(vectors[0], vectors[1]))
print(cosine_similarity(vectors[0], vectors[2]))
print(cosine_similarity(vectors[0], vectors[3]))
print(cosine_similarity(vectors[4], vectors[5]))
print(cosine_similarity(vectors[0], vectors[0]))

def benchmark(inputs: list[str], runs: int = 3) -> None:
    timings = []
    for _ in range(runs):
        start = perf_counter()
        results = list(model.embed(inputs))
        timings.append(perf_counter() - start)

        if len(results) != len(inputs) or any(vector.shape != (384,) for vector in results):
            raise ValueError("Expected one 384-dimensional embedding per headline")

    elapsed = median(timings)
    print(f"\n\nHeadlines per run: {len(inputs)}")
    print(f"Median inference time ({runs} runs): {elapsed:.6f} seconds")
    print(f"Headlines per second: {len(inputs) / elapsed:.2f}")
    print(f"Average time per headline: {elapsed * 1000 / len(inputs):.4f} ms")


benchmark(headlines)
benchmark(headlines * 100)
