"""
Example 4: Semantic Similarity + Dimensionality Control
========================================================
So sánh ngữ nghĩa giữa các text, và kiểm soát output dimensions (MRL).

Key concepts:
    - Matryoshka Representation Learning (MRL): giảm dims mà giữ quality
    - Normalize vectors khi dims < 3072
    - Cosine similarity cho semantic comparison

Requirements:
    pip install google-genai scikit-learn numpy pandas
"""

import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics.pairwise import cosine_similarity

client = genai.Client()
MODEL = "gemini-embedding-2-preview"


# ── 1. Semantic Similarity Matrix ─────────────────────────────────────
def similarity_matrix():
    """Create a full similarity matrix for a set of texts."""
    texts = [
        "What is WACC?",
        "Weighted Average Cost of Capital formula",
        "How to calculate cost of equity?",
        "Vietnam stock market outlook 2026",
        "How to bake a chocolate cake?",
    ]

    result = client.models.embed_content(model=MODEL, contents=texts)
    vectors = [e.values for e in result.embeddings]

    # Build similarity matrix
    sim_matrix = cosine_similarity(vectors)
    df = pd.DataFrame(
        sim_matrix,
        index=[t[:35] for t in texts],
        columns=[t[:35] for t in texts],
    )

    print("📊 Semantic Similarity Matrix:")
    print(df.round(4).to_string())
    return df


# ── 2. Dimensionality Control (Matryoshka) ────────────────────────────
def compare_dimensions():
    """
    Compare embedding quality across different dimensions.
    
    Default: 3072 dims (normalized).
    Recommended: 768, 1536, 3072.
    ⚠️ Dims < 3072 are NOT normalized → must normalize manually.
    """
    text = "Financial analysis of HPG stock performance in Q3 2026"
    dims_to_test = [256, 768, 1536, 3072]

    print("\n📐 Dimensionality Comparison:")
    print("-" * 50)

    embeddings = {}
    for dim in dims_to_test:
        result = client.models.embed_content(
            model=MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=dim),
        )
        vec = np.array(result.embeddings[0].values)
        norm = np.linalg.norm(vec)

        embeddings[dim] = vec
        print(f"   {dim:5d} dims | norm: {norm:.6f} | {'✅ normalized' if abs(norm - 1.0) < 0.01 else '⚠️  needs normalization'}")

    return embeddings


# ── 3. Normalize Helper ──────────────────────────────────────────────
def normalize_embedding(values: list[float]) -> np.ndarray:
    """
    Normalize embedding vector to unit length.
    Required for dims ≠ 3072 to ensure accurate cosine similarity.
    """
    vec = np.array(values)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


# ── 4. Quality vs Storage Trade-off ──────────────────────────────────
def quality_vs_storage():
    """
    Show how reducing dimensions affects similarity quality.
    Spoiler: 768 dims retains most of the quality at 1/4 the storage.
    """
    texts = [
        "How to calculate discounted cash flow?",
        "DCF valuation methodology and formula",
        "Best practices for data engineering",
    ]

    dims_to_test = [768, 1536, 3072]
    print("\n📊 Quality vs Storage Trade-off:")
    print("-" * 60)

    for dim in dims_to_test:
        result = client.models.embed_content(
            model=MODEL,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=dim),
        )
        vectors = [normalize_embedding(e.values) for e in result.embeddings]
        sim_matrix = cosine_similarity(vectors)

        # Similarity between related texts (0↔1) vs unrelated (0↔2)
        sim_related = sim_matrix[0][1]
        sim_unrelated = sim_matrix[0][2]
        storage_per_vec = dim * 4  # float32 = 4 bytes

        print(
            f"   {dim:5d} dims | "
            f"related: {sim_related:.4f} | "
            f"unrelated: {sim_unrelated:.4f} | "
            f"storage: {storage_per_vec/1024:.1f} KB/vec"
        )


# ── 5. Find Most Similar ─────────────────────────────────────────────
def find_most_similar(query: str, corpus: list[str], top_k: int = 3):
    """
    Find the top-K most similar texts from a corpus.
    Production pattern for semantic search.
    """
    # Embed query and corpus in one call
    all_texts = [query] + corpus
    result = client.models.embed_content(model=MODEL, contents=all_texts)

    query_vec = [result.embeddings[0].values]
    corpus_vecs = [e.values for e in result.embeddings[1:]]

    similarities = cosine_similarity(query_vec, corpus_vecs)[0]

    # Rank by similarity
    ranked = sorted(
        enumerate(similarities), key=lambda x: x[1], reverse=True
    )[:top_k]

    print(f"\n🔍 Query: '{query}'")
    print(f"   Top-{top_k} results:")
    for rank, (idx, sim) in enumerate(ranked, 1):
        print(f"   [{rank}] {sim:.4f} → {corpus[idx][:60]}")

    return ranked


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Gemini Embedding 2 — Similarity & Dimensions")
    print("=" * 60)

    similarity_matrix()
    compare_dimensions()
    quality_vs_storage()

    corpus = [
        "WACC = E/V × Re + D/V × Rd × (1-T). The weighted average cost of capital.",
        "Free Cash Flow = Operating Cash Flow - Capital Expenditure.",
        "P/E ratio indicates how much investors pay per dollar of earnings.",
        "Vietnam GDP growth forecast is 6.8% for 2026.",
        "Docker containers provide isolated runtime environments.",
        "The Artemis II mission orbits the Moon with a crew of 4 astronauts.",
    ]
    find_most_similar("What is the cost of capital formula?", corpus)

    print("\n✅ All similarity demos completed!")
