"""
Example 1: Basic Text Embedding with Gemini Embedding 2
========================================================
Tạo embeddings cho text đơn giản và batch text.
Sử dụng google-genai SDK (official).

Requirements:
    pip install google-genai

Environment:
    GOOGLE_API_KEY=your_api_key
"""

import os
from google import genai

# ── Setup ─────────────────────────────────────────────────────────────
client = genai.Client()

MODEL = "gemini-embedding-2-preview"  # Multimodal, 8K context, 3072 dims


# ── 1. Single Text Embedding ─────────────────────────────────────────
def single_embedding():
    """Embed a single text string."""
    result = client.models.embed_content(
        model=MODEL,
        contents="What is the Weighted Average Cost of Capital (WACC)?",
    )
    embedding = result.embeddings[0]
    print(f"✅ Single text embedding:")
    print(f"   Dimensions: {len(embedding.values)}")
    print(f"   First 5 values: {embedding.values[:5]}")
    return embedding


# ── 2. Batch Text Embedding ──────────────────────────────────────────
def batch_embedding():
    """Embed multiple texts in one API call."""
    texts = [
        "What is DCF valuation?",
        "How to calculate free cash flow?",
        "Explain the P/E ratio.",
        "What drives stock market volatility?",
        "Define enterprise value.",
    ]

    result = client.models.embed_content(
        model=MODEL,
        contents=texts,
    )

    print(f"\n✅ Batch embedding: {len(result.embeddings)} embeddings")
    for i, (text, emb) in enumerate(zip(texts, result.embeddings)):
        print(f"   [{i+1}] '{text[:40]}...' → {len(emb.values)} dims")

    return result.embeddings


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Gemini Embedding 2 — Basic Text Embedding")
    print("=" * 60)

    emb = single_embedding()
    embeddings = batch_embedding()

    print(f"\n🎯 Total embeddings created: {1 + len(embeddings)}")
