"""
Example 2: Task Instructions for Gemini Embedding 2
====================================================
Gemini Embedding 2 sử dụng TEXT PREFIX thay vì task_type enum.
Đây là cách format query/document cho từng use case.

⚠️ Chỉ áp dụng cho text-only tasks với gemini-embedding-2-preview.
   gemini-embedding-001 vẫn dùng task_type enum.

Requirements:
    pip install google-genai scikit-learn numpy
"""

from google import genai
from sklearn.metrics.pairwise import cosine_similarity

client = genai.Client()
MODEL = "gemini-embedding-2-preview"


# ══════════════════════════════════════════════════════════════════════
# ASYMMETRIC TASKS: Query format ≠ Document format
# ══════════════════════════════════════════════════════════════════════

# ── Task prefix helpers ───────────────────────────────────────────────
def prepare_query(query: str, task: str = "search result") -> str:
    """
    Format query for asymmetric retrieval.
    
    Supported tasks:
        - 'search result'      → General search
        - 'question answering'  → QA retrieval
        - 'fact checking'       → Verification
        - 'code retrieval'      → Code search
    """
    return f"task: {task} | query: {query}"


def prepare_document(content: str, title: str | None = None) -> str:
    """Format document for asymmetric retrieval."""
    if title is None:
        title = "none"
    return f"title: {title} | text: {content}"


# ── Demo: Search Retrieval ────────────────────────────────────────────
def demo_search_retrieval():
    """Search use case: query → find relevant documents."""
    print("\n📌 Asymmetric Search Retrieval")
    print("-" * 50)

    # Embed query
    query = prepare_query("How to calculate WACC?", task="search result")
    query_result = client.models.embed_content(model=MODEL, contents=query)

    # Embed documents
    documents = [
        prepare_document(
            "WACC = E/V × Re + D/V × Rd × (1-T). E is equity, D is debt, V = E+D.",
            "WACC Formula",
        ),
        prepare_document(
            "The DCF model discounts future cash flows to present value using WACC.",
            "DCF Overview",
        ),
        prepare_document(
            "Vietnam GDP grew 6.5% in Q3 2026, driven by manufacturing exports.",
            "Vietnam GDP Report",
        ),
    ]
    doc_result = client.models.embed_content(model=MODEL, contents=documents)

    # Compute similarity
    query_vec = [query_result.embeddings[0].values]
    doc_vecs = [e.values for e in doc_result.embeddings]
    similarities = cosine_similarity(query_vec, doc_vecs)[0]

    for i, (doc, sim) in enumerate(zip(documents, similarities)):
        title = doc.split(" | text:")[0].replace("title: ", "")
        print(f"   [{i+1}] {title:20s} → similarity: {sim:.4f}")


# ── Demo: Question Answering ─────────────────────────────────────────
def demo_qa_retrieval():
    """QA use case: question → find answer passage."""
    print("\n📌 Asymmetric QA Retrieval")
    print("-" * 50)

    query = prepare_query("What is the P/E ratio?", task="question answering")
    query_result = client.models.embed_content(model=MODEL, contents=query)

    documents = [
        prepare_document(
            "P/E ratio = Market Price per Share / Earnings Per Share. "
            "A high P/E may indicate overvaluation or high growth expectations.",
            "P/E Ratio Definition",
        ),
        prepare_document(
            "EV/EBITDA is enterprise value divided by EBITDA, used for comparing companies.",
            "EV/EBITDA Explanation",
        ),
    ]
    doc_result = client.models.embed_content(model=MODEL, contents=documents)

    query_vec = [query_result.embeddings[0].values]
    doc_vecs = [e.values for e in doc_result.embeddings]
    similarities = cosine_similarity(query_vec, doc_vecs)[0]

    for i, (doc, sim) in enumerate(zip(documents, similarities)):
        title = doc.split(" | text:")[0].replace("title: ", "")
        print(f"   [{i+1}] {title:25s} → similarity: {sim:.4f}")


# ══════════════════════════════════════════════════════════════════════
# SYMMETRIC TASKS: Same format for both query and document
# ══════════════════════════════════════════════════════════════════════

def prepare_symmetric(content: str, task: str = "classification") -> str:
    """
    Format for symmetric tasks.
    
    Supported tasks:
        - 'classification'       → Categorize content
        - 'clustering'           → Group similar items
        - 'sentence similarity'  → Compare meaning
    """
    return f"task: {task} | query: {content}"


def demo_clustering():
    """Clustering use case: group similar texts together."""
    print("\n📌 Symmetric Clustering")
    print("-" * 50)

    texts = [
        "Banking sector shows strong growth in Q3",
        "Financial services revenue increased 15%",
        "Technology stocks rally on AI earnings",
        "Software companies beat analyst expectations",
        "Oil prices drop amid uncertainty",
    ]

    formatted = [prepare_symmetric(t, "clustering") for t in texts]
    result = client.models.embed_content(model=MODEL, contents=formatted)

    vecs = [e.values for e in result.embeddings]
    sim_matrix = cosine_similarity(vecs)

    print("   Similarity Matrix (top pairs):")
    pairs = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            pairs.append((sim_matrix[i][j], texts[i][:35], texts[j][:35]))

    pairs.sort(reverse=True)
    for sim, t1, t2 in pairs[:3]:
        print(f"   {sim:.4f} | '{t1}...' ↔ '{t2}...'")


# ══════════════════════════════════════════════════════════════════════
# COMPARISON: v1 task_type enum (gemini-embedding-001)
# ══════════════════════════════════════════════════════════════════════
def demo_v1_task_type():
    """v1 uses task_type enum (NOT text prefix)."""
    print("\n📌 v1 task_type enum (gemini-embedding-001)")
    print("-" * 50)

    from google.genai import types

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents="What is semantic search?",
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
    )
    print(f"   Dims: {len(result.embeddings[0].values)}")
    print("   ℹ️  v1 supports: RETRIEVAL_QUERY, RETRIEVAL_DOCUMENT,")
    print("       CODE_RETRIEVAL_QUERY, QUESTION_ANSWERING, FACT_VERIFICATION,")
    print("       SEMANTIC_SIMILARITY, CLASSIFICATION, CLUSTERING")


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Gemini Embedding 2 — Task Instructions Guide")
    print("=" * 60)

    demo_search_retrieval()
    demo_qa_retrieval()
    demo_clustering()
    demo_v1_task_type()

    print("\n✅ All task instruction demos completed!")
