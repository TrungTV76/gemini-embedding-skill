"""
Example 5: LangChain + ChromaDB Integration for RAG
=====================================================
Tích hợp Gemini Embedding 2 vào RAG pipeline qua LangChain.
Pattern đang dùng trong AgenticAnalytics/rag-chatbot.

Requirements:
    pip install langchain-google-genai langchain-chroma langchain-text-splitters

⚠️ IMPORTANT:
    - Model ID for LangChain: "models/gemini-embedding-2-preview"
      (prefix "models/" required for langchain-google-genai)
    - If migrating from gemini-embedding-001 → MUST re-embed all data
      (embedding spaces are incompatible)
"""

import os
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document


# ── Config ────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
EMBEDDING_MODEL = "models/gemini-embedding-2-preview"  # ⚠️ "models/" prefix required
CHROMA_DIR = "./chroma_test_db"
COLLECTION_NAME = "finance_demo"

# Chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


# ── 1. Setup Embeddings ──────────────────────────────────────────────
def create_embeddings():
    """Create LangChain embedding function."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


# ── 2. Chunk Documents ───────────────────────────────────────────────
def chunk_documents(texts: list[dict]) -> list[Document]:
    """
    Split raw documents into chunks for embedding.
    
    Args:
        texts: list of {"content": "...", "source": "...", "title": "..."}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", ", " "],
    )

    all_chunks = []
    for item in texts:
        chunks = splitter.create_documents(
            texts=[item["content"]],
            metadatas=[{"source": item["source"], "title": item.get("title", "")}],
        )
        all_chunks.extend(chunks)

    print(f"📄 Chunked {len(texts)} documents → {len(all_chunks)} chunks")
    return all_chunks


# ── 3. Ingest to ChromaDB ────────────────────────────────────────────
def ingest_to_chroma(chunks: list[Document], embeddings):
    """Create or update ChromaDB collection with embeddings."""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    count = vectorstore._collection.count()
    print(f"✅ Ingested {count} chunks to ChromaDB ({COLLECTION_NAME})")
    return vectorstore


# ── 4. Query Vector Store ────────────────────────────────────────────
def query_vectorstore(vectorstore, query: str, k: int = 3):
    """Semantic search in ChromaDB."""
    results = vectorstore.similarity_search_with_score(query, k=k)

    print(f"\n🔍 Query: '{query}'")
    print(f"   Top-{k} results:")
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"   [{i}] score: {score:.4f} | {source}")
        print(f"       {preview}...")

    return results


# ── 5. Full RAG Pipeline Demo ────────────────────────────────────────
def demo_rag_pipeline():
    """End-to-end: chunk → embed → store → query."""

    # Sample financial documents
    sample_docs = [
        {
            "content": """
WACC (Weighted Average Cost of Capital) is the average rate a company pays
to finance its assets. Formula: WACC = E/V × Re + D/V × Rd × (1-T).
Where E = market value of equity, D = market value of debt, V = E + D,
Re = cost of equity, Rd = cost of debt, T = tax rate.
WACC is commonly used as the discount rate in DCF valuations.
            """,
            "source": "financial_models/wacc_guide.md",
            "title": "WACC Formula Guide",
        },
        {
            "content": """
DCF (Discounted Cash Flow) valuation estimates the present value of
future cash flows. Steps: 1) Project free cash flows for 5-10 years,
2) Calculate terminal value using perpetuity growth or exit multiple,
3) Discount all cash flows using WACC, 4) Sum to get enterprise value,
5) Subtract net debt to get equity value, 6) Divide by shares outstanding.
            """,
            "source": "financial_models/dcf_model.md",
            "title": "DCF Valuation Model",
        },
        {
            "content": """
HPG (Hoa Phat Group) Q3 2026 Report:
Revenue: 35,200 tỷ VND (+12% YoY). Net profit: 4,100 tỷ VND (+28% YoY).
Steel production reached 2.4 million tons. Dung Quat Phase 2 at 85% capacity.
Export revenue contribution: 32%. Key risk: China steel dumping concerns.
Analyst consensus: BUY with target price 32,500 VND/share.
            """,
            "source": "reports/HPG_Q3_2026.md",
            "title": "HPG Q3 2026 Earnings",
        },
        {
            "content": """
Vietnam macro update Q3 2026:
GDP growth: 6.5% (vs 6.2% Q2). CPI inflation: 3.8%.
SBV maintains refinancing rate at 4.5%. VND/USD: 25,680.
VN-Index closed at 1,385 (+8.2% YTD). Key drivers: manufacturing exports,
FDI inflows ($12.5B YTD), and domestic consumption recovery.
Risk factors: global trade tensions, energy prices.
            """,
            "source": "reports/vietnam_macro_Q3_2026.md",
            "title": "Vietnam Macro Q3 2026",
        },
    ]

    # Pipeline
    embeddings = create_embeddings()
    chunks = chunk_documents(sample_docs)
    vectorstore = ingest_to_chroma(chunks, embeddings)

    # Queries
    queries = [
        "How to calculate WACC?",
        "HPG earnings and revenue growth",
        "Vietnam GDP growth rate 2026",
    ]

    for q in queries:
        query_vectorstore(vectorstore, q)

    return vectorstore


# ── Cleanup ───────────────────────────────────────────────────────────
def cleanup():
    """Remove test ChromaDB directory."""
    import shutil

    if Path(CHROMA_DIR).exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"\n🗑️  Cleaned up {CHROMA_DIR}")


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Gemini Embedding 2 — LangChain + ChromaDB RAG Pipeline")
    print("=" * 60)

    try:
        demo_rag_pipeline()
    finally:
        # Uncomment to auto-cleanup test data:
        # cleanup()
        pass

    print("\n✅ RAG pipeline demo completed!")
