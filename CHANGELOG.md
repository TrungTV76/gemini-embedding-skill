# Changelog — Gemini Embedding Expert Skill

---

## [2026-04-02] v1.0.0 — Initial Release

### ✨ Features

- **SKILL.md** — Full guide: model comparison, API examples, workflow
- **examples/1_text_embedding_basic.py** — Text embedding với GenAI SDK
- **examples/2_task_instructions.py** — v2 task prefix format (search, QA, classification)
- **examples/3_multimodal_embedding.py** — Image, audio, video, PDF embedding
- **examples/4_semantic_similarity.py** — Cosine similarity + MRL dimensions (768/1536/3072)
- **examples/5_langchain_chromadb_integration.py** — LangChain + ChromaDB RAG pipeline

### 📋 Model Details

| Property | Value |
|----------|-------|
| Model ID | `gemini-embedding-2-preview` |
| Multimodal | Text, Image, Audio, Video, PDF |
| Dimensions | 128–3,072 (default: 3,072) |
| Token limit | 8,192 |
| Task types | search result, QA, classification, clustering, fact checking, code retrieval |
| Status | Preview |
| Pricing | Free tier available |

### 🔗 Integration Points

- **daily-macro-briefing v8.1** — Semantic news deduplication + cross-day fact retrieval
- **financial-modeling** — RAG cho financial reports
- **agentic-analytics** — Multimodal chart embedding
