---
name: Gemini Embedding Expert
description: Tạo embeddings cho text, images, video, audio, PDF bằng Gemini Embedding API — hỗ trợ multimodal, cross-modal search, MRL dimensions, task instructions.
version: 1.0.0
tags: [embeddings, multimodal, rag, semantic-search, vector-database, gemini]
---

# 🧬 Gemini Embedding Expert Skill

> **Gemini Embedding** = Google's embedding API cho text, image, video, audio, PDF → vector representations.
> Model mới nhất: `gemini-embedding-2-preview` — natively multimodal, 8K context, 3072 dims.
> Docs: [ai.google.dev/gemini-api/docs/embeddings](https://ai.google.dev/gemini-api/docs/embeddings)

---

## Khi nào sử dụng skill này

- Tạo vector embeddings cho RAG pipelines (Financial RAG, Daily News RAG)
- Semantic search: tìm kiếm theo ngữ nghĩa trong knowledge base
- Cross-modal search: tìm hình ảnh bằng text query hoặc ngược lại
- Classification, clustering, anomaly detection
- Embed PDF reports, audio, video cho multimodal RAG
- So sánh semantic similarity giữa các documents
- Chọn model, task type, dimensions phù hợp cho use case

---

## Skill files

```
gemini-embedding-skill/
├── SKILL.md                                    ← [ĐỌC TRƯỚC] File này
└── examples/
    ├── 1_text_embedding_basic.py              ← Text embedding cơ bản (GenAI SDK)
    ├── 2_task_instructions.py                 ← Task-specific prompting (v2)
    ├── 3_multimodal_embedding.py              ← Image, audio, video, PDF embedding
    ├── 4_semantic_similarity.py               ← Cosine similarity + dimensionality control
    └── 5_langchain_chromadb_integration.py    ← Tích hợp LangChain + ChromaDB cho RAG
```

---

## ⚠️ Critical Rules

1. **Model IDs chính xác:**
   ```
   gemini-embedding-2-preview   ← Multimodal (text, image, video, audio, PDF) — KHUYẾN NGHỊ
   gemini-embedding-001         ← Text-only, stable
   ```
   ⚠️ **KHÔNG tồn tại** model `gemini-embedding-002`. Đây là lỗi phổ biến.

2. **SDK chính thức: `google-genai`:**
   ```python
   from google import genai
   client = genai.Client()
   result = client.models.embed_content(model="gemini-embedding-2-preview", contents="...")
   ```
   - Nếu dùng LangChain: `langchain-google-genai` package với `GoogleGenerativeAIEmbeddings`.

3. **Embedding spaces KHÔNG tương thích giữa v1 và v2:**
   - Nếu upgrade từ `gemini-embedding-001` → `gemini-embedding-2-preview`, **PHẢI re-embed toàn bộ data**.
   - Không so sánh embeddings từ 2 model khác nhau.

4. **Task Instructions cho v2 (text-only tasks):**
   - v2 dùng **task prefix trong text** thay vì `task_type` enum.
   - Query: `task: search result | query: {content}`
   - Document: `title: {title} | text: {content}`
   - Chi tiết: xem mục [Task Instructions](#task-instructions-gemini-embedding-2).

5. **Dimensionality (MRL):**
   - Default: 3072 dimensions.
   - Khuyến nghị: **768**, **1536**, hoặc **3072**.
   - Chỉ 3072 đã normalized. Các dims khác **cần normalize thủ công**.

6. **Input Limits:**
   | Modality | Limit |
   |----------|-------|
   | Text | 8,192 tokens |
   | Images | ≤6 images/request (PNG, JPEG) |
   | Video | ≤120 seconds (MP4, MOV) |
   | Audio | Native (MP3, WAV) |
   | PDF | ≤6 pages |

---

## 📋 Workflow Guide

### 1. Text Embedding (Basic)
Tạo embeddings cho text đơn giản.
```python
from google import genai

client = genai.Client()
result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents="What is the meaning of life?"
)
print(result.embeddings[0].values[:5])  # First 5 dims
```

### 2. Batch Text Embedding
Embed nhiều text cùng lúc.
```python
result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=[
        "What is the meaning of life?",
        "How do I build a RAG pipeline?",
        "Explain DCF valuation model.",
    ]
)
for emb in result.embeddings:
    print(len(emb.values))  # 3072 each
```

### 3. Task Instructions (Gemini Embedding 2) {#task-instructions-gemini-embedding-2}

v2 dùng **text prefix** thay vì `task_type` enum. Rất quan trọng cho RAG/search quality.

#### Asymmetric Retrieval (Search, QA, Fact-checking, Code)
```python
# === QUERY side ===
def prepare_query(query, task="search result"):
    """
    task options: 'search result', 'question answering', 
                  'fact checking', 'code retrieval'
    """
    return f"task: {task} | query: {query}"

# === DOCUMENT side ===  
def prepare_document(content, title=None):
    if title is None:
        title = "none"
    return f"title: {title} | text: {content}"

# Embed query
query_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=prepare_query("How to calculate WACC?")
)

# Embed documents
doc_result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=[
        prepare_document("WACC = E/V × Re + D/V × Rd × (1-T)...", "WACC Formula"),
        prepare_document("DCF valuation uses future cash flows...", "DCF Overview"),
    ]
)
```

#### Symmetric Tasks (Classification, Clustering, Similarity)
```python
def prepare_symmetric(content, task="classification"):
    """task options: 'classification', 'clustering', 'sentence similarity'"""
    return f"task: {task} | query: {content}"

# Cả query và document đều dùng cùng format
texts = ["Banking sector report", "Technology sector update"]
result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=[prepare_symmetric(t, "clustering") for t in texts]
)
```

### 4. Multimodal Embedding
Embed image, audio, video, PDF trực tiếp.

```python
from google.genai import types

# === Image ===
with open("chart.png", "rb") as f:
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[types.Part.from_bytes(data=f.read(), mime_type="image/png")]
    )

# === Audio ===
with open("earnings_call.mp3", "rb") as f:
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[types.Part.from_bytes(data=f.read(), mime_type="audio/mpeg")]
    )

# === PDF ===
with open("annual_report.pdf", "rb") as f:
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[types.Part.from_bytes(data=f.read(), mime_type="application/pdf")]
    )

# === Video ===
with open("presentation.mp4", "rb") as f:
    result = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=[types.Part.from_bytes(data=f.read(), mime_type="video/mp4")]
    )
```

### 5. Aggregated Multimodal Embedding
Kết hợp text + image thành **1 embedding duy nhất**.
```python
with open("product.png", "rb") as f:
    image_bytes = f.read()

result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=[
        types.Content(parts=[
            types.Part(text="A luxury handbag with gold details"),
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        ])
    ]
)
# → 1 embedding vector (aggregated)
```

### 6. Custom Dimensions (Matryoshka)
Giảm dimensions để tiết kiệm storage.
```python
from google.genai import types

result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents="Financial analysis fundamentals",
    config=types.EmbedContentConfig(output_dimensionality=768)
)
print(len(result.embeddings[0].values))  # 768

# ⚠️ Normalize nếu dims ≠ 3072
import numpy as np
vec = np.array(result.embeddings[0].values)
vec_normed = vec / np.linalg.norm(vec)
```

### 7. Semantic Similarity
So sánh ngữ nghĩa giữa các text.
```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

texts = [
    "What is WACC?",
    "Weighted Average Cost of Capital explained",
    "How to bake a cake?"
]
result = client.models.embed_content(
    model="gemini-embedding-2-preview",
    contents=texts
)
matrix = cosine_similarity([e.values for e in result.embeddings])
# texts[0] vs texts[1] → ~0.9 (similar)
# texts[0] vs texts[2] → ~0.2 (different)
```

### 8. LangChain + ChromaDB Integration (RAG)
Dùng trong RAG pipeline hiện có.
```python
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2-preview",
    google_api_key="YOUR_API_KEY",
)

# Create vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="finance",
)

# Retrieval
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
results = retriever.invoke("What is the DCF valuation model?")
```

---

## 📊 Model Comparison

| Feature | `gemini-embedding-001` | `gemini-embedding-2-preview` |
|---------|----------------------|---------------------------|
| **Input** | Text only | Text, Image, Video, Audio, PDF |
| **Token limit** | 2,048 | 8,192 |
| **Default dims** | 3,072 | 3,072 |
| **MRL dims** | 128–3,072 | 128–3,072 |
| **Task type** | `task_type` enum | Text prefix format |
| **Cross-modal** | ❌ | ✅ |
| **Status** | Stable | Preview |
| **Pricing** | Free tier available | Free tier available |

---

## ⚠️ Common Mistakes to Avoid

1. **Dùng `gemini-embedding-002`** → Không tồn tại. Dùng `gemini-embedding-2-preview`
2. **Mix embeddings v1 và v2** → Embedding spaces khác nhau, phải re-embed toàn bộ
3. **Quên normalize khi dims < 3072** → Chỉ 3072 được normalize sẵn
4. **Dùng `task_type` enum cho v2** → v2 dùng text prefix format
5. **Dùng `genai.configure(api_key=...)` (legacy)** → Dùng `genai.Client()` với env var `GOOGLE_API_KEY`
6. **Embed video > 120s** → Cần chunk thành segments ≤120s
7. **Embed PDF > 6 pages** → Cần chunk thành segments ≤6 pages
8. **So sánh embeddings khác model** → Chỉ so sánh embeddings từ cùng 1 model

---

## Dependencies

```bash
pip install google-genai                      # Official Gemini SDK
pip install langchain-google-genai             # LangChain integration  
pip install langchain-chroma                   # ChromaDB vector store
pip install scikit-learn numpy                 # Similarity computation
```

## Tham khảo

- [Embeddings API Docs](https://ai.google.dev/gemini-api/docs/embeddings)
- [Gemini Embedding 2 Blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/)
- [Embeddings Quickstart Notebook](https://github.com/google-gemini/cookbook/blob/main/quickstarts/Embeddings.ipynb)
- [Document Search Tutorial](https://github.com/google-gemini/cookbook/blob/main/examples/Talk_to_documents_with_embeddings.ipynb)
- [ChromaDB Integration](https://docs.trychroma.com/integrations/embedding-models/google-gemini)
- [Batch Embedding API](https://ai.google.dev/gemini-api/docs/batch-api)
