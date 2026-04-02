"""
Example 3: Multimodal Embedding with Gemini Embedding 2
========================================================
Embed images, audio, video, PDF, và kết hợp text+image.
⚠️ Chỉ `gemini-embedding-2-preview` hỗ trợ multimodal.

Requirements:
    pip install google-genai

Input Limits:
    - Text: ≤8,192 tokens
    - Images: ≤6 per request (PNG, JPEG)
    - Video: ≤120 seconds (MP4, MOV)
    - Audio: MP3, WAV (native, no transcription needed)
    - PDF: ≤6 pages
"""

from google import genai
from google.genai import types
from pathlib import Path

client = genai.Client()
MODEL = "gemini-embedding-2-preview"


# ── 1. Image Embedding ────────────────────────────────────────────────
def embed_image(image_path: str):
    """Embed a single image file."""
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime = "image/png" if image_path.endswith(".png") else "image/jpeg"

    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime)],
    )

    print(f"✅ Image embedding: {len(result.embeddings[0].values)} dims")
    return result.embeddings[0]


# ── 2. Audio Embedding ────────────────────────────────────────────────
def embed_audio(audio_path: str):
    """Embed an audio file (MP3, WAV). No transcription needed."""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    mime_map = {".mp3": "audio/mpeg", ".wav": "audio/wav"}
    suffix = Path(audio_path).suffix.lower()
    mime = mime_map.get(suffix, "audio/mpeg")

    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=audio_bytes, mime_type=mime)],
    )

    print(f"✅ Audio embedding: {len(result.embeddings[0].values)} dims")
    return result.embeddings[0]


# ── 3. Video Embedding ────────────────────────────────────────────────
def embed_video(video_path: str):
    """
    Embed a video file (≤120 seconds).
    For longer videos, chunk into overlapping segments.
    """
    with open(video_path, "rb") as f:
        video_bytes = f.read()

    mime_map = {".mp4": "video/mp4", ".mov": "video/quicktime"}
    suffix = Path(video_path).suffix.lower()
    mime = mime_map.get(suffix, "video/mp4")

    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=video_bytes, mime_type=mime)],
    )

    print(f"✅ Video embedding: {len(result.embeddings[0].values)} dims")
    return result.embeddings[0]


# ── 4. PDF Embedding ──────────────────────────────────────────────────
def embed_pdf(pdf_path: str):
    """Embed a PDF document (≤6 pages). Processes both text and visual content."""
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    result = client.models.embed_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
        ],
    )

    print(f"✅ PDF embedding: {len(result.embeddings[0].values)} dims")
    return result.embeddings[0]


# ── 5. Aggregated Embedding (Text + Image → 1 vector) ────────────────
def embed_text_and_image(text: str, image_path: str):
    """
    Combine text + image into ONE aggregated embedding.
    Use types.Content with multiple parts.
    """
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime = "image/png" if image_path.endswith(".png") else "image/jpeg"

    result = client.models.embed_content(
        model=MODEL,
        contents=[
            types.Content(
                parts=[
                    types.Part(text=text),
                    types.Part.from_bytes(data=image_bytes, mime_type=mime),
                ]
            )
        ],
    )

    # → Returns 1 aggregated embedding
    print(f"✅ Aggregated (text+image) embedding: {len(result.embeddings[0].values)} dims")
    return result.embeddings[0]


# ── 6. Separate Embeddings (Text + Image → 2 vectors) ────────────────
def embed_separately(text: str, image_path: str):
    """
    Create SEPARATE embeddings for text and image in one API call.
    Pass them as separate items in the contents list.
    """
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime = "image/png" if image_path.endswith(".png") else "image/jpeg"

    result = client.models.embed_content(
        model=MODEL,
        contents=[
            text,  # → embedding[0]
            types.Part.from_bytes(data=image_bytes, mime_type=mime),  # → embedding[1]
        ],
    )

    # → Returns 2 separate embeddings
    print(f"✅ Separate embeddings: {len(result.embeddings)} vectors")
    for i, emb in enumerate(result.embeddings):
        print(f"   [{i}] {len(emb.values)} dims")
    return result.embeddings


# ── 7. Cross-Modal Search (Text query → Image results) ───────────────
def cross_modal_search(query_text: str, image_paths: list[str]):
    """
    Search images using a text query.
    Both text and images are in the same embedding space.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    # Embed text query
    query_result = client.models.embed_content(model=MODEL, contents=query_text)
    query_vec = [query_result.embeddings[0].values]

    # Embed all images
    image_parts = []
    for path in image_paths:
        with open(path, "rb") as f:
            mime = "image/png" if path.endswith(".png") else "image/jpeg"
            image_parts.append(
                types.Part.from_bytes(data=f.read(), mime_type=mime)
            )

    image_result = client.models.embed_content(model=MODEL, contents=image_parts)
    image_vecs = [e.values for e in image_result.embeddings]

    # Rank by similarity
    similarities = cosine_similarity(query_vec, image_vecs)[0]
    ranked = sorted(
        zip(image_paths, similarities), key=lambda x: x[1], reverse=True
    )

    print(f"\n🔍 Cross-modal search: '{query_text}'")
    for path, sim in ranked:
        print(f"   {sim:.4f} → {Path(path).name}")

    return ranked


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Gemini Embedding 2 — Multimodal Embedding")
    print("=" * 60)

    # NOTE: Replace with actual file paths to run
    print("\n⚠️  Replace file paths in this script with your actual files.")
    print("   Supported formats:")
    print("   - Images: PNG, JPEG (≤6 per request)")
    print("   - Audio: MP3, WAV")
    print("   - Video: MP4, MOV (≤120s)")
    print("   - PDF: ≤6 pages")
    print("   - Text: ≤8,192 tokens")

    # Example (uncomment with real files):
    # embed_image("chart.png")
    # embed_audio("earnings_call.mp3")
    # embed_pdf("annual_report.pdf")
    # embed_text_and_image("Financial chart Q3 2026", "chart.png")
    # cross_modal_search("financial chart", ["chart1.png", "chart2.png"])
