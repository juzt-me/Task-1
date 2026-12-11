import os
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ── 1. PDF Loading ────────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        return "\n".join(page.extract_text() or "" for page in reader.pages)


# ── 2. Chunking ───────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + chunk_size]))
        i += chunk_size - overlap
    return chunks


# ── 3. Embedding ──────────────────────────────────────────────────────────────

def embed(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    return model.encode(texts, show_progress_bar=False)


# ── 4. Retrieval (cosine similarity) ─────────────────────────────────────────

def retrieve(query: str, chunks: list[str], chunk_embeddings: np.ndarray,
             model: SentenceTransformer, top_k: int = 5) -> list[str]:
    query_emb = model.encode([query])
    scores = cosine_similarity(query_emb, chunk_embeddings)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


# ── 5. Generation ─────────────────────────────────────────────────────────────

def generate(query: str, context_chunks: list[str]) -> str:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    llm = genai.GenerativeModel("gemini-1.5-flash")
    context = "\n\n".join(context_chunks)
    prompt = (
        f"Answer the question using only the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )
    return llm.generate_content(prompt).text


# ── 6. Pipeline ───────────────────────────────────────────────────────────────

def build_pipeline(pdf_path: str):
    print("Loading PDF...")
    text = load_pdf(pdf_path)

    print("Chunking text...")
    chunks = chunk_text(text)

    print(f"Embedding {len(chunks)} chunks...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embed(chunks, embed_model)

    return chunks, embeddings, embed_model


def ask(query: str, chunks, embeddings, embed_model, top_k: int = 5) -> str:
    context = retrieve(query, chunks, embeddings, embed_model, top_k)
    return generate(query, context)


# ── 7. Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"
    chunks, embeddings, embed_model = build_pipeline(pdf_path)

    print("\nRAG Pipeline ready. Type 'exit' to quit.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() == "exit":
            break
        answer = ask(query, chunks, embeddings, embed_model)
        print(f"\nAnswer: {answer}\n")
  