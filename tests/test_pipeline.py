import numpy as np
import pytest
from rag_pipeline import chunk_text, embed, retrieve
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer("all-MiniLM-L6-v2")
SAMPLE_TEXT = " ".join(["word"] * 1200)


def test_chunk_text_basic():
    chunks = chunk_text(SAMPLE_TEXT, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_overlap():
    chunks = chunk_text(SAMPLE_TEXT, chunk_size=500, overlap=50)
    # each chunk should have at most 500 words
    assert all(len(c.split()) <= 500 for c in chunks)


def test_embed_shape():
    chunks = ["hello world", "RAG pipeline test"]
    embeddings = embed(chunks, MODEL)
    assert embeddings.shape == (2, 384)


def test_retrieve_returns_top_k():
    chunks = ["cats are animals", "dogs are pets", "python is a language", "RAG uses embeddings"]
    embeddings = embed(chunks, MODEL)
    results = retrieve("what is RAG?", chunks, embeddings, MODEL, top_k=2)
    assert len(results) == 2
    assert all(r in chunks for r in results)


def test_retrieve_relevance():
    chunks = ["the sky is blue", "RAG retrieves relevant chunks using embeddings", "pizza is delicious"]
    embeddings = embed(chunks, MODEL)
    results = retrieve("how does RAG work?", chunks, embeddings, MODEL, top_k=1)
    assert results[0] == "RAG retrieves relevant chunks using embeddings"
