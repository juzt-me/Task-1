# RAG Pipeline — PDF Knowledge Base with Cosine Similarity

End-to-end Retrieval-Augmented Generation (RAG) pipeline that ingests a PDF, retrieves relevant chunks via cosine similarity, and generates answers using Google Gemini.

## Architecture

```
PDF → Text Extraction → Chunking → Embedding (MiniLM)
                                        ↓
Query → Embedding → Cosine Similarity → Top-K Chunks → Gemini → Answer
```

## Setup

```bash
git clone <your-repo-url>
cd rag-pipeline

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

Get a free Gemini API key at https://aistudio.google.com/app/apikey

## Usage

### Python script
```bash
python rag_pipeline.py path/to/your.pdf
```

### Jupyter Notebook
```bash
jupyter notebook rag_pipeline.ipynb
```
Update `PDF_PATH` in the config cell, then run all cells.

## Stack

| Component  | Library                  |
|------------|--------------------------|
| PDF parsing | PyPDF2                  |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Retrieval  | scikit-learn cosine_similarity |
| Generation | Google Gemini 1.5 Flash  |
