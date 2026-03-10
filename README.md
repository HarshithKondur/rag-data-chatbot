# RAG Data Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot that lets you upload documents and ask questions about them. Answers are grounded in your documents via semantic search and powered by Claude (claude-sonnet-4-6).

## Features

- **Multi-format upload** — PDF, TXT, and CSV files
- **Smart chunking** — Overlapping sliding-window chunking preserves context at boundaries
- **FAISS vector store** — Cosine-similarity search over all your documents
- **Sentence-transformers embeddings** — `all-MiniLM-L6-v2`, fast and accurate
- **Claude-powered answers** — Grounded responses that cite source documents
- **Source citations** — Expandable panel showing exactly which document section was used and its relevance score
- **Sample documents** — Three ready-to-use docs for instant testing

## Project Structure

```
rag-data-chatbot/
├── app.py                        # Streamlit UI
├── requirements.txt
├── README.md
├── utils/
│   ├── __init__.py
│   ├── document_processor.py    # Text extraction + chunking
│   ├── vector_store.py          # FAISS index wrapper
│   └── claude_client.py         # Anthropic API integration
└── sample_docs/
    ├── ai_overview.txt           # AI / ML concepts
    ├── python_guide.txt          # Python programming reference
    └── climate_data.csv          # Global climate statistics 1990-2024
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Tip:** Use a virtual environment to avoid conflicts.
> ```bash
> python -m venv .venv && source .venv/bin/activate
> pip install -r requirements.txt
> ```

### 2. Set your Anthropic API key

Either export it as an environment variable (recommended):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Or paste it into the sidebar when the app is running.

### 3. Launch the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

## Usage

1. **Load documents** — Upload your own PDF / TXT / CSV files via the sidebar, then click **Process**. Or click **Samples** to load the built-in sample documents instantly.
2. **Ask a question** — Type your question in the chat input at the bottom.
3. **Review the answer** — The answer appears in the chat. Click **Sources** to see the exact excerpts that informed the answer, along with document name, section number, and relevance score.

## How It Works

```
User uploads files
       │
       ▼
Text extraction (pypdf / plain text / pandas CSV)
       │
       ▼
Chunking (sliding window, ~500 chars, 100-char overlap)
       │
       ▼
Embedding (sentence-transformers: all-MiniLM-L6-v2)
       │
       ▼
FAISS IndexFlatIP (cosine similarity via L2-normalised vectors)
       │
   [Query time]
       │
       ▼
Query → embed → top-4 similarity search
       │
       ▼
Retrieved chunks + question → Claude claude-sonnet-4-6
       │
       ▼
Grounded answer + source citations → Streamlit UI
```

## Configuration

| Parameter | Default | Where |
|-----------|---------|-------|
| Embedding model | `all-MiniLM-L6-v2` | `utils/vector_store.py` |
| Claude model | `claude-sonnet-4-6` | `utils/claude_client.py` |
| Chunk size (chars) | `500` | `utils/document_processor.py` |
| Chunk overlap (chars) | `100` | `utils/document_processor.py` |
| Retrieved chunks per query | `4` | `app.py` |
| Max tokens (Claude) | `1024` | `utils/claude_client.py` |

## Sample Questions to Try

After loading the sample documents:

- "What is Retrieval-Augmented Generation and why is it useful?"
- "What are the three types of machine learning?"
- "What year had the highest global temperature anomaly?"
- "How do I handle exceptions in Python?"
- "What happened to Arctic sea ice extent between 1990 and 2024?"
- "What is the difference between supervised and unsupervised learning?"

## Requirements

- Python 3.9+
- Anthropic API key (get one at https://console.anthropic.com)
- ~1 GB disk space (PyTorch + sentence-transformers models are downloaded on first run)
