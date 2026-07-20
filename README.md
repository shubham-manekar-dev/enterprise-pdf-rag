# Enterprise PDF RAG

A progressively developed enterprise knowledge assistant.

## Current version

`v0.3-local-llm-rag`

## Current capabilities

- Terminal-based question answering
- Local semantic embeddings
- Semantic policy retrieval
- Local LLM generation through Ollama
- Strict grounded prompt
- Source display
- Similarity score
- Unsupported-question refusal
- Extractive fallback when Ollama is unavailable
- Automated unit tests
- No paid API requirement

## Technology

- Python
- Sentence Transformers
- `all-MiniLM-L6-v2`
- Ollama
- `gemma3:1b`
- pytest

## Setup

Create and activate the virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1