# Enterprise PDF RAG

A progressively developed enterprise knowledge assistant.

## Current version

`v0.1-mini-retriever`

The current application:

- Uses five hardcoded enterprise policies
- Accepts questions from the terminal
- Retrieves the most relevant policy
- Returns a grounded extractive answer
- Displays the source and confidence score
- Refuses unsupported questions
- Includes automated tests

## Requirements

- Python 3.10 or newer
- Visual Studio Code
- Git

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# enterprise-pdf-rag
Scalable enterprise RAG system featuring advanced PDF layout parsing, multi-vector retrieval, and secure LLM orchestration for complex corporate documents.
