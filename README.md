# DevDocs AI

### Intelligent Developer Documentation Assistant

DevDocs AI is a Retrieval-Augmented Generation (RAG) application designed to help software developers retrieve relevant information from official technical documentation and generate contextual explanations and code examples.

## Problem Statement

Developers often spend considerable time searching through extensive technical documentation to understand APIs, functions, implementation methods and error messages.

DevDocs AI aims to simplify this process through intelligent semantic retrieval and context-aware question answering.

## Planned Features

- Automated web documentation loading
- Semantic document retrieval
- Library-specific metadata filtering
- Persistent vector database
- Technical question answering
- Code example generation
- Documentation source citations
- Interactive Streamlit interface
- RAG evaluation and testing

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Framework | LangChain |
| LLM | Ollama |
| Embeddings | Nomic Embed Text |
| Vector Database | ChromaDB |
| Web Processing | Requests, BeautifulSoup |
| Frontend | Streamlit |
| Testing | Pytest |

## RAG Pipeline

Documentation URLs → Web Loading → Text Splitting → Embeddings → ChromaDB → Semantic Retrieval → LLM → Answer with Source Citations

## Supported Documentation

- FastAPI — Initial implementation
- Pandas — Planned
- Python — Planned
- Streamlit — Planned

## Installation

1. Clone the repository.
2. Create a Python virtual environment.
3. Install dependencies using requirements.txt.
4. Install Ollama and download the required models.
5. Build the documentation index.
6. Launch the Streamlit application.

## Example Questions

- How do I create a GET endpoint in FastAPI?
- What is dependency injection?
- How do I handle HTTP exceptions?
- What is the difference between path and query parameters?
- How do I configure CORS?

## Evaluation

The application will be evaluated using retrieval relevance, answer correctness, citation accuracy and response latency.

## Future Enhancements

- Hybrid search
- BM25 retrieval
- Reranking
- Conversational RAG
- Automatic documentation updates
- FastAPI backend
- Docker deployment

## Project Status

Under Development

## Author

Zenic Tandel