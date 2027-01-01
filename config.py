from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

URLS_PATH = DATA_DIR / "urls.json"

VECTOR_STORE_PATH = BASE_DIR / "vector_store"

COLLECTION_NAME = "devdocs"

LLM_MODEL = "llama3.2:1b"

EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 150

TOP_K = 5