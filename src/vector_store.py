from langchain_chroma import Chroma

from src.embeddings import get_embeddings
from config import VECTOR_STORE_PATH, COLLECTION_NAME


def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No document chunks available.")

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_STORE_PATH)
    )

    # Clear the previous index before rebuilding
    vector_store.reset_collection()

    # Generate embeddings and store documents
    vector_store.add_documents(documents=chunks)

    print("Vector store created successfully!")

    return vector_store


def load_vector_store():

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_STORE_PATH)
    )

    if not vector_store.get(limit=1)["ids"]:
        raise ValueError(
            "Vector store is empty. Run build_index.py first."
        )

    return vector_store