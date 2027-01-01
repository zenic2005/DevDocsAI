from src.document_loader import load_documents
from src.text_splitter import split_documents
from src.vector_store import create_vector_store


def build_index():

    print("Loading documents...")

    documents = load_documents()

    if not documents:
        raise ValueError("No documents were loaded.")

    print(f"Total documents: {len(documents)}")

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("\nCreating vector store...")

    create_vector_store(chunks)

    print("\nIndexing completed successfully!")


if __name__ == "__main__":

    build_index()