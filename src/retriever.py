from src.vector_store import load_vector_store
from config import TOP_K


def get_retriever(library=None):

    vector_store = load_vector_store()

    search_kwargs = {
        "k": TOP_K
    }

    if library:

        search_kwargs["filter"] = {
            "library": library
        }

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs
    )

    return retriever


if __name__ == "__main__":

    retriever = get_retriever("FastAPI")

    question = "How do I create a GET endpoint?"

    documents = retriever.invoke(question)

    print(f"Retrieved documents: {len(documents)}")

    for i, doc in enumerate(documents, start=1):

        print(f"\nDocument {i}")
        print("-" * 50)

        print(doc.page_content)

        print("\nMetadata:")
        print(doc.metadata)