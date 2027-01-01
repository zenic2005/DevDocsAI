from langchain_ollama import OllamaEmbeddings

from config import EMBEDDING_MODEL


def get_embeddings():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    return embeddings


if __name__ == "__main__":

    embeddings = get_embeddings()

    sample_text = "FastAPI is a Python web framework."

    vector = embeddings.embed_query(sample_text)

    print("Embedding generated successfully!")

    print("\nEmbedding Dimensions:")
    print(len(vector))

    print("\nFirst 10 Embedding Values:")
    print(vector[:10])