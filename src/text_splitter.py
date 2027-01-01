from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_documents
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    documents = load_documents()

    chunks = split_documents(documents)

    print(f"Total Documents: {len(documents)}")
    print(f"Total Chunks: {len(chunks)}")

    if chunks:

        print("\nSample Chunk:")
        print(chunks[0].page_content)

        print("\nChunk Metadata:")
        print(chunks[0].metadata)

        print("\nChunk Length:")
        print(len(chunks[0].page_content))