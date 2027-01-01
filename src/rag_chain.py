from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from src.retriever import get_retriever
from src.prompts import prompt

from config import LLM_MODEL


# Initialize LLM
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)


# Create generation chain
generation_chain = (
    prompt
    | llm
    | StrOutputParser()
)


# Convert retrieved documents into context
def format_docs(documents):

    formatted_docs = []

    for doc in documents:

        formatted_docs.append(
            f"Title: {doc.metadata.get('title', 'Unknown')}\n"
            f"Source: {doc.metadata.get('source', 'Unknown')}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(formatted_docs)


# Extract unique source URLs
def extract_sources(documents):

    sources = []

    for doc in documents:

        source = {
            "title": doc.metadata.get("title", "Unknown"),
            "url": doc.metadata.get("source", "")
        }

        if source["url"] and source not in sources:

            sources.append(source)

    return sources


# Main RAG function
def answer_question(question, library="FastAPI"):

    question = question.strip()

    if not question:

        return {
            "answer": "Please enter a valid question.",
            "sources": []
        }

    # Step 1: Initialize retriever
    retriever = get_retriever(library)

    # Step 2: Retrieve documents
    documents = retriever.invoke(question)

    if not documents:

        return {
            "answer": (
                "Information not available in the "
                "indexed documentation."
            ),
            "sources": []
        }

    # Step 3: Format context
    context = format_docs(documents)

    # Step 4: Generate response
    answer = generation_chain.invoke({

        "library": library or "All libraries",
        "context": context,
        "question": question

    })

    # Step 5: Extract sources
    sources = extract_sources(documents)

    # Step 6: Return final response
    return {

        "answer": answer,
        "sources": sources

    }


if __name__ == "__main__":

    print("=" * 50)
    print("DevDocs AI - Documentation Assistant")
    print("Type 'exit' to stop.")
    print("=" * 50)

    while True:

        question = input("\nEnter your question: ")

        if question.lower().strip() == "exit":
            break

        try:

            result = answer_question(
                question,
                library="FastAPI"
            )

            print("\nAnswer:")
            print(result["answer"])

            print("\nRetrieved Sources:")

            for source in result["sources"]:

                print(f"- {source['title']}")
                print(f"  {source['url']}")

        except Exception as error:

            print(f"Error: {error}")
            