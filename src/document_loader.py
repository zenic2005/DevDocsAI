import json
import requests
import time

from pathlib import Path
from bs4 import BeautifulSoup
from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parents[1]

URLS_PATH = BASE_DIR / "data" / "urls.json"


def load_urls():

    with open(URLS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_documents():

    urls = load_urls()
    documents = []

    for item in urls:

        try:

            response = requests.get(
                item["url"],
                timeout=30
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            article = (
                soup.find("article")
                or soup.find("main")
            )

            if article is None:
                print(f"Content not found: {item['url']}")
                continue

            for tag in article.find_all(
                ["script", "style", "nav", "footer"]
            ):
                tag.decompose()

            text = article.get_text(
                separator="\n",
                strip=True
            )

            if not text.strip():
                continue

            document = Document(
                page_content=text,
                metadata={
                    "library": item["library"],
                    "title": item["title"],
                    "source": item["url"]
                }
            )

            documents.append(document)

            print(f"Loaded: {item['title']}")

        except requests.RequestException as error:

            print(f"Failed: {item['url']}")
            print(error)

        finally:
            time.sleep(1)

    return documents


if __name__ == "__main__":

    documents = load_documents()

    print(f"\nTotal documents: {len(documents)}")

    if documents:

        print("\nSample document:")
        print(documents[0].page_content[:1000])

        print("\nMetadata:")
        print(documents[0].metadata)