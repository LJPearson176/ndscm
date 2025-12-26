from src.intelligence import GDELTClient, ArxivClient, SemanticScholarClient
import logging

logging.basicConfig(level=logging.INFO)

def test_gdelt():
    print("Testing GDELT...")
    client = GDELTClient()
    news = client.fetch_news("economy")
    print(f"GDELT returned {len(news)} items.")
    for n in news[:1]:
        print(f" - {n['title']} ({n['source']})")

def test_arxiv():
    print("\nTesting Arxiv...")
    client = ArxivClient()
    news = client.fetch_news("causal inference")
    print(f"Arxiv returned {len(news)} items.")
    for n in news[:1]:
        print(f" - {n['title']} ({n['source']})")

def test_scholar():
    print("\nTesting Semantic Scholar...")
    client = SemanticScholarClient()
    news = client.fetch_news("neural ode")
    print(f"Scholar returned {len(news)} items.")
    for n in news[:1]:
        print(f" - {n['title']} ({n['source']})")

if __name__ == "__main__":
    test_gdelt()
    test_arxiv()
    test_scholar()
