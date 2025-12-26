import requests
import json
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from duckduckgo_search import DDGS
from gdeltdoc import GdeltDoc, Filters
import arxiv
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewsProvider(ABC):
    """Abstract Base Class for News Sources."""
    @abstractmethod
    def fetch_news(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        """Returns list of dicts with 'title', 'snippet', 'source', 'url'."""
        pass

class SerperClient(NewsProvider):
    """
    Client for Serper.dev (Google News API wrapper).
    """
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.url = "https://google.serper.dev/news"

    def fetch_news(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        payload = json.dumps({
            "q": query,
            "num": num_results
        })
        headers = {
            'X-API-KEY': self.api_key,
            'Content-Type': 'application/json'
        }
        
        try:
            response = requests.post(self.url, headers=headers, data=payload)
            response.raise_for_status()
            results = response.json().get("news", [])
            
            output = []
            for item in results:
                output.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "source": item.get("source", ""),
                    "url": item.get("link", "")
                })
            return output
        except Exception as e:
            logger.error(f"Serper API Error: {e}")
            return []

class JinaClient:
    """
    Client for Jina AI Reader (URL -> Content).
    Not a search provider, but a content fetcher.
    """
    @staticmethod
    def fetch_content(url: str) -> str:
        """Uses Jina Reader to get clean markdown content."""
        jina_url = f"https://r.jina.ai/{url}"
        try:
            response = requests.get(jina_url)
            if response.status_code == 200:
                return response.text
            else:
                return f"Error fetching content: {response.status_code}"
        except Exception as e:
            logger.error(f"Jina API Error: {e}")
            return ""

class WikiClient(NewsProvider):
    """
    Client for Wikipedia API.
    """
    def fetch_news(self, query: str, num_results: int = 3) -> List[Dict[str, str]]:
        # Uses standard MediaWiki API
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": num_results
        }
        headers = {'User-Agent': 'NDSCM-Agent/1.0 (internal research project)'}
        try:
            response = requests.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            search_results = data.get("query", {}).get("search", [])
            
            output = []
            for item in search_results:
                title = item.get("title")
                snippet = item.get("snippet").replace('<span class="searchmatch">', '').replace('</span>', '')
                output.append({
                    "title": title,
                    "snippet": snippet,
                    "source": "Wikipedia",
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                })
            return output
        except Exception as e:
            logger.error(f"Wiki API Error: {e}")
            return []

class DDGClient(NewsProvider):
    """
    Client for DuckDuckGo Search.
    """
    def fetch_news(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.news(query, max_results=20))  # Increased from 10
                
            output = []
            for item in results:
                output.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("body", ""), # DDG uses 'body'
                    "source": item.get("source", "DuckDuckGo"),
                    "url": item.get("url", "")
                })
            return output
        except Exception as e:
            logger.error(f"DDG API Error: {e}")
            return []

class NewsAggregator:
    """
    Aggregates news from multiple providers.
    """
    def __init__(self, providers: List[NewsProvider]):
        self.providers = providers
        
    def get_aggregated_news(self, query: str) -> str:
        all_news = []
        for provider in self.providers:
            news = provider.fetch_news(query)
            all_news.extend(news)
            
        # Deduplicate by Title (simple logic)
        seen = set()
        unique_news = []
        for item in all_news:
            if item["title"] not in seen:
                seen.add(item["title"])
                unique_news.append(item)
                
        # Format as text blob for LLM
        text_blob = ""
        for item in unique_news[:5]: # Top 5
            text_blob += f"Title: {item['title']}\nSource: {item['source']}\nSnippet: {item['snippet']}\n---\n"
            
        return text_blob

class GDELTClient(NewsProvider):
    """
    Client for GDELT Doc API (Global Events).
    Focuses on 24-48h temporal relevance.
    """
    def __init__(self):
        self.gd = GdeltDoc()

    def fetch_news(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        try:
            # GDELT specific query logic
            filters = Filters(
                keyword=query,
                timespan="24h",
                num_records=num_results,
                domain_exact="bbc.com,reuters.com,bloomberg.com,aljazeera.com" # Trusted sources
            )
            # Fallback if trusted domains yield nothing
            try:
                articles = self.gd.article_search(filters)
            except Exception:
                articles = None

            if articles is None or articles.empty:
                # Relax date/domain
                filters = Filters(keyword=query, timespan="24h", num_records=num_results)
                articles = self.gd.article_search(filters)

            if articles is None or articles.empty:
                return []

            output = []
            for _, row in articles.iterrows():
                output.append({
                    "title": row.get('title', 'Unknown Title'),
                    "snippet": f"Global Event reported by {row.get('domain', 'GDELT')}. Date: {row.get('seendate', 'Recent')}",
                    "source": "GDELT",
                    "url": row.get('url', '')
                })
            return output
        except Exception as e:
            logger.error(f"GDELT API Error: {e}")
            return []

class ArxivClient(NewsProvider):
    """
    Client for Arxiv (Technical Research).
    Sorts by SubmittedDate (Recency).
    """
    def fetch_news(self, query: str, num_results: int = 3) -> List[Dict[str, str]]:
        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=10,  # Increased from 3
                sort_by=arxiv.SortCriterion.SubmittedDate
            )
            
            output = []
            for result in client.results(search):
                output.append({
                    "title": result.title,
                    "snippet": result.summary[:300] + "...", # Truncate abstract
                    "source": "Arxiv",
                    "url": result.entry_id
                })
            return output
        except Exception as e:
            logger.error(f"Arxiv API Error: {e}")
            return []

class SemanticScholarClient(NewsProvider):
    """
    Client for Semantic Scholar (Academic Papers).
    """
    def fetch_news(self, query: str, num_results: int = 3) -> List[Dict[str, str]]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": 5,  # Increased from 3
            "fields": "title,abstract,url,year,venue"
        }
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            output = []
            for item in data.get('data', []):
                snippet = item.get('abstract')
                if not snippet: snippet = f"Published in {item.get('venue', 'Unknown')} ({item.get('year', 'N/A')})"
                
                output.append({
                    "title": item.get('title'),
                    "snippet": snippet[:300] + "..." if snippet else "",
                    "source": "Semantic Scholar",
                    "url": item.get('url', '')
                })
            return output
        except Exception as e:
            logger.error(f"Semantic Scholar API Error: {e}")
            return []
