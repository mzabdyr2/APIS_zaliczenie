"""
web_search.py — wyszukiwanie i pobieranie artykułów o pielęgnacji roślin.

CO ROBI TEN MODUŁ:
1. Tworzy zapytanie typu "how to take care of monstera plant".
2. Pyta wyszukiwarkę o kilka najlepszych artykułów.
   - Jeśli masz klucz SerpAPI -> używa Google przez SerpAPI.
   - Jeśli NIE masz klucza -> używa darmowego DuckDuckGo.
3. Wchodzi na te strony i wyciąga z nich czysty tekst (bez menu, reklam itp.).

Te teksty trafią potem do modułu RAG jako "wiedza", z której korzysta chatbot.
"""

import re

import requests
from bs4 import BeautifulSoup

from config import SEARCH_NUM_RESULTS, SERPAPI_KEY

# Udajemy zwykłą przeglądarkę, żeby strony nas nie blokowały.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def build_query(plant_name):
    """Buduje zapytanie do wyszukiwarki na podstawie nazwy rośliny."""
    return f"how to take care of {plant_name} plant watering light"


def _search_serpapi(query, num_results):
    """Wyszukiwanie przez SerpAPI (Google). Wymaga klucza API."""
    from serpapi import GoogleSearch

    search = GoogleSearch(
        {
            "q": query,
            "num": num_results,
            "api_key": SERPAPI_KEY,
            "hl": "en",
        }
    )
    data = search.get_dict()
    results = []
    for item in data.get("organic_results", [])[:num_results]:
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
        )
    return results


def _search_duckduckgo(query, num_results):
    """Darmowe wyszukiwanie przez DuckDuckGo (nie wymaga klucza)."""
    from ddgs import DDGS

    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=num_results):
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", ""),
                }
            )
    return results


def search_web(query, num_results=SEARCH_NUM_RESULTS):
    """
    Wyszukuje artykuły. Automatycznie wybiera SerpAPI lub DuckDuckGo.

    Zwraca listę słowników: {"title", "url", "snippet"}.
    """
    if SERPAPI_KEY:
        try:
            return _search_serpapi(query, num_results)
        except Exception as exc:  # gdyby SerpAPI zawiodło, próbujemy DuckDuckGo
            print(f"[web_search] SerpAPI nie zadziałało ({exc}), używam DuckDuckGo.")
    return _search_duckduckgo(query, num_results)


def fetch_article_text(url, max_chars=5000):
    """
    Pobiera stronę i wyciąga z niej sam tekst (akapity).

    max_chars ogranicza długość, żeby nie wciągać gigantycznych stron.
    """
    try:
        response = requests.get(url, headers=_HEADERS, timeout=10)
        response.raise_for_status()
    except Exception as exc:
        print(f"[web_search] Nie udało się pobrać {url}: {exc}")
        return ""

    soup = BeautifulSoup(response.text, "html.parser")

    # Usuwamy elementy, które nie są treścią (skrypty, style, nawigacja...).
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    # Bierzemy tekst z akapitów <p> — tam zwykle jest właściwa treść.
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = "\n".join(paragraphs)

    # Czyścimy nadmiarowe białe znaki.
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text[:max_chars]


def gather_care_information(plant_name, num_results=SEARCH_NUM_RESULTS):
    """
    Główna funkcja: wyszukuje artykuły i pobiera ich treść.

    Zwraca listę dokumentów: {"title", "url", "text"}.
    To jest "surowa wiedza", którą potem przetwarza moduł RAG.
    """
    query = build_query(plant_name)
    search_results = search_web(query, num_results)

    documents = []
    for result in search_results:
        url = result.get("url", "")
        if not url:
            continue
        text = fetch_article_text(url)
        # Jeśli nie udało się pobrać treści, używamy choć fragmentu (snippet).
        if len(text) < 200:
            text = result.get("snippet", "")
        if text:
            documents.append(
                {
                    "title": result.get("title", url),
                    "url": url,
                    "text": text,
                }
            )
    return documents
