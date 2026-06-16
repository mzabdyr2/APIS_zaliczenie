"""
config.py — jedno miejsce ze wszystkimi ustawieniami aplikacji.

Dzięki temu, jeśli chcesz coś zmienić (np. nazwę modelu w Ollamie),
robisz to tylko tutaj, a nie w kilku plikach naraz.
"""

import os

from dotenv import load_dotenv

# Wczytuje zmienne z pliku .env (jeśli istnieje), np. klucz do SerpAPI.
load_dotenv()


# ----------------------------------------------------------------------------
# MODEL JĘZYKOWY (Ollama)
# ----------------------------------------------------------------------------
# Adres lokalnego serwera Ollama. Po instalacji Ollamy działa on domyślnie
# pod tym adresem. Jeśli odpalasz Ollamę gdzie indziej — zmień tutaj.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Nazwa modelu językowego. Masz lokalnie llama3.2:latest, więc używamy jej.
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:latest")

# "Temperatura" steruje kreatywnością odpowiedzi (0 = przewidywalnie,
# 1 = bardziej twórczo). Dla porad pielęgnacyjnych chcemy raczej fakty.
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))


# ----------------------------------------------------------------------------
# MODEL CLIP (rozpoznawanie roślin ze zdjęcia)
# ----------------------------------------------------------------------------
# Wersja modelu CLIP z biblioteki HuggingFace. ViT-B/32 to dobry kompromis
# między jakością a szybkością i działa również na samym procesorze (CPU).
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")


# ----------------------------------------------------------------------------
# MODEL EMBEDDINGÓW (RAG)
# ----------------------------------------------------------------------------
# Model do zamiany tekstu na wektory liczbowe (embeddingi).
# Wybieramy model WIELOJĘZYCZNY, bo użytkownik pyta po polsku, a artykuły
# o pielęgnacji są zwykle po angielsku. Model wielojęzyczny rozumie oba
# języki i potrafi dopasować polskie pytanie do angielskiego fragmentu.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)


# ----------------------------------------------------------------------------
# WYSZUKIWANIE W INTERNECIE
# ----------------------------------------------------------------------------
# Klucz do SerpAPI (opcjonalny). Jeśli go nie podasz, aplikacja użyje
# darmowego wyszukiwania przez DuckDuckGo.
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")

# Ile artykułów pobrać z wyszukiwarki.
SEARCH_NUM_RESULTS = int(os.getenv("SEARCH_NUM_RESULTS", "5"))


# ----------------------------------------------------------------------------
# USTAWIENIA RAG (dzielenie tekstu na fragmenty)
# ----------------------------------------------------------------------------
# Długość pojedynczego fragmentu (w znakach) i zakładka między fragmentami.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Ile najtrafniejszych fragmentów dołączyć do kontekstu modelu.
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
