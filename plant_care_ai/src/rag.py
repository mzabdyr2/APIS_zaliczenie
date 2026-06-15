"""
rag.py — system RAG (Retrieval-Augmented Generation).

PO CO TO JEST?
Model językowy (llama3.2) nie zna szczegółów o każdej roślinie i może
"zmyślać". RAG rozwiązuje to tak:
1. Bierzemy artykuły z internetu (z modułu web_search).
2. Tniemy je na małe fragmenty ("chunki").
3. Każdy fragment zamieniamy na wektor liczb (embedding) — tak, by podobne
   znaczeniowo fragmenty miały podobne wektory.
4. Wkładamy wektory do "bazy wektorowej" (FAISS) — szybkiej wyszukiwarki.
5. Gdy użytkownik zada pytanie, zamieniamy je też na wektor i wyciągamy
   z bazy NAJBARDZIEJ PASUJĄCE fragmenty.
6. Te fragmenty dajemy modelowi jako kontekst -> odpowiada na faktach.

"Retrieval" = wyszukiwanie fragmentów. "Augmented Generation" = generowanie
odpowiedzi wzbogacone o te fragmenty.
"""

from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, RAG_TOP_K


@lru_cache(maxsize=1)
def _load_embedder():
    """Wczytuje model do zamiany tekstu na wektory (tylko raz)."""
    return SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Dzieli długi tekst na mniejsze fragmenty z lekką "zakładką".

    Dlaczego zakładka (overlap)? Żeby zdanie przecięte na granicy dwóch
    fragmentów nie zgubiło sensu — kawałek kontekstu powtarza się w obu.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # przesuwamy się do przodu, ale cofamy o "overlap" znaków
        start += chunk_size - overlap
    return chunks


class VectorStore:
    """
    Prosta baza wektorowa oparta o FAISS.

    Trzyma fragmenty tekstu + ich wektory i potrafi szybko znaleźć
    fragmenty najbardziej podobne do zadanego pytania.
    """

    def __init__(self):
        self.embedder = _load_embedder()
        self.index = None          # indeks FAISS (wyszukiwarka wektorów)
        self.chunks = []           # teksty fragmentów
        self.metadata = []         # skąd pochodzi fragment (tytuł, url)

    def add_documents(self, documents):
        """
        Dodaje dokumenty do bazy.

        documents: lista {"title", "url", "text"} (z modułu web_search).
        """
        all_chunks = []
        all_meta = []
        for doc in documents:
            for chunk in chunk_text(doc["text"]):
                all_chunks.append(chunk)
                all_meta.append({"title": doc.get("title", ""), "url": doc.get("url", "")})

        if not all_chunks:
            return

        # Zamieniamy wszystkie fragmenty na wektory naraz (szybciej).
        embeddings = self.embedder.encode(
            all_chunks, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

        # Tworzymy indeks FAISS przy pierwszym użyciu.
        if self.index is None:
            dim = embeddings.shape[1]
            # IndexFlatIP = porównywanie przez iloczyn skalarny.
            # Po normalizacji wektorów odpowiada to podobieństwu kosinusowemu.
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(embeddings)
        self.chunks.extend(all_chunks)
        self.metadata.extend(all_meta)

    def search(self, query, top_k=RAG_TOP_K):
        """
        Znajduje fragmenty najbardziej pasujące do pytania.

        Zwraca listę {"text", "title", "url", "score"}.
        """
        if self.index is None or not self.chunks:
            return []

        query_vec = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

        top_k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(
                {
                    "text": self.chunks[idx],
                    "title": self.metadata[idx]["title"],
                    "url": self.metadata[idx]["url"],
                    "score": float(score),
                }
            )
        return results

    def is_empty(self):
        return self.index is None or len(self.chunks) == 0


def build_context(retrieved_chunks):
    """
    Skleja znalezione fragmenty w jeden tekst (kontekst dla modelu).

    Dodajemy numerację i źródła, żeby model mógł się na nie powołać.
    """
    if not retrieved_chunks:
        return ""

    parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("title") or chunk.get("url") or "źródło"
        parts.append(f"[Fragment {i}] (źródło: {source})\n{chunk['text']}")
    return "\n\n".join(parts)
