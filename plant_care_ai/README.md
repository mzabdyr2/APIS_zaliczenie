# 🌿 Asystent Pielęgnacji Roślin Domowych (projekt APIS 2026)

Aplikacja AI, która **rozpoznaje roślinę ze zdjęcia** i **doradza, jak o nią dbać**.
Łączy cztery techniki sztucznej inteligencji:

1. **CLIP** — rozpoznaje gatunek rośliny ze zdjęcia.
2. **Wyszukiwanie w internecie** — znajduje artykuły o pielęgnacji.
3. **RAG** — wybiera z artykułów najtrafniejsze fragmenty jako kontekst.
4. **Model językowy `llama3.2`** (lokalnie przez Ollamę) — rozmawia z użytkownikiem.

Całość spina **agent AI**, który sam decyduje, którego narzędzia użyć, a interfejs
graficzny (Streamlit) wygląda jak ChatGPT.

---

## 📁 Struktura projektu

```
plant_care_ai/
├── app.py                  # Interfejs graficzny (Streamlit)
├── config.py               # Wszystkie ustawienia w jednym miejscu
├── requirements.txt        # Lista bibliotek do zainstalowania
├── .env.example            # Wzór pliku z kluczami (opcjonalne)
├── src/
│   ├── clip_identifier.py  # Rozpoznawanie roślin (CLIP)
│   ├── plant_labels.py     # Lista roślin + prompty dla CLIP
│   ├── web_search.py       # Wyszukiwanie i pobieranie artykułów
│   ├── rag.py              # Chunking, embeddingi, baza wektorowa (FAISS)
│   ├── llm.py              # Połączenie z modelem llama3.2 (Ollama)
│   ├── prompts.py          # Instrukcje (prompty) dla modelu
│   ├── agent.py            # Agent AI dobierający narzędzia
│   └── simple_pipeline.py  # Prosta wersja bez agenta
├── notebooks/              # Notebooki demonstracyjne (CLIP, RAG, Agent)
├── sample_images/          # Przykładowe zdjęcia roślin do testów
├── sprawozdanie/           # Sprawozdanie (dokumentacja projektu)
└── tests/                  # Proste testy
```

---

## 🚀 Jak uruchomić (krok po kroku)

### 1. Zainstaluj Ollamę i model językowy
Ollama uruchamia model językowy na Twoim komputerze.
- Pobierz Ollamę ze strony [ollama.com](https://ollama.com).
- Pobierz model (masz go już lokalnie, ale dla pewności):

```bash
ollama pull llama3.2
```

Upewnij się, że Ollama działa (zwykle startuje sama; w razie potrzeby: `ollama serve`).

### 2. Zainstaluj biblioteki Pythona
W katalogu `plant_care_ai`:

```bash
pip install -r requirements.txt
```

> Przy pierwszym uruchomieniu pobiorą się modele CLIP i embeddingów (kilkaset MB).

### 3. (Opcjonalnie) Skonfiguruj wyszukiwanie
Aplikacja domyślnie używa **darmowego DuckDuckGo** — nie musisz nic robić.
Jeśli chcesz użyć Google przez SerpAPI, skopiuj `.env.example` do `.env`
i wpisz swój klucz `SERPAPI_KEY`.

### 4. Uruchom aplikację

```bash
streamlit run app.py
```

Otworzy się przeglądarka. W panelu po lewej prześlij zdjęcie rośliny,
a w polu na dole zadaj pytanie, np. *"Jak często mam ją podlewać?"*.

---

## 🧪 Notebooki i testy

- Notebooki w `notebooks/` pokazują działanie każdego klocka osobno:
  `01_clip_rozpoznawanie.ipynb`, `02_rag_pipeline.ipynb`, `03_agent.ipynb`.
- Proste testy (bez internetu i dużych modeli):

```bash
python tests/test_basic.py
```

---

## 🔧 Najważniejsze ustawienia (`config.py`)

| Ustawienie | Domyślnie | Opis |
|------------|-----------|------|
| `LLM_MODEL` | `llama3.2:latest` | Model językowy w Ollamie |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Model rozpoznawania obrazu |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Model embeddingów (RAG) |
| `SERPAPI_KEY` | _(puste)_ | Klucz SerpAPI (opcjonalny) |

Wszystko można nadpisać zmiennymi środowiskowymi lub w pliku `.env`.

---

## ❓ Najczęstsze problemy

- **"Ollama niedostępna"** — uruchom Ollamę (`ollama serve`) i sprawdź,
  czy masz model: `ollama list`.
- **Wolne pierwsze uruchomienie** — to normalne, pobierają się modele AI.
- **Brak wyników wyszukiwania** — niektóre strony blokują pobieranie; spróbuj
  ponownie lub użyj SerpAPI.
```
