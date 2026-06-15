# Sprawozdanie — Projekt zaliczeniowy APIS 2026

**Przedmiot:** Aktualne Problemy Informatyki Stosowanej — Geoinformatyka II st.
**Temat:** Aplikacja oparta o AI do identyfikacji i pielęgnacji roślin domowych
**Autor:** _[Imię Nazwisko — proszę uzupełnić]_

> Projekt zrealizowano w zakresie **na ocenę 5.0**: rozpoznawanie roślin (CLIP),
> wyszukiwanie informacji w internecie, system RAG, chatbot oparty o lokalny
> model językowy `llama3.2`, agent AI dobierający narzędzia oraz interfejs
> graficzny w Streamlit.

---

## 1. Architektura i pipeline

System składa się z kilku współpracujących komponentów. Każdy odpowiada za jedno
zadanie, dzięki czemu całość jest czytelna i łatwa w utrzymaniu.

| Komponent | Plik | Zadanie |
|-----------|------|---------|
| Rozpoznawanie obrazu (CLIP) | `src/clip_identifier.py` | Rozpoznaje gatunek rośliny ze zdjęcia |
| Lista roślin | `src/plant_labels.py` | Zbiór gatunków i promptów dla CLIP |
| Wyszukiwanie w internecie | `src/web_search.py` | Pobiera artykuły o pielęgnacji |
| RAG (baza wektorowa) | `src/rag.py` | Chunking, embeddingi, retrieval |
| Model językowy | `src/llm.py` | Komunikacja z lokalnym `llama3.2` (Ollama) |
| Prompty | `src/prompts.py` | Instrukcje systemowe dla modelu |
| Agent AI | `src/agent.py` | Decyduje, których narzędzi użyć |
| Prosty pipeline | `src/simple_pipeline.py` | Wersja bez agenta (sztywne kroki) |
| Interfejs graficzny | `app.py` | Aplikacja webowa (Streamlit) |
| Konfiguracja | `config.py` | Wszystkie ustawienia w jednym miejscu |

**Przepływ danych (wersja z agentem):**

```
Użytkownik (zdjęcie + pytanie)
        │
        ▼
   Interfejs (Streamlit, app.py)
        │
        ▼
   Agent AI (agent.py)  ── decyduje o krokach ──┐
        │                                       │
        ├─► [Narzędzie 1] CLIP  ────────────────┤  rozpoznanie gatunku
        ├─► [Narzędzie 2] Wyszukiwanie + RAG ───┤  zebranie wiedzy do bazy wektorowej
        ├─► [Narzędzie 3] Retrieval ────────────┤  wybór trafnych fragmentów
        │                                       │
        ▼                                       │
   Model językowy llama3.2 (Ollama) ◄───────────┘  generuje odpowiedź na faktach
        │
        ▼
   Odpowiedź dla użytkownika
```

Komponenty są od siebie odseparowane (każdy to osobny moduł z jasnym interfejsem
funkcji), więc można je rozwijać i testować niezależnie. Agent spina je w całość,
ale ich logika działa też samodzielnie (np. w prostym pipeline lub w notebookach).

---

## 2. CLIP — rozpoznawanie roślin ze zdjęcia

### Integracja z aplikacją
Wykorzystano model **`openai/clip-vit-base-patch32`** z biblioteki HuggingFace
`transformers`. Model wczytywany jest raz i przechowywany w pamięci (dekorator
`@lru_cache`), bo jego inicjalizacja trwa kilka sekund. Wybrano wariant ViT-B/32,
ponieważ jest to dobry kompromis między jakością a szybkością i **działa również
na samym procesorze (CPU)**, bez konieczności posiadania karty graficznej.

### Sposób wykorzystania (architektura rozwiązania)
CLIP odwzorowuje obrazy i teksty do **wspólnej przestrzeni wektorowej**. Działanie:

1. Przygotowujemy listę ~30 popularnych roślin domowych (`plant_labels.py`).
2. Dla każdej tworzymy **prompt** w formie zdania:
   `a photo of a {nazwa} houseplant` (np. *"a photo of a monstera houseplant"*).
   Taki szablon to prosty *prompt engineering* — model lepiej rozumie, że chodzi
   o zdjęcie rośliny doniczkowej, niż przy podaniu samej nazwy.
3. Zdjęcie użytkownika i wszystkie prompty trafiają do `CLIPProcessor`, a następnie
   do modelu, który zwraca **podobieństwa** obrazu do każdego opisu
   (`logits_per_image`).
4. Funkcją `softmax` zamieniamy podobieństwa na **prawdopodobieństwa** sumujące
   się do 100%.

### Proces wyboru klasy
Wybieramy opis o najwyższym prawdopodobieństwie — to nasza rozpoznana roślina.
Zwracamy też `top_k` alternatyw z ich pewnością, co pozwala pokazać użytkownikowi,
że model "waha się" między podobnymi gatunkami. Jest to klasyczna **klasyfikacja
zero-shot**: model rozpoznaje rośliny, choć nie był trenowany na naszej liście.

---

## 3. Chatbot — model językowy

### Wybór modelu i uzasadnienie
Wykorzystano **`llama3.2`** uruchamiany lokalnie przez **Ollamę**. Powody wyboru:

- **Lokalność i prywatność** — model działa na komputerze użytkownika, dane
  (zdjęcia, pytania) nie są wysyłane do zewnętrznych usług.
- **Brak kosztów** — nie potrzeba płatnego API (jak np. OpenAI).
- **Wsparcie dla "tool calling"** — `llama3.2` potrafi prosić o wywołanie
  narzędzi, co jest kluczowe dla działania agenta (sekcja 5).
- **Rozsądny rozmiar** — model jest na tyle mały, że działa na zwykłym sprzęcie,
  a jednocześnie wystarczająco dobry do rozmowy po polsku.

Komunikacja odbywa się przez bibliotekę `ollama` (REST API pod adresem
`http://localhost:11434`). Ustawiono niską **temperaturę (0.2)**, bo zależy nam
na rzeczowych, powtarzalnych poradach, a nie na kreatywności.

### Prompt systemowy
Prompt systemowy (`src/prompts.py`, `AGENT_SYSTEM_PROMPT`) ustawia rolę modelu
jako **przyjaznego asystenta-ogrodnika** odpowiadającego po polsku. Zawiera:
- opis dostępnych narzędzi i **zasady, kiedy ich używać**,
- nakaz opierania się na kontekście z bazy wiedzy (RAG),
- **zakaz zmyślania** — jeśli czegoś nie ma w kontekście, model ma to przyznać,
- wymóg przystępnego języka, zrozumiałego dla laika.

---

## 4. RAG (Retrieval-Augmented Generation)

### Wyszukiwanie i pobieranie informacji z internetu (`web_search.py`)
1. Budujemy zapytanie typu *"how to take care of {roślina} plant watering light"*.
2. Wysyłamy je do wyszukiwarki:
   - **SerpAPI (Google)** — jeśli użytkownik poda klucz API,
   - **DuckDuckGo** — darmowy fallback, gdy klucza brak (domyślnie).
3. Z kilku najlepszych wyników pobieramy strony (`requests`) i wyciągamy z nich
   **czysty tekst** akapitów (`BeautifulSoup`), usuwając menu, skrypty, reklamy.

### Przetwarzanie i dostarczanie kontekstu
Pobrane teksty nie trafiają do modelu w całości (byłoby to za długie i zaszumione).
Zamiast tego przechodzą przez RAG, który wybiera tylko **najtrafniejsze fragmenty**
i skleja je w zwięzły kontekst (`build_context`). Dopiero ten kontekst dołączamy
do zapytania modelu.

### Mechanizm retrieval i działanie RAG (`rag.py`)
1. **Chunking** — każdy artykuł tniemy na fragmenty po ~800 znaków z zakładką
   ~150 znaków (overlap), aby zdanie przecięte na granicy nie traciło sensu.
2. **Embeddingi** — każdy fragment zamieniamy na wektor liczb modelem
   embeddingowym.
3. **Baza wektorowa** — wektory wkładamy do **FAISS** (`IndexFlatIP`). Po
   normalizacji wektorów iloczyn skalarny odpowiada **podobieństwu kosinusowemu**.
4. **Retrieval** — pytanie użytkownika również zamieniamy na wektor i pobieramy
   `top_k` (domyślnie 5) najbardziej podobnych fragmentów.

### Wybór modelu embeddingów i uzasadnienie
Wybrano **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**.
Kluczowy powód: użytkownik pyta **po polsku**, a artykuły o pielęgnacji są zwykle
**po angielsku**. Model wielojęzyczny umieszcza polskie pytanie i angielski
fragment blisko siebie w przestrzeni wektorowej, dzięki czemu retrieval działa
**międzyjęzykowo**. W testach przełączenie z modelu jednojęzycznego na
wielojęzyczny podniosło podobieństwo trafnego fragmentu z ~0.09 do ~0.63.
Model jest też mały i szybki, więc działa na CPU.

### Dodatkowe mechanizmy wspierające
- **Chunking z overlap** — zachowanie ciągłości kontekstu.
- **Normalizacja wektorów** — poprawne podobieństwo kosinusowe.
- **Vector store (FAISS)** — szybkie wyszukiwanie nawet przy wielu fragmentach.
- **Podawanie źródeł** — przy fragmentach zapisujemy tytuł/URL artykułu.

---

## 5. Agent AI

### Wykorzystane narzędzia (tools)
Agent (`src/agent.py`) ma trzy narzędzia, opisane modelowi w formacie
function calling (`TOOLS_SPEC`):

1. **`identify_plant_from_image`** — rozpoznaje roślinę ze zdjęcia (CLIP).
2. **`search_plant_care_info(plant_name)`** — wyszukuje w internecie i dodaje
   wiedzę do bazy wektorowej.
3. **`retrieve_knowledge(query)`** — wyciąga z bazy fragmenty pasujące do pytania.

### Architektura agenta i podejmowanie decyzji
Agent działa w **pętli "myśl → użyj narzędzia → zobacz wynik → myśl dalej"**:

1. Do modelu wysyłamy historię rozmowy + opisy narzędzi.
2. Model może odpowiedzieć **tekstem** (gotowa odpowiedź) lub **prośbą o narzędzie**
   (`tool_calls`).
3. Jeśli poprosił o narzędzie — wykonujemy je w Pythonie i oddajemy modelowi wynik
   (wiadomość o roli `tool`).
4. Powtarzamy, aż model zwróci finalną odpowiedź (lub do limitu iteracji —
   bezpiecznik przed zapętleniem).

Decyzje podejmuje **sam model** na podstawie promptu systemowego i opisów narzędzi —
nie ma sztywno zakodowanej kolejności. Np. przy pierwszym pytaniu o nowe zdjęcie
agent najpierw je rozpozna, potem wyszuka informacje, a na koniec odpowie; przy
kolejnym pytaniu o tę samą roślinę pominie rozpoznawanie i wyszukiwanie,
korzystając z już zebranej wiedzy.

### Zarządzanie przepływem informacji
Agent przechowuje **stan**: ostatnie zdjęcie, rozpoznaną roślinę, listę roślin,
dla których już wyszukano informacje, oraz wspólną bazę wektorową. Przed każdą
turą dokleja do wiadomości krótką **podpowiedź o stanie** (np. "[STAN: roślina
rozpoznana, informacje są już w bazie]"), co pomaga modelowi nie powtarzać
zbędnych kroków. Wykonane kroki są logowane (`last_steps`) i pokazywane w
interfejsie, co czyni działanie agenta przejrzystym.

---

## 6. Interfejs graficzny

### Opis interfejsu (`app.py`)
Interfejs zbudowano w **Streamlit** i celowo przypomina narzędzia typu ChatGPT:
- **Panel boczny (sidebar)** — przesyłanie zdjęcia rośliny, podgląd zdjęcia,
  przycisk "Rozpoznaj roślinę", status połączenia z modelem, przycisk czyszczenia
  rozmowy.
- **Główne okno** — historia rozmowy w formie dymków (użytkownik / asystent).
- **Pole tekstowe na dole** (`st.chat_input`) — wpisywanie pytań z wysyłaniem
  Enterem, jak w komunikatorze.

### Wykorzystane technologie i komponenty (widgety)
- `st.file_uploader` — wgrywanie zdjęcia,
- `st.image` — podgląd zdjęcia,
- `st.chat_message` / `st.chat_input` — czat w stylu ChatGPT,
- `st.spinner` — informacja "myślę..." podczas pracy modelu,
- `st.expander` — rozwijany podgląd narzędzi użytych przez agenta,
- `st.session_state` — pamięć rozmowy i agenta między interakcjami.

### Funkcjonalności i interakcja
Użytkownik wgrywa zdjęcie w panelu bocznym i zadaje pytanie w polu czatu. Agent
sam rozpoznaje roślinę, zbiera wiedzę i odpowiada, a interfejs dodatkowo pokazuje,
**jakich narzędzi użył**. Aplikacja czytelnie informuje też, gdy Ollama jest
niedostępna, podpowiadając, jak ją uruchomić.

---

## 7. Wyniki i analiza

### Przykładowe wyniki rozpoznawania (CLIP)
Test na przykładowych zdjęciach (`sample_images/`):

| Zdjęcie | Rozpoznanie (top-1) | Pewność | Poprawne? |
|---------|---------------------|---------|-----------|
| `aloe.jpg` | Aloes | ~38% | ✅ tak |
| `snake_plant.jpg` | Sansewieria (wężownica) | ~47% | ✅ tak |
| `monstera.jpg` | Pothos (epipremnum) | ~63% | ⚠️ częściowo (mylone z monsterą) |

### Przykładowe wyniki RAG (retrieval)
Dla rośliny *snake plant* i pytań po polsku (model wielojęzyczny):

| Pytanie | Podobieństwo top-1 | Trafność fragmentu |
|---------|--------------------|--------------------|
| "Jak często podlewać?" | ~0.63 | fragment o podlewaniu co 2–4 tygodnie |
| "Ile światła potrzebuje?" | ~0.27 | fragment o ustawieniu przy oknie |

### Analiza jakości i ograniczenia
**Mocne strony:**
- Pełny, działający przepływ: zdjęcie → rozpoznanie → wyszukiwanie → RAG → odpowiedź.
- Agent realnie dobiera narzędzia zamiast wykonywać sztywny pipeline.
- Działa lokalnie i bez płatnych API (DuckDuckGo + Ollama).
- Retrieval międzyjęzykowy dzięki wielojęzycznym embeddingom.

**Ograniczenia:**
- CLIP myli rośliny o **podobnych liściach** (monstera vs pothos vs filodendron).
  Można to poprawić: większy model CLIP, dopracowane prompty, węższa lista
  gatunków lub kilka promptów na gatunek.
- Jakość odpowiedzi zależy od **jakości znalezionych artykułów**; część stron
  blokuje pobieranie treści (wtedy używamy krótkiego opisu z wyników wyszukiwania).
- Mały model językowy `llama3.2` bywa mniej precyzyjny niż duże modele komercyjne.
- Zależność od internetu (wyszukiwanie) i od uruchomionej lokalnie Ollamy.

**Możliwy rozwój:** trwała baza wektorowa (cache między sesjami), większy model
CLIP/LLM, ocena trafności rozpoznania (próg pewności i pytanie użytkownika o
potwierdzenie gatunku), obsługa wielu zdjęć.

---

## Jak uruchomić projekt

Instrukcja krok po kroku znajduje się w pliku `README.md` w katalogu projektu.
W skrócie:

```bash
pip install -r requirements.txt      # instalacja zależności
ollama pull llama3.2                  # pobranie modelu językowego
ollama serve                         # uruchomienie Ollamy (jeśli nie działa)
streamlit run app.py                 # uruchomienie aplikacji
```
