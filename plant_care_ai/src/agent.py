"""
agent.py — agent AI, który SAM decyduje, jakich narzędzi użyć.

Czym różni się agent od zwykłego pipeline'u?
- Sztywny pipeline: zawsze robi te same kroki w tej samej kolejności.
- Agent: dostaje cel i narzędzia, a sam wybiera, co i kiedy zrobić.
  Np. gdy nie ma jeszcze wiedzy o roślinie, postanawia ją wyszukać;
  gdy już ma, od razu odpowiada.

JAK TO DZIAŁA TECHNICZNIE:
1. Dajemy modelowi listę narzędzi (z opisami).
2. Model w odpowiedzi może poprosić: "wywołaj narzędzie X z argumentami Y".
3. My uruchamiamy to narzędzie w Pythonie i oddajemy modelowi wynik.
4. Model patrzy na wynik i albo prosi o kolejne narzędzie, albo odpowiada
   użytkownikowi. Powtarzamy aż do gotowej odpowiedzi.
Ten cykl "myśl -> użyj narzędzia -> zobacz wynik -> myśl dalej" to istota
działania agenta.
"""

import json

from src import clip_identifier, llm, web_search
from src.plant_labels import english_to_polish
from src.prompts import AGENT_SYSTEM_PROMPT
from src.rag import VectorStore, build_context

# ---------------------------------------------------------------------------
# OPIS NARZĘDZI dla modelu (format zgodny z Ollama / OpenAI function calling).
# Model czyta te opisy, żeby wiedzieć, kiedy i jak użyć danego narzędzia.
# ---------------------------------------------------------------------------
TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "identify_plant_from_image",
            "description": (
                "Rozpoznaje gatunek rośliny na podstawie zdjęcia przesłanego "
                "przez użytkownika. Użyj, gdy jest dostępne zdjęcie, a roślina "
                "nie została jeszcze rozpoznana."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_plant_care_info",
            "description": (
                "Wyszukuje w internecie informacje o pielęgnacji podanej "
                "rośliny i dodaje je do bazy wiedzy. Użyj, gdy znasz gatunek "
                "rośliny, a nie masz jeszcze o niej zebranych informacji."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plant_name": {
                        "type": "string",
                        "description": "Angielska nazwa rośliny, np. 'monstera'.",
                    }
                },
                "required": ["plant_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_knowledge",
            "description": (
                "Wyszukuje w bazie wiedzy fragmenty najlepiej pasujące do "
                "pytania użytkownika. Użyj przed udzieleniem szczegółowej "
                "odpowiedzi o pielęgnacji."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Pytanie lub temat do wyszukania w bazie wiedzy.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


class PlantCareAgent:
    """Agent prowadzący rozmowę i zarządzający narzędziami oraz stanem."""

    def __init__(self):
        # Pamięć rozmowy zaczyna się od promptu systemowego.
        self.messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
        self.vector_store = VectorStore()  # baza wiedzy (RAG)
        self.current_image = None          # ostatnio przesłane zdjęcie
        self.identified_plant = None       # rozpoznana roślina (dict)
        self.searched_plants = set()       # dla jakich roślin już szukaliśmy
        self.last_steps = []               # log decyzji (do podglądu w UI)

    # --- ustawianie stanu z zewnątrz (np. z interfejsu) ---
    def set_image(self, image):
        """Zapamiętuje zdjęcie przesłane przez użytkownika."""
        self.current_image = image
        self.identified_plant = None  # nowe zdjęcie = trzeba rozpoznać od nowa

    # --- implementacje narzędzi (to faktycznie wykonuje Python) ---
    def _tool_identify_plant(self):
        if self.current_image is None:
            return "Brak zdjęcia. Poproś użytkownika o przesłanie zdjęcia rośliny."
        results = clip_identifier.identify_plant(self.current_image, top_k=3)
        self.identified_plant = results[0]
        best = results[0]
        alternatives = ", ".join(
            f"{r['polish']} ({r['confidence']:.0%})" for r in results[1:]
        )
        return (
            f"Rozpoznana roślina: {best['polish']} "
            f"(angielska nazwa: {best['english']}, "
            f"pewność: {best['confidence']:.0%}). "
            f"Inne możliwości: {alternatives}."
        )

    def _tool_search_care_info(self, plant_name):
        documents = web_search.gather_care_information(plant_name)
        if not documents:
            return f"Nie znaleziono informacji w internecie o roślinie '{plant_name}'."
        self.vector_store.add_documents(documents)
        self.searched_plants.add(plant_name.lower())
        sources = "; ".join(d["title"][:60] for d in documents)
        return (
            f"Dodano do bazy wiedzy {len(documents)} artykułów o roślinie "
            f"'{plant_name}'. Źródła: {sources}."
        )

    def _tool_retrieve_knowledge(self, query):
        chunks = self.vector_store.search(query)
        if not chunks:
            return "Baza wiedzy jest pusta lub brak pasujących fragmentów."
        return build_context(chunks)

    def _run_tool(self, name, arguments):
        """Uruchamia odpowiednie narzędzie po nazwie i loguje krok."""
        self.last_steps.append({"tool": name, "args": arguments})
        if name == "identify_plant_from_image":
            return self._tool_identify_plant()
        if name == "search_plant_care_info":
            return self._tool_search_care_info(arguments.get("plant_name", ""))
        if name == "retrieve_knowledge":
            return self._tool_retrieve_knowledge(arguments.get("query", ""))
        return f"Nieznane narzędzie: {name}"

    # --- główna pętla agenta ---
    def chat(self, user_message, max_iterations=6):
        """
        Przetwarza wiadomość użytkownika.

        Zwraca tekst odpowiedzi. Po drodze model może wielokrotnie prosić
        o użycie narzędzi — obsługujemy to w pętli.
        """
        self.last_steps = []

        # Podpowiadamy modelowi stan (czy jest zdjęcie, czy roślina rozpoznana).
        hint = self._build_state_hint()
        self.messages.append({"role": "user", "content": hint + user_message})

        for _ in range(max_iterations):
            message = llm.chat(self.messages, tools=TOOLS_SPEC)
            self.messages.append(message)

            tool_calls = message.get("tool_calls")
            if not tool_calls:
                # Model nie chce już narzędzi -> to jest finalna odpowiedź.
                return message.get("content", "")

            # Wykonujemy każde zażądane narzędzie i oddajemy modelowi wyniki.
            for call in tool_calls:
                fn = call["function"]
                name = fn["name"]
                arguments = fn.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                result = self._run_tool(name, arguments)
                self.messages.append(
                    {"role": "tool", "name": name, "content": str(result)}
                )

        # Bezpiecznik: gdyby model wpadł w pętlę narzędzi, prosimy o podsumowanie.
        self.messages.append(
            {
                "role": "user",
                "content": "Podsumuj proszę odpowiedź na podstawie zebranych informacji.",
            }
        )
        final = llm.chat(self.messages)
        self.messages.append(final)
        return final.get("content", "")

    def _build_state_hint(self):
        """Krótka informacja dla modelu o aktualnym stanie (zdjęcie, roślina)."""
        parts = []
        if self.current_image is not None and self.identified_plant is None:
            parts.append("[STAN: użytkownik przesłał zdjęcie, roślina jeszcze nierozpoznana]")
        if self.identified_plant is not None:
            name = self.identified_plant["english"]
            parts.append(f"[STAN: rozpoznana roślina to '{name}']")
            if name.lower() in self.searched_plants:
                parts.append("[STAN: informacje o tej roślinie są już w bazie wiedzy]")
        if parts:
            return "\n".join(parts) + "\n\n"
        return ""
