"""
llm.py — połączenie z lokalnym modelem językowym llama3.2 przez Ollamę.

Ollama to program, który uruchamia modele językowe na Twoim komputerze.
Ten plik to "tłumacz" między naszą aplikacją a Ollamą:
- wysyła wiadomości do modelu,
- odbiera odpowiedź,
- obsługuje też "tool calling" (model sam prosi o użycie narzędzia).
"""

import ollama

from config import LLM_MODEL, LLM_TEMPERATURE, OLLAMA_HOST

# Klient wskazujący na lokalny serwer Ollama.
_client = ollama.Client(host=OLLAMA_HOST)


def is_available():
    """
    Sprawdza, czy Ollama działa i czy model jest dostępny.

    Przydatne, żeby pokazać użytkownikowi czytelny komunikat zamiast błędu.
    """
    try:
        _client.list()
        return True
    except Exception:
        return False


def chat(messages, tools=None, temperature=LLM_TEMPERATURE):
    """
    Wysyła rozmowę do modelu i zwraca jego odpowiedź.

    Argumenty:
        messages: lista wiadomości w formacie
                  [{"role": "system"/"user"/"assistant"/"tool", "content": "..."}]
        tools: opcjonalna lista definicji narzędzi (dla agenta).
        temperature: kreatywność odpowiedzi.

    Zwraca:
        Obiekt odpowiedzi Ollamy (message z polami content i ewentualnie
        tool_calls).
    """
    response = _client.chat(
        model=LLM_MODEL,
        messages=messages,
        tools=tools,
        options={"temperature": temperature},
    )
    return response["message"]


def simple_answer(system_prompt, user_prompt, temperature=LLM_TEMPERATURE):
    """
    Wygodny skrót: zadaj jedno pytanie z promptem systemowym i odbierz tekst.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    message = chat(messages, temperature=temperature)
    return message.get("content", "")
