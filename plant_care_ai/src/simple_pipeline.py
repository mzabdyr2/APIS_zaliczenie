"""
simple_pipeline.py — PROSTA wersja systemu (bez agenta).

To jest "sztywny" przepływ kroków, zawsze w tej samej kolejności:
1. Rozpoznaj roślinę ze zdjęcia (CLIP).
2. Wyszukaj w internecie informacje o pielęgnacji.
3. Zbuduj bazę wiedzy (RAG) i wyciągnij pasujące fragmenty.
4. Poproś model językowy o odpowiedź na podstawie tych fragmentów.

Odpowiada poziomowi 3.5 z wymagań. Wersja z agentem (agent.py) robi to samo,
ale SAMA decyduje o kolejności i doborze kroków.
"""

from src import clip_identifier, llm, web_search
from src.prompts import RAG_ANSWER_PROMPT
from src.rag import VectorStore, build_context


def run_pipeline(image, question):
    """
    Wykonuje pełny przepływ: zdjęcie + pytanie -> odpowiedź.

    Zwraca słownik z wynikami pośrednimi (przydatne do pokazania w notebooku).
    """
    steps = {}

    # 1. Rozpoznanie rośliny
    identification = clip_identifier.identify_plant(image, top_k=3)
    plant = identification[0]
    steps["identification"] = identification
    steps["plant"] = plant

    # 2. Wyszukanie informacji w internecie
    documents = web_search.gather_care_information(plant["english"])
    steps["documents"] = documents

    # 3. Budowa bazy wiedzy (RAG) i wyszukanie fragmentów
    store = VectorStore()
    store.add_documents(documents)
    retrieved = store.search(question)
    context = build_context(retrieved)
    steps["retrieved"] = retrieved
    steps["context"] = context

    # 4. Odpowiedź modelu na podstawie kontekstu
    prompt = RAG_ANSWER_PROMPT.format(context=context, question=question)
    answer = llm.simple_answer(
        system_prompt="Jesteś pomocnym asystentem-ogrodnikiem.",
        user_prompt=prompt,
    )
    steps["answer"] = answer

    return steps
