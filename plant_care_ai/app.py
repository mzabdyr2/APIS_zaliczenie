"""
app.py — interfejs graficzny aplikacji (Streamlit).

Wygląd i działanie przypomina ChatGPT:
- panel boczny (sidebar) do przesłania zdjęcia rośliny,
- główne okno z historią rozmowy,
- pole tekstowe na dole do wpisywania pytań.

Uruchomienie:
    streamlit run app.py
"""

import io

import streamlit as st
from PIL import Image

from config import LLM_MODEL
from src import llm
from src.agent import PlantCareAgent

# --- Konfiguracja strony ---
st.set_page_config(page_title="🌿 Asystent Roślin", page_icon="🌿", layout="centered")


# --- Inicjalizacja stanu sesji (pamięć między kliknięciami) ---
def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = PlantCareAgent()
    if "history" not in st.session_state:
        # historia do WYŚWIETLENIA (rola, treść)
        st.session_state.history = []
    if "image_bytes" not in st.session_state:
        st.session_state.image_bytes = None


init_state()


# --- PANEL BOCZNY: zdjęcie i ustawienia ---
with st.sidebar:
    st.header("🌱 Twoja roślina")

    uploaded = st.file_uploader(
        "Prześlij zdjęcie rośliny",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        # Reagujemy tylko, gdy to NOWE zdjęcie.
        if image_bytes != st.session_state.image_bytes:
            st.session_state.image_bytes = image_bytes
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            st.session_state.agent.set_image(pil_image)
            st.session_state.history.append(
                ("system_note", "📷 Przesłano nowe zdjęcie rośliny.")
            )

    if st.session_state.image_bytes is not None:
        st.image(st.session_state.image_bytes, caption="Przesłane zdjęcie", use_container_width=True)

        if st.button("🔍 Rozpoznaj roślinę"):
            with st.spinner("Analizuję zdjęcie modelem CLIP..."):
                result = st.session_state.agent._tool_identify_plant()
            st.session_state.history.append(("assistant", result))
            st.rerun()

    # Pokaż, co aktualnie wiadomo o roślinie.
    plant = st.session_state.agent.identified_plant
    if plant:
        st.success(f"Rozpoznano: **{plant['polish']}**\n\n(pewność: {plant['confidence']:.0%})")

    st.divider()

    # Status połączenia z modelem językowym.
    if llm.is_available():
        st.caption(f"✅ Model językowy: `{LLM_MODEL}` (Ollama działa)")
    else:
        st.caption("⚠️ Ollama niedostępna. Uruchom `ollama serve` i pobierz model.")

    if st.button("🗑️ Wyczyść rozmowę"):
        st.session_state.agent = PlantCareAgent()
        st.session_state.history = []
        st.session_state.image_bytes = None
        st.rerun()


# --- GŁÓWNE OKNO: tytuł ---
st.title("🌿 Asystent Pielęgnacji Roślin")
st.caption("Prześlij zdjęcie rośliny w panelu po lewej i zapytaj, jak o nią dbać.")


# --- Wyświetlanie historii rozmowy ---
for role, content in st.session_state.history:
    if role == "system_note":
        st.info(content)
    else:
        with st.chat_message("user" if role == "user" else "assistant"):
            st.markdown(content)


# --- Pole wpisywania wiadomości (na dole, jak w ChatGPT) ---
user_input = st.chat_input("Zadaj pytanie o swoją roślinę...")

if user_input:
    st.session_state.history.append(("user", user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    if not llm.is_available():
        warning = (
            "⚠️ Nie mogę połączyć się z modelem językowym (Ollama). "
            "Upewnij się, że Ollama jest uruchomiona i masz pobrany model "
            f"`{LLM_MODEL}` (komenda: `ollama pull {LLM_MODEL}`)."
        )
        st.session_state.history.append(("assistant", warning))
        with st.chat_message("assistant"):
            st.markdown(warning)
    else:
        with st.chat_message("assistant"):
            with st.spinner("Myślę i dobieram narzędzia..."):
                answer = st.session_state.agent.chat(user_input)
            st.markdown(answer)

            # Pokaż, jakich narzędzi użył agent (przejrzystość działania).
            steps = st.session_state.agent.last_steps
            if steps:
                with st.expander("🛠️ Co zrobił agent (użyte narzędzia)"):
                    for i, step in enumerate(steps, start=1):
                        st.write(f"{i}. **{step['tool']}** — argumenty: `{step['args']}`")

        st.session_state.history.append(("assistant", answer))
