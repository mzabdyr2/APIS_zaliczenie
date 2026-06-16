"""
Proste testy logiki, które NIE wymagają internetu ani dużych modeli AI.

Uruchomienie (z katalogu plant_care_ai):
    python -m pytest tests/ -v
albo bez pytest:
    python tests/test_basic.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plant_labels import build_clip_prompts, english_to_polish, get_polish_names
from src.rag import build_context, chunk_text
from src.web_search import build_query


def test_chunk_text_dzieli_tekst():
    text = "A" * 2000
    chunks = chunk_text(text, chunk_size=800, overlap=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 800 for c in chunks)


def test_chunk_text_pusty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_clip_prompty_maja_format():
    prompts = build_clip_prompts()
    assert len(prompts) == len(get_polish_names())
    assert all(p.startswith("a photo of a ") for p in prompts)


def test_english_to_polish():
    assert english_to_polish("monstera") == "Monstera dziurawa"
    assert english_to_polish("cos_nieznanego") == "cos_nieznanego"


def test_build_query():
    q = build_query("monstera")
    assert "monstera" in q
    assert "care" in q


def test_build_context_pusty():
    assert build_context([]) == ""


def test_build_context_laczy_fragmenty():
    chunks = [
        {"text": "Podlewaj raz w tygodniu.", "title": "Art1", "url": "http://a"},
        {"text": "Lubi jasne miejsce.", "title": "Art2", "url": "http://b"},
    ]
    ctx = build_context(chunks)
    assert "Fragment 1" in ctx
    assert "Fragment 2" in ctx
    assert "Podlewaj" in ctx


if __name__ == "__main__":
    # Pozwala uruchomić plik bez pytest.
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"OK  {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{passed}/{len(tests)} testów przeszło.")
