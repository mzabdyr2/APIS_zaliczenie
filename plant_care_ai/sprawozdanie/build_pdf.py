"""
build_pdf.py — zamienia sprawozdanie.md na sprawozdanie.pdf.

Używa czysto-pythonowych bibliotek (markdown + fpdf2), więc nie wymaga
instalowania zewnętrznych programów (pandoc, LaTeX itp.).

Uruchomienie (z katalogu sprawozdanie):
    python build_pdf.py
"""

import os
import re

import markdown
from fpdf import FPDF

HERE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(HERE, "sprawozdanie.md")
PDF_PATH = os.path.join(HERE, "sprawozdanie.pdf")

# Czcionka z obsługą polskich znaków.
FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def md_to_html(md_text):
    """Zamienia Markdown na HTML (z tabelami i blokami kodu)."""
    return markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists"]
    )


def main():
    with open(MD_PATH, encoding="utf-8") as f:
        md_text = f.read()

    html = md_to_html(md_text)
    # fpdf2 nie obsługuje znacznika <code> w niektórych miejscach (np. w tabelach),
    # więc usuwamy same znaczniki, zostawiając tekst w środku.
    html = re.sub(r"</?code[^>]*>", "", html)

    # Czcionka DejaVu nie zawiera emotek — zamieniamy je na tekst.
    emoji_map = {
        "✅": "[TAK]",
        "⚠️": "[!]",
        "⚠": "[!]",
        "🌿": "", "🌱": "", "📷": "", "🔍": "", "🛠️": "", "🗑️": "",
        "❓": "", "🚀": "", "🧪": "", "🔧": "", "📁": "",
    }
    for emoji, replacement in emoji_map.items():
        html = html.replace(emoji, replacement)

    pdf = FPDF()
    # Rejestrujemy czcionki Unicode (zwykła, pogrubiona, kursywa).
    pdf.add_font("DejaVu", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
    # DejaVuSans nie ma osobnego pliku kursywy, więc dla "I" używamy zwykłego.
    pdf.add_font("DejaVu", "I", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
    pdf.set_font("DejaVu", size=11)
    pdf.add_page()
    # font_family + pre_code_font wymuszają czcionkę Unicode również w blokach
    # kodu (domyślnie fpdf używa "Courier", który nie zna polskich znaków).
    pdf.write_html(html, font_family="DejaVu", pre_code_font="DejaVu")

    pdf.output(PDF_PATH)
    print(f"Zapisano: {PDF_PATH}")


if __name__ == "__main__":
    main()
