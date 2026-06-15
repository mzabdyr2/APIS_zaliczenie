"""
clip_identifier.py — rozpoznawanie rośliny ze zdjęcia za pomocą modelu CLIP.

JAK TO DZIAŁA (w prostych słowach):
1. CLIP potrafi zamienić ZDJĘCIE na wektor liczb i TEKST na wektor liczb,
   w tej samej "przestrzeni". Obraz i pasujący do niego opis mają wektory
   skierowane w podobną stronę.
2. Bierzemy zdjęcie użytkownika i listę opisów ("a photo of a monstera...",
   "a photo of a cactus...", itd.).
3. Liczymy podobieństwo zdjęcia do każdego opisu.
4. Opis z najwyższym podobieństwem = najbardziej prawdopodobna roślina.

To jest tzw. "zero-shot classification" — model rozpoznaje rośliny,
choć nie był specjalnie trenowany na naszej liście gatunków.
"""

from functools import lru_cache

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_MODEL
from src.plant_labels import PLANTS, build_clip_prompts


@lru_cache(maxsize=1)
def _load_clip():
    """
    Wczytuje model CLIP i jego "procesor" (przygotowuje obrazy/tekst).

    Używamy @lru_cache, żeby model wczytał się tylko RAZ i potem był
    trzymany w pamięci (wczytywanie trwa kilka sekund).
    """
    model = CLIPModel.from_pretrained(CLIP_MODEL)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model.eval()  # tryb "tylko przewidywanie", bez uczenia
    return model, processor


def identify_plant(image, top_k=3):
    """
    Rozpoznaje roślinę na zdjęciu.

    Argumenty:
        image: ścieżka do pliku, obiekt PIL.Image albo plik (np. z Streamlit).
        top_k: ile najlepszych dopasowań zwrócić.

    Zwraca:
        Listę słowników, np.:
        [{"polish": "Monstera dziurawa", "english": "monstera",
          "confidence": 0.87}, ...]
        posortowaną od najbardziej do najmniej prawdopodobnej.
    """
    model, processor = _load_clip()

    # 1. Wczytujemy obraz i upewniamy się, że jest w formacie RGB.
    if isinstance(image, (str, bytes)):
        pil_image = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        # obiekt typu "plik" (np. z uploadu w Streamlit)
        pil_image = Image.open(image).convert("RGB")

    # 2. Przygotowujemy listę opisów tekstowych (promptów).
    prompts = build_clip_prompts()

    # 3. Procesor zamienia obraz i teksty na format zrozumiały dla modelu.
    inputs = processor(
        text=prompts,
        images=pil_image,
        return_tensors="pt",
        padding=True,
    )

    # 4. Model liczy podobieństwa. torch.no_grad() = "nie ucz się, tylko licz".
    with torch.no_grad():
        outputs = model(**inputs)
        # logits_per_image to "surowe" podobieństwa obrazu do każdego opisu.
        logits = outputs.logits_per_image  # kształt: [1, liczba_opisów]
        # softmax zamienia je na prawdopodobieństwa sumujące się do 100%.
        probs = logits.softmax(dim=1)[0]

    # 5. Wybieramy top_k najlepszych dopasowań.
    top_k = min(top_k, len(PLANTS))
    top_probs, top_indices = probs.topk(top_k)

    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        polish, english = PLANTS[idx]
        results.append(
            {
                "polish": polish,
                "english": english,
                "confidence": round(float(prob), 4),
            }
        )

    return results
