"""
plant_labels.py — lista popularnych roślin domowych.

CLIP nie "wie" sam z siebie, jakie rośliny istnieją. Działa na zasadzie
porównania: dajemy mu listę możliwych nazw, a on mówi, do której nazwy
zdjęcie pasuje najbardziej. Dlatego potrzebujemy gotowej listy gatunków.

Każda roślina ma:
- nazwę polską (do pokazania użytkownikowi),
- nazwę angielską (lepiej działa z CLIP i wyszukiwarką).
"""

# Lista (nazwa_polska, nazwa_angielska).
PLANTS = [
    ("Monstera dziurawa", "monstera"),
    ("Skrzydłokwiat", "peace lily"),
    ("Sansewieria (wężownica)", "snake plant"),
    ("Zamiokulkas", "zz plant"),
    ("Pothos (epipremnum)", "pothos"),
    ("Fikus benjamina", "ficus benjamina"),
    ("Fikus lirowaty", "fiddle leaf fig"),
    ("Aloes", "aloe vera"),
    ("Storczyk (falenopsis)", "phalaenopsis orchid"),
    ("Paproć (nefrolepis)", "boston fern"),
    ("Filodendron", "philodendron"),
    ("Kalatea", "calathea"),
    ("Dracena", "dracaena"),
    ("Juka", "yucca plant"),
    ("Kaktus", "cactus"),
    ("Sukulent", "succulent"),
    ("Bluszcz pospolity", "english ivy"),
    ("Palma areka", "areca palm"),
    ("Grubosz (drzewko szczęścia)", "jade plant"),
    ("Begonia", "begonia"),
    ("Anturium", "anthurium"),
    ("Difenbachia", "dieffenbachia"),
    ("Maranta", "prayer plant"),
    ("Pilea (roślina pieniążkowa)", "chinese money plant"),
    ("Hoja (roślina woskowa)", "hoya plant"),
    ("Geranium (pelargonia)", "geranium"),
    ("Fiołek afrykański", "african violet"),
    ("Cyklamen", "cyclamen"),
    ("Bambus szczęścia", "lucky bamboo"),
    ("Croton", "croton plant"),
]


def get_polish_names():
    """Zwraca listę polskich nazw roślin."""
    return [pl for pl, _en in PLANTS]


def get_english_names():
    """Zwraca listę angielskich nazw roślin."""
    return [en for _pl, en in PLANTS]


def build_clip_prompts():
    """
    Tworzy opisy tekstowe (prompty) dla modelu CLIP.

    CLIP najlepiej działa, gdy tekst ma formę zdania opisującego zdjęcie,
    np. "a photo of a monstera houseplant". Taki szablon nazywamy
    "prompt engineering" — pomaga modelowi zrozumieć, że chodzi o zdjęcie
    rośliny doniczkowej.
    """
    return [f"a photo of a {en} houseplant" for _pl, en in PLANTS]


def english_to_polish(english_name):
    """Zamienia angielską nazwę z powrotem na polską (do wyświetlenia)."""
    for pl, en in PLANTS:
        if en == english_name:
            return pl
    return english_name
