"""Zentrale Konstanten für IER (Passau / Fürstenzell, Hilfsfrist, Wetter)."""

REGION_CENTER = (48.5480, 13.3900)  # Passau / Fürstenzell
REGION_DIST_M = 7500
FLOOD_LEVEL_M = 298.0               # Referenz-Pegel Donau/Inn (ü. NN)
CACHE_PATH = "cache/passau_fuerstenzell.graphml"

HILFSFRIST_SEC = 12 * 60            # Bayerische Hilfsfrist: 12 Minuten
MAX_SPEED_MPS = 140.0 / 3.6         # Max. Tempo für zulässige A*-Heuristik

DEFAULT_SPEEDS = {
    "motorway": 120, "trunk": 100, "primary": 80, "secondary": 70,
    "tertiary": 60, "residential": 35, "unclassified": 45, "service": 25,
}

WEATHER_MODES = {
    "normal": "Normal (Trocken)",
    "ice_snow": "Glatteis / Schnee",
    "flood_storm": "Starkregen / Hochwasser",
}

INCIDENT_CATEGORIES = [
    "Verkehrsunfall (PKW)",
    "Verkehrsunfall (LKW / Schwer)",
    "Medizinischer Notfall (Herzinfarkt)",
    "Gebäudebrand",
    "Unwetter- / Wasserschaden",
]

CRITICAL_CONDITIONS = [
    "Eingeklemmte Person",
    "Bewusstlos / Reanimation",
    "Stark blutend",
    "Überflutung / Keller unter Wasser",
]
