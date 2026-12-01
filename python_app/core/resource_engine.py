"""Modul 2: KI-/NLP-Auswertung von Notruf-Stichpunkten & Bedarfsberechnung."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# Bekannte Orte in Passau / Fürstenzell für schnelle Ortserkennung im Text
KNOWN_PLACES: Dict[str, Tuple[float, float]] = {
    "hauptbahnhof": (48.5736, 13.4508),
    "bahnhof": (48.5736, 13.4508),
    "altstadt": (48.5742, 13.4650),
    "klinikum": (48.5675, 13.4480),
    "uni": (48.5665, 13.4530),
    "universität": (48.5665, 13.4530),
    "innstraße": (48.5665, 13.4530),
    "kohlbruck": (48.5585, 13.4125),
    "heining": (48.5790, 13.4010),
    "fürstenzell": (48.5236, 13.3189),
    "neuburg": (48.5115, 13.4360),
    "a3": (48.5450, 13.4020),
    "passau-mitte": (48.5450, 13.4020),
    "passau": (48.5730, 13.4550),
}


@dataclass
class ParsedEmergency:
    category: str
    num_injured: int = 1
    has_children: bool = False
    conditions: List[str] = field(default_factory=list)
    weather_mode: Optional[str] = None
    place_name: Optional[str] = None
    coords: Optional[Tuple[float, float]] = None
    detected_tags: List[str] = field(default_factory=list)


@dataclass
class ResourceRequirement:
    vehicle_counts: Dict[str, int] = field(default_factory=dict)
    required_tools: Set[str] = field(default_factory=set)
    required_medical: Set[str] = field(default_factory=set)
    severity_score: int = 50


def parse_emergency_notes(notes: str) -> ParsedEmergency:
    """
    Wertet kurze Notruf-Stichpunkte (Freitext) automatisch aus und extrahiert:
    Kategorie, Verletztenzahl, Kinder, kritische Zustände, Wetter & Ort.
    """
    t = notes.lower()
    tags: List[str] = []

    # 1. Einsatzkategorie erkennen
    if any(w in t for w in ("lkw", "sattelzug", "schwerer unfall", "massenkarambolage")):
        cat = "Verkehrsunfall (LKW / Schwer)"
    elif any(w in t for w in ("brand", "feuer", "flammen", "rauch", "brennt")):
        cat = "Gebäudebrand"
    elif any(w in t for w in ("herzinfarkt", "reanimation", "herz", "brustschmerz", "bewusstlos", "atemnot")):
        cat = "Medizinischer Notfall (Herzinfarkt)"
    elif any(w in t for w in ("hochwasser", "überflut", "keller", "wasser", "sturm", "baum auf straße")):
        cat = "Unwetter- / Wasserschaden"
    else:
        cat = "Verkehrsunfall (PKW)"
    tags.append(f"Kategorie: {cat}")

    # 2. Verletztenanzahl aus Zahlen im Text erkennen (z.B. "3 verletzte" oder "2 personen")
    m_inj = re.search(r"(\d+)\s*(verletz|person|opfer|patient|insassen|kinder)", t)
    num_injured = int(m_inj.group(1)) if m_inj else (0 if cat == "Unwetter- / Wasserschaden" else 1)
    if m_inj:
        tags.append(f"Verletzte: {num_injured}")

    # 3. Kinder / Säuglinge
    has_children = any(w in t for w in ("kind", "kinder", "baby", "säugling", "kleinkind", "schüler"))
    if has_children:
        tags.append("Kind beteiligt → Pädiatrie")

    # 4. Kritische Zustände
    conditions: List[str] = []
    if any(w in t for w in ("eingeklemmt", "einklemm", "klemmt")):
        conditions.append("Eingeklemmte Person")
        tags.append("Eingeklemmt → Rettungssatz")
    if any(w in t for w in ("bewusstlos", "reanimation", "atmet nicht", "leblos")):
        conditions.append("Bewusstlos / Reanimation")
        tags.append("Bewusstlos → NEF + Defi")
    if any(w in t for w in ("blut", "polytrauma", "schwer verletzt")):
        conditions.append("Stark blutend")
        tags.append("Starke Blutung → Trauma")
    if any(w in t for w in ("keller", "überflut", "unter wasser")):
        conditions.append("Überflutung / Keller unter Wasser")
        tags.append("Wasser → Tauchpumpe")

    # 5. Wetter-Hinweis im Text (optional)
    weather_mode = None
    if any(w in t for w in ("glatteis", "schnee", "eis", "glatt", "winter")):
        weather_mode = "ice_snow"
        tags.append("Wetter: Glatteis/Schnee")
    elif any(w in t for w in ("starkregen", "hochwasser", "unwetter", "gewitter", "überflut")):
        weather_mode = "flood_storm"
        tags.append("Wetter: Starkregen/Hochwasser")

    # 6. Ortserkennung
    place_name, coords = None, None
    for key, gps in KNOWN_PLACES.items():
        if key in t:
            place_name, coords = key.capitalize(), gps
            tags.append(f"Ort erkannt: {place_name}")
            break

    return ParsedEmergency(cat, num_injured, has_children, conditions, weather_mode, place_name, coords, tags)


def compute_requirements(
    category: str,
    num_injured: int = 1,
    has_children: bool = False,
    conditions: List[str] | None = None,
) -> ResourceRequirement:
    """Übersetzt erkannte Parameter regelbasiert in Fahrzeuge, Werkzeuge und Medizin-Sets."""
    conditions = conditions or []
    req = ResourceRequirement()

    def need(v_type: str, count: int) -> None:
        req.vehicle_counts[v_type] = max(req.vehicle_counts.get(v_type, 0), count)

    if category == "Verkehrsunfall (PKW)":
        need("RTW", max(1, (num_injured + 1) // 2))
        need("HLF", 1)
        need("Polizei", 1)
        req.required_tools.add("Verkehrsabsicherung")
        req.required_medical.add("Traumaversorgung")
        req.severity_score = 50
    elif category == "Verkehrsunfall (LKW / Schwer)":
        need("RTW", max(1, (num_injured + 1) // 2))
        need("NEF", 1)
        need("HLF", 1)
        need("Polizei", 1)
        req.required_tools.update({"Rettungssatz", "Verkehrsabsicherung"})
        req.required_medical.update({"Traumaversorgung", "Narkose-Set", "Defibrillator"})
        req.severity_score = 75
    elif category == "Medizinischer Notfall (Herzinfarkt)":
        need("RTW", max(1, num_injured))
        need("NEF", 1)
        req.required_medical.update({"Defibrillator", "Narkose-Set"})
        req.severity_score = 85
    elif category == "Gebäudebrand":
        need("HLF", 1)
        need("DLK", 1)
        need("RTW", max(1, num_injured))
        req.required_tools.update({"Wärmebildkamera", "Drehleiter"})
        req.severity_score = 80
    elif category == "Unwetter- / Wasserschaden":
        need("HLF", 1)
        req.required_tools.add("Tauchpumpe")
        if num_injured > 0:
            need("RTW", max(1, (num_injured + 1) // 2))
        req.severity_score = 45

    if has_children:
        req.required_medical.add("Pädiatrie-Koffer")
        need("RTW", max(1, req.vehicle_counts.get("RTW", 0)))
        req.severity_score += 10
    if "Eingeklemmte Person" in conditions:
        need("HLF", 1)
        need("NEF", 1)
        req.required_tools.add("Rettungssatz")
        req.required_medical.add("Narkose-Set")
        req.severity_score += 15
    if "Bewusstlos / Reanimation" in conditions:
        need("NEF", 1)
        need("RTW", max(1, req.vehicle_counts.get("RTW", 0)))
        req.required_medical.update({"Defibrillator", "Narkose-Set"})
        req.severity_score += 15
    if "Stark blutend" in conditions:
        need("NEF", 1)
        req.required_medical.add("Traumaversorgung")
        req.severity_score += 10
    if "Überflutung / Keller unter Wasser" in conditions:
        need("HLF", 1)
        req.required_tools.add("Tauchpumpe")

    req.severity_score = min(100, req.severity_score)
    return req
