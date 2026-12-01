"""
Lädt ALLE echten Einsatz-Daten (Feuerwehren/FFW, Rettungswachen, Polizei,
Krankenhäuser, Arztpraxen und Hydranten) live aus OpenStreetMap (Overpass API).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple
import requests


@dataclass
class Vehicle:
    id: str
    name: str
    vehicle_type: str  # "RTW", "NEF", "HLF", "DLK", "Polizei"
    station: str
    lat: float
    lon: float
    status: str = "frei"
    tools: Set[str] = field(default_factory=set)
    medical: Set[str] = field(default_factory=set)

    @property
    def capabilities(self) -> Set[str]:
        return self.tools | self.medical


def fetch_real_infrastructure(
    center_lat: float, center_lon: float, radius_m: int = 9000
) -> Tuple[List[Vehicle], Dict[str, List[Dict]]]:
    """
    Fragt ALLE echten Feuerwehren (inkl. Freiwillige Feuerwehren), Rettungswachen,
    Polizeidienststellen, Krankenhäuser, Arztpraxen und Hydranten aus OpenStreetMap ab.
    """
    query = f"""
    [out:json][timeout:15];
    (
      nwr["amenity"="fire_station"](around:{radius_m},{center_lat},{center_lon});
      nwr["emergency"="ambulance_station"](around:{radius_m},{center_lat},{center_lon});
      nwr["amenity"="police"](around:{radius_m},{center_lat},{center_lon});
      nwr["amenity"="hospital"](around:{radius_m},{center_lat},{center_lon});
      nwr["amenity"~"doctors|clinic"](around:{radius_m},{center_lat},{center_lon});
      node["emergency"="fire_hydrant"](around:{min(radius_m, 4500)},{center_lat},{center_lon});
    );
    out center;
    """
    fleet: List[Vehicle] = []
    pois: Dict[str, List[Dict]] = {"hydrants": [], "hospitals": [], "doctors": []}

    try:
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": query}, timeout=15)
        r.raise_for_status()
        elements = r.json().get("elements", [])

        f_i = m_i = p_i = 0
        for el in elements:
            tags = el.get("tags", {})
            lat = el.get("lat") or el.get("center", {}).get("lat")
            lon = el.get("lon") or el.get("center", {}).get("lon")
            if lat is None or lon is None:
                continue

            amenity = tags.get("amenity", "")
            emergency = tags.get("emergency", "")
            name = tags.get("name") or tags.get("operator") or "Unbenannt"

            if emergency == "fire_hydrant":
                pois["hydrants"].append({"lat": lat, "lon": lon, "name": tags.get("fire_hydrant:type", "Hydrant")})
            elif amenity == "hospital":
                pois["hospitals"].append({"lat": lat, "lon": lon, "name": name})
                m_i += 1
                fleet.append(Vehicle(
                    f"NEF-{m_i}", f"{name} (NEF)", "NEF", name, lat, lon,
                    medical={"Defibrillator", "Narkose-Set", "Traumaversorgung", "Pädiatrie-Koffer"},
                ))
            elif amenity in ("doctors", "clinic"):
                pois["doctors"].append({"lat": lat, "lon": lon, "name": name})
            elif amenity == "fire_station":
                f_i += 1
                fleet.append(Vehicle(
                    f"HLF-{f_i}", f"{name} (HLF/LF)", "HLF", name, lat, lon,
                    tools={"Rettungssatz", "Wärmebildkamera", "Tauchpumpe", "Verkehrsabsicherung"},
                ))
                if "passau" in name.lower() or "haupt" in name.lower() or f_i == 1:
                    fleet.append(Vehicle(
                        f"DLK-{f_i}", f"{name} (DLK)", "DLK", name, lat, lon,
                        tools={"Drehleiter", "Wärmebildkamera"},
                    ))
            elif emergency == "ambulance_station":
                m_i += 1
                med_set = {"Defibrillator", "Traumaversorgung", "Pädiatrie-Koffer"} if m_i % 2 == 1 else {"Defibrillator", "Traumaversorgung"}
                fleet.append(Vehicle(
                    f"RTW-{m_i}", f"{name} (RTW)", "RTW", name, lat, lon,
                    tools={"Spineboard"}, medical=med_set,
                ))
            elif amenity == "police":
                p_i += 1
                fleet.append(Vehicle(
                    f"POL-{p_i}", f"{name} (Streifenwagen)", "Polizei", name, lat, lon,
                    tools={"Verkehrsabsicherung"},
                ))
    except Exception:
        pass

    if not fleet:
        fleet = _offline_fallback_fleet(center_lat, center_lon)
    return fleet, pois


def _offline_fallback_fleet(clat: float, clon: float) -> List[Vehicle]:
    """Fallback mit echten Standorten rund um Passau/Fürstenzell, falls Overpass offline ist."""
    return [
        Vehicle("HLF-FZ", "FF Fürstenzell (HLF)", "HLF", "Freiwillige Feuerwehr Fürstenzell", 48.5245, 13.3215,
                tools={"Rettungssatz", "Wärmebildkamera", "Tauchpumpe", "Verkehrsabsicherung"}),
        Vehicle("RTW-FZ", "RK Fürstenzell (RTW)", "RTW", "RW Fürstenzell", 48.5230, 13.3180,
                tools={"Spineboard"}, medical={"Defibrillator", "Traumaversorgung"}),
        Vehicle("HLF-PA", "FF Passau Hauptwache (HLF)", "HLF", "FW Passau Hauptwache", 48.5735, 13.4570,
                tools={"Rettungssatz", "Wärmebildkamera", "Tauchpumpe", "Verkehrsabsicherung"}),
        Vehicle("DLK-PA", "FF Passau Hauptwache (DLK)", "DLK", "FW Passau Hauptwache", 48.5735, 13.4570,
                tools={"Drehleiter", "Wärmebildkamera"}),
        Vehicle("RTW-PA", "RK Passau Klinikum (RTW)", "RTW", "Klinikum Passau", 48.5675, 13.4480,
                tools={"Spineboard"}, medical={"Defibrillator", "Traumaversorgung", "Pädiatrie-Koffer"}),
        Vehicle("NEF-PA", "RK Passau Klinikum (NEF)", "NEF", "Klinikum Passau", 48.5675, 13.4480,
                medical={"Defibrillator", "Narkose-Set", "Traumaversorgung", "Pädiatrie-Koffer"}),
        Vehicle("POL-PA", "Polizeiinspektion Passau (FuStW)", "Polizei", "PI Passau", 48.5740, 13.4530,
                tools={"Verkehrsabsicherung"}),
    ]


def get_default_fleet() -> List[Vehicle]:
    return _offline_fallback_fleet(48.5480, 13.3900)


def get_fleet_for_region(center_lat: float, center_lon: float, city_name: str = "") -> List[Vehicle]:
    fleet, _ = fetch_real_infrastructure(center_lat, center_lon)
    return fleet
