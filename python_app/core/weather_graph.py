"""
Modul 3 (Teil 1): Straßengraph (OSMnx + .graphml-Cache),
Höhendaten & Live-Wetter (Open-Meteo API) und dynamische Kantengewichtung.
"""

import math
import os
from typing import Any, Dict

import networkx as nx
import numpy as np
import osmnx as ox
import requests

from config import CACHE_PATH, DEFAULT_SPEEDS, FLOOD_LEVEL_M, REGION_CENTER, REGION_DIST_M


def _parse_speed(raw: Any, highway: Any) -> float:
    if isinstance(raw, list):
        raw = raw[0]
    if raw is not None and str(raw).strip().isdigit():
        return float(str(raw).strip())
    if isinstance(highway, list):
        highway = highway[0]
    return float(DEFAULT_SPEEDS.get(str(highway), 45.0))


def _approx_elevation(lat: float, lon: float) -> float:
    """Topografische Näherung für Passau/Fürstenzell (Flusstal ~294 m, Hügel bis ~400 m)."""
    dist_river = abs(lat - 48.572) * 111.0
    return round(294.0 + min(110.0, dist_river * 18.0) + 10.0 * math.sin(lon * 45.0), 1)


def _add_elevations(G: nx.MultiDiGraph) -> None:
    """Lädt echte Höhendaten via Open-Meteo Elevation API (oder nutzt Fallback)."""
    nodes = list(G.nodes(data=True))
    sample = nodes[:: max(1, len(nodes) // 100)][:100]
    try:
        lats = ",".join(f"{d['y']:.5f}" for _, d in sample)
        lons = ",".join(f"{d['x']:.5f}" for _, d in sample)
        r = requests.get(f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}", timeout=5)
        r.raise_for_status()
        elevs = r.json()["elevation"]
        s_coords = np.array([[d["y"], d["x"]] for _, d in sample])
        for n_id, d in nodes:
            idx = int(np.argmin(np.sum((s_coords - np.array([d["y"], d["x"]])) ** 2, axis=1)))
            G.nodes[n_id]["elevation"] = float(elevs[idx])
    except Exception:
        for n_id, d in nodes:
            G.nodes[n_id]["elevation"] = _approx_elevation(d["y"], d["x"])


def _build_offline_graph(center: tuple[float, float] = REGION_CENTER) -> nx.MultiDiGraph:
    """Erzeugt einen verbundenen Ersatz-Graph rund um `center`, falls Overpass offline ist."""
    from core.router import haversine_m

    G = nx.MultiDiGraph(crs="EPSG:4326")
    clat, clon = center
    lats = np.linspace(clat - 0.075, clat + 0.075, 16)
    lons = np.linspace(clon - 0.11, clon + 0.11, 20)
    grid = np.zeros((16, 20), dtype=int)
    nid = 1

    for r in range(16):
        for c in range(20):
            lat, lon = float(lats[r]), float(lons[c])
            G.add_node(nid, y=round(lat, 6), x=round(lon, 6), elevation=_approx_elevation(lat, lon))
            grid[r, c] = nid
            nid += 1

    def link(u: int, v: int, hw: str, spd: str, tunnel: str = "no", bridge: str = "no") -> None:
        dist = max(30.0, haversine_m(G.nodes[u]["y"], G.nodes[u]["x"], G.nodes[v]["y"], G.nodes[v]["x"]))
        for a, b in ((u, v), (v, u)):
            G.add_edge(a, b, key=0, length=round(dist, 1), highway=hw, maxspeed=spd, tunnel=tunnel, bridge=bridge)

    for r in range(16):
        for c in range(20):
            u = int(grid[r, c])
            if c + 1 < 20:
                hw, spd = ("motorway", "120") if r == 4 else (("primary", "80") if r in (8, 12) else ("residential", "35"))
                tun = "yes" if (r in (8, 10) and c in (6, 12, 15)) else "no"
                br = "yes" if (r == 12 and c in (9, 10, 11)) else "no"
                link(u, int(grid[r, c + 1]), hw, spd, tun, br)
            if r + 1 < 16:
                hw, spd = ("primary", "70") if c in (5, 11, 16) else ("residential", "35")
                tun = "yes" if (c == 11 and r in (5, 9)) else "no"
                link(u, int(grid[r + 1, c]), hw, spd, tun)
    return G


def load_or_build_graph(
    center: tuple[float, float] = REGION_CENTER,
    cache_path: str = CACHE_PATH,
    force_rebuild: bool = False,
) -> nx.MultiDiGraph:
    """Lädt den Graph aus dem lokalen .graphml-Cache oder baut ihn neu auf."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path) and not force_rebuild:
        G = ox.load_graphml(cache_path)
        for _, d in G.nodes(data=True):
            d["elevation"] = float(d.get("elevation", 310.0))
        for _, _, _, d in G.edges(keys=True, data=True):
            for k in ("length", "travel_time_base", "grade_abs", "travel_time_weather"):
                d[k] = float(d.get(k, 10.0))
            for k in ("is_tunnel", "is_minor", "is_flood_prone", "is_blocked"):
                d[k] = int(float(d.get(k, 0)))
        return G

    try:
        G = ox.graph_from_point(center, dist=REGION_DIST_M, network_type="drive", simplify=True)
    except Exception:
        G = _build_offline_graph(center)

    _add_elevations(G)
    for u, v, _, d in G.edges(keys=True, data=True):
        length = float(d.get("length", 20.0))
        hw = d.get("highway", "residential")
        hw_str = str(hw[0] if isinstance(hw, list) else hw)
        speed_mps = _parse_speed(d.get("maxspeed"), hw_str) / 3.6
        eu, ev = G.nodes[u]["elevation"], G.nodes[v]["elevation"]

        is_tunnel = str(d.get("tunnel", "")).lower() == "yes" or str(d.get("layer", "0")) in ("-1", "-2")
        is_bridge = str(d.get("bridge", "")).lower() == "yes"
        d["travel_time_base"] = round(length / max(1.0, speed_mps), 2)
        d["grade_abs"] = round(abs(ev - eu) / max(1.0, length), 4)
        d["is_tunnel"] = int(is_tunnel)
        d["is_minor"] = int(hw_str in {"residential", "living_street", "unclassified", "service"})
        d["is_flood_prone"] = int((min(eu, ev) <= FLOOD_LEVEL_M) and not is_bridge)
        d["travel_time_weather"] = d["travel_time_base"]
        d["is_blocked"] = 0

    ox.save_graphml(G, cache_path)
    return G


def apply_weather_weights(G: nx.MultiDiGraph, mode: str) -> Dict[str, int]:
    """Passt `travel_time_weather` je nach Wetterlage an (Normal, Glatteis, Hochwasser)."""
    blocked, slowed = 0, 0
    for _, _, _, d in G.edges(keys=True, data=True):
        base = float(d["travel_time_base"])
        d["is_blocked"] = 0

        if mode == "normal":
            d["travel_time_weather"] = base
        elif mode == "ice_snow":
            factor = 0.78
            if d["is_minor"]:
                factor *= 0.65
            if d["grade_abs"] >= 0.04:  # >= 4 % Steigung bei Glatteis kritisch
                factor *= 0.45
            if factor < 0.75:
                slowed += 1
            d["travel_time_weather"] = round(base / factor, 2)
        elif mode == "flood_storm":
            if d["is_tunnel"]:
                d["travel_time_weather"] = math.inf
                d["is_blocked"] = 1
                blocked += 1
            elif d["is_flood_prone"]:
                d["travel_time_weather"] = round(base / 0.25, 2)  # 4x langsamer in Senken
                slowed += 1
            else:
                d["travel_time_weather"] = round(base / 0.85, 2)
    return {"blocked": blocked, "slowed": slowed}


def fetch_live_weather(lat: float, lon: float) -> Dict[str, Any]:
    """Ruft Live-Wetter inkl. Windrichtung über Open-Meteo (ohne API-Key) ab."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
        "&current=temperature_2m,precipitation,rain,snowfall,wind_speed_10m,wind_direction_10m"
    )
    try:
        cur = requests.get(url, timeout=4).json()["current"]
        temp, rain, snow = float(cur["temperature_2m"]), float(cur["rain"]), float(cur["snowfall"])
        wind = float(cur.get("wind_speed_10m", 15.0))
        wdeg = float(cur.get("wind_direction_10m", 245.0))
        if snow > 0.1 or (temp <= 1.0 and float(cur["precipitation"]) > 0):
            return {"ok": True, "mode": "ice_snow", "wind_kmh": wind, "wind_deg": wdeg, "text": f"Schnee/Glätte ({temp:.1f} °C, Wind {wind:.0f} km/h)"}
        if rain >= 4.0 or wind >= 65.0:
            return {"ok": True, "mode": "flood_storm", "wind_kmh": wind, "wind_deg": wdeg, "text": f"Starkregen/Sturm ({rain:.1f} mm/h, Wind {wind:.0f} km/h)"}
        return {"ok": True, "mode": "normal", "wind_kmh": wind, "wind_deg": wdeg, "text": f"Unkritisch ({temp:.1f} °C, Wind {wind:.0f} km/h)"}
    except Exception:
        return {"ok": False, "mode": "normal", "wind_kmh": 15.0, "wind_deg": 245.0, "text": "Offline-Fallback: Normal"}
