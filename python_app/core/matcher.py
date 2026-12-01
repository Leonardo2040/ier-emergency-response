"""Modul 4: Kombinatorisches Fahrzeug-Matching (Makespan-Minimierung) & Klassischer Vergleich."""

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import networkx as nx

from core.resource_engine import ResourceRequirement
from core.router import RouteResult, astar_route, evaluate_weather_time, haversine_m, snap_to_graph
from data.fleet_data import Vehicle


@dataclass
class DispatchedVehicle:
    vehicle: Vehicle
    route: RouteResult
    actual_time_sec: float
    blocked: bool = False


@dataclass
class DispatchPlan:
    success: bool
    dispatched: List[DispatchedVehicle] = field(default_factory=list)
    makespan_sec: float = math.inf
    compute_ms: float = 0.0
    blocked_hit: bool = False
    missing_equip: Set[str] = field(default_factory=set)
    notes: List[str] = field(default_factory=list)


def _covers_requirements(vehicles: List[Vehicle], req: ResourceRequirement) -> Tuple[bool, Set[str]]:
    """Prüft, ob alle Fahrzeugtypen, Werkzeuge und Medizin-Sets abgedeckt sind."""
    counts: Dict[str, int] = {}
    caps: Set[str] = set()
    for v in vehicles:
        counts[v.vehicle_type] = counts.get(v.vehicle_type, 0) + 1
        caps |= v.capabilities

    types_ok = all(counts.get(vt, 0) >= need for vt, need in req.vehicle_counts.items())
    needed_caps = req.required_tools | req.required_medical
    missing = needed_caps - caps
    return (types_ok and not missing), missing


def dispatch_ier(
    G: nx.MultiDiGraph, lat: float, lon: float, fleet: List[Vehicle], req: ResourceRequirement
) -> DispatchPlan:
    """
    Strategie B (IER):
    1. Berechnet Wetter-A*-Routen für alle freien Fahrzeuge.
    2. Prüft Fahrzeug-Kombinationen auf 100 % Bedarfsdeckung und wählt die Kombination
       mit der kleinsten maximalen Eintreffzeit (Makespan).
    """
    t0 = time.perf_counter()
    target = snap_to_graph(G, lat, lon)
    cache: Dict[int, RouteResult] = {}
    candidates: List[Tuple[Vehicle, RouteResult]] = []

    for v in fleet:
        if v.status != "frei":
            continue
        v_node = snap_to_graph(G, v.lat, v.lon)
        if v_node not in cache:
            cache[v_node] = astar_route(G, v_node, target, "travel_time_weather")
        if cache[v_node].found and not math.isinf(cache[v_node].time_sec):
            candidates.append((v, cache[v_node]))

    # Nach Eintreffzeit sortieren
    candidates.sort(key=lambda item: item[1].time_sec)

    best_combo: List[Tuple[Vehicle, RouteResult]] | None = None
    best_score = (math.inf, 999, math.inf)  # (Makespan, Fahrzeuganzahl, Fahrzeit-Summe)

    max_k = min(len(candidates), max(sum(req.vehicle_counts.values()) + 1, 4))
    for k in range(1, max_k + 1):
        for combo in itertools.combinations(candidates, k):
            makespan = max(r.time_sec for _, r in combo)
            if makespan > best_score[0]:
                continue
            ok, _ = _covers_requirements([v for v, _ in combo], req)
            if ok:
                key = (makespan, k, sum(r.time_sec for _, r in combo))
                if key < best_score:
                    best_score = key
                    best_combo = list(combo)

    ms = round((time.perf_counter() - t0) * 1000, 2)
    if best_combo is None:
        return DispatchPlan(False, compute_ms=ms, notes=["Bedarf mit freien Fahrzeugen nicht deckbar."])

    dispatched = [DispatchedVehicle(v, r, r.time_sec) for v, r in best_combo]
    return DispatchPlan(
        success=True,
        dispatched=dispatched,
        makespan_sec=round(best_score[0], 2),
        compute_ms=ms,
        notes=["100 % Bedarfsdeckung bei minimalem Makespan."],
    )


def dispatch_classical(
    G: nx.MultiDiGraph, lat: float, lon: float, fleet: List[Vehicle], req: ResourceRequirement
) -> DispatchPlan:
    """
    Strategie A (Klassisch):
    Wählt geografisch nächste Fahrzeuge ohne Ausstattungs-Check und routet ohne Wetterdaten.
    """
    t0 = time.perf_counter()
    target = snap_to_graph(G, lat, lon)
    free = sorted(
        [v for v in fleet if v.status == "frei"],
        key=lambda v: haversine_m(v.lat, v.lon, lat, lon),
    )

    selected: List[Vehicle] = []
    needed = dict(req.vehicle_counts)
    for v in free:
        if needed.get(v.vehicle_type, 0) > 0:
            selected.append(v)
            needed[v.vehicle_type] -= 1

    cache: Dict[int, RouteResult] = {}
    dispatched: List[DispatchedVehicle] = []
    hit_blocked = False

    for v in selected:
        v_node = snap_to_graph(G, v.lat, v.lon)
        if v_node not in cache:
            cache[v_node] = astar_route(G, v_node, target, "travel_time_base")
        r = cache[v_node]
        real_t, blk = evaluate_weather_time(G, r.path_nodes) if r.found else (math.inf, True)
        hit_blocked = hit_blocked or blk
        dispatched.append(DispatchedVehicle(v, r, real_t, blk))

    ok, missing = _covers_requirements(selected, req)
    makespan = math.inf if (hit_blocked or not dispatched) else max(d.actual_time_sec for d in dispatched)

    notes = []
    if hit_blocked:
        notes.append("Sackgasse: Route führt in gesperrte/überflutete Straße!")
    if missing:
        notes.append(f"Fehlende Ausstattung: {', '.join(sorted(missing))}")

    return DispatchPlan(
        success=ok and not hit_blocked,
        dispatched=dispatched,
        makespan_sec=round(makespan, 2) if not math.isinf(makespan) else math.inf,
        compute_ms=round((time.perf_counter() - t0) * 1000, 2),
        blocked_hit=hit_blocked,
        missing_equip=missing,
        notes=notes,
    )
