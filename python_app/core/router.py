"""Modul 3 (Teil 2): Eigener A*-Algorithmus mit Luftlinien-Heuristik."""

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import networkx as nx
import osmnx as ox

from config import MAX_SPEED_MPS


@dataclass
class RouteResult:
    found: bool
    path_nodes: List[int] = field(default_factory=list)
    path_coords: List[Tuple[float, float]] = field(default_factory=list)
    time_sec: float = math.inf
    distance_m: float = 0.0
    compute_ms: float = 0.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Luftliniendistanz zweier GPS-Koordinaten in Metern."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def snap_to_graph(G: nx.MultiDiGraph, lat: float, lon: float) -> int:
    return int(ox.nearest_nodes(G, X=lon, Y=lat))


def _best_edge(G: nx.MultiDiGraph, u: int, v: int, weight: str) -> Tuple[float, float]:
    """Kleinstes Kantengewicht und zugehörige Länge zwischen u und v."""
    best_w, best_len = math.inf, 0.0
    for data in (G.get_edge_data(u, v) or {}).values():
        w = float(data.get(weight, math.inf))
        if w < best_w:
            best_w, best_len = w, float(data.get("length", 0.0))
    return best_w, best_len


def astar_route(
    G: nx.MultiDiGraph, start: int, goal: int, weight: str = "travel_time_weather"
) -> RouteResult:
    """Klassischer A*-Algorithmus: f(n) = g(n) + h(n) mit zulässiger Heuristik."""
    t0 = time.perf_counter()
    gy, gx = float(G.nodes[goal]["y"]), float(G.nodes[goal]["x"])

    def h(n: int) -> float:
        nd = G.nodes[n]
        return haversine_m(float(nd["y"]), float(nd["x"]), gy, gx) / MAX_SPEED_MPS

    heap: List[Tuple[float, int]] = [(h(start), start)]
    came_from: Dict[int, int] = {}
    g_score: Dict[int, float] = {start: 0.0}
    visited = set()

    while heap:
        _, cur = heapq.heappop(heap)
        if cur in visited:
            continue
        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()

            coords = [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in path]
            dist = sum(_best_edge(G, path[i], path[i + 1], weight)[1] for i in range(len(path) - 1))
            return RouteResult(True, path, coords, round(g_score[goal], 2), round(dist, 1),
                               round((time.perf_counter() - t0) * 1000, 2))

        visited.add(cur)
        for nxt in G.successors(cur):
            w, _ = _best_edge(G, cur, nxt, weight)
            if math.isinf(w):
                continue
            new_g = g_score[cur] + w
            if new_g < g_score.get(nxt, math.inf):
                came_from[nxt] = cur
                g_score[nxt] = new_g
                heapq.heappush(heap, (new_g + h(nxt), nxt))

    return RouteResult(False, compute_ms=round((time.perf_counter() - t0) * 1000, 2))


def evaluate_weather_time(G: nx.MultiDiGraph, path: List[int]) -> Tuple[float, bool]:
    """Prüft, wie lange eine (klassische) Route bei echtem Wetter dauert und ob sie blockiert ist."""
    total = 0.0
    for i in range(len(path) - 1):
        w, _ = _best_edge(G, path[i], path[i + 1], "travel_time_weather")
        if math.isinf(w):
            return math.inf, True
        total += w
    return round(total, 2), False
