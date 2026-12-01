"""Modul 5: Automatisierter Benchmark (Klassisch vs. IER) für Jugend forscht."""

import math
import random
from typing import Callable, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from config import CRITICAL_CONDITIONS, HILFSFRIST_SEC, INCIDENT_CATEGORIES, WEATHER_MODES
from core.matcher import dispatch_classical, dispatch_ier
from core.resource_engine import compute_requirements
from core.weather_graph import apply_weather_weights
from data.fleet_data import get_default_fleet


def run_benchmark(
    G: nx.MultiDiGraph,
    n: int = 50,
    weather_filter: str = "mixed",
    seed: int = 42,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Simuliert N zufällige Notfälle und vergleicht Strategie A (Klassisch) vs. Strategie B (IER)."""
    rng = random.Random(seed)
    nodes = list(G.nodes())
    weathers = list(WEATHER_MODES.keys()) if weather_filter == "mixed" else [weather_filter]

    scenarios = [
        (i + 1, rng.choice(nodes), rng.choice(INCIDENT_CATEGORIES), rng.randint(1, 3),
         rng.random() < 0.3, rng.sample(CRITICAL_CONDITIONS, k=rng.randint(0, 1)), rng.choice(weathers))
        for i in range(n)
    ]
    scenarios.sort(key=lambda s: s[6])  # nach Wetter gruppieren

    rows, active_w = [], None
    for idx, (sc_id, node, cat, inj, child, conds, w_mode) in enumerate(scenarios):
        if w_mode != active_w:
            active_w = w_mode
            apply_weather_weights(G, w_mode)

        fleet = get_default_fleet()
        for v in fleet:
            if rng.random() < 0.15:
                v.status = "besetzt"

        req = compute_requirements(cat, inj, child, conds)
        lat, lon = float(G.nodes[node]["y"]), float(G.nodes[node]["x"])
        plan_a = dispatch_classical(G, lat, lon, fleet, req)
        plan_b = dispatch_ier(G, lat, lon, fleet, req)

        rows.append({
            "Szenario": sc_id,
            "Kategorie": cat,
            "Wetter": WEATHER_MODES[w_mode],
            "Klassisch_Min": round(plan_a.makespan_sec / 60, 2) if not math.isinf(plan_a.makespan_sec) else np.nan,
            "IER_Min": round(plan_b.makespan_sec / 60, 2) if not math.isinf(plan_b.makespan_sec) else np.nan,
            "Klassisch_Erfolg": plan_a.success,
            "IER_Erfolg": plan_b.success,
            "Klassisch_Sackgasse": plan_a.blocked_hit,
            "Klassisch_Hilfsfrist": plan_a.success and plan_a.makespan_sec <= HILFSFRIST_SEC,
            "IER_Hilfsfrist": plan_b.success and plan_b.makespan_sec <= HILFSFRIST_SEC,
            "IER_ms": plan_b.compute_ms,
        })
        if progress_cb:
            progress_cb((idx + 1) / n)

    df = pd.DataFrame(rows).sort_values("Szenario").reset_index(drop=True)
    summary = {
        "a_avg_min": round(float(df.loc[df["Klassisch_Erfolg"], "Klassisch_Min"].mean()), 2),
        "b_avg_min": round(float(df.loc[df["IER_Erfolg"], "IER_Min"].mean()), 2),
        "a_hilfsfrist_pct": round(float(df["Klassisch_Hilfsfrist"].mean() * 100), 1),
        "b_hilfsfrist_pct": round(float(df["IER_Hilfsfrist"].mean() * 100), 1),
        "prevented_errors": int((~df["Klassisch_Erfolg"]).sum() - (~df["IER_Erfolg"]).sum()),
        "a_blocked": int(df["Klassisch_Sackgasse"].sum()),
        "avg_ms": round(float(df["IER_ms"].mean()), 1),
    }
    return df, summary


def create_charts(df: pd.DataFrame, summary: Dict[str, float]) -> plt.Figure:
    """Erstellt zwei Vergleichsdiagramme für die Auswertung."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    a_t = df.loc[df["Klassisch_Erfolg"], "Klassisch_Min"].dropna()
    b_t = df.loc[df["IER_Erfolg"], "IER_Min"].dropna()
    bp = ax1.boxplot([a_t, b_t], labels=["Klassisch (A)", "IER (B)"], patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#ef4444", "#10b981"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax1.axhline(12.0, color="#f59e0b", linestyle="--", label="Hilfsfrist (12 Min)")
    ax1.set_title("Eintreffzeit vollständiger Ausrüstung")
    ax1.set_ylabel("Minuten")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    a_fail_pct = (~df["Klassisch_Erfolg"]).mean() * 100
    b_fail_pct = (~df["IER_Erfolg"]).mean() * 100
    x = np.arange(2)
    ax2.bar(x - 0.17, [summary["a_hilfsfrist_pct"], a_fail_pct], 0.34, label="Klassisch (A)", color="#ef4444")
    ax2.bar(x + 0.17, [summary["b_hilfsfrist_pct"], b_fail_pct], 0.34, label="IER (B)", color="#10b981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Hilfsfrist ≤ 12 Min (%)", "Fehldispositionen (%)"])
    ax2.set_ylim(0, 110)
    ax2.set_title("Zuverlässigkeit & Hilfsfrist")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return fig
