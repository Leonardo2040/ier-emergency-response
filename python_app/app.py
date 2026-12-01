"""IER – Intelligent Emergency Response: Kompakte Leitstellen-Software (Streamlit + Folium)."""

import math
import random
import time
import folium
import pandas as pd
import streamlit as st
from geopy.geocoders import Nominatim
from streamlit_folium import st_folium

from config import WEATHER_MODES
from core.matcher import dispatch_classical, dispatch_ier
from core.resource_engine import compute_requirements, parse_emergency_notes
from core.router import astar_route, haversine_m, snap_to_graph
from core.weather_graph import apply_weather_weights, fetch_live_weather, load_or_build_graph
from data.fleet_data import fetch_real_infrastructure
from simulation.benchmark import create_charts, run_benchmark

COLORS = {"RTW": "#2563eb", "NEF": "#f59e0b", "HLF": "#dc2626", "DLK": "#7c3aed", "Polizei": "#0284c7"}
PRESET_CITIES = {
    "Passau / Fürstenzell": (48.5480, 13.3900),
    "München": (48.1370, 11.5760),
    "Regensburg": (49.0130, 12.1020),
    "Nürnberg": (49.4520, 11.0770),
    "Deggendorf": (48.8350, 12.9620),
}


@st.cache_resource(show_spinner="Lade Straßennetz...")
def get_graph(city_name: str, lat: float, lon: float):
    safe = "".join(c if c.isalnum() else "_" for c in city_name.lower())
    return load_or_build_graph(center=(lat, lon), cache_path=f"cache/{safe}.graphml")


def fmt_time(sec: float) -> str:
    if math.isinf(sec) or math.isnan(sec):
        return "Blockiert (∞)"
    return f"{int(sec // 60)} Min {int(sec % 60):02d} Sek"


def make_map(G, lat, lon, fleet, pois, weather_mode, plan_ier, plan_cls, near_hydrants, zoom: int = 12, fire_hazard: bool = False, wind_deg: float = 245.0):
    m = folium.Map(location=[lat, lon], zoom_start=zoom, max_zoom=19, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="🛰️ Satellit", max_zoom=19,
    ).add_to(m)

    if fire_hazard:
        folium.Circle([lat, lon], radius=50, color="#E11D48", fill=True, fill_opacity=0.15, tooltip="Absperrradius 50m").add_to(m)
        folium.Circle([lat, lon], radius=100, color="#E11D48", dash_array="4,4", fill=False, tooltip="Absperrradius 100m").add_to(m)
        smoke_rad = math.radians((wind_deg + 180) % 360)
        end_lat = lat + 0.0025 * math.cos(smoke_rad)
        end_lon = lon + 0.0038 * math.sin(smoke_rad)
        folium.PolyLine([(lat, lon), (end_lat, end_lon)], color="#E11D48", weight=10, opacity=0.35, tooltip="Rauchausbreitung (Live-Wind)").add_to(m)

    fg_hyd = folium.FeatureGroup(name="💧 Hydranten", show=True)
    for h in pois.get("hydrants", []):
        folium.CircleMarker([h["lat"], h["lon"]], radius=4, color="#06b6d4", fill=True,
                            tooltip=f"Hydrant ({h['name']})").add_to(fg_hyd)
    for h in near_hydrants:
        folium.CircleMarker([h["lat"], h["lon"]], radius=10, color="#E11D48", weight=3, fill=False,
                            tooltip=f"Nächster Hydrant: {h['dist']} m").add_to(m)
    fg_hyd.add_to(m)

    fg_med = folium.FeatureGroup(name="🏥 Krankenhäuser & Arztpraxen", show=True)
    for h in pois.get("hospitals", []):
        folium.Marker([h["lat"], h["lon"]], tooltip=f"🏥 {h['name']}",
                      icon=folium.Icon(color="green", icon="plus-sign")).add_to(fg_med)
    for d in pois.get("doctors", []):
        folium.CircleMarker([d["lat"], d["lon"]], radius=5, color="#10b981", fill=True,
                            tooltip=f"🩺 Arztpraxis: {d['name']}").add_to(fg_med)
    fg_med.add_to(m)

    if weather_mode == "flood_storm":
        for u, v, _, d in G.edges(keys=True, data=True):
            if d.get("is_blocked"):
                folium.PolyLine([(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])],
                                color="#991b1b", weight=5, dash_array="6,6", tooltip="Gesperrt").add_to(m)

    if plan_cls:
        for dv in plan_cls.dispatched:
            if dv.route.found:
                folium.PolyLine(dv.route.path_coords, color="#6b7280", weight=3, dash_array="8,8").add_to(m)
    if plan_ier:
        for dv in plan_ier.dispatched:
            if dv.route.found:
                folium.PolyLine(dv.route.path_coords, color="#E11D48",
                                weight=5, tooltip=f"IER: {dv.vehicle.name}").add_to(m)

    for v in fleet:
        ic = "red" if v.vehicle_type in ("HLF", "DLK") else ("darkblue" if v.vehicle_type == "Polizei" else "blue")
        folium.Marker([v.lat, v.lon], tooltip=f"{v.name} ({v.status})",
                      icon=folium.Icon(color=ic if v.status == "frei" else "gray")).add_to(m)

    folium.Marker([lat, lon], tooltip="Einsatzort", icon=folium.Icon(color="orange", icon="exclamation-sign")).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def main() -> None:
    st.set_page_config(page_title="IER — Integrierte Leitstelle", page_icon="🚑", layout="wide")
    st.markdown("""
    <style>
      .stApp { background-color: #0A0A0A; color: #F5F5F5; }
      h1, h2, h3 { letter-spacing: -0.03em !important; font-weight: 700 !important; color: #FAFAFA !important; }
      div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stMetric"] {
        background-color: #141414 !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 16px !important;
        padding: 16px !important;
      }
      button[kind="primary"] {
        background-color: #E11D48 !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
      }
    </style>
    """, unsafe_allow_html=True)

    if "city_name" not in st.session_state:
        st.session_state.city_name = "Passau / Fürstenzell"
        st.session_state.center = PRESET_CITIES["Passau / Fürstenzell"]
        st.session_state.hilfsfrist_sec = 12 * 60
        st.session_state.fleet, st.session_state.pois = fetch_real_infrastructure(*st.session_state.center)
        st.session_state.pos = st.session_state.center
        st.session_state.zoom = 12
        st.session_state.notes = ""
        st.session_state.active_incidents = []
        st.session_state.call_start = None

    free_cnt = sum(1 for v in st.session_state.fleet if v.status == "frei")
    st.title("🚑 IER – Integrierte Leitstelle")
    st.caption(
        f"Zentrale: **{st.session_state.city_name}** · Hilfsfrist: **{st.session_state.hilfsfrist_sec // 60} Min** · "
        f"🟢 **{free_cnt}/{len(st.session_state.fleet)} Fahrzeuge frei** · "
        f"📡 **{len(st.session_state.active_incidents)} aktive Einsätze**"
    )

    G = get_graph(st.session_state.city_name, *st.session_state.center)
    tab1, tab_track, tab2, tab3, tab4, tab5 = st.tabs(
        ["🚨 Leitstelle", "🛰️ Live-Tracking", "📡 Aktive Einsätze", "🚒 Flotte", "📊 Benchmark", "⚙️ Zentrale"]
    )

    with tab1:
        col_in, col_map = st.columns([1, 1.55])
        with col_in:
            st.subheader("Notruf-Annahme")
            address = st.text_input("Genaue Adresse (Einsatzort)", placeholder="z. B. Innstraße 40, Passau")
            if address and st.session_state.call_start is None:
                st.session_state.call_start = time.time()

            if st.button("📍 Auf Karte anzeigen", use_container_width=True) and address.strip():
                try:
                    loc = Nominatim(user_agent="ier_show", timeout=4).geocode(f"{address}, {st.session_state.city_name}, Deutschland")
                    if loc:
                        st.session_state.pos = (loc.latitude, loc.longitude)
                        st.session_state.zoom = 16
                except Exception:
                    pass
                st.rerun()

            notes = st.text_area("Notruf-Stichpunkte (KI wertet aus)", value=st.session_state.notes, height=100)
            st.session_state.notes = notes
            if notes and st.session_state.call_start is None:
                st.session_state.call_start = time.time()

            if st.session_state.call_start:
                st.caption(f"⏱️ Dispositions-Stoppuhr: **{int(time.time() - st.session_state.call_start)} Sek** (Ziel < 60s)")

            if st.button("Einsatzvorschlag berechnen", type="primary", use_container_width=True):
                if address.strip():
                    try:
                        loc = Nominatim(user_agent="ier_disp", timeout=4).geocode(f"{address}, {st.session_state.city_name}, Deutschland")
                        if loc:
                            st.session_state.pos = (loc.latitude, loc.longitude)
                            st.session_state.zoom = 16
                    except Exception:
                        pass

                parsed = parse_emergency_notes(notes)
                live_w = fetch_live_weather(*st.session_state.pos)
                w_mode = parsed.weather_mode or live_w["mode"]
                apply_weather_weights(G, w_mode)
                req = compute_requirements(parsed.category, parsed.num_injured, parsed.has_children, parsed.conditions)

                near_hyd = []
                if parsed.category == "Gebäudebrand":
                    near_hyd = sorted(
                        [{"dist": round(haversine_m(*st.session_state.pos, h["lat"], h["lon"])), **h}
                         for h in st.session_state.pois.get("hydrants", [])],
                        key=lambda x: x["dist"],
                    )[:3]

                hosp_info = None
                if parsed.num_injured > 0 and st.session_state.pois.get("hospitals"):
                    inc_n = snap_to_graph(G, *st.session_state.pos)
                    best_t, best_h = math.inf, None
                    for h in st.session_state.pois["hospitals"]:
                        r = astar_route(G, inc_n, snap_to_graph(G, h["lat"], h["lon"]))
                        if r.time_sec < best_t:
                            best_t, best_h = r.time_sec, h["name"]
                    if best_h:
                        hosp_info = f"{best_h} ({fmt_time(best_t)} ab Unfallort)"

                st.session_state.res = (
                    parsed, w_mode, live_w, req, near_hyd, hosp_info,
                    dispatch_ier(G, *st.session_state.pos, st.session_state.fleet, req),
                    dispatch_classical(G, *st.session_state.pos, st.session_state.fleet, req),
                )

            if "res" in st.session_state:
                parsed, w_mode, live_w, _, near_hyd, hosp_info, _, _ = st.session_state.res
                st.success("**KI-Analyse:** " + " · ".join(parsed.detected_tags))
                st.info(f"**Live-Wetter:** {live_w['text']} → **{WEATHER_MODES[w_mode]}**")
                if near_hyd:
                    st.info("**3 Nächste Hydranten:** " + ", ".join(f"{h['name']} ({h['dist']} m)" for h in near_hyd))
                if hosp_info:
                    st.success(f"**Zielklinik:** {hosp_info}")

        with col_map:
            res = st.session_state.get("res")
            f_map = make_map(
                G, *st.session_state.pos, st.session_state.fleet, st.session_state.pois,
                res[1] if res else "normal", res[6] if res else None, res[7] if res else None,
                res[4] if res else [], zoom=st.session_state.get("zoom", 12),
                fire_hazard=(res[0].category == "Gebäudebrand") if res else False,
                wind_deg=res[2].get("wind_deg", 245.0) if res else 245.0,
            )
            out = st_folium(f_map, height=460, use_container_width=True, key="map")
            if out and out.get("last_clicked"):
                c = out["last_clicked"]
                lw = fetch_live_weather(c["lat"], c["lon"])
                st.info(f"**Orts-Details:** `{c['lat']:.5f}, {c['lon']:.5f}` · {lw['text']}")

        if "res" in st.session_state:
            parsed, w_mode, live_w, req, _, hosp_info, p_ier, p_cls = st.session_state.res
            st.markdown("---")
            # Explainable AI Box
            reasons = []
            if p_cls.blocked_hit:
                reasons.append("Überflutete Unterführungen wurden im A*-Graphen gesperrt und umfahren.")
            if p_cls.missing_equip:
                reasons.append(f"Spezialausstattung ({', '.join(sorted(p_cls.missing_equip))}) wurde durch IER vollständig abgedeckt.")
            if not reasons:
                reasons.append("Optimale Fahrzeugkombination nach Live-Wetter und kürzestem Makespan gewählt.")
            st.info("**Warum diese Entscheidung? (Explainable AI):** " + " | ".join(reasons))

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Empfohlener Einsatzplan (IER)")
                st.metric("Ankunft aller Fahrzeuge", fmt_time(p_ier.makespan_sec))
                st.dataframe(pd.DataFrame([
                    {"Fahrzeug": d.vehicle.name, "Zeit": fmt_time(d.actual_time_sec),
                     "Ausstattung": ", ".join(sorted(d.vehicle.capabilities))}
                    for d in p_ier.dispatched
                ]), hide_index=True, use_container_width=True)
                b1, b2 = st.columns(2)
                if p_ier.dispatched and b1.button("Jetzt alarmieren", type="primary", use_container_width=True):
                    for d in p_ier.dispatched:
                        d.vehicle.status = "besetzt"
                        d.vehicle.busy_info = f"{parsed.category} · {address or 'Einsatzort'}"
                    st.session_state.active_incidents.insert(0, {
                        "id": f"EIN-{101 + len(st.session_state.active_incidents)}",
                        "cat": parsed.category,
                        "addr": address or f"{st.session_state.pos[0]:.4f}, {st.session_state.pos[1]:.4f}",
                        "pos": st.session_state.pos,
                        "start": time.time(),
                        "units": [d.vehicle.id for d in p_ier.dispatched],
                        "etas": {d.vehicle.id: d.actual_time_sec for d in p_ier.dispatched},
                        "hosp": hosp_info,
                    })
                    st.session_state.call_start = None
                    st.rerun()
                proto_txt = (
                    f"IER EINSATZPROTOKOLL\nZentrale: {st.session_state.city_name}\n"
                    f"Kategorie: {parsed.category}\nOrt: {address or st.session_state.pos}\n"
                    f"Wetter: {live_w['text']}\nMakespan: {fmt_time(p_ier.makespan_sec)}\n"
                    f"Einheiten: {', '.join(d.vehicle.name for d in p_ier.dispatched)}\n"
                )
                b2.download_button("Protokoll exportieren", data=proto_txt, file_name="ier_protokoll.txt", use_container_width=True)
            with c2:
                st.subheader("Vergleich: Herkömmliche Leitstelle")
                st.metric("Tatsächliche Ankunftszeit", fmt_time(p_cls.makespan_sec))
                for n in p_cls.notes:
                    st.warning(n)
                st.dataframe(pd.DataFrame([
                    {"Fahrzeug": d.vehicle.name, "Zeit": fmt_time(d.actual_time_sec),
                     "Sackgasse": "Ja" if d.blocked else "Nein"}
                    for d in p_cls.dispatched
                ]), hide_index=True, use_container_width=True)

    with tab_track:
        st.subheader("🛰️ Live-Tracking (FMS 3 Anfahrt → FMS 4 Vor Ort)")
        if not st.session_state.active_incidents:
            st.info("Aktuell keine Einheiten auf Anfahrt. Alarmiere im Tab „Leitstelle“ oder starte eine Großschadenslage.")
        else:
            for inc in st.session_state.active_incidents:
                elapsed = time.time() - inc["start"]
                st.markdown(f"**{inc['id']} · {inc['cat']}** — {inc['addr']}")
                for uid in inc["units"]:
                    eta_total = max(30.0, inc.get("etas", {}).get(uid, 300.0) / 10.0)
                    frac = min(1.0, elapsed / eta_total)
                    status_lbl = "FMS 4 · Am Einsatzort" if frac >= 1.0 else f"FMS 3 · Anfahrt ({int(frac * 100)} %)"
                    st.progress(frac, text=f"{uid} — {status_lbl}")

    with tab2:
        h_left, h_right = st.columns([3, 1.5])
        h_left.subheader("Laufende Einsätze & Nachalarmierung")
        if h_right.button("⚡ Großschadenslage (3 Notfälle)", type="primary", use_container_width=True):
            apply_weather_weights(G, "flood_storm")
            nodes_list = list(G.nodes())
            for sc_txt in ("LKW Unfall, 2 Verletzte, eingeklemmt", "Wohnungsbrand, 1 Person bewusstlos", "Keller überflutet"):
                p = parse_emergency_notes(sc_txt)
                r = compute_requirements(p.category, p.num_injured, p.has_children, p.conditions)
                nd = G.nodes[random.choice(nodes_list)]
                plan = dispatch_ier(G, nd["y"], nd["x"], st.session_state.fleet, r)
                if plan.dispatched:
                    for d in plan.dispatched:
                        d.vehicle.status = "besetzt"
                        d.vehicle.busy_info = f"Großlage: {p.category}"
                    st.session_state.active_incidents.insert(0, {
                        "id": f"EIN-{101 + len(st.session_state.active_incidents)}",
                        "cat": f"Großlage: {p.category}",
                        "addr": f"{nd['y']:.4f}, {nd['x']:.4f}",
                        "pos": (nd["y"], nd["x"]),
                        "start": time.time(),
                        "units": [d.vehicle.id for d in plan.dispatched],
                        "etas": {d.vehicle.id: d.actual_time_sec for d in plan.dispatched},
                        "hosp": None,
                    })
            st.rerun()

        if not st.session_state.active_incidents:
            st.info("Aktuell keine aktiven Einsätze.")
        for idx, inc in enumerate(list(st.session_state.active_incidents)):
            mins = int((time.time() - inc["start"]) // 60)
            with st.container(border=True):
                h1, h2 = st.columns([4, 1])
                h1.markdown(f"**{inc['id']} · {inc['cat']}** — {inc['addr']} *(läuft seit {mins} Min)*")
                if inc.get("hosp"):
                    h1.caption(f"Zielklinik: {inc['hosp']}")
                if h2.button("Einsatz beenden", key=f"end_{inc['id']}"):
                    for v in st.session_state.fleet:
                        if v.id in inc["units"]:
                            v.status = "frei"
                            v.busy_info = ""
                    st.session_state.active_incidents.pop(idx)
                    st.rerun()
                st.write("Alarmiert: " + ", ".join(inc["units"]))
                rcols = st.columns(5)
                for r_i, vtype in enumerate(("RTW", "NEF", "HLF", "DLK", "Polizei")):
                    if rcols[r_i].button(f"+ {vtype}", key=f"re_{inc['id']}_{vtype}"):
                        free = [v for v in st.session_state.fleet if v.status == "frei" and v.vehicle_type == vtype]
                        if free:
                            pick = free[0]
                            pick.status = "besetzt"
                            pick.busy_info = f"Nachalarmierung {inc['id']}"
                            inc["units"].append(pick.id)
                            st.rerun()
                        else:
                            st.warning(f"Kein freies Fahrzeug vom Typ {vtype} verfügbar.")

    with tab3:
        bc1, bc2, _ = st.columns([1.4, 1, 3])
        if bc1.button("🎲 Paralleleinsätze simulieren"):
            for v in st.session_state.fleet:
                v.status, v.busy_info = "frei", ""
            for vtype in ("HLF", "RTW", "Polizei"):
                grp = [v for v in st.session_state.fleet if v.vehicle_type == vtype]
                if len(grp) >= 2:
                    pick = random.choice(grp)
                    pick.status = "besetzt"
                    pick.busy_info = f"🚨 Paralleleinsatz · ⏱️ seit {random.randint(4, 20)} Min"
            st.rerun()
        if bc2.button("Alle frei setzen"):
            for v in st.session_state.fleet:
                v.status, v.busy_info = "frei", ""
            st.rerun()
        for i, v in enumerate(st.session_state.fleet):
            c1, c2, c3 = st.columns([2, 3, 1])
            c1.write(f"**{v.name}** ({v.station})")
            c2.caption(", ".join(sorted(v.capabilities)))
            if v.status == "besetzt" and getattr(v, "busy_info", ""):
                c2.markdown(f":red[{v.busy_info}]")
            v.status = "frei" if c3.toggle("Frei", v.status == "frei", key=f"f_{i}") else "besetzt"

    with tab4:
        n = st.slider("Anzahl Szenarien (N)", 10, 100, 50, 10)
        if st.button("🔬 Benchmark starten", type="primary"):
            prog = st.progress(0.0)
            st.session_state.bench = run_benchmark(G, n, "mixed", progress_cb=prog.progress)
            prog.empty()
        if "bench" in st.session_state:
            df_b, s = st.session_state.bench
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Ø Zeit IER", f"{s['b_avg_min']} Min", f"{s['b_avg_min'] - s['a_avg_min']:+.2f} Min", delta_color="inverse")
            k2.metric("Hilfsfrist IER", f"{s['b_hilfsfrist_pct']} %", f"{s['b_hilfsfrist_pct'] - s['a_hilfsfrist_pct']:+.1f} %")
            k3.metric("Verhinderte Fehler", s["prevented_errors"], f"{s['a_blocked']} Sackgassen", delta_color="off")
            k4.metric("Ø Rechenzeit", f"{s['avg_ms']} ms")
            st.pyplot(create_charts(df_b, s), use_container_width=True)

    with tab5:
        c1, c2 = st.columns([2, 1])
        city_input = c1.text_input("Ort / Stadt für die Zentrale", value=st.session_state.city_name)
        hf_in = c2.number_input("Hilfsfrist (Minuten)", 5, 20, st.session_state.hilfsfrist_sec // 60)
        if st.button("✅ Leitstelle auf diesen Ort umstellen", type="primary"):
            new_lat, new_lon = PRESET_CITIES.get(city_input, st.session_state.center)
            if city_input not in PRESET_CITIES:
                try:
                    loc = Nominatim(user_agent="ier_cfg", timeout=3).geocode(f"{city_input}, Deutschland")
                    if loc:
                        new_lat, new_lon = loc.latitude, loc.longitude
                except Exception:
                    pass
            st.session_state.city_name = city_input
            st.session_state.center = st.session_state.pos = (new_lat, new_lon)
            st.session_state.hilfsfrist_sec = int(hf_in) * 60
            st.session_state.fleet, st.session_state.pois = fetch_real_infrastructure(new_lat, new_lon)
            st.session_state.pop("res", None)
            st.rerun()


if __name__ == "__main__":
    main()
