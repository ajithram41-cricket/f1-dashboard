#!/usr/bin/env python3
"""
F1 Telemetry & Strategy Dashboard — single-file edition
=========================================================
Everything in one file: pandas/numpy analysis, Flask backend, and the
HTML/CSS/JS frontend (served via render_template_string). No templates/
or static/ folders needed.

Run:
    pip install flask pandas numpy fastf1
    python f1_dashboard.py
Then open http://127.0.0.1:5050
"""

import os
import warnings
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template_string

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "_fastf1_cache")

app = Flask(__name__)
STATE = {"laps": None, "meta": None}

TEAM_COLORS = {
    "Red Bull Racing": "#3671C6", "Ferrari": "#E8002D", "Mercedes": "#27F4D2",
    "McLaren": "#FF8000", "Aston Martin": "#229971", "Alpine": "#FF87BC",
    "Williams": "#64C4FF", "RB": "#6692FF", "Sauber": "#52E252",
    "Haas F1 Team": "#B6BABD",
}

DRIVER_TEAMS = {
    "VER": "Red Bull Racing", "TSU": "Red Bull Racing",
    "LEC": "Ferrari", "HAM": "Ferrari",
    "RUS": "Mercedes", "ANT": "Mercedes",
    "NOR": "McLaren", "PIA": "McLaren",
    "ALO": "Aston Martin", "STR": "Aston Martin",
    "GAS": "Alpine", "COL": "Alpine",
    "ALB": "Williams", "SAI": "Williams",
    "HAD": "RB", "LAW": "RB",
    "HUL": "Sauber", "BOR": "Sauber",
    "OCO": "Haas F1 Team", "BEA": "Haas F1 Team",
}


def driver_color(driver):
    return TEAM_COLORS.get(DRIVER_TEAMS.get(driver, ""), "#9AA4B2")


# ==========================================================================
# DATA LOADING
# ==========================================================================

def load_fastf1_session(year, gp, session_code, cache_dir):
    try:
        import fastf1
        os.makedirs(cache_dir, exist_ok=True)
        fastf1.Cache.enable_cache(cache_dir)

        session = fastf1.get_session(int(year), gp, session_code)
        session.load(telemetry=False, weather=False, messages=False)
        laps = session.laps[["Driver", "LapNumber", "LapTime", "Stint",
                              "Compound", "TyreLife", "Sector1Time",
                              "Sector2Time", "Sector3Time"]].copy()
        laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()
        laps["Sector1"] = laps["Sector1Time"].dt.total_seconds()
        laps["Sector2"] = laps["Sector2Time"].dt.total_seconds()
        laps["Sector3"] = laps["Sector3Time"].dt.total_seconds()
        laps.dropna(subset=["LapTimeSeconds"], inplace=True)
        meta = {"source": "fastf1", "label": f"{year} {gp} ({session_code})"}
        return laps, meta
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def generate_sample_data(drivers=("VER", "NOR", "LEC", "HAM"), num_laps=55, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    compounds = ["SOFT", "MEDIUM", "HARD"]

    for driver in drivers:
        base_pace = rng.uniform(90.0, 92.5)
        stint = 1
        tyre_life = 0
        compound = rng.choice(compounds)
        pit_laps = sorted(rng.choice(range(10, num_laps - 5), size=2, replace=False))

        for lap in range(1, num_laps + 1):
            if lap in pit_laps:
                stint += 1
                tyre_life = 0
                compound = rng.choice([c for c in compounds if c != compound])
            tyre_life += 1

            deg_rate = {"SOFT": 0.045, "MEDIUM": 0.028, "HARD": 0.018}[compound]
            degradation = deg_rate * (tyre_life ** 1.15)
            noise = rng.normal(0, 0.15)
            fuel_effect = -0.03 * lap
            lap_time = base_pace + degradation + fuel_effect + noise

            s1 = lap_time * rng.uniform(0.30, 0.32)
            s2 = lap_time * rng.uniform(0.34, 0.36)
            s3 = lap_time - s1 - s2

            rows.append({
                "Driver": driver, "LapNumber": lap, "LapTimeSeconds": lap_time,
                "Stint": stint, "Compound": compound, "TyreLife": tyre_life,
                "Sector1": s1, "Sector2": s2, "Sector3": s3,
            })

    df = pd.DataFrame(rows)
    meta = {"source": "sample", "label": "Sample race data (synthetic)"}
    return df, meta


# ==========================================================================
# ANALYSIS
# ==========================================================================

def driver_summary(laps):
    out = []
    for driver, group in laps.groupby("Driver"):
        out.append({
            "driver": driver, "color": driver_color(driver),
            "laps": int(len(group)),
            "best": round(float(group["LapTimeSeconds"].min()), 3),
            "avg": round(float(group["LapTimeSeconds"].mean()), 3),
        })
    return sorted(out, key=lambda d: d["best"])


def lap_pace_series(laps, drivers):
    series = []
    for driver in drivers:
        df = laps[laps["Driver"] == driver].sort_values("LapNumber")
        series.append({
            "driver": driver, "color": driver_color(driver),
            "laps": df["LapNumber"].tolist(),
            "times": [round(float(t), 3) for t in df["LapTimeSeconds"]],
        })
    return series


def compute_tire_degradation(laps, driver):
    df = laps[laps["Driver"] == driver]
    stints, points = [], []
    for (stint, compound), group in df.groupby(["Stint", "Compound"]):
        x = group["TyreLife"].values
        y = group["LapTimeSeconds"].values
        for xi, yi in zip(x, y):
            points.append({"stint": int(stint), "compound": compound,
                            "x": float(xi), "y": round(float(yi), 3)})
        if len(group) < 3:
            continue
        slope, intercept = np.polyfit(x, y, 1)
        xs = [float(x.min()), float(x.max())]
        ys = [slope * xv + intercept for xv in xs]
        stints.append({
            "stint": int(stint), "compound": compound, "laps": int(len(group)),
            "deg_rate": round(float(slope), 4),
            "avg_lap_time": round(float(y.mean()), 3),
            "fit_x": xs, "fit_y": [round(v, 3) for v in ys],
        })
    return {"points": points, "stints": sorted(stints, key=lambda s: s["stint"])}


def compute_pace_delta(laps, driver_a, driver_b):
    a = laps[laps["Driver"] == driver_a].set_index("LapNumber")["LapTimeSeconds"]
    b = laps[laps["Driver"] == driver_b].set_index("LapNumber")["LapTimeSeconds"]
    df = pd.concat([a.rename(driver_a), b.rename(driver_b)], axis=1).dropna()
    df["Delta"] = df[driver_a] - df[driver_b]
    df["RollingDelta"] = df["Delta"].rolling(window=3, min_periods=1).mean()
    return {
        "laps": df.index.tolist(),
        "delta": [round(float(v), 3) for v in df["Delta"]],
        "rolling": [round(float(v), 3) for v in df["RollingDelta"]],
        "avg_delta": round(float(df["Delta"].mean()), 3),
    }


def simulate_pit_strategy(laps, driver, pit_loss=22.0):
    df = laps[laps["Driver"] == driver]
    total_laps = int(df["LapNumber"].max())
    stints = df.groupby("Stint")["LapTimeSeconds"].agg(["mean", "count"])
    actual_stops = len(stints) - 1
    actual_time = float(df["LapTimeSeconds"].sum()) + actual_stops * pit_loss

    avg_pace = float(df["LapTimeSeconds"].mean())
    scenarios = []
    for stops in range(0, 4):
        est_pace = avg_pace - stops * 0.25
        est_time = est_pace * total_laps + stops * pit_loss
        scenarios.append({
            "stops": stops, "est_total_time": round(est_time, 1),
            "est_avg_pace": round(est_pace, 3), "is_actual": stops == actual_stops,
        })
    best = min(scenarios, key=lambda s: s["est_total_time"])
    return {
        "scenarios": scenarios, "actual_time": round(actual_time, 1),
        "actual_stops": int(actual_stops), "best_stops": best["stops"],
    }


def sector_heatmap(laps, driver):
    df = laps[laps["Driver"] == driver].sort_values("LapNumber")
    matrix = df[["Sector1", "Sector2", "Sector3"]].to_numpy().T
    norm = (matrix - matrix.min(axis=1, keepdims=True)) / (
        matrix.max(axis=1, keepdims=True) - matrix.min(axis=1, keepdims=True) + 1e-9
    )
    return {
        "laps": df["LapNumber"].tolist(),
        "sectors": ["Sector 1", "Sector 2", "Sector 3"],
        "values": [[round(float(v), 4) for v in row] for row in matrix],
        "normalized": [[round(float(v), 4) for v in row] for row in norm],
    }


def require_data():
    if STATE["laps"] is None:
        return jsonify({"error": "No data loaded yet. Load sample or live data first."}), 400
    return None


# ==========================================================================
# FRONTEND (HTML + CSS + JS, all inline)
# ==========================================================================

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>F1 Telemetry &amp; Strategy Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root {
  --bg: #0A0C0F; --panel: #12161B; --panel-2: #1A1F26; --border: #242A32;
  --text: #E9EDF2; --muted: #7C8896; --accent: #FF1E2D; --accent-dim: #5C0F14;
  --teal: #00E0C6; --amber: #FFC400;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  --sans: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text); font-family:var(--sans); -webkit-font-smoothing:antialiased; }
h1,h2 { margin:0; }

.lights-overlay { position:fixed; inset:0; background:var(--bg); display:flex; flex-direction:column; align-items:center; justify-content:center; gap:28px; z-index:999; transition:opacity .35s ease; }
.lights-overlay.hidden { opacity:0; pointer-events:none; }
.lights-rig { display:flex; gap:18px; padding:18px 26px; background:var(--panel); border:1px solid var(--border); border-radius:10px; }
.bulb { width:28px; height:28px; border-radius:50%; background:var(--accent-dim); box-shadow:inset 0 0 6px rgba(0,0,0,.5); transition:background .15s ease, box-shadow .15s ease; }
.bulb.lit { background:var(--accent); box-shadow:0 0 18px 4px rgba(255,30,45,.65); }
.lights-caption { font-family:var(--mono); letter-spacing:.25em; font-size:12px; color:var(--muted); text-transform:uppercase; }
@media (prefers-reduced-motion: reduce) { .lights-overlay { display:none; } }

.app { max-width:1280px; margin:0 auto; padding:18px 22px 60px; }
.pitwall { display:flex; align-items:center; gap:24px; padding:16px 20px; background:var(--panel); border:1px solid var(--border); border-radius:10px; flex-wrap:wrap; }
.pitwall-id { display:flex; align-items:center; gap:10px; }
.pitwall-tag { font-family:var(--mono); font-size:11px; color:var(--bg); background:var(--accent); padding:3px 7px; border-radius:4px; font-weight:700; letter-spacing:.05em; }
.pitwall h1 { font-size:18px; font-weight:800; letter-spacing:-0.01em; text-transform:uppercase; }
.pitwall-session { flex:1; }
.session-pill { font-family:var(--mono); font-size:12px; color:var(--muted); background:var(--panel-2); border:1px solid var(--border); padding:6px 12px; border-radius:999px; display:inline-block; }
.session-pill.active { color:var(--teal); border-color:var(--teal); }
.pitwall-controls { display:flex; gap:10px; }

.btn { font-family:var(--sans); font-size:13px; font-weight:600; padding:9px 16px; border-radius:6px; border:1px solid var(--border); background:var(--panel-2); color:var(--text); cursor:pointer; transition:transform .08s ease, border-color .15s ease; }
.btn:hover { border-color:var(--muted); }
.btn:active { transform:scale(.97); }
.btn-accent { background:var(--accent); border-color:var(--accent); color:#fff; }
.btn-accent:hover { border-color:#fff; }
.btn-ghost { background:transparent; }
.btn-small { padding:6px 12px; font-size:12px; }

.live-form { margin-top:12px; display:flex; align-items:end; gap:14px; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 18px; flex-wrap:wrap; }
.live-form.hidden { display:none; }
.live-form label { display:flex; flex-direction:column; font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; gap:4px; }
.live-form input, .live-form select, .select { font-family:var(--mono); background:var(--panel-2); border:1px solid var(--border); color:var(--text); padding:8px 10px; border-radius:6px; font-size:13px; }
.live-hint { font-size:11px; color:var(--muted); max-width:260px; }

.main-grid { display:grid; grid-template-columns:220px 1fr; gap:18px; margin-top:18px; }
@media (max-width:820px) { .main-grid { grid-template-columns:1fr; } }

.sidebar { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; align-self:start; }
.sidebar-title { font-size:11px; text-transform:uppercase; letter-spacing:.1em; color:var(--muted); margin-bottom:12px; }
.empty-hint { color:var(--muted); font-size:13px; }
.driver-row { display:flex; align-items:center; gap:10px; padding:8px 6px; border-bottom:1px solid var(--border); font-family:var(--mono); font-size:12px; }
.driver-row:last-child { border-bottom:none; }
.swatch { width:10px; height:10px; border-radius:2px; flex-shrink:0; }
.driver-code { font-weight:700; width:38px; }
.driver-stats { color:var(--muted); margin-left:auto; text-align:right; }

.panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; min-height:480px; }
.tabs { display:flex; gap:4px; border-bottom:1px solid var(--border); margin-bottom:16px; flex-wrap:wrap; }
.tab { background:none; border:none; color:var(--muted); font-family:var(--sans); font-weight:600; font-size:13px; padding:10px 14px; cursor:pointer; border-bottom:2px solid transparent; }
.tab.active { color:var(--text); border-bottom-color:var(--accent); }
.tab-panel { display:none; }
.tab-panel.active { display:block; }

.panel-controls { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
.panel-label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.chip-picks { display:flex; gap:6px; flex-wrap:wrap; }
.chip { font-family:var(--mono); font-size:12px; padding:5px 10px; border-radius:999px; border:1px solid var(--border); background:var(--panel-2); color:var(--muted); cursor:pointer; }
.chip.selected { color:#fff; border-color:currentColor; }
.delta-avg { font-family:var(--mono); font-size:12px; color:var(--teal); margin-left:auto; }
.chart-box { position:relative; height:360px; }

.table-wrap { margin-top:16px; overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-family:var(--mono); font-size:12px; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
th { color:var(--muted); text-transform:uppercase; font-size:10px; letter-spacing:.05em; }
tr.actual-row { color:var(--amber); }

.strategy-summary { font-family:var(--mono); font-size:13px; color:var(--teal); margin-bottom:6px; }
.heatmap { display:flex; flex-direction:column; gap:3px; overflow-x:auto; padding-bottom:6px; }
.heatmap-row { display:flex; gap:3px; align-items:center; }
.heatmap-row .row-label { width:64px; flex-shrink:0; font-family:var(--mono); font-size:11px; color:var(--muted); }
.heatmap-cell { width:14px; height:22px; border-radius:2px; flex-shrink:0; }
.heatmap-legend { display:flex; align-items:center; gap:8px; margin-top:12px; font-family:var(--mono); font-size:11px; color:var(--muted); }
.legend-bar { width:160px; height:10px; border-radius:4px; background:linear-gradient(90deg,#1B9E5A,#FFC400,#E8002D); }
.hidden { display:none !important; }
</style>
</head>
<body>

<div id="lights-overlay" class="lights-overlay" aria-hidden="true">
  <div class="lights-rig">
    <span class="bulb"></span><span class="bulb"></span><span class="bulb"></span>
    <span class="bulb"></span><span class="bulb"></span>
  </div>
  <p class="lights-caption" id="lights-caption">FORMATION LAP</p>
</div>

<div class="app">
  <header class="pitwall">
    <div class="pitwall-id">
      <span class="pitwall-tag">P/W</span>
      <h1>TELEMETRY &amp; STRATEGY</h1>
    </div>
    <div class="pitwall-session"><span class="session-pill" id="session-pill">NO SESSION LOADED</span></div>
    <div class="pitwall-controls">
      <button class="btn btn-ghost" id="btn-sample">Load Sample Race</button>
      <button class="btn btn-accent" id="btn-live-toggle">Pull Live Session</button>
    </div>
  </header>

  <form id="live-form" class="live-form hidden">
    <label>Year<input type="number" id="live-year" value="2024" min="1950" max="2026"></label>
    <label>Grand Prix<input type="text" id="live-gp" value="Bahrain" placeholder="e.g. Monza"></label>
    <label>Session
      <select id="live-session">
        <option value="R">Race</option><option value="Q">Qualifying</option>
        <option value="FP1">Practice 1</option><option value="FP2">Practice 2</option><option value="FP3">Practice 3</option>
      </select>
    </label>
    <button type="submit" class="btn btn-accent">Pull Session</button>
    <span class="live-hint">Needs outbound access to F1 live-timing servers — falls back to sample data if unreachable.</span>
  </form>

  <div class="main-grid">
    <aside class="sidebar">
      <h2 class="sidebar-title">Drivers</h2>
      <div id="driver-list" class="driver-list"><p class="empty-hint">Load a session to see drivers here.</p></div>
    </aside>

    <main class="panel">
      <nav class="tabs" id="tabs">
        <button class="tab active" data-tab="pace">Lap Pace</button>
        <button class="tab" data-tab="degradation">Tire Degradation</button>
        <button class="tab" data-tab="delta">Pace Delta</button>
        <button class="tab" data-tab="strategy">Pit Strategy</button>
        <button class="tab" data-tab="sectors">Sector Heatmap</button>
      </nav>

      <section class="tab-panel active" id="panel-pace">
        <div class="panel-controls">
          <span class="panel-label">Compare drivers:</span>
          <div id="pace-driver-picks" class="chip-picks"></div>
          <button class="btn btn-small" id="btn-pace-refresh">Update Chart</button>
        </div>
        <div class="chart-box"><canvas id="chart-pace"></canvas></div>
      </section>

      <section class="tab-panel" id="panel-degradation">
        <div class="panel-controls"><span class="panel-label">Driver:</span><select id="deg-driver" class="select"></select></div>
        <div class="chart-box"><canvas id="chart-degradation"></canvas></div>
        <div class="table-wrap"><table id="table-degradation"></table></div>
      </section>

      <section class="tab-panel" id="panel-delta">
        <div class="panel-controls">
          <span class="panel-label">A:</span><select id="delta-a" class="select"></select>
          <span class="panel-label">B:</span><select id="delta-b" class="select"></select>
          <button class="btn btn-small" id="btn-delta-refresh">Compare</button>
          <span id="delta-avg" class="delta-avg"></span>
        </div>
        <div class="chart-box"><canvas id="chart-delta"></canvas></div>
      </section>

      <section class="tab-panel" id="panel-strategy">
        <div class="panel-controls"><span class="panel-label">Driver:</span><select id="strategy-driver" class="select"></select></div>
        <div id="strategy-summary" class="strategy-summary"></div>
        <div class="table-wrap"><table id="table-strategy"></table></div>
      </section>

      <section class="tab-panel" id="panel-sectors">
        <div class="panel-controls"><span class="panel-label">Driver:</span><select id="sector-driver" class="select"></select></div>
        <div id="heatmap" class="heatmap"></div>
        <div class="heatmap-legend"><span>FAST</span><div class="legend-bar"></div><span>SLOW</span></div>
      </section>
    </main>
  </div>
</div>

<script>
const state = { drivers: [], selectedPace: new Set(), charts: {} };

function runLights(caption, done) {
  const overlay = document.getElementById('lights-overlay');
  const bulbs = overlay.querySelectorAll('.bulb');
  document.getElementById('lights-caption').textContent = caption || 'LOADING';
  bulbs.forEach(b => b.classList.remove('lit'));
  overlay.classList.remove('hidden');
  let i = 0;
  const step = () => {
    if (i < bulbs.length) { bulbs[i].classList.add('lit'); i++; setTimeout(step, 160); }
    else { setTimeout(() => { bulbs.forEach(b => b.classList.remove('lit')); overlay.classList.add('hidden'); if (done) done(); }, 220); }
  };
  step();
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}

async function loadSample() {
  runLights('FORMATION LAP', async () => {
    try { onSessionLoaded(await api('/api/load/sample', { method:'POST' })); }
    catch (e) { alert(e.message); }
  });
}

async function loadLive(year, gp, sessionCode) {
  runLights('PULLING TELEMETRY', async () => {
    try {
      const data = await api('/api/load/live', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({year, gp, session: sessionCode}) });
      onSessionLoaded(data);
    } catch (e) { alert('Live session unavailable: ' + e.message + '\nTry "Load Sample Race" instead.'); }
  });
}

function onSessionLoaded(data) {
  state.drivers = data.drivers;
  const pill = document.getElementById('session-pill');
  pill.textContent = data.meta.label.toUpperCase();
  pill.classList.add('active');
  renderDriverList();
  populateAllDriverSelects();
  state.selectedPace = new Set(state.drivers.slice(0,4).map(d => d.driver));
  renderPaceChips();
  refreshPaceChart(); refreshDegradation(); refreshStrategy(); refreshHeatmap();
}

function renderDriverList() {
  const el = document.getElementById('driver-list'); el.innerHTML = '';
  state.drivers.forEach(d => {
    const row = document.createElement('div'); row.className = 'driver-row';
    row.innerHTML = `<span class="swatch" style="background:${d.color}"></span><span class="driver-code">${d.driver}</span><span class="driver-stats">best ${d.best}s · avg ${d.avg}s</span>`;
    el.appendChild(row);
  });
}

function populateAllDriverSelects() {
  const codes = state.drivers.map(d => d.driver);
  ['deg-driver','delta-a','delta-b','strategy-driver','sector-driver'].forEach(id => {
    document.getElementById(id).innerHTML = codes.map(c => `<option value="${c}">${c}</option>`).join('');
  });
  if (codes.length > 1) document.getElementById('delta-b').value = codes[1];
}

document.getElementById('tabs').addEventListener('click', (e) => {
  const btn = e.target.closest('.tab'); if (!btn) return;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
});

function renderPaceChips() {
  const el = document.getElementById('pace-driver-picks'); el.innerHTML = '';
  state.drivers.forEach(d => {
    const chip = document.createElement('span');
    chip.className = 'chip' + (state.selectedPace.has(d.driver) ? ' selected' : '');
    chip.style.color = state.selectedPace.has(d.driver) ? d.color : '';
    chip.textContent = d.driver;
    chip.onclick = () => { state.selectedPace.has(d.driver) ? state.selectedPace.delete(d.driver) : state.selectedPace.add(d.driver); renderPaceChips(); };
    el.appendChild(chip);
  });
}

async function refreshPaceChart() {
  if (state.selectedPace.size === 0) return;
  const data = await api('/api/lap-pace?drivers=' + encodeURIComponent([...state.selectedPace].join(',')));
  const ctx = document.getElementById('chart-pace');
  if (state.charts.pace) state.charts.pace.destroy();
  const allLaps = data.series.length ? data.series[0].laps : [];
  state.charts.pace = new Chart(ctx, {
    type: 'line',
    data: { labels: allLaps, datasets: data.series.map(s => ({ label: s.driver, data: s.times, borderColor: s.color, backgroundColor: s.color, pointRadius: 2, borderWidth: 2, tension: 0.15 })) },
    options: chartOptions('Lap Number', 'Lap Time (s)'),
  });
}

async function refreshDegradation() {
  const driver = document.getElementById('deg-driver').value; if (!driver) return;
  const data = await api('/api/degradation?driver=' + driver);
  const ctx = document.getElementById('chart-degradation');
  if (state.charts.degradation) state.charts.degradation.destroy();
  const compoundColor = { SOFT:'#E8002D', MEDIUM:'#FFC400', HARD:'#E9EDF2' };
  const byStint = {};
  data.points.forEach(p => { const key = `Stint ${p.stint} (${p.compound})`; (byStint[key] = byStint[key] || []).push({x:p.x, y:p.y, compound:p.compound}); });
  const scatterSets = Object.entries(byStint).map(([label, pts]) => ({ label, data: pts.map(p => ({x:p.x, y:p.y})), backgroundColor: compoundColor[pts[0].compound] || '#9AA4B2', pointRadius: 4, showLine: false }));
  const fitSets = data.stints.map(s => ({ label: `Fit S${s.stint}`, data: [{x:s.fit_x[0], y:s.fit_y[0]}, {x:s.fit_x[1], y:s.fit_y[1]}], borderColor: compoundColor[s.compound] || '#9AA4B2', borderDash:[6,4], borderWidth:2, pointRadius:0, showLine:true }));
  state.charts.degradation = new Chart(ctx, { type:'scatter', data:{ datasets:[...scatterSets, ...fitSets] }, options: chartOptions('Tyre Life (laps)', 'Lap Time (s)') });
  document.getElementById('table-degradation').innerHTML = `<tr><th>Stint</th><th>Compound</th><th>Laps</th><th>Deg Rate (s/lap)</th><th>Avg Lap (s)</th></tr>${data.stints.map(s => `<tr><td>${s.stint}</td><td>${s.compound}</td><td>${s.laps}</td><td>${s.deg_rate}</td><td>${s.avg_lap_time}</td></tr>`).join('')}`;
}

async function refreshDelta() {
  const a = document.getElementById('delta-a').value, b = document.getElementById('delta-b').value;
  if (!a || !b || a === b) return;
  const data = await api(`/api/pace-delta?a=${a}&b=${b}`);
  const ctx = document.getElementById('chart-delta');
  if (state.charts.delta) state.charts.delta.destroy();
  document.getElementById('delta-avg').textContent = `avg Δ ${data.avg_delta}s (${data.avg_delta >= 0 ? a + ' slower' : a + ' faster'})`;
  state.charts.delta = new Chart(ctx, {
    data: { labels: data.laps, datasets: [
      { type:'bar', label:'Lap delta', data:data.delta, backgroundColor: data.delta.map(v => v>=0 ? 'rgba(232,0,45,.45)' : 'rgba(54,113,198,.45)') },
      { type:'line', label:'3-lap rolling avg', data:data.rolling, borderColor:'#00E0C6', borderWidth:2.5, pointRadius:0, tension:0.2 },
    ]},
    options: chartOptions('Lap Number', `Delta (s) — +ve = ${a} slower`),
  });
}

async function refreshStrategy() {
  const driver = document.getElementById('strategy-driver').value; if (!driver) return;
  const data = await api('/api/pit-strategy?driver=' + driver);
  document.getElementById('strategy-summary').textContent = `Actual: ${data.actual_stops} stop(s), ~${data.actual_time}s total · Model suggests ${data.best_stops} stop(s) would be fastest (simplified, no traffic/safety cars).`;
  document.getElementById('table-strategy').innerHTML = `<tr><th>Stops</th><th>Est. Total Time (s)</th><th>Est. Avg Pace (s)</th><th></th></tr>${data.scenarios.map(s => `<tr class="${s.is_actual ? 'actual-row' : ''}"><td>${s.stops}</td><td>${s.est_total_time}</td><td>${s.est_avg_pace}</td><td>${s.is_actual ? '← actual' : ''}</td></tr>`).join('')}`;
}

async function refreshHeatmap() {
  const driver = document.getElementById('sector-driver').value; if (!driver) return;
  const data = await api('/api/sector-heatmap?driver=' + driver);
  const el = document.getElementById('heatmap'); el.innerHTML = '';
  data.sectors.forEach((label, rowIdx) => {
    const row = document.createElement('div'); row.className = 'heatmap-row';
    const rowLabel = document.createElement('span'); rowLabel.className = 'row-label'; rowLabel.textContent = label;
    row.appendChild(rowLabel);
    data.normalized[rowIdx].forEach(v => { const cell = document.createElement('div'); cell.className = 'heatmap-cell'; cell.style.background = heatColor(v); row.appendChild(cell); });
    el.appendChild(row);
  });
}

function heatColor(v) {
  const stops = [[27,158,90],[255,196,0],[232,0,45]];
  const seg = v < 0.5 ? 0 : 1; const t = v < 0.5 ? v/0.5 : (v-0.5)/0.5;
  const c0 = stops[seg], c1 = stops[seg+1] || stops[seg];
  const r = Math.round(c0[0]+(c1[0]-c0[0])*t), g = Math.round(c0[1]+(c1[1]-c0[1])*t), b = Math.round(c0[2]+(c1[2]-c0[2])*t);
  return `rgb(${r},${g},${b})`;
}

function chartOptions(xLabel, yLabel) {
  const gridColor = 'rgba(255,255,255,0.06)', textColor = '#7C8896';
  return {
    responsive:true, maintainAspectRatio:false, interaction:{mode:'nearest', intersect:false},
    plugins:{ legend:{ labels:{ color:'#E9EDF2', font:{ family:'ui-monospace, monospace', size:11 } } } },
    scales:{
      x:{ title:{display:true, text:xLabel, color:textColor}, ticks:{color:textColor}, grid:{color:gridColor} },
      y:{ title:{display:true, text:yLabel, color:textColor}, ticks:{color:textColor}, grid:{color:gridColor} },
    },
  };
}

document.getElementById('btn-sample').addEventListener('click', loadSample);
document.getElementById('btn-live-toggle').addEventListener('click', () => document.getElementById('live-form').classList.toggle('hidden'));
document.getElementById('live-form').addEventListener('submit', (e) => {
  e.preventDefault();
  loadLive(document.getElementById('live-year').value, document.getElementById('live-gp').value, document.getElementById('live-session').value);
});
document.getElementById('btn-pace-refresh').addEventListener('click', refreshPaceChart);
document.getElementById('deg-driver').addEventListener('change', refreshDegradation);
document.getElementById('btn-delta-refresh').addEventListener('click', refreshDelta);
document.getElementById('strategy-driver').addEventListener('change', refreshStrategy);
document.getElementById('sector-driver').addEventListener('change', refreshHeatmap);
window.addEventListener('DOMContentLoaded', () => document.getElementById('lights-overlay').classList.add('hidden'));
</script>
</body>
</html>
"""


# ==========================================================================
# ROUTES
# ==========================================================================

@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/api/load/sample", methods=["POST"])
def load_sample():
    laps, meta = generate_sample_data()
    STATE["laps"], STATE["meta"] = laps, meta
    return jsonify({"meta": meta, "drivers": driver_summary(laps)})


@app.route("/api/load/live", methods=["POST"])
def load_live():
    body = request.get_json(force=True) or {}
    year = body.get("year", 2024)
    gp = body.get("gp", "Bahrain")
    session_code = body.get("session", "R")

    laps, meta = load_fastf1_session(year, gp, session_code, CACHE_DIR)
    if laps is None:
        return jsonify({"error": meta, "fallback_available": True}), 502

    STATE["laps"], STATE["meta"] = laps, meta
    return jsonify({"meta": meta, "drivers": driver_summary(laps)})


@app.route("/api/drivers")
def drivers_route():
    err = require_data()
    if err: return err
    return jsonify({"meta": STATE["meta"], "drivers": driver_summary(STATE["laps"])})


@app.route("/api/lap-pace")
def lap_pace_route():
    err = require_data()
    if err: return err
    selected = [d.strip().upper() for d in request.args.get("drivers", "").split(",") if d.strip()]
    valid = set(STATE["laps"]["Driver"].unique())
    selected = [d for d in selected if d in valid] or list(valid)
    return jsonify({"series": lap_pace_series(STATE["laps"], selected)})


@app.route("/api/degradation")
def degradation_route():
    err = require_data()
    if err: return err
    driver = request.args.get("driver", "").upper()
    if driver not in set(STATE["laps"]["Driver"].unique()):
        return jsonify({"error": f"Unknown driver '{driver}'"}), 400
    return jsonify(compute_tire_degradation(STATE["laps"], driver))


@app.route("/api/pace-delta")
def pace_delta_route():
    err = require_data()
    if err: return err
    a, b = request.args.get("a", "").upper(), request.args.get("b", "").upper()
    valid = set(STATE["laps"]["Driver"].unique())
    if a not in valid or b not in valid or a == b:
        return jsonify({"error": "Provide two distinct, valid driver codes."}), 400
    return jsonify(compute_pace_delta(STATE["laps"], a, b))


@app.route("/api/pit-strategy")
def pit_strategy_route():
    err = require_data()
    if err: return err
    driver = request.args.get("driver", "").upper()
    if driver not in set(STATE["laps"]["Driver"].unique()):
        return jsonify({"error": f"Unknown driver '{driver}'"}), 400
    return jsonify(simulate_pit_strategy(STATE["laps"], driver))


@app.route("/api/sector-heatmap")
def sector_heatmap_route():
    err = require_data()
    if err: return err
    driver = request.args.get("driver", "").upper()
    if driver not in set(STATE["laps"]["Driver"].unique()):
        return jsonify({"error": f"Unknown driver '{driver}'"}), 400
    return jsonify(sector_heatmap(STATE["laps"], driver))


if __name__ == "__main__":
    app.run(debug=True, port=5050)
