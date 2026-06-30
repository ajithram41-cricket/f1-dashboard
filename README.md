# F1 Telemetry & Strategy Dashboard

A single-file web app for analyzing Formula 1 race data — tire degradation, driver pace deltas, pit-stop strategy simulation, and sector time heatmaps — built with **pandas**, **numpy**, **Flask**, and a **Chart.js**-powered frontend.

Pulls real session data via the [FastF1](https://docs.fastf1.dev/) API, or falls back to a built-in synthetic race generator so the app always runs, even offline.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/flask-backend-black)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

- **Live or sample data** — pull a real FastF1 session (year, Grand Prix, session type) or generate a realistic synthetic race instantly, offline.
- **Lap pace comparison** — interactive multi-driver line chart, color-coded by team.
- **Tire degradation curves** — per-stint lap time vs. tyre life, with a `numpy.polyfit` linear fit per compound and a degradation-rate table.
- **Driver pace delta** — lap-by-lap gap between two drivers with a `pandas.rolling` 3-lap average.
- **Pit-stop strategy simulation** — compares the driver's actual stop count against 0–3 stop scenarios to estimate the fastest strategy.
- **Sector time heatmap** — color-coded grid (green→red) of sector times across the race.
- **Single file** — backend, API, and the entire HTML/CSS/JS frontend live in one `f1_dashboard.py`. No build step, no separate template/static folders.

## Demo

A "lights out" sequence (inspired by an F1 race start) plays while data loads, then the dashboard reveals five tabs: Lap Pace, Tire Degradation, Pace Delta, Pit Strategy, and Sector Heatmap.

## Getting started

### Prerequisites

- Python 3.9+

### Install

```bash
git clone https://github.com/ajithramb/f1-telemetry-dashboard.git
cd f1-telemetry-dashboard
pip install flask pandas numpy fastf1
```

### Run

```bash
python f1_dashboard.py
```

Open **http://127.0.0.1:5050** in your browser.

## Usage

1. Click **Load Sample Race** for instant offline data, or **Pull Live Session** and enter a year, Grand Prix, and session type (Race / Qualifying / Practice) to fetch real FastF1 data.
   - Live data requires outbound network access to F1 live-timing servers. If unreachable, the app shows an error and you can fall back to sample data.
2. Browse the sidebar for a quick driver summary (best lap, average lap).
3. Use the tabs to explore each analysis. Most charts let you pick which driver(s) to inspect via dropdowns or toggleable chips.

## API reference

The frontend talks to a small JSON API exposed by the same Flask app:

| Endpoint | Method | Description |
|---|---|---|
| `/api/load/sample` | POST | Generate synthetic race data |
| `/api/load/live` | POST | Body: `{year, gp, session}` — pulls a real FastF1 session |
| `/api/drivers` | GET | Driver summary for the current session |
| `/api/lap-pace?drivers=VER,NOR` | GET | Lap time series per driver |
| `/api/degradation?driver=VER` | GET | Per-stint degradation points + linear fit |
| `/api/pace-delta?a=VER&b=NOR` | GET | Lap-by-lap delta + rolling average |
| `/api/pit-strategy?driver=VER` | GET | 0–3 stop scenario comparison |
| `/api/sector-heatmap?driver=VER` | GET | Normalized sector time matrix |

## Project structure

```
f1-telemetry-dashboard/
└── f1_dashboard.py   # everything — analysis, Flask routes, embedded HTML/CSS/JS
```

## Tech stack

- **Backend**: Flask, pandas, numpy
- **Data source**: [FastF1](https://docs.fastf1.dev/) (live) + synthetic generator (offline fallback)
- **Frontend**: vanilla HTML/CSS/JS, [Chart.js](https://www.chartjs.org/) via CDN — no build tools, no npm

## Limitations

- Single in-memory session — this is a local, single-user tool rather than a multi-tenant service.
- The pit-strategy model is intentionally simplified (no safety cars, traffic, or weather); it illustrates the pit-loss vs. tyre-freshness trade-off rather than predicting real race outcomes.
- FastF1 needs outbound access to F1's live-timing servers — restricted networks will need to rely on sample data.

## License

MIT — see [LICENSE](LICENSE) for details.

## Acknowledgments

- [FastF1](https://github.com/theOehrly/Fast-F1) for the timing data API
- [Chart.js](https://www.chartjs.org/) for charting

## Credits
- github @ajithram41-cricket https://github.com/ajithram41-cricket
- Linkedin https://www.linkedin.com/in/ajithram-cs/
