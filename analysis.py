"""Mission statistics (Day 19) and configurable warnings (Day 20)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from schema import UNITS


# ---- battery ---------------------------------------------------------------
@dataclass(frozen=True)
class Battery:
    """Voltage range used to turn voltage into a rough charge percentage.

    The defaults suit a 6S Li-ion pack. Real discharge curves are not linear,
    so the percentage is an estimate.
    """
    full: float = 25.2
    empty: float = 19.8


def battery_percent(voltage, battery: Battery = Battery()):
    pct = (voltage - battery.empty) / (battery.full - battery.empty) * 100
    return np.clip(pct, 0, 100)


# ---- derived columns -------------------------------------------------------
SPEED_HALF_WINDOW = 5  # samples on each side used for the vertical speed


def vertical_speed(depth: pd.Series, t_min: pd.Series, k: int = SPEED_HALF_WINDOW) -> pd.Series:
    """Vertical speed in m/min (positive = descending), from a smoothed depth."""
    smooth = depth.rolling(5, center=True, min_periods=1).median()
    return (smooth.shift(-k) - smooth.shift(k)) / (t_min.shift(-k) - t_min.shift(k))


def prepare(df: pd.DataFrame, battery: Battery = Battery()) -> pd.DataFrame:
    """Add time_min, battery_pct and vertical_speed to a cleaned table."""
    out = df.copy()
    out["time_min"] = out["timestamp"] / 60
    out["battery_pct"] = battery_percent(out["voltage"], battery)
    out["vertical_speed"] = vertical_speed(out["depth"], out["time_min"])
    return out


# ---- statistics ------------------------------------------------------------
def _first(s: pd.Series):
    s = s.dropna()
    return float(s.iloc[0]) if len(s) else float("nan")


def _last(s: pd.Series):
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")


def mission_stats(df: pd.DataFrame, battery: Battery = Battery()) -> dict:
    """Headline numbers for a cleaned mission table."""
    d = prepare(df, battery) if "time_min" not in df else df
    duration_min = float(d["time_min"].max() - d["time_min"].min())
    depth = d["depth"]
    at_max = float(d.loc[depth.idxmax(), "time_min"]) if depth.notna().any() else float("nan")
    v_start, v_end = _first(d["voltage"]), _last(d["voltage"])
    speed = d["vertical_speed"]
    dt = d["timestamp"].diff().median()
    return {
        "duration_min": round(duration_min, 1),
        "samples": int(len(d)),
        "sample_rate_hz": round(1 / dt, 2) if dt and dt > 0 else float("nan"),
        "max_depth": round(float(depth.max()), 1),
        "max_depth_at_min": round(at_max, 1),
        "mean_depth": round(float(depth.mean()), 1),
        "temp_min": round(float(d["temperature"].min()), 1),
        "temp_mean": round(float(d["temperature"].mean()), 1),
        "temp_max": round(float(d["temperature"].max()), 1),
        "voltage_start": round(v_start, 2),
        "voltage_end": round(v_end, 2),
        "voltage_drop": round(v_start - v_end, 2),
        "discharge_v_per_min": round((v_start - v_end) / duration_min, 3) if duration_min else float("nan"),
        "battery_start_pct": round(float(battery_percent(v_start, battery))),
        "battery_end_pct": round(float(battery_percent(v_end, battery))),
        "max_roll": round(float(d["roll"].abs().max()), 1),
        "max_pitch": round(float(d["pitch"].abs().max()), 1),
        "max_descent": round(float(speed.max()), 1),
        "max_ascent": round(float(-speed.min()), 1),
    }


STAT_LABELS = [
    ("duration_min", "Mission duration", "min"),
    ("samples", "Samples", ""),
    ("sample_rate_hz", "Sample rate", "Hz"),
    ("max_depth", "Maximum depth", "m"),
    ("max_depth_at_min", "Time of maximum depth", "min"),
    ("mean_depth", "Average depth", "m"),
    ("temp_min", "Temperature, minimum", "°C"),
    ("temp_mean", "Temperature, average", "°C"),
    ("temp_max", "Temperature, maximum", "°C"),
    ("voltage_start", "Voltage at start", "V"),
    ("voltage_end", "Voltage at end", "V"),
    ("voltage_drop", "Voltage drop", "V"),
    ("discharge_v_per_min", "Discharge rate", "V/min"),
    ("battery_start_pct", "Battery at start (estimate)", "%"),
    ("battery_end_pct", "Battery at end (estimate)", "%"),
    ("max_roll", "Largest roll angle", "deg"),
    ("max_pitch", "Largest pitch angle", "deg"),
    ("max_descent", "Fastest descent", "m/min"),
    ("max_ascent", "Fastest ascent", "m/min"),
]


def stats_table(stats: dict) -> pd.DataFrame:
    return pd.DataFrame([{"statistic": label, "value": stats[key], "unit": unit}
                         for key, label, unit in STAT_LABELS])


# ---- warnings --------------------------------------------------------------
WARNING = "warning"
CRITICAL = "critical"


@dataclass(frozen=True)
class Thresholds:
    max_depth: float = 15.0           # m
    max_temperature: float = 35.0     # °C
    voltage_warning: float = 22.5     # V
    voltage_critical: float = 21.5    # V
    max_tilt: float = 30.0            # deg, roll or pitch
    max_vertical_speed: float = 10.0  # m/min
    min_duration_s: float = 3.0       # ignore blips shorter than this
    merge_gap_s: float = 5.0          # join events closer together than this


@dataclass(frozen=True)
class Event:
    rule: str
    severity: str
    metric: str        # which chart the event belongs to
    start_min: float
    end_min: float
    duration_s: float
    peak: float
    limit: float
    unit: str

    @property
    def message(self) -> str:
        return f"{self.rule}: peak {self.peak:g} {self.unit} (limit {self.limit:g} {self.unit})"


def _runs(mask: np.ndarray, t_s: np.ndarray, sample_s: float, th: Thresholds) -> list:
    """Start/end index of each stretch where the condition holds."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    runs = [(int(g[0]), int(g[-1])) for g in groups]
    merged = [runs[0]]
    for a, b in runs[1:]:
        if t_s[a] - t_s[merged[-1][1]] <= th.merge_gap_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if t_s[b] - t_s[a] + sample_s >= th.min_duration_s]


def find_warnings(df: pd.DataFrame, th: Thresholds = Thresholds()) -> list:
    """Stretches of the mission that break a threshold, sorted by start time."""
    d = df if "vertical_speed" in df else prepare(df)
    t_s = d["timestamp"].to_numpy()
    sample_s = float(np.median(np.diff(t_s))) if len(t_s) > 1 else 1.0
    tilt = np.maximum(d["roll"].abs(), d["pitch"].abs())
    speed = d["vertical_speed"]
    volt = d["voltage"]

    rules = [  # name, severity, metric, condition, series for the peak, limit, unit, peak is max?
        ("Depth limit exceeded", WARNING, "depth", d["depth"] > th.max_depth, d["depth"], th.max_depth, "m", True),
        ("High temperature", WARNING, "temperature", d["temperature"] > th.max_temperature,
         d["temperature"], th.max_temperature, "°C", True),
        ("Low battery", WARNING, "voltage", (volt < th.voltage_warning) & (volt >= th.voltage_critical),
         volt, th.voltage_warning, "V", False),
        ("Critical battery", CRITICAL, "voltage", volt < th.voltage_critical,
         volt, th.voltage_critical, "V", False),
        ("Excessive tilt", WARNING, "attitude", tilt > th.max_tilt, tilt, th.max_tilt, "deg", True),
        ("Fast descent", WARNING, "speed", speed > th.max_vertical_speed,
         speed, th.max_vertical_speed, "m/min", True),
        ("Fast ascent", WARNING, "speed", speed < -th.max_vertical_speed,
         -speed, th.max_vertical_speed, "m/min", True),
    ]
    events = []
    for rule, severity, metric, cond, series, limit, unit, peak_is_max in rules:
        mask = cond.fillna(False).to_numpy()
        for a, b in _runs(mask, t_s, sample_s, th):
            window = series.iloc[a:b + 1]
            peak = window.max() if peak_is_max else window.min()
            events.append(Event(rule, severity, metric, float(d["time_min"].iloc[a]),
                                float(d["time_min"].iloc[b]), round(float(t_s[b] - t_s[a] + sample_s), 1),
                                round(float(peak), 2), float(limit), unit))
    return sorted(events, key=lambda e: e.start_min)


def events_table(events: list) -> pd.DataFrame:
    cols = ["severity", "rule", "start_min", "end_min", "duration_s", "peak", "limit", "unit"]
    rows = [{c: getattr(e, c) for c in cols} for e in events]
    return pd.DataFrame(rows, columns=cols)


def overall_status(events: list) -> str:
    if any(e.severity == CRITICAL for e in events):
        return "Critical"
    return "Warning" if events else "Nominal"


# ---- text report -----------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *rows])


def report_markdown(name: str, stats: dict, events: list, messages: list, th: Thresholds) -> str:
    lines = [f"# Mission report: {name}", "", f"**Status:** {overall_status(events)}", "",
             "## Statistics", "", _md_table(stats_table(stats)), "", "## Warnings", ""]
    lines.append(_md_table(events_table(events)) if events else "No thresholds were exceeded.")
    lines += ["", "## Thresholds used", "",
              f"- Depth above {th.max_depth:g} m", f"- Temperature above {th.max_temperature:g} °C",
              f"- Voltage below {th.voltage_warning:g} V (warning) or {th.voltage_critical:g} V (critical)",
              f"- Roll or pitch beyond {th.max_tilt:g} deg",
              f"- Vertical speed above {th.max_vertical_speed:g} m/min",
              "", "## Data quality", ""]
    lines += [f"- {m}" for m in messages]
    return "\n".join(lines) + "\n"
