"""Simulated ROV mission logs (Day 16).

A depth profile drives everything else: temperature falls with depth, pitch
follows the vertical speed, and the battery drains faster under load. Real
data is not needed to develop and test the dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from schema import REQUIRED


@dataclass(frozen=True)
class Scenario:
    points: tuple                    # (minute, depth in m) control points
    temp_gradient: float = 0.07      # °C lost per metre of depth
    voltage_drop: float = 1.6        # total battery sag over the mission, V
    bursts: tuple = ()               # (minute, width_min, roll_deg, pitch_deg) current gusts
    smooth_s: float = 20.0           # smoothing of the depth profile, seconds


SCENARIOS = {
    # the profile from the project brief: down to 12.4 m and back, calm water
    "survey": Scenario(points=((0, 0), (5, 2.8), (10, 7.8), (15, 12.4), (20, 9.9), (25, 5.0), (30, 0))),
    # deeper than the default limit, battery runs very low
    "deep-dive": Scenario(points=((0, 0), (4, 12), (8, 19.5), (16, 20), (22, 9), (27, 1), (30, 0)),
                          temp_gradient=0.12, voltage_drop=4.3),
    # strong current gusts and a fast ascent
    "rough-water": Scenario(points=((0, 0), (3, 5), (9, 9), (14, 9.5), (15.7, 9.5), (16.2, 2), (20, 3),
                                    (26, 6), (30, 0)),
                            voltage_drop=3.1, smooth_s=8.0,
                            bursts=((8.5, 0.5, 24, 36), (18.5, 0.6, -33, 10), (24, 0.4, 18, -35))),
}


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    padded = np.pad(values, window, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="same")[window:-window]


def simulate(scenario: str = "survey", minutes: float = 30.0, hz: float = 1.0, seed: int = 7) -> pd.DataFrame:
    """One simulated mission as a table with the standard columns."""
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * hz) + 1
    t_s = np.arange(n) / hz
    t_min = t_s / 60

    xs, ys = zip(*sc.points)
    depth = _smooth(np.interp(t_min, xs, ys), max(int(sc.smooth_s * hz), 1))
    speed = np.gradient(depth, t_min)  # m/min

    temperature = 29.1 - sc.temp_gradient * depth + _smooth(rng.normal(0, 0.12, n), 15)

    burst_roll = np.zeros(n)
    burst_pitch = np.zeros(n)
    for minute, width, roll_amp, pitch_amp in sc.bursts:
        bump = np.exp(-0.5 * ((t_min - minute) / width) ** 2)
        burst_roll += roll_amp * bump
        burst_pitch += pitch_amp * bump
    roll = 1.5 * np.sin(2 * np.pi * t_s / 85 + rng.uniform(0, 6)) + _smooth(rng.normal(0, 1.0, n), 5) + burst_roll
    pitch = 0.8 * speed + _smooth(rng.normal(0, 0.8, n), 5) + burst_pitch

    heading = 180 + np.cumsum(_smooth(rng.normal(0, 0.35, n), 5)) + 8 * np.sin(2 * np.pi * t_min / 6)

    load = 0.5 + 0.5 * np.clip(np.abs(speed) / 5, 0, 1) + 0.4 * np.clip(np.abs(burst_roll) / 30, 0, 1)
    energy = np.cumsum(load) / load.sum()
    voltage = 25.2 - sc.voltage_drop * energy - 0.04 * load + rng.normal(0, 0.012, n)

    df = pd.DataFrame({
        "timestamp": t_s, "depth": depth + rng.normal(0, 0.04, n), "temperature": temperature,
        "roll": roll, "pitch": pitch, "yaw": heading % 360, "voltage": voltage,
    })
    df["timestamp"] = df["timestamp"].round(3)
    if float(hz).is_integer():
        df["timestamp"] = df["timestamp"].astype(int)  # 0, 1, 2 ... like a real log
    df["depth"] = df["depth"].clip(lower=0).round(2)
    df = df.round({"temperature": 2, "roll": 1, "pitch": 1, "yaw": 1, "voltage": 2})
    return df[list(REQUIRED)]


def inject_defects(df: pd.DataFrame, seed: int = 3):
    """Turn a clean mission into a messy log, like a real one.

    Returns (messy table of text, dict of what was injected).
    """
    rng = np.random.default_rng(seed)
    d = df.copy().astype(object)
    pool = list(rng.permutation(np.arange(40, len(d) - 40)))
    take = lambda k: [pool.pop() for _ in range(k)]
    cols = ["depth", "temperature", "roll", "pitch", "yaw", "voltage"]

    blank = take(6)
    for i, r in enumerate(blank):
        d.loc[r, cols[i % 6]] = None
    for r in take(2):
        d.loc[r, "temperature"] = "ERR"
    d.loc[take(1)[0], "depth"] = 9999            # impossible depth
    for r in take(2):
        d.loc[r, "temperature"] = -127           # sensor error code
    d.loc[take(1)[0], "depth"] = float(d.loc[pool[0], "depth"]) + 6.0   # depth spike
    for r in take(2):
        d.loc[r, "voltage"] = 0.0                # power dropouts

    dup_rows = take(3)
    gap_start = 700                               # 25 samples missing = a time gap
    removed = list(range(gap_start, gap_start + 25))
    duplicates = d.loc[dup_rows]
    d = d.drop(index=removed)
    d = pd.concat([d, duplicates])
    moved = d.index[300]                          # one row logged out of order
    d = pd.concat([d.drop(index=moved), d.loc[[moved]]])

    d["operator_note"] = ""
    d.columns = [" Timestamp", "Depth ", "TEMP", "roll", "pitch", "Yaw", "Voltage", "operator_note"]
    injected = {"blank": 6, "non_numeric": 2, "out_of_range": 3, "spikes": 3,
                "duplicates": 3, "gap_samples": 25}
    return d.reset_index(drop=True), injected
