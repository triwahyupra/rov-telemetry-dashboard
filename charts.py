"""Plotly figures for the dashboard (Day 18)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis import CRITICAL, Battery, Thresholds, battery_percent

BLUE = "#2f6fb5"
GREEN = "#2e9e6b"
ORANGE = "#e08a00"
RED = "#d62828"
PURPLE = "#7b5ea7"
SHADE = {"warning": "rgba(224,138,0,0.18)", CRITICAL: "rgba(214,40,40,0.18)"}


def with_gap_breaks(df: pd.DataFrame, gaps: list) -> pd.DataFrame:
    """Insert an empty row in each time gap so lines are not drawn across it."""
    if not gaps:
        return df
    breaks = pd.DataFrame({"timestamp": [start + length / 2 for start, length in gaps]})
    breaks["time_min"] = breaks["timestamp"] / 60
    return pd.concat([df, breaks]).sort_values("timestamp").reset_index(drop=True)


def _base(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=16)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    return fig


def _shade(fig: go.Figure, events: list, metrics: tuple, **kwargs) -> None:
    for e in events:
        if e.metric in metrics:
            fig.add_vrect(x0=e.start_min, x1=max(e.end_min, e.start_min + 0.05), fillcolor=SHADE[e.severity],
                          line_width=0, layer="below", **kwargs)


def _time_axis(fig: go.Figure, **kwargs) -> None:
    fig.update_xaxes(title_text="Time (min)", ticksuffix=" min", **kwargs)


def depth_chart(df, events, th: Thresholds, gaps=()) -> go.Figure:
    d = with_gap_breaks(df, list(gaps))
    fig = go.Figure(go.Scatter(x=d["time_min"], y=d["depth"], mode="lines", name="Depth",
                               line=dict(color=BLUE, width=2), connectgaps=False,
                               hovertemplate="%{y:.1f} m"))
    top = float(df["depth"].max())
    show_limit = th.max_depth <= top * 1.6 + 2
    bottom = max(top, th.max_depth if show_limit else 0) * 1.06 + 0.5
    if show_limit:
        fig.add_hline(y=th.max_depth, line=dict(color=RED, dash="dash", width=1.5),
                      annotation_text="Depth limit", annotation_position="bottom right")
    fig.update_yaxes(range=[bottom, -0.04 * bottom], title_text="Depth (m)", ticksuffix=" m")
    _shade(fig, events, ("depth",))
    _time_axis(fig)
    return _base(fig, "Mission depth profile")


def battery_chart(df, events, th: Thresholds, battery: Battery = Battery(), gaps=()) -> go.Figure:
    d = with_gap_breaks(df, list(gaps))
    fig = go.Figure(go.Scatter(
        x=d["time_min"], y=d["voltage"], mode="lines", name="Voltage", line=dict(color=BLUE, width=2),
        connectgaps=False, customdata=battery_percent(d["voltage"], battery),
        hovertemplate="%{y:.2f} V (about %{customdata:.0f}%)"))
    fig.add_hline(y=th.voltage_warning, line=dict(color=ORANGE, dash="dash", width=1.5),
                  annotation_text="Warning", annotation_position="top right")
    fig.add_hline(y=th.voltage_critical, line=dict(color=RED, dash="dash", width=1.5),
                  annotation_text="Critical", annotation_position="top right")
    low = min(float(df["voltage"].min()), th.voltage_critical) - 0.3
    high = max(float(df["voltage"].max()), th.voltage_warning) + 0.3
    fig.update_yaxes(range=[low, high], title_text="Voltage (V)", ticksuffix=" V")
    _shade(fig, events, ("voltage",))
    _time_axis(fig)
    return _base(fig, "Battery voltage")


def temperature_chart(df, events, th: Thresholds, gaps=()) -> go.Figure:
    d = with_gap_breaks(df, list(gaps))
    fig = go.Figure(go.Scatter(x=d["time_min"], y=d["temperature"], mode="lines", name="Temperature",
                               line=dict(color=GREEN, width=2), connectgaps=False,
                               hovertemplate="%{y:.1f} °C"))
    low, high = float(df["temperature"].min()), float(df["temperature"].max())
    if th.max_temperature <= high + 5:
        fig.add_hline(y=th.max_temperature, line=dict(color=RED, dash="dash", width=1.5),
                      annotation_text="Limit", annotation_position="top right")
        high = max(high, th.max_temperature)
    pad = max((high - low) * 0.15, 0.3)
    fig.update_yaxes(range=[low - pad, high + pad], title_text="Temperature (°C)", ticksuffix=" °C")
    _shade(fig, events, ("temperature",))
    _time_axis(fig)
    return _base(fig, "Water temperature")


def attitude_chart(df, events, th: Thresholds, gaps=()) -> go.Figure:
    d = with_gap_breaks(df, list(gaps))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        row_heights=[0.6, 0.4], subplot_titles=("Roll and pitch", "Heading (yaw)"))
    fig.add_trace(go.Scatter(x=d["time_min"], y=d["roll"], name="Roll", mode="lines",
                             line=dict(color=BLUE, width=1.5), connectgaps=False,
                             hovertemplate="%{y:.1f}°"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["time_min"], y=d["pitch"], name="Pitch", mode="lines",
                             line=dict(color=ORANGE, width=1.5), connectgaps=False,
                             hovertemplate="%{y:.1f}°"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["time_min"], y=d["yaw"], name="Yaw", mode="markers",
                             marker=dict(color=PURPLE, size=3), hovertemplate="%{y:.0f}°"), row=2, col=1)
    for sign in (1, -1):
        fig.add_hline(y=sign * th.max_tilt, line=dict(color=RED, dash="dash", width=1), row=1, col=1)
    _shade(fig, events, ("attitude",), row=1, col=1)
    fig.update_yaxes(title_text="Angle (deg)", row=1, col=1)
    fig.update_yaxes(title_text="Heading (deg)", range=[0, 360], tickvals=[0, 90, 180, 270, 360],
                     row=2, col=1)
    fig.update_xaxes(title_text="Time (min)", ticksuffix=" min", row=2, col=1)
    return _base(fig, "Attitude", height=480)
