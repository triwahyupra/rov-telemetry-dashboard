"""Read and clean a mission CSV (Day 17).

Steps: normalise headers -> parse time -> coerce numbers -> sort and drop
duplicate timestamps -> mask impossible values -> mask spikes -> fill short
gaps -> wrap angles. Every step is counted in a CleaningReport.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from schema import ALIASES, REQUIRED, SENSORS, SENSOR_NAMES


class TelemetryError(ValueError):
    """The file cannot be used as a mission log."""


@dataclass
class CleaningReport:
    rows_read: int = 0
    rows_kept: int = 0
    renamed: dict = field(default_factory=dict)       # original header -> standard name
    ignored_columns: list = field(default_factory=list)
    time_format: str = "seconds"
    bad_timestamps: int = 0
    duplicates: int = 0
    reordered: bool = False
    missing: dict = field(default_factory=dict)       # blank cells per sensor
    non_numeric: dict = field(default_factory=dict)   # text where a number belongs
    out_of_range: dict = field(default_factory=dict)  # physically impossible values
    spikes: dict = field(default_factory=dict)
    interpolated: int = 0                              # cells filled by interpolation
    unfilled: dict = field(default_factory=dict)      # cells still missing afterwards
    gaps: list = field(default_factory=list)          # (start_s, length_s) of time gaps
    median_dt: float = 0.0

    @property
    def problems(self) -> int:
        """Number of individual problems found (not counting renamed headers)."""
        return (self.bad_timestamps + self.duplicates + len(self.gaps)
                + sum(self.missing.values()) + sum(self.non_numeric.values())
                + sum(self.out_of_range.values()) + sum(self.spikes.values()))

    def messages(self) -> list:
        out = [f"Read {self.rows_read} rows, kept {self.rows_kept}."]
        if self.renamed:
            out.append("Renamed headers: " + ", ".join(f"{a} -> {b}" for a, b in self.renamed.items()) + ".")
        if self.ignored_columns:
            out.append("Ignored extra columns: " + ", ".join(self.ignored_columns) + ".")
        if self.time_format != "seconds":
            out.append(f"Timestamps were read as {self.time_format} and converted to seconds.")
        if self.bad_timestamps:
            out.append(f"Dropped {self.bad_timestamps} rows with an unreadable timestamp.")
        if self.duplicates:
            out.append(f"Removed {self.duplicates} duplicate timestamps.")
        if self.reordered:
            out.append("Rows were out of order and have been sorted by time.")
        for title, data in (("blank cells", self.missing), ("non-numeric values", self.non_numeric),
                            ("impossible values (outside the physical range)", self.out_of_range),
                            ("spikes", self.spikes)):
            if sum(data.values()):
                out.append(f"Found {sum(data.values())} {title}: "
                           + ", ".join(f"{k} {v}" for k, v in data.items() if v) + ".")
        if self.interpolated:
            out.append(f"Filled {self.interpolated} missing values by interpolation (short gaps only).")
        if sum(self.unfilled.values()):
            out.append(f"{sum(self.unfilled.values())} values could not be filled: "
                       + ", ".join(f"{k} {v}" for k, v in self.unfilled.items() if v) + ".")
        for start, length in self.gaps:
            out.append(f"Time gap of {length:g} s starting at {start:g} s (no samples recorded).")
        if self.problems == 0:
            out.append("No problems found.")
        return out


def _normalise_headers(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    names = []
    for original in df.columns:
        key = str(original).strip().lower().replace(" ", "_")
        key = ALIASES.get(key, key)
        if key != str(original).strip():
            report.renamed[str(original).strip()] = key
        names.append(key)
    df = df.copy()
    df.columns = names
    df = df.loc[:, ~pd.Index(names).duplicated()]  # keep the first of any repeated header
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise TelemetryError(
            f"Missing column(s): {', '.join(missing)}. "
            f"Found: {', '.join(map(str, df.columns))}. "
            f"Expected: {', '.join(REQUIRED)}.")
    report.ignored_columns = [c for c in df.columns if c not in REQUIRED]
    return df[list(REQUIRED)]


def _parse_time(col: pd.Series, report: CleaningReport) -> pd.Series:
    numeric = pd.to_numeric(col, errors="coerce")
    present = int(col.notna().sum())
    if present and numeric.notna().sum() >= 0.5 * present:
        return numeric
    try:
        parsed = pd.to_datetime(col, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(col, errors="coerce", utc=True)
    report.time_format = "date-times"
    return (parsed - parsed.min()).dt.total_seconds()


def hampel_mask(values: pd.Series, tolerance: float, window: int = 7, n_sigmas: float = 4.0) -> pd.Series:
    """True where a value jumps away from its neighbours (rolling median / MAD)."""
    median = values.rolling(window, center=True, min_periods=3).median()
    mad = (values - median).abs().rolling(window, center=True, min_periods=3).median()
    limit = np.maximum(n_sigmas * 1.4826 * mad, tolerance)
    return ((values - median).abs() > limit).fillna(False)


def clean(raw: pd.DataFrame, interpolate_limit: int = 5):
    """Clean a raw (all-text) table. Returns (clean DataFrame, CleaningReport)."""
    report = CleaningReport(rows_read=len(raw))
    if len(raw) == 0:
        raise TelemetryError("The file has a header but no data rows.")
    df = _normalise_headers(raw, report)

    # time: parse, drop unreadable, sort, remove duplicates, start at 0
    t = _parse_time(df["timestamp"], report)
    keep = t.notna()
    report.bad_timestamps = int((~keep).sum())
    df = df.assign(timestamp=t)[keep].reset_index(drop=True)
    if df.empty:
        raise TelemetryError("None of the timestamps could be read.")
    report.reordered = not df["timestamp"].is_monotonic_increasing
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates("timestamp", keep="first").reset_index(drop=True)
    report.duplicates = before - len(df)
    df["timestamp"] = df["timestamp"] - df["timestamp"].iloc[0]

    # numbers: count blanks, text, impossible values
    for col in SENSORS:
        text = df[col.name]
        numeric = pd.to_numeric(text, errors="coerce")
        report.missing[col.name] = int(text.isna().sum())
        report.non_numeric[col.name] = int((text.notna() & numeric.isna()).sum())
        impossible = (numeric < col.min) | (numeric > col.max)
        report.out_of_range[col.name] = int(impossible.sum())
        df[col.name] = numeric.mask(impossible)
        if col.wrap360:
            df[col.name] = df[col.name] % 360

    # spikes
    for col in SENSORS:
        if col.spike_tol is not None:
            mask = hampel_mask(df[col.name], col.spike_tol)
            report.spikes[col.name] = int(mask.sum())
            df.loc[mask, col.name] = np.nan

    # fill short gaps (time-based, only between valid samples)
    values = df[list(SENSOR_NAMES)]
    missing_before = int(values.isna().sum().sum())
    filled = values.set_axis(df["timestamp"]).interpolate(
        method="index", limit_area="inside").set_axis(df.index)
    for name in SENSOR_NAMES:  # leave long gaps empty instead of inventing data
        blank = values[name].isna()
        run_length = blank.groupby(blank.ne(blank.shift()).cumsum()).transform("sum")
        filled[name] = filled[name].mask(blank & (run_length > interpolate_limit))
    df[list(SENSOR_NAMES)] = filled
    report.interpolated = missing_before - int(df[list(SENSOR_NAMES)].isna().sum().sum())
    report.unfilled = {c: int(df[c].isna().sum()) for c in SENSOR_NAMES}

    # time gaps (rows that are missing altogether)
    dt = df["timestamp"].diff().dropna()
    report.median_dt = float(dt.median()) if len(dt) else 0.0
    if report.median_dt > 0:
        limit = max(3 * report.median_dt, 2.0)
        for i in dt.index[dt > limit]:
            report.gaps.append((float(df["timestamp"].iloc[i - 1]), float(dt[i])))

    report.rows_kept = len(df)
    return df, report


def read_and_clean(source, interpolate_limit: int = 5):
    """Read a CSV (path, bytes or file object) and clean it."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(bytes(source))
    try:
        raw = pd.read_csv(source, dtype=str, sep=None, engine="python",
                          encoding="utf-8-sig", skipinitialspace=True)
    except (pd.errors.EmptyDataError, csv.Error):
        raise TelemetryError("The file is empty or is not a readable CSV file.") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise TelemetryError(f"The file could not be read as CSV: {exc}") from None
    raw = raw.apply(lambda s: s.str.strip())
    return clean(raw, interpolate_limit)
