"""Sensor data structure of an ROV mission log (Day 15)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    unit: str
    description: str
    min: float | None = None       # physically possible range, used by the cleaner
    max: float | None = None
    spike_tol: float | None = None  # smallest jump (in the unit) that counts as a spike
    wrap360: bool = False           # angle that should be wrapped into 0-360


TIMESTAMP = Column("timestamp", "s", "Seconds since the start of the mission (a date-time also works)")

SENSORS = (
    Column("depth", "m", "Depth below the surface", -2, 6000, spike_tol=1.0),
    Column("temperature", "°C", "Water temperature", -5, 60, spike_tol=1.5),
    Column("roll", "deg", "Rotation around the long axis", -180, 180),
    Column("pitch", "deg", "Nose up (+) or down (-)", -90, 90),
    Column("yaw", "deg", "Heading, wrapped into 0-360", -360, 360, wrap360=True),
    Column("voltage", "V", "Battery voltage", 0, 60, spike_tol=0.5),
)

COLUMNS = (TIMESTAMP, *SENSORS)
REQUIRED = tuple(c.name for c in COLUMNS)
SENSOR_NAMES = tuple(c.name for c in SENSORS)
UNITS = {c.name: c.unit for c in COLUMNS}

# Header names that other loggers commonly use
ALIASES = {
    "time": "timestamp", "t": "timestamp", "time_s": "timestamp",
    "temp": "temperature", "temp_c": "temperature", "water_temp": "temperature",
    "heading": "yaw", "volt": "voltage", "vbat": "voltage", "battery_voltage": "voltage",
}

EXAMPLE_CSV = (
    "timestamp,depth,temperature,roll,pitch,yaw,voltage\n"
    "0,0,29.1,0,0,180,25.2\n"
    "1,0.5,29.0,1,2,181,25.1\n"
    "2,1.2,28.9,1,1,182,25.0\n"
)


def schema_rows() -> list:
    """The data structure as rows for a table."""
    rows = []
    for c in COLUMNS:
        limit = "" if c.min is None else f"{c.min:g} to {c.max:g}"
        rows.append({"column": c.name, "unit": c.unit, "description": c.description,
                     "valid range": limit})
    return rows
