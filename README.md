# ROV Telemetry Dashboard

Visualize ROV sensor measurements from a mission log. Load a CSV, let the cleaner fix common logging problems, and get a depth profile, battery curve, temperature and attitude charts, mission statistics, and warnings against thresholds you can change.

It works offline on CSV files. Real-time telemetry (for example from ROS) is left for a later version.

**Live demo:** _add your Streamlit Cloud link here_

## Screenshots

| Overview | Warnings | Data quality |
|---|---|---|
| ![Overview](assets/01-overview.png) | ![Warnings](assets/02-warnings.png) | ![Data quality](assets/03-data-quality.png) |

## Features

- **Charts (Plotly):** depth profile with 0 m at the top, battery voltage with warning and critical lines, water temperature, roll and pitch, and heading. Hover shows exact values, and the battery chart also shows the estimated charge.
- **Mission statistics:** duration, maximum and average depth, temperature range, voltage drop and discharge rate, estimated battery left, largest tilt, fastest descent and ascent.
- **Configurable warnings:** depth, temperature, battery (warning and critical), tilt, and vertical speed. Each event shows its start, duration and peak value, and is shaded on the charts.
- **Data cleaning:** fixes what real logs contain and reports every repair (see below).
- **Exports:** cleaned data (CSV), warnings (CSV) and a mission report (Markdown).
- **Command line:** generate simulated missions and check a log with an exit code, so it can gate a script.

## Data format

```csv
timestamp,depth,temperature,roll,pitch,yaw,voltage
0,0,29.1,0,0,180,25.2
1,0.5,29.0,1,2,181,25.1
2,1.2,28.9,1,1,182,25.0
```

| Column | Unit | Meaning | Valid range |
|---|---|---|---|
| timestamp | s | Seconds since the start (a date-time also works) | |
| depth | m | Depth below the surface | -2 to 6000 |
| temperature | °C | Water temperature | -5 to 60 |
| roll | deg | Rotation around the long axis | -180 to 180 |
| pitch | deg | Nose up (+) or down (-) | -90 to 90 |
| yaw | deg | Heading, wrapped into 0-360 | -360 to 360 |
| voltage | V | Battery voltage | 0 to 60 |

Header names are case-insensitive, extra columns are ignored, and common aliases (`time`, `temp`, `heading`, `vbat`) are understood. Comma and semicolon separators both work.

## How the data is processed

```
CSV file → read → clean → derive → statistics and warnings → charts
```

| Cleaning step | What it does |
|---|---|
| Headers | Trims and lowercases names, maps aliases, ignores extra columns, and stops with a clear message if a column is missing |
| Time | Reads seconds or date-times, drops unreadable rows, sorts rows that are out of order, removes duplicate timestamps (keeps the first), starts the clock at 0 |
| Numbers | Counts blank cells and text where a number belongs (`ERR`) |
| Impossible values | Masks values outside the physical range, such as 9999 m or the `-127` °C error code of some temperature sensors |
| Spikes | Masks one-sample jumps in depth, temperature and voltage with a rolling median filter. Normal noise and real dives are left alone |
| Short gaps | Fills up to 5 missing samples in a row by interpolation. Longer gaps stay empty instead of inventing data |
| Time gaps | Reports stretches where no samples were recorded and breaks the chart line there |
| Angles | Wraps yaw into 0-360 |

Derived columns: time in minutes, battery charge in percent, and vertical speed in m/min (from the smoothed depth).

## Warnings

| Rule | Default | Severity |
|---|---|---|
| Depth limit exceeded | depth above 15 m | warning |
| High temperature | above 35 °C | warning |
| Low battery | voltage below 22.5 V | warning |
| Critical battery | voltage below 21.5 V | critical |
| Excessive tilt | roll or pitch beyond 30° | warning |
| Fast descent / ascent | vertical speed above 10 m/min | warning |

All limits are set in the sidebar. A condition must last at least 3 s to count, and events less than 5 s apart are merged, so a single noisy sample does not raise an alarm. The overall status is Nominal, Warning or Critical.

The battery percentage is a linear estimate between a full and an empty voltage (default 25.2 V and 19.8 V, a 6S Li-ion pack). Real batteries do not discharge linearly, so treat it as a rough guide.

## Sample missions

`sample_data/` holds four **simulated** missions, 30 minutes at 1 Hz. They are not from a real ROV.

| Mission | Status | What it shows |
|---|---|---|
| 01 survey | Nominal | Calm dive to 12.4 m and back. Voltage 25.2 to 23.6 V, about 70% left |
| 02 deep dive | Critical | Depth limit exceeded from 5.6 to 18.7 min (peak 20.1 m), low battery from 18.7 min, critical battery from 25.2 min (down to 20.9 V) |
| 03 rough water | Warning | Three tilt events (up to 36.9°), a fast ascent (15.2 m/min at 15.8 min), low battery in the last 4 minutes |
| 04 dirty log | Nominal | Mission 01 with errors added, to show the cleaner |

**Mission 04 in detail:** 1779 rows read, 1776 kept. The cleaner found and repaired 3 duplicate timestamps, rows out of order, 6 blank cells, 2 `ERR` values, 3 impossible values (including `-127` °C and 9999 m), 3 spikes (a depth jump and two voltage dropouts), and reported a 26 s gap. After cleaning, the statistics match mission 01 (12.4 m, 70% battery), and a test checks that depth, temperature and voltage stay within 0.3 of the original signal.

Regenerate the files with `python scripts/make_sample_data.py`.

## Run locally

```powershell
git clone https://github.com/triwahyupra/rov-telemetry-dashboard.git
cd rov-telemetry-dashboard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose a sample mission in the sidebar, or switch to **Upload CSV** (the sidebar offers a CSV template).

## Command line

```powershell
# write a simulated mission (survey, deep-dive, rough-water or dirty)
python cli.py generate deep-dive --out missions\deep.csv

# clean a log, check it, and write a report
python cli.py check missions\deep.csv --report report.md --cleaned cleaned.csv
```

`check` accepts every threshold (`--max-depth`, `--voltage-warning`, and so on). Its exit code is 1 when a critical event is found. Use `--fail-on warning` to also fail on warnings, or `--fail-on never`. It returns 2 for a file that cannot be read.

## Project structure

```
├── app.py            # Streamlit dashboard
├── schema.py         # Sensor data structure and valid ranges
├── cleaning.py       # CSV reading and cleaning
├── analysis.py       # Statistics, battery estimate, warnings, report
├── charts.py         # Plotly figures
├── simulator.py      # Simulated missions and injected defects
├── cli.py            # Command line
├── scripts/          # Sample data generator
├── sample_data/      # Four simulated mission logs
├── tests/            # 55 tests
└── assets/           # Screenshots
```

Run the tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

## Limitations

- The sample data is simulated. Real logs will have their own quirks, so the cleaning rules and thresholds should be tuned on real data.
- The cleaner assumes timestamps in seconds (or date-times) and one mission per file.
- Spike removal works on depth, temperature and voltage. A real one-sample change in those signals would also be removed, though normal dives and discharge are not affected.
- Ranges and thresholds are generic defaults, not limits for a specific vehicle.
- The vertical speed comes from a smoothed depth, so very short manoeuvres are averaged out.
- There is no position data, so the dashboard has no map or track.

## Next steps

- Read ROS 2 bags (rosbag2) directly
- Live telemetry instead of files
- Compare several missions side by side
- Position track and map once the log has coordinates
- Per-vehicle threshold profiles saved to a file

## Tech

Python, Streamlit, Plotly, pandas, NumPy, pytest

## License

MIT
