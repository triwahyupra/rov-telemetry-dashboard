from pathlib import Path

import pandas as pd
import streamlit as st

from analysis import (
    Battery,
    Thresholds,
    events_table,
    find_warnings,
    mission_stats,
    overall_status,
    prepare,
    report_markdown,
    stats_table,
)
from charts import attitude_chart, battery_chart, depth_chart, temperature_chart
from cleaning import TelemetryError, read_and_clean
from schema import EXAMPLE_CSV, schema_rows

SAMPLE_DIR = Path(__file__).parent / "sample_data"
SAMPLE_NAMES = {
    "mission_01_survey": "1. Survey: calm water, within limits",
    "mission_02_deep_dive": "2. Deep dive: depth limit and low battery",
    "mission_03_rough_water": "3. Rough water: gusts and a fast ascent",
    "mission_04_dirty_log": "4. Dirty log: shows the data cleaning",
}

st.set_page_config(page_title="ROV Telemetry Dashboard", layout="wide")
st.title("ROV Telemetry Dashboard")
st.write("Visualize sensor measurements from an ROV mission log and check them against safety thresholds.")


@st.cache_data(show_spinner="Reading and cleaning the log...")
def load_mission(source):
    return read_and_clean(source)


# ---- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Mission log")
    mode = st.radio("Source", ["Sample mission", "Upload CSV"])
    source, name = None, ""
    if mode == "Sample mission":
        files = sorted(SAMPLE_DIR.glob("*.csv"))
        if files:
            pick = st.selectbox("Mission", files, format_func=lambda p: SAMPLE_NAMES.get(p.stem, p.stem))
            source, name = str(pick), pick.name
        else:
            st.warning("No sample missions found.")
    else:
        uploaded = st.file_uploader("Mission CSV", type=["csv"])
        if uploaded:
            source, name = uploaded.getvalue(), uploaded.name
        with st.expander("Expected format"):
            st.dataframe(pd.DataFrame(schema_rows()), hide_index=True, width="stretch")
            st.download_button("Download a CSV template", EXAMPLE_CSV, "mission_template.csv", "text/csv")

    st.header("Warning thresholds")
    max_depth = st.number_input("Maximum depth (m)", 0.0, 6000.0, 15.0, 0.5)
    max_temp = st.number_input("Maximum temperature (°C)", -5.0, 60.0, 35.0, 0.5)
    v_warn = st.number_input("Low battery warning (V)", 0.0, 60.0, 22.5, 0.1)
    v_crit = st.number_input("Critical battery (V)", 0.0, 60.0, 21.5, 0.1)
    max_tilt = st.number_input("Maximum roll or pitch (deg)", 1.0, 180.0, 30.0, 1.0)
    max_speed = st.number_input("Maximum vertical speed (m/min)", 0.5, 200.0, 10.0, 0.5)
    with st.expander("Battery model"):
        full = st.number_input("Full voltage (V)", 1.0, 60.0, 25.2, 0.1)
        empty = st.number_input("Empty voltage (V)", 0.0, 59.0, 19.8, 0.1)
        st.caption("The charge percentage is a linear estimate between these two voltages. "
                   "Real batteries do not discharge linearly.")

if source is None:
    st.info("Upload a mission CSV in the sidebar to begin, or switch to a sample mission.")
    st.stop()
if v_crit > v_warn:
    st.sidebar.error("The critical voltage must not be above the warning voltage.")
    st.stop()
if empty >= full:
    st.sidebar.error("The empty voltage must be below the full voltage.")
    st.stop()

try:
    clean_df, report = load_mission(source)
except TelemetryError as exc:
    st.error(str(exc))
    with st.expander("Expected format", expanded=True):
        st.dataframe(pd.DataFrame(schema_rows()), hide_index=True, width="stretch")
        st.code(EXAMPLE_CSV, language="csv")
    st.stop()

th = Thresholds(max_depth, max_temp, v_warn, v_crit, max_tilt, max_speed)
battery = Battery(full, empty)
data = prepare(clean_df, battery)
stats = mission_stats(data, battery)
events = find_warnings(data, th)
status = overall_status(events)
gaps = report.gaps

# ---- headline --------------------------------------------------------------
st.caption(f"Log: {name}")
if status == "Nominal":
    st.success("Nominal: every reading stayed within the thresholds.")
elif status == "Warning":
    st.warning(f"Warning: {len(events)} threshold event(s). See the Warnings tab.")
else:
    st.error(f"Critical: {sum(e.severity == 'critical' for e in events)} critical event(s). See the Warnings tab.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Maximum depth", f"{stats['max_depth']:.1f} m", f"at {stats['max_depth_at_min']:.1f} min", delta_color="off")
k2.metric("Temperature (average)", f"{stats['temp_mean']:.1f} °C",
          f"{stats['temp_min']:.1f} to {stats['temp_max']:.1f} °C", delta_color="off")
k3.metric("Battery (estimate)", f"{stats['battery_end_pct']:.0f}%", f"{-stats['voltage_drop']:+.2f} V", delta_color="off")
k4.metric("Mission duration", f"{stats['duration_min']:.0f} min", f"{stats['samples']} samples", delta_color="off")

tab_over, tab_sensors, tab_warn, tab_stats, tab_quality = st.tabs(
    ["Overview", "Sensors", "Warnings", "Statistics", "Data quality"])

with tab_over:
    st.plotly_chart(depth_chart(data, events, th, gaps), width="stretch")
    st.plotly_chart(battery_chart(data, events, th, battery, gaps), width="stretch")

with tab_sensors:
    st.plotly_chart(temperature_chart(data, events, th, gaps), width="stretch")
    st.plotly_chart(attitude_chart(data, events, th, gaps), width="stretch")

with tab_warn:
    if not events:
        st.success("No thresholds were exceeded.")
    else:
        for e in events:
            show = st.error if e.severity == "critical" else st.warning
            show(f"**{e.rule}** from {e.start_min:.1f} to {e.end_min:.1f} min ({e.duration_s:g} s). "
                 f"Peak {e.peak:g} {e.unit}, limit {e.limit:g} {e.unit}.")
        table = events_table(events)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download warnings (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "warnings.csv", "text/csv")
    st.caption(f"Events shorter than {th.min_duration_s:g} s are ignored, and events less than "
               f"{th.merge_gap_s:g} s apart are merged.")

with tab_stats:
    st.dataframe(stats_table(stats), hide_index=True, width="stretch")
    st.download_button("Download mission report (Markdown)",
                       report_markdown(name, stats, events, report.messages(), th),
                       "mission_report.md", "text/markdown")

with tab_quality:
    st.write(f"**{report.problems} problem(s) found** while reading the log.")
    for message in report.messages():
        st.write(f"- {message}")
    st.subheader("Cleaned data")
    st.dataframe(clean_df.head(200), hide_index=True, width="stretch")
    st.caption("First 200 rows. The download contains every row.")
    st.download_button("Download cleaned data (CSV)", clean_df.to_csv(index=False).encode("utf-8"),
                       "cleaned_mission.csv", "text/csv")
