import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from analysis import (  # noqa: E402
    Battery, Thresholds, battery_percent, events_table, find_warnings, mission_stats,
    overall_status, prepare, report_markdown, stats_table, vertical_speed,
)
from charts import attitude_chart, battery_chart, depth_chart, temperature_chart, with_gap_breaks  # noqa: E402
from cleaning import TelemetryError, hampel_mask, read_and_clean  # noqa: E402
from schema import EXAMPLE_CSV, REQUIRED, SENSOR_NAMES  # noqa: E402
from simulator import SCENARIOS, inject_defects, simulate  # noqa: E402

SAMPLES = ROOT / "sample_data"
HEADER = "timestamp,depth,temperature,roll,pitch,yaw,voltage"


def csv(*rows, header=HEADER):
    return "\n".join([header, *rows]).encode()


def steady_rows(n=40, depth="5", volt="24"):
    return [f"{i},{depth},28,0,0,180,{volt}" for i in range(n)]


# ---- schema ----------------------------------------------------------------
def test_schema_matches_the_project_brief():
    assert REQUIRED == ("timestamp", "depth", "temperature", "roll", "pitch", "yaw", "voltage")
    assert SENSOR_NAMES == REQUIRED[1:]


def test_example_csv_from_the_brief_is_valid():
    df, rep = read_and_clean(EXAMPLE_CSV.encode())
    assert len(df) == 3 and rep.problems == 0


# ---- reading and cleaning --------------------------------------------------
def test_headers_are_normalised_and_extras_ignored():
    raw = csv("0,1,28,0,0,180,24,hello", "1,1,28,0,0,180,24,", header=" Time , DEPTH ,Temp,Roll,Pitch,Heading,Volt,notes")
    df, rep = read_and_clean(raw)
    assert list(df.columns) == list(REQUIRED)
    assert rep.renamed["Time"] == "timestamp" and rep.renamed["Heading"] == "yaw"
    assert rep.ignored_columns == ["notes"]


def test_semicolon_separator_and_bom():
    raw = ("\ufeff" + HEADER.replace(",", ";") + "\n0;1;28;0;0;180;24\n1;1;28;0;0;180;24\n").encode("utf-8")
    df, _ = read_and_clean(raw)
    assert len(df) == 2 and df["depth"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize("raw, fragment", [
    (b"", "empty"),
    (HEADER.encode(), "no data rows"),
    (b"timestamp,depth\n0,1\n", "Missing column"),
    (csv("abc,1,28,0,0,180,24"), "timestamps"),
])
def test_unusable_files_raise_a_clear_error(raw, fragment):
    with pytest.raises(TelemetryError, match=fragment):
        read_and_clean(raw)


def test_missing_column_error_names_the_columns():
    with pytest.raises(TelemetryError) as exc:
        read_and_clean(b"timestamp,depth\n0,1\n")
    assert "temperature" in str(exc.value) and "voltage" in str(exc.value)


def test_non_numeric_text_is_counted_and_repaired():
    rows = steady_rows()
    rows[10] = "10,ERR,28,0,0,180,24"
    df, rep = read_and_clean(csv(*rows))
    assert rep.non_numeric["depth"] == 1 and rep.interpolated == 1
    assert df.loc[10, "depth"] == pytest.approx(5.0)


def test_duplicates_are_dropped_keeping_the_first():
    rows = steady_rows(10)
    rows.insert(5, "4,9,28,0,0,180,24")   # second row with timestamp 4
    df, rep = read_and_clean(csv(*rows))
    assert rep.duplicates == 1 and len(df) == 10
    assert df.loc[4, "depth"] == 5.0


def test_rows_out_of_order_are_sorted():
    rows = steady_rows(10)
    rows.append(rows.pop(2))
    df, rep = read_and_clean(csv(*rows))
    assert rep.reordered and df["timestamp"].is_monotonic_increasing


@pytest.mark.parametrize("column, bad", [("depth", "9999"), ("temperature", "-127")])
def test_impossible_values_are_masked(column, bad):
    rows = steady_rows()
    parts = rows[10].split(",")
    parts[REQUIRED.index(column)] = bad
    rows[10] = ",".join(parts)
    df, rep = read_and_clean(csv(*rows))
    assert rep.out_of_range[column] == 1
    assert df.loc[10, column] == pytest.approx(5.0 if column == "depth" else 28.0)


def test_a_single_spike_is_replaced():
    rows = steady_rows()
    rows[20] = "20,11,28,0,0,180,24"
    df, rep = read_and_clean(csv(*rows))
    assert rep.spikes["depth"] == 1 and df.loc[20, "depth"] == pytest.approx(5.0)


def test_normal_noise_and_a_real_dive_are_not_spikes():
    rng = np.random.default_rng(0)
    steady = pd.Series(5 + rng.normal(0, 0.04, 200))
    dive = pd.Series(np.linspace(0, 20, 200) + rng.normal(0, 0.04, 200))
    assert not hampel_mask(steady, 1.0).any()
    assert not hampel_mask(dive, 1.0).any()


def test_short_gaps_are_filled_and_long_gaps_left_empty():
    rows = steady_rows()
    for i in range(10, 18):               # 8 blanks in a row: longer than the limit
        rows[i] = f"{i},,28,0,0,180,24"
    for i in (25, 26):                    # 2 blanks: filled
        rows[i] = f"{i},,28,0,0,180,24"
    df, rep = read_and_clean(csv(*rows))
    assert df.loc[10:17, "depth"].isna().all() and df.loc[25:26, "depth"].notna().all()
    assert rep.interpolated == 2 and rep.unfilled["depth"] == 8


def test_angles_are_wrapped_and_time_starts_at_zero():
    rows = ["100,1,28,0,0,-10,24", "101,1,28,0,0,360,24", "102,1,28,0,0,90,24"]
    df, _ = read_and_clean(csv(*rows))
    assert df["yaw"].tolist() == [350.0, 0.0, 90.0]
    assert df["timestamp"].tolist() == [0.0, 1.0, 2.0]


def test_datetime_timestamps_are_converted_to_seconds():
    rows = ["2026-01-05T10:00:00,1,28,0,0,180,24", "2026-01-05T10:00:01,1,28,0,0,180,24",
            "2026-01-05T10:00:03,1,28,0,0,180,24"]
    df, rep = read_and_clean(csv(*rows))
    assert df["timestamp"].tolist() == [0.0, 1.0, 3.0] and rep.time_format == "date-times"


def test_time_gap_is_reported():
    rows = [r for i, r in enumerate(steady_rows(60)) if not 20 <= i < 40]
    _, rep = read_and_clean(csv(*rows))
    assert rep.gaps == [(19.0, 21.0)]


def test_dirty_sample_log_reports_exactly_what_was_injected():
    df, rep = read_and_clean(SAMPLES / "mission_04_dirty_log.csv")
    assert rep.non_numeric["temperature"] == 2
    assert sum(rep.out_of_range.values()) == 3
    assert sum(rep.spikes.values()) == 3
    assert sum(rep.missing.values()) == 6
    assert rep.duplicates == 3 and rep.reordered
    assert rep.gaps == [(699.0, 26.0)]
    assert rep.interpolated == 14 and sum(rep.unfilled.values()) == 0
    assert len(df) == 1776 and not df.isna().any().any()


def test_cleaning_recovers_the_original_signal():
    df, _ = read_and_clean(SAMPLES / "mission_04_dirty_log.csv")
    truth = simulate("survey", seed=7).set_index("timestamp")
    got = df.set_index("timestamp")
    common = got.index.intersection(truth.index)
    for column in ("depth", "temperature", "voltage"):
        assert (got.loc[common, column] - truth.loc[common, column]).abs().max() < 0.3, column


def test_clean_sample_logs_have_no_problems():
    for name in ("mission_01_survey", "mission_02_deep_dive", "mission_03_rough_water"):
        _, rep = read_and_clean(SAMPLES / f"{name}.csv")
        assert rep.problems == 0, name


# ---- battery, speed, statistics -------------------------------------------
def test_battery_percent():
    b = Battery(25.2, 19.8)
    assert battery_percent(25.2, b) == 100 and battery_percent(19.8, b) == 0
    assert battery_percent(22.5, b) == pytest.approx(50)
    assert battery_percent(30, b) == 100 and battery_percent(10, b) == 0


def test_vertical_speed_of_a_steady_descent():
    t_min = pd.Series(np.arange(60) / 60)
    speed = vertical_speed(pd.Series(2.0 * t_min), t_min)   # 2 m per minute
    assert speed.iloc[:5].isna().all() and speed.iloc[-5:].isna().all()     # no data beyond the ends
    assert speed.iloc[10:-10].round(3).eq(2.0).all()


def test_mission_stats_match_the_project_brief():
    s = mission_stats(simulate("survey"))
    assert s["duration_min"] == 30.0 and s["samples"] == 1801 and s["sample_rate_hz"] == 1.0
    assert s["max_depth"] == pytest.approx(12.4, abs=0.1) and s["max_depth_at_min"] == pytest.approx(15, abs=0.5)
    assert s["temp_min"] == pytest.approx(28.2, abs=0.1)
    assert s["voltage_start"] == pytest.approx(25.2, abs=0.05) and s["voltage_end"] == pytest.approx(23.6, abs=0.1)
    assert s["battery_end_pct"] == 70


def test_stats_table_lists_every_statistic():
    table = stats_table(mission_stats(simulate("survey")))
    assert {"statistic", "value", "unit"} == set(table.columns) and len(table) == 19


# ---- warnings --------------------------------------------------------------
def frame(n=120, **overrides):
    base = {"timestamp": np.arange(n), "depth": 5.0, "temperature": 28.0, "roll": 0.0,
            "pitch": 0.0, "yaw": 180.0, "voltage": 24.0}
    base.update(overrides)
    return pd.DataFrame(base)


def with_block(column, value, start, stop, n=120, base=None):
    df = frame(n)
    if base is not None:
        df[column] = base
    df.loc[start:stop, column] = value
    return df


def test_a_clean_steady_mission_has_no_warnings():
    events = find_warnings(prepare(frame()))
    assert events == [] and overall_status(events) == "Nominal"


def test_depth_limit_event_has_the_right_window_and_peak():
    events = find_warnings(prepare(with_block("depth", 17.5, 30, 49)), Thresholds(max_depth=15, max_vertical_speed=1000))
    assert len(events) == 1
    e = events[0]
    assert e.rule == "Depth limit exceeded" and e.severity == "warning" and e.metric == "depth"
    assert e.start_min == pytest.approx(30 / 60) and e.duration_s == 20 and e.peak == 17.5


def test_short_blips_are_ignored_and_close_events_are_merged():
    blip = with_block("temperature", 40, 50, 51)                       # 2 s < 3 s minimum
    assert find_warnings(prepare(blip)) == []
    df = frame()
    df.loc[30:35, "temperature"] = 40
    df.loc[38:43, "temperature"] = 40                                   # 2 s apart: merged
    events = find_warnings(prepare(df))
    assert len(events) == 1 and events[0].duration_s == 14


def test_battery_warning_then_critical_do_not_overlap():
    volt = np.concatenate([np.full(40, 24.0), np.linspace(24, 20.5, 80)])
    events = find_warnings(prepare(frame(voltage=volt)), Thresholds(voltage_warning=22.5, voltage_critical=21.5))
    rules = [e.rule for e in events]
    assert rules == ["Low battery", "Critical battery"]
    assert events[0].end_min <= events[1].start_min + 0.05
    assert overall_status(events) == "Critical"


def test_tilt_uses_roll_or_pitch_in_either_direction():
    assert find_warnings(prepare(with_block("roll", -35, 20, 40)))[0].rule == "Excessive tilt"
    assert find_warnings(prepare(with_block("pitch", 35, 20, 40)))[0].peak == 35


def test_fast_ascent_and_fast_descent_are_told_apart():
    down = frame(depth=np.concatenate([np.linspace(0, 12, 60), np.full(60, 12.0)]))       # 12 m in 1 min
    up = frame(depth=np.concatenate([np.full(60, 12.0), np.linspace(12, 0, 60)]))
    assert {e.rule for e in find_warnings(prepare(down))} == {"Fast descent"}
    assert {e.rule for e in find_warnings(prepare(up))} == {"Fast ascent"}


def test_thresholds_are_configurable():
    df = prepare(with_block("depth", 17.5, 30, 49))
    no_speed_rule = dict(max_vertical_speed=1000)   # the instant depth step is not what this test is about
    assert find_warnings(df, Thresholds(max_depth=20, **no_speed_rule)) == []
    assert len(find_warnings(df, Thresholds(max_depth=10, **no_speed_rule))) == 1


def test_missing_data_does_not_create_warnings():
    df = frame()
    df.loc[30:60, "depth"] = np.nan
    assert find_warnings(prepare(df)) == []


@pytest.mark.parametrize("name, status, rules", [
    ("mission_01_survey", "Nominal", set()),
    ("mission_02_deep_dive", "Critical", {"Depth limit exceeded", "Low battery", "Critical battery"}),
    ("mission_03_rough_water", "Warning", {"Fast ascent", "Excessive tilt", "Low battery"}),
    ("mission_04_dirty_log", "Nominal", set()),
])
def test_sample_missions_behave_as_described(name, status, rules):
    df, _ = read_and_clean(SAMPLES / f"{name}.csv")
    events = find_warnings(prepare(df))
    assert overall_status(events) == status
    assert {e.rule for e in events} == rules


def test_rough_water_has_three_tilt_events():
    df, _ = read_and_clean(SAMPLES / "mission_03_rough_water.csv")
    assert sum(e.rule == "Excessive tilt" for e in find_warnings(prepare(df))) == 3


def test_events_table_and_report():
    df, rep = read_and_clean(SAMPLES / "mission_02_deep_dive.csv")
    data = prepare(df)
    events = find_warnings(data)
    table = events_table(events)
    assert list(table.columns)[:2] == ["severity", "rule"] and len(table) == len(events)
    text = report_markdown("deep.csv", mission_stats(data), events, rep.messages(), Thresholds())
    assert "# Mission report: deep.csv" in text and "**Status:** Critical" in text and "Critical battery" in text


# ---- simulator -------------------------------------------------------------
def test_simulation_is_deterministic():
    pd.testing.assert_frame_equal(simulate("deep-dive", seed=4), simulate("deep-dive", seed=4))
    assert not simulate("deep-dive", seed=4).equals(simulate("deep-dive", seed=5))


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_simulated_values_are_physically_plausible(scenario):
    df = simulate(scenario)
    assert list(df.columns) == list(REQUIRED) and len(df) == 1801
    assert df["timestamp"].tolist() == list(range(1801))
    assert df["depth"].between(0, 30).all() and df["temperature"].between(10, 35).all()
    assert df["yaw"].between(0, 360, inclusive="left").all() and df["voltage"].between(15, 26).all()
    assert df["voltage"].iloc[-1] < df["voltage"].iloc[0]


def test_sample_files_match_the_generator():
    expected = {"mission_01_survey": simulate("survey", seed=7), "mission_02_deep_dive": simulate("deep-dive", seed=11),
                "mission_03_rough_water": simulate("rough-water", seed=5)}
    for name, df in expected.items():
        pd.testing.assert_frame_equal(pd.read_csv(SAMPLES / f"{name}.csv"), df, check_dtype=False)


def test_inject_defects_changes_the_header_and_adds_text():
    dirty, injected = inject_defects(simulate("survey"))
    assert " Timestamp" in dirty.columns and "operator_note" in dirty.columns
    assert injected["duplicates"] == 3 and (dirty["TEMP"] == "ERR").sum() == 2


# ---- charts ----------------------------------------------------------------
@pytest.fixture(scope="module")
def deep_dive():
    df, rep = read_and_clean(SAMPLES / "mission_02_deep_dive.csv")
    data = prepare(df)
    return data, find_warnings(data), rep


def test_depth_chart_is_inverted_and_marks_the_limit(deep_dive):
    data, events, _ = deep_dive
    fig = depth_chart(data, events, Thresholds())
    assert isinstance(fig, go.Figure) and len(fig.data) == 1
    low, high = fig.layout.yaxis.range
    assert low > high                                           # 0 m is at the top
    assert any(s.y0 == 15 for s in fig.layout.shapes)           # depth limit line
    assert sum(s.type == "rect" for s in fig.layout.shapes) == sum(e.metric == "depth" for e in events)


def test_battery_chart_has_both_thresholds_and_percent_hover(deep_dive):
    data, events, _ = deep_dive
    fig = battery_chart(data, events, Thresholds())
    assert sorted(s.y0 for s in fig.layout.shapes if s.type == "line") == [21.5, 22.5]
    assert fig.data[0].customdata.max() <= 100


def test_other_charts_build_and_serialise(deep_dive):
    data, events, _ = deep_dive
    th = Thresholds()
    assert len(temperature_chart(data, events, th).data) == 1
    assert [t.name for t in attitude_chart(data, events, th).data] == ["Roll", "Pitch", "Yaw"]
    for fig in (depth_chart(data, events, th), battery_chart(data, events, th)):
        assert fig.to_json()


def test_gap_breaks_split_the_line():
    df = prepare(frame(10))
    broken = with_gap_breaks(df, [(4.0, 10.0)])
    assert len(broken) == 11 and broken["timestamp"].is_monotonic_increasing
    assert broken["depth"].isna().sum() == 1 and with_gap_breaks(df, []) is df


# ---- command line ----------------------------------------------------------
def test_cli_generate(tmp_path):
    out = tmp_path / "m.csv"
    assert cli.main(["generate", "survey", "--out", str(out), "--minutes", "5"]) == 0
    assert len(pd.read_csv(out)) == 301
    dirty = tmp_path / "d.csv"
    assert cli.main(["generate", "dirty", "--out", str(dirty)]) == 0
    assert "operator_note" in pd.read_csv(dirty).columns


def test_cli_check_exit_codes():
    ok, critical, rough = (str(SAMPLES / f"{n}.csv") for n in
                           ("mission_01_survey", "mission_02_deep_dive", "mission_03_rough_water"))
    assert cli.main(["check", ok]) == 0
    assert cli.main(["check", critical]) == 1
    assert cli.main(["check", critical, "--fail-on", "never"]) == 0
    assert cli.main(["check", rough]) == 0                          # warnings only
    assert cli.main(["check", rough, "--fail-on", "warning"]) == 1
    assert cli.main(["check", ok, "--fail-on", "warning"]) == 0
    assert cli.main(["check", critical, "--max-depth", "30", "--voltage-critical", "10",
                     "--voltage-warning", "15"]) == 0               # looser thresholds


def test_cli_check_writes_report_and_cleaned_data(tmp_path, capsys):
    report, cleaned = tmp_path / "r.md", tmp_path / "c.csv"
    code = cli.main(["check", str(SAMPLES / "mission_04_dirty_log.csv"),
                     "--report", str(report), "--cleaned", str(cleaned)])
    assert code == 0
    assert "Mission report" in report.read_text(encoding="utf-8")
    assert len(pd.read_csv(cleaned)) == 1776
    assert "Removed 3 duplicate timestamps" in capsys.readouterr().out


def test_cli_check_bad_input(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("timestamp,depth\n0,1\n")
    assert cli.main(["check", str(bad)]) == 2
    assert cli.main(["check", str(tmp_path / "missing.csv")]) == 2
