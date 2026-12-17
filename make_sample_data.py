"""Write the sample mission logs to sample_data/.

    python scripts/make_sample_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simulator import inject_defects, simulate  # noqa: E402

OUT = ROOT / "sample_data"


def main():
    OUT.mkdir(exist_ok=True)
    simulate("survey", seed=7).to_csv(OUT / "mission_01_survey.csv", index=False)
    simulate("deep-dive", seed=11).to_csv(OUT / "mission_02_deep_dive.csv", index=False)
    simulate("rough-water", seed=5).to_csv(OUT / "mission_03_rough_water.csv", index=False)
    dirty, injected = inject_defects(simulate("survey", seed=7))
    dirty.to_csv(OUT / "mission_04_dirty_log.csv", index=False)
    print("Injected into mission_04_dirty_log.csv:", injected)
    for f in sorted(OUT.glob("*.csv")):
        print(f.name, f"{f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
