import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_utils import plot_pressure_over_time, plot_pressure_by_radius

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "hw01"
PROCESSED_DIR = ROOT / "data" / "processed" / "hw01"
FIGURES_DIR = ROOT / "figures" / "hw02"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

pumping_test = pd.read_csv(RAW_DIR / "pumping_test.txt", sep="\t")
wells_clean = pd.read_csv(PROCESSED_DIR / "wells_clean.csv")

plot_pressure_over_time(pumping_test, FIGURES_DIR)
plot_pressure_by_radius(wells_clean, FIGURES_DIR)

assert (FIGURES_DIR / "pressure_over_time.png").exists()
assert (FIGURES_DIR / "pressure_over_time.svg").exists()
assert (FIGURES_DIR / "pressure_by_radius.png").exists()
assert (FIGURES_DIR / "pressure_by_radius.svg").exists()

print("Готово! Все четыре файла созданы.")