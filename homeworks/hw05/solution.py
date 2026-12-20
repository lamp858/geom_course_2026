from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[2]
HW04_DIR = ROOT / "homeworks" / "hw04"
HW05_DIR = ROOT / "homeworks" / "hw05"
FIGURES_HW04 = ROOT / "figures" / "hw04"
FIGURES_DIR = ROOT / "figures" / "hw05"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
HW05_DIR.mkdir(parents=True, exist_ok=True)

# ============ 1. Проверка field_data.npz ============
data = np.load(HW04_DIR / "field_data.npz", allow_pickle=True)

required_keys = {
    "time_h",
    "radius_m",
    "well_id",
    "pressure_field",
    "contour_levels",
}
assert required_keys.issubset(set(data.keys()))

time_h = data["time_h"]
radius_m = data["radius_m"]
well_id = data["well_id"]
pressure_field = data["pressure_field"]
contour_levels = data["contour_levels"]

assert time_h.shape == (13,)
assert radius_m.shape == (7,)
assert well_id.shape == (7,)
assert pressure_field.shape == (13, 7)
assert contour_levels.shape == (9,)
assert np.all(np.diff(time_h) > 0)
assert np.all(np.diff(radius_m) > 0)

assert (FIGURES_HW04 / "pressure_maps.svg").exists()
assert (FIGURES_HW04 / "pressure_maps.svg").stat().st_size > 0

# ============ 2. Длинная таблица ============
time_grid, radius_grid = np.meshgrid(time_h, radius_m, indexing="ij")
time_index, radius_index = np.indices(pressure_field.shape)

long_table = pd.DataFrame({
    "time_h": time_grid.reshape(-1),
    "radius_m": radius_grid.reshape(-1),
    "well_id": well_id[radius_index.reshape(-1)],
    "pressure_mpa": pressure_field.reshape(-1),
})

assert long_table.shape == (91, 4)
assert long_table["time_h"].nunique() == 13
assert long_table["radius_m"].nunique() == 7
assert not long_table.isna().any().any()

long_csv_path = HW05_DIR / "pressure_long.csv"
long_table.to_csv(long_csv_path, index=False)

reloaded = pd.read_csv(long_csv_path)
assert reloaded.shape == (91, 4)
assert np.allclose(reloaded["pressure_mpa"].to_numpy(), long_table["pressure_mpa"].to_numpy())

# ============ 3. Анимация ============
margin = 0.1
y_min = pressure_field.min() - margin
y_max = pressure_field.max() + margin

fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xscale("log")
ax.set_xlabel("Radius, m")
ax.set_ylabel("Pressure, MPa")
ax.set_ylim(y_min, y_max)
ax.grid(True, alpha=0.3)

line, = ax.plot([], [], marker="o", color="tab:blue")
title = ax.set_title("")

def update(frame_index):
    line.set_data(radius_m, pressure_field[frame_index])
    title.set_text(f"Pressure at time = {time_h[frame_index]:.2f} h")
    return line, title

anim = FuncAnimation(fig, update, frames=len(time_h), blit=True)
anim.save(FIGURES_DIR / "pressure_animation.gif", writer=PillowWriter(fps=2))
plt.close(fig)

print("Готово! pressure_long.csv и pressure_animation.gif созданы.")