from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "hw01"
PROCESSED_DIR = ROOT / "data" / "processed" / "hw01"
FIGURES_HW02 = ROOT / "figures" / "hw02"
FIGURES_DIR = ROOT / "figures" / "hw03"
HW03_DIR = ROOT / "homeworks" / "hw03"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
HW03_DIR.mkdir(parents=True, exist_ok=True)

# ============ 1. Проверка предыдущих результатов ============
for path in [
    FIGURES_HW02 / "pressure_over_time.svg",
    FIGURES_HW02 / "pressure_by_radius.svg",
]:
    assert path.exists()
    assert path.stat().st_size > 0

pumping_test = pd.read_csv(RAW_DIR / "pumping_test.txt", sep="\t")
wells = pd.read_csv(PROCESSED_DIR / "wells_clean.csv")

assert pumping_test.shape == (13, 4)
assert wells.shape[0] == 7
assert not pumping_test.isna().any().any()
assert not wells.isna().any().any()

# ============ 2. Подготовка массивов ============
time_h = pumping_test["time_h"].to_numpy()
boundary_pressure_mpa = pumping_test["boundary_pressure_mpa"].to_numpy()
well_pressure_mpa = pumping_test["well_pressure_mpa"].to_numpy()

well_id = wells["well_id"].to_numpy()
radius_m = wells["radius_m"].to_numpy()
observation_pressure_mpa = wells["pressure_mpa"].to_numpy()

order = np.argsort(radius_m)
well_id = well_id[order]
radius_m = radius_m[order]
observation_pressure_mpa = observation_pressure_mpa[order]

pressure_drop_mpa = boundary_pressure_mpa - well_pressure_mpa
observation_drop_mpa = 12.0 - observation_pressure_mpa

# ============ 3. Композиция 2 x 2 ============
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

# Панель A: line plot
ax = axes[0, 0]
ax.plot(time_h, boundary_pressure_mpa, marker="o", label="Boundary")
ax.plot(time_h, well_pressure_mpa, marker="s", label="Well")
ax.set_title("A. Pressure over time")
ax.set_xlabel("Time, h")
ax.set_ylabel("Pressure, MPa")
ax.grid(True, alpha=0.3)
ax.legend()

# Панель B: scatter plot
ax = axes[0, 1]
sc = ax.scatter(radius_m, observation_pressure_mpa,
                c=observation_pressure_mpa, cmap="viridis")
ax.set_title("B. Pressure by radius")
ax.set_xlabel("Radius, m")
ax.set_ylabel("Pressure, MPa")
ax.grid(True, alpha=0.3)
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Pressure, MPa")

# Панель C: bar chart
ax = axes[1, 0]
ax.bar(well_id, observation_drop_mpa, color="tab:orange")
ax.set_title("C. Pressure drop by well")
ax.set_xlabel("Well")
ax.set_ylabel("Pressure drop, MPa")
ax.grid(True, alpha=0.3, axis="y")

# Панель D: boxplot
ax = axes[1, 1]
ax.boxplot([boundary_pressure_mpa, well_pressure_mpa],
           tick_labels=["Boundary", "Well"])
ax.set_title("D. Pressure distributions")
ax.set_ylabel("Pressure, MPa")
ax.grid(True, alpha=0.3, axis="y")

fig.savefig(FIGURES_DIR / "pressure_overview.png", dpi=200, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "pressure_overview.svg", bbox_inches="tight")
plt.close(fig)

# ============ 4. Boxplot vs violin plot ============
fig2, axes2 = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)

ax = axes2[0]
ax.boxplot([boundary_pressure_mpa, well_pressure_mpa],
           tick_labels=["Boundary", "Well"])
ax.set_title("Boxplot")
ax.set_ylabel("Pressure, MPa")
ax.grid(True, alpha=0.3, axis="y")

ax = axes2[1]
ax.violinplot([boundary_pressure_mpa, well_pressure_mpa],
              showmeans=True)
ax.set_xticks([1, 2])
ax.set_xticklabels(["Boundary", "Well"])
ax.set_title("Violin plot")
ax.set_ylabel("Pressure, MPa")
ax.grid(True, alpha=0.3, axis="y")

fig2.savefig(FIGURES_DIR / "distributions.png", dpi=200, bbox_inches="tight")
fig2.savefig(FIGURES_DIR / "distributions.svg", bbox_inches="tight")
plt.close(fig2)

# ============ 6. Сохранение viz_data.npz ============
output_path = HW03_DIR / "viz_data.npz"
np.savez(
    output_path,
    time_h=time_h,
    boundary_pressure_mpa=boundary_pressure_mpa,
    well_pressure_mpa=well_pressure_mpa,
    pressure_drop_mpa=pressure_drop_mpa,
    well_id=well_id,
    radius_m=radius_m,
    observation_pressure_mpa=observation_pressure_mpa,
    observation_drop_mpa=observation_drop_mpa,
)

loaded = np.load(output_path, allow_pickle=True)
print("Ключи в viz_data.npz:", list(loaded.keys()))
for key in loaded.keys():
    print(f"  {key}: shape={loaded[key].shape}, dtype={loaded[key].dtype}")

# Проверка, что всё совпадает
assert np.allclose(loaded["time_h"], time_h)
assert np.allclose(loaded["radius_m"], radius_m)
assert np.allclose(loaded["observation_pressure_mpa"], observation_pressure_mpa)

print("\nГотово! Все файлы созданы.")