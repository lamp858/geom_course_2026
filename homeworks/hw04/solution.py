from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HW03_DIR = ROOT / "homeworks" / "hw03"
HW04_DIR = ROOT / "homeworks" / "hw04"
FIGURES_DIR = ROOT / "figures" / "hw04"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
HW04_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(HW03_DIR / "viz_data.npz", allow_pickle=True)

required_keys = {
    "time_h",
    "boundary_pressure_mpa",
    "well_pressure_mpa",
    "pressure_drop_mpa",
    "well_id",
    "radius_m",
    "observation_pressure_mpa",
    "observation_drop_mpa",
}
assert required_keys.issubset(set(data.keys()))

time_h = data["time_h"]
well_pressure_mpa = data["well_pressure_mpa"]
well_id = data["well_id"]
radius_m = data["radius_m"]
observation_pressure_mpa = data["observation_pressure_mpa"]

assert time_h.shape == (13,)
assert well_pressure_mpa.shape == (13,)
assert well_id.shape == (7,)
assert radius_m.shape == (7,)
assert observation_pressure_mpa.shape == (7,)
assert np.all(np.diff(time_h) > 0)
assert np.all(np.diff(radius_m) > 0)

time_component = well_pressure_mpa - well_pressure_mpa[0]
radius_component = observation_pressure_mpa - observation_pressure_mpa[0]

pressure_field = (
    well_pressure_mpa[0]
    + time_component[:, np.newaxis]
    + radius_component[np.newaxis, :]
)
assert pressure_field.shape == (13, 7)

field_for_plot = pressure_field.T
assert field_for_plot.shape == (7, 13)

vmin = pressure_field.min()
vmax = pressure_field.max()
levels = np.linspace(vmin, vmax, 9)

assert (radius_m > 0).all()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

ax = axes[0]
mesh = ax.pcolormesh(
    time_h,
    radius_m,
    field_for_plot,
    shading="auto",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
)
ax.set_yscale("log")
ax.set_title("A. Heat map (pcolormesh)")
ax.set_xlabel("Time, h")
ax.set_ylabel("Radius, m")
ax.grid(True, alpha=0.3)
cbar_a = fig.colorbar(mesh, ax=ax)
cbar_a.set_label("Pressure, MPa")

ax = axes[1]
filled = ax.contourf(
    time_h,
    radius_m,
    field_for_plot,
    levels=levels,
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
)
lines = ax.contour(
    time_h,
    radius_m,
    field_for_plot,
    levels=levels,
    colors="black",
    linewidths=0.6,
)
ax.clabel(lines, fmt="%.2f")
ax.set_yscale("log")
ax.set_title("B. Filled contours + isolines")
ax.set_xlabel("Time, h")
ax.set_ylabel("Radius, m")
ax.grid(True, alpha=0.3)
cbar_b = fig.colorbar(filled, ax=ax)
cbar_b.set_label("Pressure, MPa")

fig.savefig(FIGURES_DIR / "pressure_maps.png", dpi=200, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "pressure_maps.svg", bbox_inches="tight")
plt.close(fig)

fig2, ax2 = plt.subplots(figsize=(8, 5), constrained_layout=True)

lines2 = ax2.contour(
    time_h,
    radius_m,
    field_for_plot,
    levels=levels,
    colors="black",
    linewidths=0.8,
)
ax2.clabel(lines2, fmt="%.2f")
ax2.set_yscale("log")
ax2.set_title("Pressure isolines")
ax2.set_xlabel("Time, h")
ax2.set_ylabel("Radius, m")
ax2.grid(True, alpha=0.3)

fig2.savefig(FIGURES_DIR / "pressure_isolines.png", dpi=200, bbox_inches="tight")
fig2.savefig(FIGURES_DIR / "pressure_isolines.svg", bbox_inches="tight")
plt.close(fig2)

output_path = HW04_DIR / "field_data.npz"
np.savez(
    output_path,
    time_h=time_h,
    radius_m=radius_m,
    well_id=well_id,
    pressure_field=pressure_field,
    contour_levels=levels,
)

loaded = np.load(output_path, allow_pickle=True)
print("Ключи в field_data.npz:", list(loaded.keys()))
for key in loaded.keys():
    print(f"  {key}: shape={loaded[key].shape}, dtype={loaded[key].dtype}")

assert np.allclose(loaded["pressure_field"], pressure_field)
assert np.allclose(loaded["contour_levels"], levels)

print("\nГотово! Все файлы созданы.")