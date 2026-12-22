from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[2]
HW07_DIR = ROOT / "homeworks" / "hw07"
DATA_PATH = HW07_DIR / "data" / "thermal_history.npz"
FIGURES_DIR = ROOT / "figures" / "hw07"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============ 1. Загрузка ============
data = np.load(DATA_PATH, allow_pickle=False)
x_m = data["x_m"]
z_m = data["z_m"]
ages_ma = data["ages_ma"]
temperature_C = data["temperature_C"]
active = data["active"]

assert x_m.shape == (46,)
assert z_m.shape == (112,)
assert ages_ma.shape == (18,)
assert temperature_C.shape == (18, 112, 46)
assert active.shape == (18, 112, 46)
assert np.all(np.diff(x_m) > 0)
assert np.all(np.diff(z_m) > 0)
assert np.all(np.diff(ages_ma) < 0)
assert set(np.unique(active)).issubset({0, 1})

# ============ 2. Выбор эпох ============
EPOCH_1 = 0
EPOCH_2 = 9

for k in [EPOCH_1, EPOCH_2]:
    mask_k = active[k] == 1
    temps = temperature_C[k][mask_k]
    print(f"Эпоха {k}: age={ages_ma[k]} Ma, active={mask_k.sum()}, "
          f"T_min={temps.min():.2f}, T_max={temps.max():.2f}")

# ============ 3. Сетка ============
X, Z = np.meshgrid(x_m, z_m, indexing="xy")
assert X.shape == (112, 46)
assert Z.shape == (112, 46)
assert np.isclose(X[5, 10], x_m[10])
assert np.isclose(Z[5, 10], z_m[5])

# ============ 4. Контрольные точки ============
def find_control_points(k):
    mask_k = active[k] == 1
    z_indices = np.where(mask_k.any(axis=1))[0]
    z_min_idx = z_indices.min()
    z_max_idx = z_indices.max()
    z_mid_idx = z_indices[len(z_indices) // 2]
    points = []
    for label, j in zip(["A", "B", "C"], [z_min_idx, z_mid_idx, z_max_idx]):
        i = int(np.where(mask_k[j])[0][0])
        points.append({
            "label": label,
            "j": int(j),
            "i": int(i),
            "x": float(x_m[i]),
            "z": float(z_m[j]),
            "T": float(temperature_C[k, j, i]),
        })
    return points

points_1 = find_control_points(EPOCH_1)
points_2 = find_control_points(EPOCH_2)

print("\nКонтрольные точки:")
for k, pts in [(EPOCH_1, points_1), (EPOCH_2, points_2)]:
    for p in pts:
        print(f"  k={k} {p['label']}: j={p['j']} i={p['i']} "
              f"x={p['x']:.1f} z={p['z']:.1f} T={p['T']:.2f}")

# ============ 5. Сравнение двух эпох ============
fig = plt.figure(figsize=(18, 10))
vmin, vmax = 17, 170

for row, (k, pts) in enumerate([(EPOCH_1, points_1), (EPOCH_2, points_2)]):
    T = np.where(active[k] == 1, temperature_C[k], np.nan)

    ax = fig.add_subplot(2, 3, row * 3 + 1)
    pcm = ax.pcolormesh(X, Z, T, shading="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(f"Map, age={ages_ma[k]} Ma")
    ax.set_xlabel("x, m")
    ax.set_ylabel("z, m")
    fig.colorbar(pcm, ax=ax, label="Temperature, °C")
    for p in pts:
        ax.plot(p["x"], p["z"], "r*", markersize=10)
        ax.text(p["x"], p["z"], p["label"], color="red", fontsize=12)

    ax = fig.add_subplot(2, 3, row * 3 + 2, projection="3d")
    surf = ax.plot_surface(X, Z, T, cmap="viridis", vmin=vmin, vmax=vmax,
                           rcount=len(z_m), ccount=len(x_m))
    ax.set_title(f"Surface, age={ages_ma[k]} Ma")
    ax.set_xlabel("x, m")
    ax.set_ylabel("z, m")
    ax.set_zlabel("Temperature, °C")
    for p in pts:
        ax.scatter(p["x"], p["z"], p["T"], color="red", s=50)
        ax.text(p["x"], p["z"], p["T"], p["label"], color="red")
    fig.colorbar(surf, ax=ax, label="Temperature, °C")

    ax = fig.add_subplot(2, 3, row * 3 + 3, projection="3d")
    ax.plot_wireframe(X, Z, T, rstride=1, cstride=1, color="tab:blue", linewidth=0.3)
    ax.set_title(f"Wireframe, age={ages_ma[k]} Ma")
    ax.set_xlabel("x, m")
    ax.set_ylabel("z, m")
    ax.set_zlabel("Temperature, °C")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "comparison.png", dpi=150, bbox_inches="tight")
fig.savefig(FIGURES_DIR / "comparison.svg", bbox_inches="tight")
plt.close(fig)

# ============ 6. Эксперимент с камерой ============
k = EPOCH_1
T = np.where(active[k] == 1, temperature_C[k], np.nan)

fig = plt.figure(figsize=(12, 5))
for idx, (elev, azim) in enumerate([(30, -60), (60, 30)], start=1):
    ax = fig.add_subplot(1, 2, idx, projection="3d")
    ax.plot_surface(X, Z, T, cmap="viridis", vmin=vmin, vmax=vmax,
                    rcount=len(z_m), ccount=len(x_m))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"elev={elev}, azim={azim}")
    ax.set_xlabel("x, m")
    ax.set_ylabel("z, m")
    ax.set_zlabel("Temperature, °C")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "camera.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ============ 7. Эксперимент с нулями ============
k = EPOCH_1
T_correct = np.where(active[k] == 1, temperature_C[k], np.nan)
T_wrong = np.where(active[k] == 1, temperature_C[k], 0.0)

inactive_coords = np.argwhere(active[k] == 0)
j_inactive, i_inactive = inactive_coords[0]
print(f"\nНеактивная ячейка: j={j_inactive}, i={i_inactive}, "
      f"x={x_m[i_inactive]:.1f}, z={z_m[j_inactive]:.1f}, "
      f"исходно NaN, подставлено 0")

fig = plt.figure(figsize=(14, 5))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(X, Z, T_correct, cmap="viridis", vmin=0, vmax=170,
                 rcount=len(z_m), ccount=len(x_m))
ax1.set_title("Correct: NaN outside")
ax1.set_xlabel("x, m"); ax1.set_ylabel("z, m"); ax1.set_zlabel("Temperature, °C")

ax2 = fig.add_subplot(1, 2, 2, projection="3d")
ax2.plot_surface(X, Z, T_wrong, cmap="viridis", vmin=0, vmax=170,
                 rcount=len(z_m), ccount=len(x_m))
ax2.set_title("Wrong: T = 0 outside")
ax2.set_xlabel("x, m"); ax2.set_ylabel("z, m"); ax2.set_zlabel("Temperature, °C")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "mask_error.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ============ 8. GIF ============
fig, ax = plt.subplots(figsize=(8, 5), subplot_kw={"projection": "3d"})

def update(k):
    ax.clear()
    T = np.where(active[k] == 1, temperature_C[k], np.nan)
    ax.plot_surface(X, Z, T, cmap="viridis", vmin=vmin, vmax=vmax,
                    rcount=len(z_m), ccount=len(x_m))
    ax.set_title(f"Age = {ages_ma[k]} Ma")
    ax.set_xlabel("x, m"); ax.set_ylabel("z, m"); ax.set_zlabel("Temperature, °C")
    ax.view_init(elev=30, azim=-60)

anim = FuncAnimation(fig, update, frames=len(ages_ma), blit=False)
anim.save(FIGURES_DIR / "thermal_history.gif", writer=PillowWriter(fps=2))
plt.close(fig)

print("\nГотово! Все файлы созданы.")