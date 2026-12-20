import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Подключаем наш модуль data_utils
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import (
    read_wells,
    read_layers,
    read_pumping_test,
    print_table_info,
    DatasetInfo,
)

# Корень репозитория
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "hw01"
PROCESSED_DIR = ROOT / "data" / "processed" / "hw01"
EXPORTS_DIR = ROOT / "exports" / "hw01"

# Создаём выходные папки
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ============ 3. Чтение трёх форматов ============
wells = read_wells(RAW_DIR / "wells.csv")
layers = read_layers(RAW_DIR / "layers.xlsx")
pumping_test = read_pumping_test(RAW_DIR / "pumping_test.txt")

print_table_info("wells", wells)
print_table_info("layers", layers)
print_table_info("pumping_test", pumping_test)

# ============ 4. Проверка данных ============
print("\n=== Пропуски в wells ===")
print(wells.isna().sum())

wells_clean = wells.dropna(subset=["pressure_mpa"]).copy()

assert (wells_clean["radius_m"] > 0).all()
assert (layers["thickness_m"] > 0).all()
assert layers["porosity_fraction"].between(0, 1).all()

print("\nПосле очистки wells_clean.shape =", wells_clean.shape)

# ============ 5. Вычисления для столбцов ============
wells_clean["pressure_pa"] = wells_clean["pressure_mpa"] * 1_000_000
wells_clean["pressure_difference_mpa"] = 12 - wells_clean["pressure_mpa"]
wells_clean["relative_change_percent"] = (
    wells_clean["pressure_difference_mpa"] / 12 * 100
)

# ============ 6. Математические функции NumPy ============
theta_rad = wells_clean["azimuth_deg"] * np.pi / 180
wells_clean["x_check"] = wells_clean["radius_m"] * np.cos(theta_rad)
wells_clean["y_check"] = wells_clean["radius_m"] * np.sin(theta_rad)

assert np.allclose(wells_clean["x_check"], wells_clean["x_m"], atol=0.02)
assert np.allclose(wells_clean["y_check"], wells_clean["y_m"], atol=0.02)

wells_clean["log_radius"] = np.log(wells_clean["radius_m"])

pumping_test["decay"] = np.exp(-pumping_test["time_h"] / 36)

print("\n=== decay (первые 5) ===")
print(pumping_test["decay"].head())

# ============ 7. Минимум, максимум, среднее ============
print("\n=== Статистика ===")
for col in ["pressure_mpa", "radius_m", "thickness_m", "porosity_fraction"]:
    if col in wells_clean.columns:
        values = wells_clean[col].to_numpy()
        print(f"{col}: min={values.min():.4f}, max={values.max():.4f}, mean={values.mean():.4f}")
    elif col in layers.columns:
        values = layers[col].to_numpy()
        print(f"{col}: min={values.min():.4f}, max={values.max():.4f}, mean={values.mean():.4f}")

# ============ 8. Выбор элементов ============
pressure = wells_clean["pressure_mpa"].to_numpy()

print("\n=== Индексация ===")
print("первое давление:", pressure[0])
print("последнее давление:", pressure[-1])
print("первые три:", pressure[:3])
print("каждое второе:", pressure[::2])

mask = pressure < pressure.mean()
print("давления ниже среднего:", pressure[mask])

far_rows = wells_clean[wells_clean["radius_m"] > 100]
print("\nСтроки дальше 100 м:")
print(far_rows[["well_id", "radius_m", "pressure_mpa"]])

# ============ 9. Двумерный массив ============
pressure_matrix = pumping_test[
    ["boundary_pressure_mpa", "well_pressure_mpa"]
].to_numpy()

print("\n=== pressure_matrix ===")
print("ndim:", pressure_matrix.ndim)
print("shape:", pressure_matrix.shape)
print("size:", pressure_matrix.size)
print("dtype:", pressure_matrix.dtype)

# ============ 10. Трёхмерный массив ============
experiment_1 = pressure_matrix
experiment_2 = pressure_matrix + 0.05
pressure_cube = np.stack([experiment_1, experiment_2], axis=0)

print("\n=== pressure_cube ===")
print("shape:", pressure_cube.shape)
print("первая таблица:\n", pressure_cube[0])
print("вторая таблица:\n", pressure_cube[1])
print("первая строка первой таблицы:", pressure_cube[0, 0])
print("столбец давления в скважине:\n", pressure_cube[:, :, 1])

# ============ 11. Транспонирование и reshape ============
pressure_transposed = pressure_matrix.T
print("\nshape после транспонирования:", pressure_transposed.shape)

flat = pressure_cube.reshape(-1)
restored = flat.reshape(pressure_cube.shape)
assert np.allclose(restored, pressure_cube)

# ============ 12. DatasetInfo ============
print("\n=== DatasetInfo ===")
info_wells = DatasetInfo("wells", wells)
info_layers = DatasetInfo("layers", layers)
info_pumping = DatasetInfo("pumping_test", pumping_test)
for info in [info_wells, info_layers, info_pumping]:
    print(info.describe())

# ============ 13. Сохранение и загрузка ============
wells_clean.to_csv(PROCESSED_DIR / "wells_clean.csv", index=False)

summary_rows = []
for col in ["pressure_mpa", "radius_m"]:
    values = wells_clean[col].to_numpy()
    summary_rows.append({
        "column": col,
        "min": values.min(),
        "max": values.max(),
        "mean": values.mean(),
    })
for col in ["thickness_m", "porosity_fraction"]:
    values = layers[col].to_numpy()
    summary_rows.append({
        "column": col,
        "min": values.min(),
        "max": values.max(),
        "mean": values.mean(),
    })

summary = pd.DataFrame(summary_rows)
summary.to_excel(PROCESSED_DIR / "table_summary.xlsx", index=False)

np.save(PROCESSED_DIR / "pressure_matrix.npy", pressure_matrix)
np.savez(PROCESSED_DIR / "pressure_cube.npz", pressure_cube=pressure_cube)

matrix_loaded = np.load(PROCESSED_DIR / "pressure_matrix.npy")
cube_loaded = np.load(PROCESSED_DIR / "pressure_cube.npz")["pressure_cube"]

assert np.allclose(matrix_loaded, pressure_matrix)
assert np.allclose(cube_loaded, pressure_cube)

with open(EXPORTS_DIR / "results.txt", "w", encoding="utf-8") as f:
    f.write(f"pressure_matrix shape: {pressure_matrix.shape}\n")
    f.write(f"pressure_cube shape: {pressure_cube.shape}\n")
    f.write("\nСтатистика:\n")
    f.write(summary.to_string(index=False))
    f.write("\n")

print("\n=== Готово! Все файлы сохранены ===")