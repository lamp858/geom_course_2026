from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_pressure_over_time(table, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        table["time_h"],
        table["boundary_pressure_mpa"],
        marker="o",
        color="tab:blue",
        label="Boundary pressure",
    )
    ax.plot(
        table["time_h"],
        table["well_pressure_mpa"],
        marker="s",
        color="tab:orange",
        label="Well pressure",
    )

    min_index = table["well_pressure_mpa"].idxmin()
    min_time = table.loc[min_index, "time_h"]
    min_pressure = table.loc[min_index, "well_pressure_mpa"]

    ax.annotate(
        f"{min_pressure:.2f} MPa",
        xy=(min_time, min_pressure),
        xytext=(10, 10),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="black"),
    )

    ax.set_xlabel("Time, h")
    ax.set_ylabel("Pressure, MPa")
    ax.set_title("Pressure change over time")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(output_dir / "pressure_over_time.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_over_time.svg", bbox_inches="tight")
    plt.close(fig)


def plot_pressure_by_radius(table, output_dir):
    wells_sorted = table.sort_values("radius_m")
    assert (wells_sorted["radius_m"] > 0).all()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        wells_sorted["radius_m"],
        wells_sorted["pressure_mpa"],
        linestyle="none",
        marker="o",
        color="tab:green",
        label="Observation wells",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Distance, m")
    ax.set_ylabel("Pressure, MPa")
    ax.set_title("Pressure in observation wells")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(output_dir / "pressure_by_radius.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_by_radius.svg", bbox_inches="tight")
    plt.close(fig)