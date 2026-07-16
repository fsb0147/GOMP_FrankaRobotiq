#!/usr/bin/env python3
"""Plot all-joint position, velocity, torque, and power from JointStateDataLogger CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_data(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        joints = [
            field.removesuffix("_pos_rad")
            for field in fields
            if field.endswith("_pos_rad") and not field.endswith("_target_pos_rad")
        ]
        if not joints:
            raise ValueError(f"No '*_pos_rad' joint columns found in: {path}")
        columns = {"step"}
        for joint in joints:
            columns.update(
                {
                    f"{joint}_pos_rad",
                    f"{joint}_vel_rad_s",
                    f"{joint}_applied_torque_nm",
                    f"{joint}_mechanical_power_w",
                    f"{joint}_target_pos_rad",
                }
            )
        missing = columns.difference(fields)
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        data = {column: [] for column in columns}
        for row in reader:
            for column in columns:
                data[column].append(float(row[column]))
    if not data["step"]:
        raise ValueError(f"CSV contains no data rows: {path}")
    return joints, {column: np.asarray(values) for column, values in data.items()}


def style(axis, ylabel: str):
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.margins(x=0.01)


def main():
    args = parse_args()
    output = args.output or args.csv_path.with_name(f"{args.csv_path.stem}_plot.png")
    joints, data = load_data(args.csv_path)
    step = data["step"]
    colors = plt.get_cmap("tab10").colors
    to_deg = 180.0 / np.pi

    fig, axes = plt.subplots(4, 1, figsize=(18, 18), sharex=True, constrained_layout=True)
    fig.suptitle(f"Robot joint states: {args.csv_path.name}", fontsize=16)

    for index, joint in enumerate(joints):
        color = colors[index % len(colors)]
        axes[0].plot(step, data[f"{joint}_pos_rad"] * to_deg, color=color, label=joint)
        axes[0].plot(step, data[f"{joint}_target_pos_rad"] * to_deg, color=color, linestyle="--", alpha=0.45)
        axes[1].plot(step, data[f"{joint}_vel_rad_s"], color=color, label=joint)
        axes[2].plot(step, data[f"{joint}_applied_torque_nm"], color=color, label=joint)
        axes[3].plot(step, data[f"{joint}_mechanical_power_w"], color=color, label=joint)

    style(axes[0], "Position / target (deg)")
    axes[0].set_title("Solid: measured position; dashed: position target")
    style(axes[1], "Velocity (rad/s)")
    style(axes[2], "Applied torque (N m)")
    style(axes[3], "Mechanical power (W)")
    for axis in axes[1:]:
        axis.axhline(0.0, color="black", linewidth=0.7)
    for axis in axes:
        axis.legend(loc="upper right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Recorded environment step")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(output.resolve())
    print(f"samples={len(step)}")
    print(f"joints={', '.join(joints)}")
    for joint in joints:
        print(
            f"{joint}: "
            f"max_abs_vel={np.max(np.abs(data[f'{joint}_vel_rad_s'])):.6f} rad/s, "
            f"max_abs_torque={np.max(np.abs(data[f'{joint}_applied_torque_nm'])):.6f} Nm, "
            f"max_abs_power={np.max(np.abs(data[f'{joint}_mechanical_power_w'])):.6f} W"
        )


if __name__ == "__main__":
    main()
