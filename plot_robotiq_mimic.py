#!/usr/bin/env python3
"""Plot Robotiq master and PhysX mimic joint validation data from CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


JOINTS = {
    "finger_joint": "Master finger",
    "right_outer_knuckle_joint": "R outer knuckle",
    "right_inner_finger_joint": "R inner finger",
    "right_inner_finger_knuckle_joint": "R inner knuckle",
    "left_inner_finger_joint": "L inner finger",
    "left_inner_finger_knuckle_joint": "L inner knuckle",
}
FOLLOWERS = tuple(name for name in JOINTS if name != "finger_joint")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"CSV contains no data rows: {path}")
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def style_axis(axis, ylabel):
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.margins(x=0.01)


def main():
    args = parse_args()
    data = load_csv(args.csv_path)
    output = args.output or args.csv_path.with_name(f"{args.csv_path.stem}_plot.png")
    step = data["step"]
    colors = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(3, 2, figsize=(16, 14), sharex=True, constrained_layout=True)
    fig.suptitle("Robotiq Master and PhysX Mimic Joint Validation", fontsize=16)

    axis = axes[0, 0]
    axis.plot(step, data["master_target_rad"], "--", color="black", label="Target")
    axis.plot(step, data["finger_joint_pos_rad"], color=colors[0], label="Measured")
    style_axis(axis, "Master position (rad)")
    axis.legend(loc="best")

    axis = axes[0, 1]
    axis.plot(step, data["master_position_error_rad"], color=colors[3])
    axis.axhline(0.0, color="black", linewidth=0.8)
    style_axis(axis, "Target - measured (rad)")
    axis.set_title(f"Final master error: {data['master_position_error_rad'][-1]:.3e} rad")

    axis = axes[1, 0]
    for index, (joint, label) in enumerate(JOINTS.items()):
        axis.plot(step, data[f"{joint}_pos_rad"], color=colors[index], label=label)
    style_axis(axis, "Measured position (rad)")
    axis.legend(loc="best", ncol=2, fontsize=8)

    axis = axes[1, 1]
    for index, (joint, label) in enumerate(JOINTS.items()):
        axis.plot(step, data[f"{joint}_vel_rad_s"], color=colors[index], label=label)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_yscale("symlog", linthresh=0.1)
    style_axis(axis, "Measured velocity (rad/s, symlog)")
    axis.legend(loc="best", ncol=2, fontsize=8)

    axis = axes[2, 0]
    for index, joint in enumerate(FOLLOWERS, start=1):
        axis.plot(
            step,
            data[f"{joint}_mimic_pos_residual_rad"],
            color=colors[index],
            label=JOINTS[joint],
        )
    axis.plot(
        step,
        data["max_mimic_position_residual_rad"],
        color="black",
        linewidth=1.5,
        label="Max absolute residual",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(0.01, color="gray", linestyle=":", linewidth=0.9)
    axis.axhline(-0.01, color="gray", linestyle=":", linewidth=0.9)
    style_axis(axis, "Position residual (rad)")
    axis.legend(loc="best", ncol=2, fontsize=8)

    axis = axes[2, 1]
    for index, joint in enumerate(FOLLOWERS, start=1):
        axis.plot(
            step,
            data[f"{joint}_mimic_vel_residual_rad_s"],
            color=colors[index],
            label=JOINTS[joint],
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_yscale("symlog", linthresh=0.1)
    style_axis(axis, "Velocity residual (rad/s, symlog)")
    axis.legend(loc="best", ncol=2, fontsize=8)

    for axis in axes[-1]:
        axis.set_xlabel("Control step")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    main()
