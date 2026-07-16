#!/usr/bin/env python3
"""Plot the gripper-only Franka CSV produced by record_franka_gripper.py."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))
GRIPPER_JOINTS = (
    "finger_joint",
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
    "right_inner_finger_knuckle_joint",
    "left_inner_finger_knuckle_joint",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_columns(path: Path, columns: set[str]) -> dict[str, np.ndarray]:
    values = {column: [] for column in columns}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = columns.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        for row in reader:
            for column in columns:
                values[column].append(float(row[column]))
    if not values["sim_time_s"]:
        raise ValueError(f"CSV contains no data rows: {path}")
    return {column: np.asarray(items) for column, items in values.items()}


def style_axis(axis, ylabel: str):
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.margins(x=0.01)


def main():
    args = parse_args()
    output = args.output or args.csv_path.with_name(f"{args.csv_path.stem}_plot.png")
    columns = {
        "sim_time_s",
        "finger_target_rad",
        "finger_joint_position_rad",
        "finger_joint_velocity_rad_s",
        "finger_joint_computed_torque_Nm",
        "finger_joint_applied_torque_Nm",
        "panda_hand_reaction_force_x_N",
        "panda_hand_reaction_force_y_N",
        "panda_hand_reaction_force_z_N",
    }
    columns.update(f"{joint}_position_rad" for joint in ARM_JOINTS + GRIPPER_JOINTS)
    data = load_columns(args.csv_path, columns)
    time = data["sim_time_s"]
    to_deg = 180.0 / np.pi
    colors = plt.get_cmap("tab10").colors

    arm_delta_deg = np.vstack(
        [(data[f"{joint}_position_rad"] - data[f"{joint}_position_rad"][0]) * to_deg for joint in ARM_JOINTS]
    )
    reaction_force = np.sqrt(
        data["panda_hand_reaction_force_x_N"] ** 2
        + data["panda_hand_reaction_force_y_N"] ** 2
        + data["panda_hand_reaction_force_z_N"] ** 2
    )

    fig, axes = plt.subplots(3, 2, figsize=(17, 13), sharex=True, constrained_layout=True)
    fig.suptitle("Franka Default-Pose Hold and Robotiq Gripper Cycling", fontsize=16)

    axis = axes[0, 0]
    axis.plot(time, data["finger_target_rad"] * to_deg, "--", color="black", label="Command")
    axis.plot(time, data["finger_joint_position_rad"] * to_deg, color=colors[0], label="Measured")
    style_axis(axis, "Master position (deg)")
    axis.legend(loc="best")

    axis = axes[0, 1]
    for index, joint in enumerate(GRIPPER_JOINTS):
        axis.plot(time, data[f"{joint}_position_rad"] * to_deg, label=joint, color=colors[index])
    style_axis(axis, "All gripper positions (deg)")
    axis.legend(loc="best", ncol=2, fontsize=7)

    axis = axes[1, 0]
    axis.plot(time, data["finger_joint_velocity_rad_s"], color=colors[1])
    axis.axhline(0.0, color="black", linewidth=0.7)
    style_axis(axis, "Master velocity (rad/s)")

    axis = axes[1, 1]
    axis.plot(time, data["finger_joint_computed_torque_Nm"], label="Computed", color=colors[2])
    axis.plot(time, data["finger_joint_applied_torque_Nm"], label="Applied (clipped)", color=colors[3])
    axis.axhline(30.0, color="gray", linestyle=":", linewidth=0.8)
    axis.axhline(-30.0, color="gray", linestyle=":", linewidth=0.8)
    style_axis(axis, "Master torque (N m)")
    axis.legend(loc="best")

    axis = axes[2, 0]
    for index, joint in enumerate(ARM_JOINTS):
        axis.plot(time, arm_delta_deg[index], label=joint, color=colors[index])
    axis.axhline(0.0, color="black", linewidth=0.7)
    style_axis(axis, "Arm displacement from start (deg)")
    axis.legend(loc="best", ncol=2, fontsize=7)
    axis.set_title(f"Maximum absolute arm displacement: {np.max(np.abs(arm_delta_deg)):.4f} deg")

    axis = axes[2, 1]
    axis.plot(time, reaction_force, color=colors[4])
    style_axis(axis, "panda_hand reaction force norm (N)")
    axis.set_title(f"Peak reaction force: {np.max(reaction_force):.2f} N")

    for axis in axes[-1]:
        axis.set_xlabel("Simulation time (s)")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(output.resolve())
    print(f"duration_s={time[-1] - time[0]:.6f}")
    print(f"finger_position_min_deg={np.min(data['finger_joint_position_rad']) * to_deg:.6f}")
    print(f"finger_position_max_deg={np.max(data['finger_joint_position_rad']) * to_deg:.6f}")
    print(f"finger_velocity_abs_max_rad_s={np.max(np.abs(data['finger_joint_velocity_rad_s'])):.6f}")
    print(f"applied_torque_abs_max_Nm={np.max(np.abs(data['finger_joint_applied_torque_Nm'])):.6f}")
    print(f"arm_displacement_abs_max_deg={np.max(np.abs(arm_delta_deg)):.6f}")
    print(f"panda_hand_reaction_force_max_N={np.max(reaction_force):.6f}")


if __name__ == "__main__":
    main()
