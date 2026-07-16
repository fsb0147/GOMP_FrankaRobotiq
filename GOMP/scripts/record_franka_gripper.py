"""Open/close a Robotiq gripper on a stationary Franka and log articulation data.

Run this script through ``isaaclab.sh``.  The seven Panda arm joints are held at
their initial pose; only the Robotiq master joint receives a changing target.
"""

import argparse
import csv
import math
import os
import re
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--usd_path",
    type=str,
    default="/home/shubao/share/Franka/base/gomp_franka/gomp_franka.usd",
    help="Franka/Robotiq USD file.",
)
parser.add_argument(
    "--output",
    type=str,
    default="logs/franka_gripper_joint_data.csv",
    help="CSV output path (relative paths are resolved from the current directory).",
)
parser.add_argument("--open_deg", type=float, default=0.0, help="Open finger_joint target in degrees.")
parser.add_argument("--closed_deg", type=float, default=47.0, help="Closed finger_joint target in degrees.")
parser.add_argument("--switch_seconds", type=float, default=2.0, help="Time between open/close commands.")
parser.add_argument(
    "--duration_seconds",
    type=float,
    default=0.0,
    help="Stop automatically after this many seconds; 0 runs until the window is closed.",
)
parser.add_argument("--physics_dt", type=float, default=1.0 / 120.0, help="Physics time step in seconds.")
parser.add_argument("--flush_every", type=int, default=120, help="Flush the CSV every N simulation steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402


PANDA_DEFAULT_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.569,
    "panda_joint3": 0.0,
    "panda_joint4": -2.810,
    "panda_joint5": 0.0,
    "panda_joint6": 3.037,
    "panda_joint7": 0.741,
}

ROBOTIQ_JOINTS = (
    "finger_joint",
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
    "right_inner_finger_knuckle_joint",
    "left_inner_finger_knuckle_joint",
)

JOINT_QUANTITIES = (
    ("position_rad", "joint_pos"),
    ("velocity_rad_s", "joint_vel"),
    ("acceleration_rad_s2", "joint_acc"),
    ("position_target_rad", "joint_pos_target"),
    ("velocity_target_rad_s", "joint_vel_target"),
    ("effort_target_Nm", "joint_effort_target"),
    ("computed_torque_Nm", "computed_torque"),
    ("applied_torque_Nm", "applied_torque"),
)


def _safe_column_name(name: str) -> str:
    """Return a stable CSV-safe name without losing readability."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def _make_robot_cfg(usd_path: str) -> ArticulationCfg:
    """Build the actuator configuration used by this custom USD."""
    initial_joint_pos = dict(PANDA_DEFAULT_JOINT_POS)
    initial_joint_pos.update({name: 0.0 for name in ROBOTIQ_JOINTS})
    return ArticulationCfg(
        prim_path="/World/Robot",
        articulation_root_prim_path="/franka",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial_joint_pos),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=87.0,
                velocity_limit_sim=2.175,
                stiffness=400.0,
                damping=80.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=12.0,
                velocity_limit_sim=2.61,
                stiffness=400.0,
                damping=80.0,
            ),
            # The other Robotiq joints follow finger_joint through PhysxMimicJointAPI.
            "robotiq_gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                effort_limit_sim=30.0,
                velocity_limit_sim=2.0,
                stiffness=2000.0,
                damping=100.0,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


def _tensor_value(tensor: torch.Tensor | None, joint_id: int) -> float:
    if tensor is None:
        return math.nan
    return float(tensor[0, joint_id].item())


def _build_fieldnames(robot: Articulation) -> list[str]:
    fields = ["step", "sim_time_s", "gripper_command", "finger_target_rad"]
    for joint_name in robot.joint_names:
        prefix = _safe_column_name(joint_name)
        fields.extend(f"{prefix}_{quantity}" for quantity, _ in JOINT_QUANTITIES)

    # PhysX reports the measured reaction wrench on every child body.  It is
    # logged in addition to generalized joint effort/torque above.
    wrench_components = ("force_x_N", "force_y_N", "force_z_N", "torque_x_Nm", "torque_y_Nm", "torque_z_Nm")
    for body_name in robot.body_names:
        prefix = _safe_column_name(body_name)
        fields.extend(f"{prefix}_reaction_{component}" for component in wrench_components)
    return fields


def _write_row(
    writer: csv.DictWriter,
    robot: Articulation,
    step: int,
    sim_time: float,
    command: str,
    finger_target: float,
) -> None:
    row = {
        "step": step,
        "sim_time_s": sim_time,
        "gripper_command": command,
        "finger_target_rad": finger_target,
    }
    for joint_id, joint_name in enumerate(robot.joint_names):
        prefix = _safe_column_name(joint_name)
        for quantity, attribute in JOINT_QUANTITIES:
            row[f"{prefix}_{quantity}"] = _tensor_value(getattr(robot.data, attribute, None), joint_id)

    reaction_wrenches = robot.data.body_incoming_joint_wrench_b[0]
    wrench_components = ("force_x_N", "force_y_N", "force_z_N", "torque_x_Nm", "torque_y_Nm", "torque_z_Nm")
    for body_id, body_name in enumerate(robot.body_names):
        prefix = _safe_column_name(body_name)
        for component_id, component in enumerate(wrench_components):
            row[f"{prefix}_reaction_{component}"] = float(reaction_wrenches[body_id, component_id].item())
    writer.writerow(row)


def main() -> None:
    usd_path = os.path.abspath(os.path.expanduser(args_cli.usd_path))
    if not os.path.isfile(usd_path):
        raise FileNotFoundError(f"USD does not exist: {usd_path}")
    if args_cli.switch_seconds <= 0.0:
        raise ValueError("--switch_seconds must be greater than zero")
    if args_cli.physics_dt <= 0.0:
        raise ValueError("--physics_dt must be greater than zero")

    output_path = Path(args_cli.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.physics_dt, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(2.0, 2.0, 1.5), target=(0.0, 0.0, 0.5))
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)
    robot = Articulation(_make_robot_cfg(usd_path))

    sim.reset()
    robot.reset()
    sim_dt = sim.get_physics_dt()
    robot.update(sim_dt)

    missing_arm = [name for name in PANDA_DEFAULT_JOINT_POS if name not in robot.joint_names]
    if missing_arm:
        raise RuntimeError(f"USD is missing Panda joints: {missing_arm}")
    if "finger_joint" not in robot.joint_names:
        raise RuntimeError("USD is missing Robotiq master joint 'finger_joint'")

    arm_joint_ids = [robot.joint_names.index(name) for name in PANDA_DEFAULT_JOINT_POS]
    finger_joint_id = robot.joint_names.index("finger_joint")
    # Capture the actual Play/reset pose.  These exact values remain the arm targets.
    locked_arm_pose = robot.data.joint_pos[:, arm_joint_ids].clone()
    robot.write_joint_state_to_sim(
        locked_arm_pose,
        torch.zeros_like(locked_arm_pose),
        joint_ids=arm_joint_ids,
    )
    robot.set_joint_position_target(locked_arm_pose, joint_ids=arm_joint_ids)
    robot.write_data_to_sim()
    open_target = math.radians(args_cli.open_deg)
    closed_target = math.radians(args_cli.closed_deg)
    switch_steps = max(1, round(args_cli.switch_seconds / sim_dt))
    max_steps = math.inf if args_cli.duration_seconds <= 0.0 else math.ceil(args_cli.duration_seconds / sim_dt)

    print(f"[INFO] USD: {usd_path}")
    print(f"[INFO] Joints ({len(robot.joint_names)}): {robot.joint_names}")
    print(f"[INFO] Arm pose locked at: {locked_arm_pose[0].tolist()}")
    print(f"[INFO] CSV: {output_path}")
    print("[INFO] Close the simulator window to stop and finalize the CSV.")

    step = 0
    flush_every = max(1, args_cli.flush_every)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_build_fieldnames(robot))
        writer.writeheader()
        while simulation_app.is_running() and step < max_steps:
            closed = (step // switch_steps) % 2 == 1
            finger_target = closed_target if closed else open_target
            command = "close" if closed else "open"

            robot.set_joint_position_target(locked_arm_pose, joint_ids=arm_joint_ids)
            robot.set_joint_position_target(
                torch.tensor([[finger_target]], device=robot.device), joint_ids=[finger_joint_id]
            )
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim_dt)

            _write_row(writer, robot, step, (step + 1) * sim_dt, command, finger_target)
            if (step + 1) % flush_every == 0:
                csv_file.flush()
            step += 1
        csv_file.flush()

    print(f"[INFO] Finished. Wrote {step} time steps to: {output_path}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
