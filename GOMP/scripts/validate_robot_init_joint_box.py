"""Validate and derive a Franka joint initialization box with the real Isaac Lab assets.

The script performs the following steps:

1. Uniformly samples the seven Franka arm joints inside a candidate box.
2. Teleports one sample into each cloned simulation environment.
3. Reads the TCP pose from PhysX (actual USD forward kinematics).
4. Rejects samples outside the requested TCP workspace, in contact, or close to
   a kinematic singularity.
5. Reports the accepted joint extrema and robust quantile bounds.
6. Re-samples the derived quantile box because an axis-aligned min/max box can
   contain invalid joint combinations even when all source samples were valid.

This is an analysis utility. It does not edit the task configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def _float_list(value: str, expected: int = 7) -> list[float]:
    values = [float(item.strip()) for item in value.split(",")]
    if len(values) != expected:
        raise argparse.ArgumentTypeError(f"expected {expected} comma-separated values, got {len(values)}")
    return values


parser = argparse.ArgumentParser(
    description="Sample Franka joint poses and derive a collision/workspace/singularity-filtered initialization box."
)
parser.add_argument(
    "--robot-usd",
    type=str,
    default=str(Path(__file__).resolve().parents[2] / "assets/franka_base/gomp_franka_robotiq_8axis_deletemimic.usd"),
)
parser.add_argument("--robot-articulation-root", type=str, default="/franka")
parser.add_argument("--table-usd", type=str, default="/home/shubao/share/Franka/base/franka_lab/lab_table.usd")
parser.add_argument("--table-height", type=float, default=0.116)
parser.add_argument("--tcp-body", type=str, default="panda_hand")
parser.add_argument("--tcp-offset", type=lambda value: _float_list(value, 3), default=[0.0, 0.0, 0.14])
parser.add_argument("--finger-position-deg", type=float, default=46.0)

# Original GOMP initialization box. Angles are radians.
parser.add_argument(
    "--joint-min",
    type=_float_list,
    default=[-0.3, -0.4636, -0.2, -2.7432, -0.3335, 1.5269, -math.pi / 2],
)
parser.add_argument(
    "--joint-max",
    type=_float_list,
    default=[0.3, 0.5432, 0.2, -1.5237, 0.3335, 2.5744, math.pi / 2],
)

parser.add_argument("--samples", type=int, default=20000, help="Number of samples in the input box.")
parser.add_argument("--validation-samples", type=int, default=5000, help="Samples used to re-check the derived box.")
parser.add_argument("--batch-size", type=int, default=64, help="Number of cloned PhysX environments.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--settle-steps", type=int, default=2, help="Physics steps after teleporting each batch.")

# TCP workspace expressed in each environment's local frame.
parser.add_argument("--workspace-x", type=lambda value: _float_list(value, 2), default=[0.30, 0.70])
parser.add_argument("--workspace-y", type=lambda value: _float_list(value, 2), default=[-0.35, 0.35])
parser.add_argument("--tcp-clearance", type=float, default=0.05, help="Minimum TCP height above the table.")
parser.add_argument("--tcp-z-max", type=float, default=0.75)

# The 6x7 geometric Jacobian mixes metres and radians, so this is an empirical
# screening threshold rather than a dimensionless physical constant.
parser.add_argument("--min-singular-value", type=float, default=0.03)
parser.add_argument("--max-condition-number", type=float, default=80.0)
parser.add_argument("--contact-force-threshold", type=float, default=1.0)
parser.add_argument("--bound-quantile", type=float, default=0.01)
parser.add_argument(
    "--output",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "robot_init_joint_box_validation.csv"),
)
parser.add_argument("--summary", type=str, default=None)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG


ARM_JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]


def _validate_args() -> None:
    if args.samples <= 0 or args.validation_samples < 0 or args.batch_size <= 0:
        raise ValueError("samples and batch-size must be positive; validation-samples must be non-negative")
    if args.settle_steps < 1:
        raise ValueError("settle-steps must be at least one")
    if not 0.0 <= args.bound_quantile < 0.5:
        raise ValueError("bound-quantile must be in [0, 0.5)")
    joint_min = torch.tensor(args.joint_min)
    joint_max = torch.tensor(args.joint_max)
    if torch.any(joint_min >= joint_max):
        raise ValueError("every joint-min value must be smaller than joint-max")
    for name, bounds in (("workspace-x", args.workspace_x), ("workspace-y", args.workspace_y)):
        if bounds[0] >= bounds[1]:
            raise ValueError(f"{name} minimum must be smaller than maximum")


def _make_robot_cfg() -> ArticulationCfg:
    robot_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot_cfg.spawn = sim_utils.UsdFileCfg(
        usd_path=str(Path(args.robot_usd).expanduser().resolve()),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # Match the training configuration. This custom USD does not author
            # sufficient adjacent-link collision filtering for self-collisions;
            # enabling them produces permanent false-positive contact forces.
            enabled_self_collisions=False,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=4,
        ),
    )
    root = args.robot_articulation_root
    robot_cfg.articulation_root_prim_path = root if root.startswith("/") else f"/{root}"
    robot_cfg.init_state.joint_pos.pop("panda_finger_joint.*", None)
    robot_cfg.actuators.pop("panda_hand", None)
    robot_cfg.init_state.joint_pos["finger_joint"] = math.radians(args.finger_position_deg)
    robot_cfg.actuators["robotiq_gripper"] = ImplicitActuatorCfg(
        joint_names_expr=["finger_joint"],
        effort_limit_sim=30.0,
        stiffness=5000.0,
        damping=500.0,
    )
    return robot_cfg


def _make_scene() -> InteractiveScene:
    scene_cfg = InteractiveSceneCfg(
        num_envs=args.batch_size,
        env_spacing=2.5,
        replicate_physics=True,
    )
    scene_cfg.robot = _make_robot_cfg()
    scene_cfg.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(args.table_usd).expanduser().resolve()),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
    )
    # The closed Robotiq fingers legitimately contact each other, so sensing the
    # entire gripper would reject every sample. Monitor the Panda links and hand
    # for external scene/table contacts. TCP clearance protects the tool tip.
    articulation_root = args.robot_articulation_root
    articulation_root = articulation_root if articulation_root.startswith("/") else f"/{articulation_root}"
    scene_cfg.arm_contacts = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot{articulation_root}/panda_(link[0-7]|hand)",
        update_period=0.0,
        history_length=1,
        debug_vis=False,
    )
    return InteractiveScene(scene_cfg)


def _resolve_indices(robot) -> tuple[list[int], int, int]:
    arm_ids, resolved_names = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
    if resolved_names != ARM_JOINT_NAMES:
        raise RuntimeError(f"arm joint resolution mismatch: expected {ARM_JOINT_NAMES}, got {resolved_names}")
    body_ids, body_names = robot.find_bodies(args.tcp_body, preserve_order=True)
    if len(body_ids) != 1:
        raise RuntimeError(f"TCP body '{args.tcp_body}' resolved to {body_names}; expected exactly one body")
    body_id = body_ids[0]
    jacobian_body_id = body_id - 1 if robot.is_fixed_base else body_id
    return arm_ids, body_id, jacobian_body_id


def _tcp_jacobian(robot, jacobian_body_id: int, arm_ids: list[int], body_quat_w: torch.Tensor) -> torch.Tensor:
    jacobian = robot.root_physx_view.get_jacobians()[:, jacobian_body_id, :, arm_ids].clone()
    offset_b = torch.tensor(args.tcp_offset, device=robot.device, dtype=jacobian.dtype).expand(robot.num_instances, 3)
    offset_w = math_utils.quat_apply(body_quat_w, offset_b)
    angular_columns = jacobian[:, 3:6, :].transpose(1, 2)
    offset_columns = offset_w.unsqueeze(1).expand(-1, angular_columns.shape[1], -1)
    point_velocity_columns = torch.cross(angular_columns, offset_columns, dim=-1)
    jacobian[:, 0:3, :] += point_velocity_columns.transpose(1, 2)
    return jacobian


def _evaluate_samples(
    samples: torch.Tensor,
    scene: InteractiveScene,
    sim: SimulationContext,
    arm_ids: list[int],
    body_id: int,
    jacobian_body_id: int,
    writer: csv.DictWriter | None,
    phase: str,
) -> tuple[torch.Tensor, dict[str, int]]:
    robot = scene["robot"]
    arm_contact_sensor = scene["arm_contacts"]
    device = robot.device
    valid_chunks: list[torch.Tensor] = []
    counts = {
        "total": 0,
        "workspace": 0,
        "collision": 0,
        "singularity": 0,
        "valid": 0,
    }

    for start in range(0, samples.shape[0], args.batch_size):
        current = samples[start : start + args.batch_size]
        count = current.shape[0]
        # Fill unused clone slots with the first real sample. They are discarded below.
        padded = current[0].repeat(args.batch_size, 1)
        padded[:count] = current

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, arm_ids] = padded.to(device=device, dtype=joint_pos.dtype)
        if "finger_joint" in robot.joint_names:
            finger_id = robot.joint_names.index("finger_joint")
            joint_pos[:, finger_id] = math.radians(args.finger_position_deg)

        arm_contact_sensor.reset()
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        robot.set_joint_position_target(joint_pos)
        for _ in range(args.settle_steps):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.get_physics_dt())

        body_pose = robot.data.body_pose_w[:, body_id]
        body_pos_w = body_pose[:, :3]
        body_quat_w = body_pose[:, 3:7]
        offset_b = torch.tensor(args.tcp_offset, device=device, dtype=body_pos_w.dtype).expand(args.batch_size, 3)
        tcp_pos_w = body_pos_w + math_utils.quat_apply(body_quat_w, offset_b)
        tcp_pos_local = tcp_pos_w - scene.env_origins

        jacobian = _tcp_jacobian(robot, jacobian_body_id, arm_ids, body_quat_w)
        singular_values = torch.linalg.svdvals(jacobian)
        sigma_min = singular_values[:, -1]
        condition = singular_values[:, 0] / sigma_min.clamp_min(1.0e-8)

        arm_forces = arm_contact_sensor.data.net_forces_w
        if arm_forces is None:
            raise RuntimeError("contact sensors did not produce force data")
        contact_force = torch.linalg.vector_norm(arm_forces, dim=-1).amax(dim=1)

        workspace_ok = (
            (tcp_pos_local[:, 0] >= args.workspace_x[0])
            & (tcp_pos_local[:, 0] <= args.workspace_x[1])
            & (tcp_pos_local[:, 1] >= args.workspace_y[0])
            & (tcp_pos_local[:, 1] <= args.workspace_y[1])
            & (tcp_pos_local[:, 2] >= args.table_height + args.tcp_clearance)
            & (tcp_pos_local[:, 2] <= args.tcp_z_max)
        )
        collision_ok = contact_force <= args.contact_force_threshold
        singularity_ok = (sigma_min >= args.min_singular_value) & (condition <= args.max_condition_number)
        valid = workspace_ok & collision_ok & singularity_ok

        current_valid = valid[:count]
        if torch.any(current_valid):
            valid_chunks.append(current[current_valid.cpu()].clone())

        counts["total"] += count
        counts["workspace"] += int((~workspace_ok[:count]).sum().item())
        counts["collision"] += int((~collision_ok[:count]).sum().item())
        counts["singularity"] += int((~singularity_ok[:count]).sum().item())
        counts["valid"] += int(current_valid.sum().item())

        if writer is not None:
            q_cpu = current.cpu()
            tcp_cpu = tcp_pos_local[:count].detach().cpu()
            sigma_cpu = sigma_min[:count].detach().cpu()
            condition_cpu = condition[:count].detach().cpu()
            force_cpu = contact_force[:count].detach().cpu()
            workspace_cpu = workspace_ok[:count].detach().cpu()
            collision_cpu = collision_ok[:count].detach().cpu()
            singularity_cpu = singularity_ok[:count].detach().cpu()
            valid_cpu = current_valid.detach().cpu()
            for row_id in range(count):
                row = {
                    "phase": phase,
                    "sample_id": start + row_id,
                    **{f"panda_joint{i + 1}_rad": float(q_cpu[row_id, i]) for i in range(7)},
                    "tcp_x_m": float(tcp_cpu[row_id, 0]),
                    "tcp_y_m": float(tcp_cpu[row_id, 1]),
                    "tcp_z_m": float(tcp_cpu[row_id, 2]),
                    "jacobian_sigma_min": float(sigma_cpu[row_id]),
                    "jacobian_condition": float(condition_cpu[row_id]),
                    "max_contact_force_n": float(force_cpu[row_id]),
                    "workspace_ok": int(workspace_cpu[row_id]),
                    "collision_ok": int(collision_cpu[row_id]),
                    "singularity_ok": int(singularity_cpu[row_id]),
                    "valid": int(valid_cpu[row_id]),
                }
                writer.writerow(row)

        print(
            f"[{phase}] {min(start + count, samples.shape[0])}/{samples.shape[0]} "
            f"valid={counts['valid']} ({counts['valid'] / counts['total']:.2%})",
            flush=True,
        )

    if valid_chunks:
        return torch.cat(valid_chunks, dim=0), counts
    return torch.empty((0, 7), dtype=samples.dtype), counts


def _sample_box(count: int, lower: torch.Tensor, upper: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return lower + torch.rand((count, 7), generator=generator) * (upper - lower)


def _bounds(values: torch.Tensor, quantile: float) -> dict[str, list[float]]:
    return {
        "raw_min_rad": values.amin(dim=0).tolist(),
        "raw_max_rad": values.amax(dim=0).tolist(),
        "robust_min_rad": torch.quantile(values, quantile, dim=0).tolist(),
        "robust_max_rad": torch.quantile(values, 1.0 - quantile, dim=0).tolist(),
    }


def _print_box(label: str, lower: list[float], upper: list[float]) -> None:
    print(f"\n{label}")
    print("  min rad:", [round(value, 6) for value in lower])
    print("  max rad:", [round(value, 6) for value in upper])
    print("  min deg:", [round(math.degrees(value), 3) for value in lower])
    print("  max deg:", [round(math.degrees(value), 3) for value in upper])


def main() -> None:
    _validate_args()
    robot_path = Path(args.robot_usd).expanduser().resolve()
    table_path = Path(args.table_usd).expanduser().resolve()
    if not robot_path.is_file():
        raise FileNotFoundError(f"robot USD does not exist: {robot_path}")
    if not table_path.is_file():
        raise FileNotFoundError(f"table USD does not exist: {table_path}")

    output_path = Path(args.output).expanduser().resolve()
    summary_path = (
        Path(args.summary).expanduser().resolve()
        if args.summary
        else output_path.with_name(f"{output_path.stem}_summary.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    sim_cfg = SimulationCfg(dt=1.0 / 80.0, device=args.device)
    # Isaac Lab defaults reserve hundreds of MiB for GPU contact buffers. This
    # validation scene is small, so use bounded buffers to coexist with training.
    sim_cfg.physx.gpu_max_rigid_contact_count = 2**19
    sim_cfg.physx.gpu_max_rigid_patch_count = 2**14
    sim_cfg.physx.gpu_found_lost_pairs_capacity = 2**18
    sim_cfg.physx.gpu_found_lost_aggregate_pairs_capacity = 2**18
    sim_cfg.physx.gpu_total_aggregate_pairs_capacity = 2**18
    sim = SimulationContext(sim_cfg)
    scene = _make_scene()
    sim.reset()
    scene.reset()

    robot = scene["robot"]
    arm_ids, body_id, jacobian_body_id = _resolve_indices(robot)
    print("[INFO] Robot joints:", robot.joint_names)
    print("[INFO] Robot bodies:", robot.body_names)
    print(f"[INFO] TCP: body={args.tcp_body}, offset={args.tcp_offset}")

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    lower = torch.tensor(args.joint_min, dtype=torch.float32)
    upper = torch.tensor(args.joint_max, dtype=torch.float32)
    samples = _sample_box(args.samples, lower, upper, generator)

    fieldnames = (
        ["phase", "sample_id"]
        + [f"panda_joint{i}_rad" for i in range(1, 8)]
        + [
            "tcp_x_m",
            "tcp_y_m",
            "tcp_z_m",
            "jacobian_sigma_min",
            "jacobian_condition",
            "max_contact_force_n",
            "workspace_ok",
            "collision_ok",
            "singularity_ok",
            "valid",
        ]
    )

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        accepted, initial_counts = _evaluate_samples(
            samples, scene, sim, arm_ids, body_id, jacobian_body_id, writer, "initial"
        )

        summary: dict[str, object] = {
            "robot_usd": str(robot_path),
            "table_usd": str(table_path),
            "table_height_m": args.table_height,
            "tcp_body": args.tcp_body,
            "tcp_offset_m": args.tcp_offset,
            "input_min_rad": args.joint_min,
            "input_max_rad": args.joint_max,
            "filters": {
                "workspace_x_m": args.workspace_x,
                "workspace_y_m": args.workspace_y,
                "tcp_z_min_m": args.table_height + args.tcp_clearance,
                "tcp_z_max_m": args.tcp_z_max,
                "min_singular_value": args.min_singular_value,
                "max_condition_number": args.max_condition_number,
                "contact_force_threshold_n": args.contact_force_threshold,
            },
            "initial_counts": initial_counts,
        }

        if accepted.shape[0] == 0:
            summary["error"] = "No valid samples; relax filters or inspect USD/contact configuration."
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            raise RuntimeError(summary["error"])

        derived = _bounds(accepted, args.bound_quantile)
        summary["accepted_bounds"] = derived
        _print_box("Accepted raw extrema", derived["raw_min_rad"], derived["raw_max_rad"])
        _print_box(
            f"Accepted {args.bound_quantile:.1%}/{1.0 - args.bound_quantile:.1%} quantile box",
            derived["robust_min_rad"],
            derived["robust_max_rad"],
        )

        if args.validation_samples > 0:
            robust_lower = torch.tensor(derived["robust_min_rad"], dtype=torch.float32)
            robust_upper = torch.tensor(derived["robust_max_rad"], dtype=torch.float32)
            validation_samples = _sample_box(args.validation_samples, robust_lower, robust_upper, generator)
            _, validation_counts = _evaluate_samples(
                validation_samples, scene, sim, arm_ids, body_id, jacobian_body_id, writer, "derived_box"
            )
            summary["derived_box_validation_counts"] = validation_counts
            summary["derived_box_valid_rate"] = validation_counts["valid"] / validation_counts["total"]

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[RESULT] Per-sample CSV: {output_path}")
    print(f"[RESULT] Summary JSON:  {summary_path}")
    print(
        "[NOTE] A high accepted-sample rate does not guarantee every corner of an axis-aligned box is valid. "
        "Use derived_box_valid_rate and inspect the rejected rows before changing robot_init_joints_box."
    )


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    sys.exit(exit_code)
