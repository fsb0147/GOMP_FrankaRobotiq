"""Display the configured B601 reset pose without a policy or physics stepping."""
import argparse
import csv
import math
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--episode_csv", type=Path, help="Optional 60 Hz joint-target CSV for keyboard single-step replay.")
parser.add_argument("--hold_s", type=float, default=0.0,
                    help="Seconds of physics per row; 0 uses CSV timing. Larger values change replay dynamics.")
parser.add_argument("--record_video", type=Path, help="Save replay camera MP4 (waiting time is omitted).")
parser.add_argument("--video_fps", type=int, default=30)
parser.add_argument("--auto_play", action="store_true",
                    help="Automatically execute all CSV rows, then save video and exit.")
parser.add_argument("--no_table", action="store_true", help="Omit the table for this preview only.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.record_video:
    args.enable_cameras = True
launcher = AppLauncher(args)
app = launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils.math import combine_frame_transforms
from lib.tasks.franka.franka_gomp_env_cfg import FrankaGOMPEnv


def main():
    rows = []
    if args.record_video and (not args.episode_csv or args.video_fps <= 0):
        raise ValueError("Recording requires --episode_csv and positive --video_fps")
    if args.auto_play and not args.episode_csv:
        raise ValueError("--auto_play requires --episode_csv")
    if args.record_video and args.record_video.exists():
        raise FileExistsError(f"Refusing to overwrite {args.record_video}")
    if args.hold_s < 0 or not math.isfinite(args.hold_s):
        raise ValueError("--hold_s must be finite and non-negative")
    if args.episode_csv:
        with args.episode_csv.open(newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            command_columns = [f"joint{i}_command_deg" for i in range(1, 7)]
            actual_columns = [f"joint{i}_actual_deg" for i in range(1, 7)]
            if "elapsed_s" not in columns:
                raise ValueError("CSV requires elapsed_s")
            if all(key in columns for key in command_columns):
                joint_columns = command_columns
            elif all(key in columns for key in actual_columns):
                joint_columns = actual_columns
                print("[REPLAY] Actual-angle CSV: recorded positions will be used as tracking targets, "
                      "not direct state playback or original policy inference.", flush=True)
            else:
                raise ValueError("CSV requires joint1..6_command_deg or joint1..6_actual_deg")
            for row in reader:
                values = [float(row[key]) for key in joint_columns]
                timestamp = float(row["elapsed_s"])
                if not all(math.isfinite(x) for x in [timestamp, *values]):
                    raise ValueError("CSV contains non-finite values")
                if timestamp < 0 or (rows and timestamp <= rows[-1][0]):
                    raise ValueError("CSV elapsed_s must be non-negative and strictly increasing")
                rows.append((timestamp, values))
        if not rows:
            raise ValueError("CSV has no data rows")
    # Reuse training's robot/TCP/table settings, but do not create an RL env,
    # objects, observations, grasp caches, or policy actions.
    cfg = FrankaGOMPEnv()
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.robot = cfg.scene.robot
    scene_cfg.table = None if args.no_table else cfg.scene.table
    scene_cfg.light = AssetBaseCfg(
        prim_path="/World/PreviewLight",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0),
    )
    if args.record_video:
        from isaaclab.sensors import CameraCfg
        scene_cfg.replay_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ReplayCamera", update_period=0.0,
            width=960, height=540, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, horizontal_aperture=30.0, clipping_range=(0.01, 30.0)),
        )
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 80.0, device=args.device))
    scene = InteractiveScene(scene_cfg)
    robot = scene["robot"]
    pos = robot.cfg.init_state.pos
    sim.set_camera_view(
        eye=[pos[0] + 0.85, pos[1] - 1.25, pos[2] + 0.75],
        target=[pos[0] + 0.07, pos[1], pos[2] + 0.16],
    )
    sim.reset()
    state = robot.data.default_root_state.clone()
    state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(state[:, :7])
    robot.write_root_velocity_to_sim(state[:, 7:])
    q = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(sim.get_physics_dt())
    print("[INITIAL_POSE] base XYZ:", state[0, :3].tolist(), flush=True)
    print("[INITIAL_POSE] joint angles (degrees):", dict(zip(robot.joint_names, torch.rad2deg(q[0]).tolist())), flush=True)
    body_ids, _ = robot.find_bodies("gripper_end")
    offset = torch.tensor(cfg.scene.ee_frame.target_frames[0].offset.pos, device=robot.device).reshape(1, 3)
    tcp, _ = combine_frame_transforms(
        robot.data.body_pos_w[:, body_ids[0]], robot.data.body_quat_w[:, body_ids[0]], offset
    )
    print("[INITIAL_POSE] TCP world XYZ:", tcp[0].tolist(), flush=True)
    if not rows:
        print("[INITIAL_POSE] Static preview: NO policy actions and NO physics stepping. Close the window to exit.", flush=True)
        while app.is_running():
            sim.render()
        return

    import carb.input
    import omni.appwindow

    # Resolve explicit names, never assume articulation's internal joint order.
    joint_ids = [robot.joint_names.index(f"joint{i}") for i in range(1, 7)]
    commands = torch.deg2rad(torch.tensor([row[1] for row in rows], device=robot.device))
    limits = robot.data.joint_limits[0, joint_ids]
    invalid = ((commands < limits[:, 0] - 1e-5) | (commands > limits[:, 1] + 1e-5)).any(dim=1)
    print(f"[REPLAY] {args.episode_csv.resolve()}: {len(rows)} rows; {invalid.sum().item()} rows exceed USD joint limits.", flush=True)
    print("[REPLAY] SPACE / RIGHT / N: tap for next row, hold to run; release to stop after current row. LEFT / P: previous target; R: reset; ESC: exit.", flush=True)
    if args.auto_play:
        print("[REPLAY] Automatic playback enabled; exits at end of CSV. ESC still exits early.", flush=True)
    print("[REPLAY] Applies position TARGETS with physics, NOT teleporting to each row. Waiting freezes simulation time.", flush=True)
    print("[REPLAY] No task object, policy, or real-robot connection. CSV retiming to physics ticks is approximate.", flush=True)
    pending = {"next": False, "previous": False, "reset": False, "exit": False}
    forward_keys = (carb.input.KeyboardInput.SPACE, carb.input.KeyboardInput.RIGHT, carb.input.KeyboardInput.N)
    held_forward = set()
    hold_started = 0.0

    def on_key(event, *_):
        nonlocal hold_started
        if event.type == carb.input.KeyboardEventType.KEY_RELEASE and event.input in forward_keys:
            held_forward.discard(event.input)
            return False
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input in forward_keys:
                if event.input not in held_forward:
                    if not held_forward:
                        hold_started = time.monotonic()
                    held_forward.add(event.input)
                    pending["next"] = True
                return False
            elif event.input in (carb.input.KeyboardInput.LEFT, carb.input.KeyboardInput.P):
                held_forward.clear()
                pending["previous"] = True
                return False
            elif event.input == carb.input.KeyboardInput.R:
                held_forward.clear()
                pending["reset"] = True
                return False
            elif event.input == carb.input.KeyboardInput.ESCAPE:
                held_forward.clear()
                pending["exit"] = True
                return False
        return True

    input_interface = carb.input.acquire_input_interface()
    window = omni.appwindow.get_default_app_window()
    keyboard = window.get_keyboard() if window is not None else None
    if keyboard is None and not args.auto_play:
        raise RuntimeError("Keyboard playback requires a GUI; use --auto_play in headless mode")
    subscription = input_interface.subscribe_to_keyboard_events(keyboard, on_key) if keyboard else None
    index = 0
    target_time = 0.0
    physics_steps = 0
    dt = sim.get_physics_dt()
    video_writer = None
    video_time = 0.0
    video_frames = 0
    if args.record_video:
        import cv2
        camera = scene["replay_camera"]
        camera.set_world_poses_from_view(
            eyes=torch.tensor([[pos[0] + 0.85, pos[1] - 1.25, pos[2] + 0.75]], device=robot.device),
            targets=torch.tensor([[pos[0] + 0.07, pos[1], pos[2] + 0.16]], device=robot.device),
        )
        for _ in range(4):
            sim.render()
        args.record_video.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(str(args.record_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                       args.video_fps, (960, 540))
        if not video_writer.isOpened():
            raise RuntimeError(f"Cannot open video writer: {args.record_video}")
        print(f"[VIDEO] Recording to {args.record_video.resolve()}; waiting omitted; resets/previous targets remain in recording.", flush=True)
    try:
        while app.is_running() and not pending["exit"]:
            sim.render()
            if pending["exit"] or not app.is_running():
                break
            # Confirm keys are physically down, so a lost KEY_RELEASE (e.g.
            # after a focus change) cannot leave continuous playback latched.
            for key in tuple(held_forward):
                if input_interface.get_keyboard_value(keyboard, key) <= 0.0:
                    held_forward.discard(key)
            if pending["reset"]:
                pending["reset"] = pending["next"] = pending["previous"] = False
                # Space is also Kit's timeline toggle. Restore playback before
                # forwarding/resetting physics if the default shortcut paused it.
                if not sim.is_playing():
                    sim.play()
                robot.write_root_pose_to_sim(state[:, :7])
                robot.write_root_velocity_to_sim(state[:, 7:])
                robot.write_joint_state_to_sim(q, torch.zeros_like(q))
                robot.set_joint_position_target(q)
                scene.reset()
                scene.write_data_to_sim()
                sim.forward()
                scene.update(dt)
                index, target_time, physics_steps = 0, 0.0, 0
                print("[REPLAY] Reset to initial pose; next key executes CSV row 1.", flush=True)
            if pending["previous"]:
                pending["previous"] = pending["next"] = False
                if index <= 1:
                    pending["reset"] = True
                    continue
                # index points at the next row. Replay the preceding target
                # through physics, rather than teleporting/rewinding state.
                index -= 2
                pending["next"] = True
                print("[REPLAY] Moving toward previous CSV target (not reversing physics).", flush=True)
            continuing = bool(held_forward) and time.monotonic() - hold_started >= 0.3
            if not args.auto_play and not pending["next"] and not continuing:
                continue
            pending["next"] = pending["previous"] = False
            if index >= len(rows):
                held_forward.clear()
                if args.auto_play:
                    print("[REPLAY] Automatic playback complete.", flush=True)
                    break
                print("[REPLAY] End of CSV. Press R to restart.", flush=True)
                continue
            # SimulationContext.step() blocks in a render loop while paused.
            # Kit may have processed its own space shortcut despite our event
            # handler. Explicitly resume before each manually requested row.
            if not sim.is_playing():
                sim.play()
            target = q.clone()
            target[:, joint_ids] = commands[index]
            robot.set_joint_position_target(target)
            interval = (rows[index + 1][0] - rows[index][0]) if index + 1 < len(rows) else (
                rows[-1][0] - rows[-2][0] if len(rows) > 1 else 1.0 / 60.0)
            target_time += args.hold_s or interval
            end_step = max(physics_steps + 1, math.ceil(target_time / dt - 1e-7))
            for _ in range(end_step - physics_steps):
                scene.write_data_to_sim()
                # Process GUI input only in the outer loop, preventing the
                # timeline shortcut from pausing midway through this row.
                sim.step(render=False)
                scene.update(dt)
            physics_steps = end_step
            if video_writer is not None:
                # Sample the replay at row boundaries. Repeat a frame as needed
                # for long hold intervals; wall-clock keyboard waits add none.
                sim.render()
                camera.update(dt, force_recompute=True)
                rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                video_time += args.hold_s or interval
                frame_end = int(video_time * args.video_fps + 1e-6)
                for _ in range(frame_end - video_frames):
                    video_writer.write(bgr)
                video_frames = frame_end
            actual = torch.rad2deg(robot.data.joint_pos[0, joint_ids]).tolist()
            print(f"[REPLAY] Row {index + 1}/{len(rows)} CSV t={rows[index][0]:.6f}s; "
                  f"target(deg)={[round(x, 3) for x in rows[index][1]]}; "
                  f"actual(deg)={[round(x, 3) for x in actual]}"
                  + (" [WARNING: target outside USD limits]" if invalid[index].item() else ""), flush=True)
            index += 1
            # Ignore key events received during execution; do not queue motion.
            pending["next"] = False
    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[VIDEO] Saved {video_frames} frames: {args.record_video.resolve()}", flush=True)
        if subscription is not None:
            input_interface.unsubscribe_to_keyboard_events(keyboard, subscription)


if __name__ == "__main__":
    try:
        main()
        if args.auto_play and args.record_video and args.headless:
            # The manually managed MP4 and keyboard subscription are already
            # closed in main's finally. Some Kit builds hang while tearing down
            # a camera-enabled headless stage. This standalone batch process
            # owns no external state: exit after flushing instead of hanging.
            import os
            print("[REPLAY] Headless recording flushed; exiting standalone batch process.", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    finally:
        # Camera sensor recording is manually flushed above. Do not wait for
        # Replicator's orchestrator, which we never started in this viewer.
        app.close(wait_for_replicator=False)
