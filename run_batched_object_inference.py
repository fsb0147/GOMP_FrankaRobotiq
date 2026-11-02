#!/usr/bin/env python3
"""Evaluate an object JSON in small batches on multiple GPUs.

Each GPU owns one worker and runs its assigned Isaac Sim processes sequentially.
This keeps at most one renderer on each GPU while allowing the two GPUs to work
in parallel.  play_ppo.py records 50 episodes for every environment and writes
one success_summary.csv per batch; this script merges those files afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OBJECTS = ROOT / "GOMP/data/GOMP_USD/seen_custom.json"
DEFAULT_TARGET_POSES = ROOT / "GOMP/data/GOMP_USD/target_poses.example.json"
DEFAULT_CHECKPOINT = (
    ROOT
    / "GOMP/logs/rsl_rl/franka_gomp"
    / "2026-09-02_17-34-23_AllObjects131-CPUMeshCache-Roll4-NoEnergy-C1-2048Total-2GPU-40000Iter-MB8-Curr100K300K-Seed123"
    / "model_8700.pt"
)

_print_lock = threading.Lock()
_process_lock = threading.Lock()
_active_processes: set[subprocess.Popen[str]] = set()
_master_log_path: Path | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run per-object inference/video recording in GPU-safe batches."
    )
    parser.add_argument("--objects", type=Path, default=DEFAULT_OBJECTS)
    parser.add_argument("--target-poses", type=Path, default=DEFAULT_TARGET_POSES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpus", default="0,1", help="Comma-separated physical GPU IDs.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--no-video", action="store_true", help="Keep per-object success CSVs but do not create MP4 files.")
    parser.add_argument("--record-pointcloud-video", action="store_true",
                        help="Save Teacher/Student pre-action point-cloud projections and action/frame CSVs.")
    parser.add_argument("--export-pointcloud-frames", action="store_true",
                        help="Export every pre-action input cloud as PLY + NPZ, grouped by object and episode.")
    parser.add_argument("--record-episode-joint-commands", action="store_true",
                        help="Save B601 joint-target CSVs per episode: Student at 60 Hz, Teacher at physics frequency.")
    parser.add_argument("--record-episode-joint-positions", action="store_true",
                        help="Save actual B601 joint positions after every IK/physics step (12.5 ms by default), before reset.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--episode-timeout-s", type=float, default=None)
    parser.add_argument(
        "--fixed-roll-deg",
        type=float,
        default=None,
        help="Fix the task object's initial roll for every episode (for example, 0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to inference_env_videos/model_<step>_batched_<timestamp>.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Prepare batches without launching Isaac Sim.")
    parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim GUI (prefer one GPU/batch).")
    return parser.parse_args()


def log(message: str, stream=None) -> None:
    with _print_lock:
        print(message, file=stream or sys.stdout, flush=True)
        if _master_log_path is not None:
            with _master_log_path.open("a", encoding="utf-8") as master_log:
                master_log.write(message + "\n")


def validate_args(args: argparse.Namespace) -> tuple[list[dict], list[str]]:
    args.objects = args.objects.expanduser().resolve()
    args.target_poses = args.target_poses.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    for label, path in (
        ("object dataset", args.objects),
        ("target-pose file", args.target_poses),
        ("checkpoint", args.checkpoint),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        raise ValueError("Video width, height, and FPS must be positive")
    gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpu_ids or any(not item.isdigit() for item in gpu_ids):
        raise ValueError("--gpus must contain numeric IDs, for example: 0,1")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpus contains duplicate GPU IDs")
    with args.objects.open("r", encoding="utf-8") as stream:
        objects = json.load(stream)
    if not isinstance(objects, list) or not objects:
        raise ValueError(f"Object dataset must be a non-empty JSON list: {args.objects}")
    return objects, gpu_ids


def child_environment(args: argparse.Namespace, batch_json: Path, num_envs: int, gpu_id: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu_id,
            # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to logical cuda:0.
            "NVDR_DEVICE": "cuda:0",
            "HEADLESS": "0" if args.gui else "1",
            "VIDEO": "0",
            "NUM_ENVS": str(num_envs),
            "CHECKPOINT": str(args.checkpoint),
            # Match the current B601 right-arm training setup. The checkpoint
            # has a six-action policy, so do not instantiate the second arm.
            "GOMP_ROBOT_USD": str(ROOT / "GOMP/data/Rebot601/reBot_B601_RS/reBot_B601_RS.usda"),
            "GOMP_ROBOT_ARTICULATION_ROOT": "/Geometry/base_link",
            "GOMP_B601_ARM_INIT_RAD": "0,0,0,0,0,0",
            "GOMP_SINGLE_ARM": "1",
            "GOMP_ROBOT_POS": "0.0,0.70,0.0",
            "GOMP_ROBOT_ROT_WXYZ": "1.0,0.0,0.0,0.0",
            "GOMP_TABLE_USD": os.environ.get(
                "GOMP_TABLE_USD", str(ROOT / "GOMP/data/Rebot601/object_table/object_table.usd")
            ),
            "GOMP_TABLE_POS": "0.11,0.35,0.01",
            "GOMP_TABLE_HEIGHT": "0.0",
            "GOMP_OPERATE_RANGE": "0.15,0.20,0.60,1.20",
            "GOMP_OBJECT_BEGIN_Y": "0.70",
            "GOMP_INIT_POS_CURRICULUM": "0",
            "GOMP_OBJECT_FILE": str(batch_json),
            "GOMP_TARGET_POSE_FILE": str(args.target_poses),
            "GOMP_EE_OFFSET_POS": "-0.03,0.0,0.0",
            "GOMP_CONTACT_ENTER_THRESHOLD": "0.018",
            "GOMP_CONTACT_EXIT_THRESHOLD": "0.023",
            "GOMP_CONTACT_CONFIRM_STEPS": "1",
            "GOMP_BIMANUAL_CONTACT_BONUS": "0.1",
            "GOMP_FORCE_RECOMPUTE_GRASPS": "0",
            "GOMP_ALLOW_GRASP_CACHE_FALLBACK": "0",
            "GOMP_VISUALIZE_OPERATE_RANGE": "1",
            "GOMP_VISUALIZE_TARGET_POSITION": "1",
            "GOMP_PRINT_EPISODE_RESULTS": "1",
            "GOMP_DEBUG_CONTACTS": "0",
            "GOMP_DEBUG_ACTIONS": "0",
            "GOMP_PLAY_MAX_STEPS": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    # Shell roll overrides are ignored unless explicitly requested via CLI.
    env.pop("GOMP_FIXED_ROLL_DEG", None)
    if args.fixed_roll_deg is not None:
        env["GOMP_FIXED_ROLL_DEG"] = str(args.fixed_roll_deg)
    # Keep inference resets deterministic with respect to the configured box.
    env.pop("GOMP_OBJECT_INIT_POS", None)
    # Ensure stale shell settings do not change the reward used for evaluation.
    env.pop("GOMP_LAMBDA_SINGLE", None)
    env.pop("GOMP_LAMBDA_PROGRESS", None)
    return env


def run_batch(
    args: argparse.Namespace,
    output_dir: Path,
    batch_index: int,
    batch: list[dict],
    gpu_id: str,
) -> dict[str, object]:
    batch_number = batch_index + 1
    batch_dir = output_dir / f"batch_{batch_number:02d}_gpu{gpu_id}"
    artifact_dir = batch_dir / ("results" if args.no_video else "videos")
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_json = batch_dir / "objects.json"
    with batch_json.open("w", encoding="utf-8") as stream:
        json.dump(batch, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    object_ids = [str(item.get("id", index)) for index, item in enumerate(batch)]
    command = [
        str(ROOT / "run_teacher_inference.sh"),
        "--seed",
        str(args.seed),
        "--eval_episodes", str(args.episodes),
    ]
    if args.episode_timeout_s is not None:
        command.extend(["--eval_episode_length_s", str(args.episode_timeout_s)])
    if args.record_pointcloud_video or args.export_pointcloud_frames:
        command.extend(["--record_pointcloud_video", "--record_pointcloud_video_dir",
                        str(batch_dir / "pointcloud_videos")])
    if args.export_pointcloud_frames:
        command.append("--export_pointcloud_frames")
    if args.record_episode_joint_commands:
        command.extend(["--record_episode_joint_commands", "--record_episode_joint_commands_dir",
                        str(batch_dir / "joint_commands")])
    if args.record_episode_joint_positions:
        command.extend(["--record_episode_joint_positions", "--record_episode_joint_positions_dir",
                        str(batch_dir / "joint_positions")])
    if args.no_video:
        command.extend(["--record_env_results", "--record_env_results_dir", str(artifact_dir)])
    else:
        command.extend([
            "--record_env_videos", "--record_env_videos_dir", str(artifact_dir),
            "--record_env_video_width", str(args.width),
            "--record_env_video_height", str(args.height),
            "--record_env_video_fps", str(args.fps),
        ])
    env = child_environment(args, batch_json, len(batch), gpu_id)
    metadata = {
        "batch": batch_number,
        "gpu": gpu_id,
        "object_ids": object_ids,
        "num_envs": len(batch),
        "command": command,
    }
    with (batch_dir / "batch_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    label = f"[batch {batch_number:02d} GPU {gpu_id}]"
    if args.dry_run:
        log(f"{label} prepared {len(batch)} objects: {','.join(object_ids)}")
        return {**metadata, "returncode": 0, "dry_run": True}

    log(f"{label} START objects={','.join(object_ids)}")
    log_path = batch_dir / "inference.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as logfile:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        with _process_lock:
            _active_processes.add(process)
        assert process.stdout is not None
        try:
            for line in process.stdout:
                logfile.write(line)
                # Keep the console readable while retaining the complete per-batch log.
                if any(token in line for token in ("[EPISODE]", "[ENV_RESULT]", "Success Rate:", "Error", "Traceback")):
                    log(f"{label} {line.rstrip()}")
            returncode = process.wait()
        finally:
            with _process_lock:
                _active_processes.discard(process)

    status = "DONE" if returncode == 0 else "FAILED"
    log(f"{label} {status} returncode={returncode} log={log_path}")
    return {**metadata, "returncode": returncode, "dry_run": False}


def run_gpu_queue(
    args: argparse.Namespace,
    output_dir: Path,
    batches: list[list[dict]],
    gpu_id: str,
    batch_indices: list[int],
) -> list[dict[str, object]]:
    return [run_batch(args, output_dir, index, batches[index], gpu_id) for index in batch_indices]


def merge_summaries(
    output_dir: Path, results: list[dict[str, object]], no_video: bool
) -> tuple[Path, int, int]:
    output_csv = output_dir / "success_summary.csv"
    total_success = 0
    total_episodes = 0
    fieldnames = [
        "batch",
        "gpu",
        "batch_env_id",
        "object_id",
        "success",
        "total",
        "success_rate",
        "frames",
        "video",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in sorted(results, key=lambda item: int(item["batch"])):
            batch_number = int(result["batch"])
            gpu_id = str(result["gpu"])
            artifact_dir = "results" if no_video else "videos"
            summary = output_dir / f"batch_{batch_number:02d}_gpu{gpu_id}" / artifact_dir / "success_summary.csv"
            if not summary.is_file():
                continue
            with summary.open("r", encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    success = int(row["success"])
                    episodes = int(row["total"])
                    total_success += success
                    total_episodes += episodes
                    video_path = summary.parent / row["video"] if row["video"] else None
                    writer.writerow(
                        {
                            "batch": batch_number,
                            "gpu": gpu_id,
                            "batch_env_id": row["env_id"],
                            "object_id": row["object_id"],
                            "success": success,
                            "total": episodes,
                            "success_rate": row["success_rate"],
                            "frames": row["frames"],
                            "video": str(video_path.relative_to(output_dir)) if video_path is not None else "",
                        }
                    )
    return output_csv, total_success, total_episodes


def terminate_children(_signum=None, _frame=None) -> None:
    with _process_lock:
        processes = list(_active_processes)
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def main() -> int:
    global _master_log_path
    args = parse_args()
    objects, gpu_ids = validate_args(args)
    checkpoint_label = args.checkpoint.stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "inference_env_videos" / f"{checkpoint_label}_batched{args.batch_size}_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _master_log_path = output_dir / "run.log"
    batches = [objects[index : index + args.batch_size] for index in range(0, len(objects), args.batch_size)]

    manifest = {
        "objects": str(args.objects),
        "target_poses": str(args.target_poses),
        "checkpoint": str(args.checkpoint),
        "object_count": len(objects),
        "batch_size": args.batch_size,
        "batch_count": len(batches),
        "gpus": gpu_ids,
        "episodes_per_object": 50,
        "video": None if args.no_video else {"width": args.width, "height": args.height, "fps": args.fps},
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    log(
        f"[batched inference] objects={len(objects)} batches={len(batches)} "
        f"batch_size={args.batch_size} GPUs={','.join(gpu_ids)} output={output_dir}"
    )
    assignments = {gpu: list(range(index, len(batches), len(gpu_ids))) for index, gpu in enumerate(gpu_ids)}
    for gpu, indices in assignments.items():
        log(f"[GPU {gpu}] batches=" + ",".join(str(index + 1) for index in indices))

    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        futures = [
            executor.submit(run_gpu_queue, args, output_dir, batches, gpu, assignments[gpu])
            for gpu in gpu_ids
        ]
        for future in futures:
            results.extend(future.result())

    with (output_dir / "batch_results.json").open("w", encoding="utf-8") as stream:
        json.dump(sorted(results, key=lambda item: int(item["batch"])), stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    if args.dry_run:
        log(f"[batched inference] dry run complete: {output_dir}")
        return 0

    summary_path, total_success, total_episodes = merge_summaries(output_dir, results, args.no_video)
    failed = [result for result in results if int(result["returncode"]) != 0]
    expected_episodes = len(objects) * 50
    rate = total_success / total_episodes if total_episodes else 0.0
    log(
        f"[batched inference] merged success={total_success}/{total_episodes} rate={rate:.6f} "
        f"expected_episodes={expected_episodes} summary={summary_path}"
    )
    if failed or total_episodes != expected_episodes:
        failed_batches = ",".join(str(result["batch"]) for result in failed) or "none"
        log(
            f"[batched inference] INCOMPLETE failed_batches={failed_batches}; "
            "inspect the corresponding inference.log files.",
            stream=sys.stderr,
        )
        return 1
    log("[batched inference] COMPLETE: all objects finished 50 episodes.")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate_children)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        terminate_children()
        log("[batched inference] interrupted; active Isaac Sim processes were terminated.", stream=sys.stderr)
        raise SystemExit(130)
