"""Generate single-joint B601 direction checks for simulation, not real-robot execution."""
import argparse
import csv
import math
from pathlib import Path


def generate(joint, fps, move_seconds, hold_seconds, angle):
    values = [0.0]
    targets = [-angle, 0.0] if joint in (2, 3) else [angle, 0.0, -angle, 0.0]
    hold_steps = round(hold_seconds * fps)
    move_steps = round(move_seconds * fps)
    values.extend([0.0] * hold_steps)
    for target in targets:
        start = values[-1]
        for step in range(1, move_steps + 1):
            u = step / move_steps
            blend = 10 * u**3 - 15 * u**4 + 6 * u**5
            values.append(start + (target - start) * blend)
        values.extend([target] * hold_steps)
    for index, angle_value in enumerate(values):
        q = [0.0] * 6
        q[joint - 1] = angle_value
        yield [f"{index / fps:.9f}", *[f"{value:.9f}" for value in q]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "joint_direction_tests")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--move-seconds", type=float, default=3.0)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--angle", type=float, default=50.0)
    args = parser.parse_args()
    if (args.fps <= 0 or not all(math.isfinite(x) for x in
            (args.move_seconds, args.hold_seconds, args.angle))
            or round(args.move_seconds * args.fps) < 1
            or args.hold_seconds < 0 or not 0 < args.angle <= 50):
        parser.error("Require fps > 0, move >= one sample, hold >= 0 and 0 < angle <= 50 degrees")
    paths = [args.output_dir / f"joint{joint}_direction.csv" for joint in range(1, 7)]
    if any(path.exists() for path in paths):
        parser.error("An output file already exists; choose a new --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for joint, path in enumerate(paths, start=1):
        rows = list(generate(joint, args.fps, args.move_seconds, args.hold_seconds, args.angle))
        with path.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["elapsed_s", *[f"joint{i}_command_deg" for i in range(1, 7)]])
            writer.writerows(rows)
        print(f"{path}: {len(rows)} rows, {rows[-1][0]} seconds")
    print("Simulation-only direction checks. Inactive joint TARGETS stay at zero; actual joints can deviate.")


if __name__ == "__main__":
    main()
