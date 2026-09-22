#!/usr/bin/env python3
"""Generate one cubic Bezier route and split it at a left/right handoff line."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def xy(value: str) -> np.ndarray:
    values = np.asarray([float(item.strip()) for item in value.split(",")], dtype=np.float64)
    if values.shape != (2,):
        raise argparse.ArgumentTypeError("XY values must be formatted as x,y")
    return values


def bounds(value: str) -> tuple[float, float, float, float]:
    values = tuple(float(item.strip()) for item in value.split(","))
    if len(values) != 4:
        raise argparse.ArgumentTypeError("Bounds must be formatted as xmin,ymin,xmax,ymax")
    if values[0] >= values[2] or values[1] >= values[3]:
        raise argparse.ArgumentTypeError("Bounds must satisfy xmin<xmax and ymin<ymax")
    return values


def route_json(
    points: np.ndarray,
    control_points: np.ndarray,
    route_bounds: tuple[float, float, float, float],
    route_color: list[float],
    segment: str,
) -> dict:
    return {
        "coordinate_frame": "environment_local",
        "segment": segment,
        "green_box_bounds": {
            "x": [route_bounds[0], route_bounds[2]],
            "y": [route_bounds[1], route_bounds[3]],
        },
        "spline_control_points_xy": control_points.tolist(),
        "control_point_color_rgb": [0.1, 0.8, 1.0],
        "control_polygon_width_m": 0.005,
        "control_point_size_m": 0.035,
        "route_color_rgb": route_color,
        "route_width_m": 0.012,
        "lookahead_m": 0.05,
        "max_path_error_m": 0.05,
        "waypoints_xy": np.round(points, 6).tolist(),
        "visualize_preset_route": True,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=xy, default=xy("0.5,0.0"))
    parser.add_argument("--control-1", type=xy, default=xy("0.35,0.25"))
    parser.add_argument("--control-2", type=xy, default=xy("0.65,0.70"))
    parser.add_argument("--control-3", type=xy, default=xy("0.65,0.78"))
    parser.add_argument("--control-4", type=xy, default=xy("0.50,0.88"))
    parser.add_argument("--goal", type=xy, default=xy("0.5,0.95"))
    parser.add_argument("--handoff-y", type=float, default=0.47625)
    parser.add_argument("--samples", type=int, default=81)
    parser.add_argument("--left-bounds", type=bounds, default=bounds("0.2,-0.25,0.8,0.6"))
    parser.add_argument("--right-bounds", type=bounds, default=bounds("0.2,0.3525,0.8,1.2025"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.samples < 5:
        parser.error("--samples must be at least 5")
    controls = np.stack([
        args.start,
        args.control_1,
        args.control_2,
        args.control_3,
        args.control_4,
        args.goal,
    ])
    t = np.linspace(0.0, 1.0, args.samples)
    degree = len(controls) - 1
    points = np.zeros((args.samples, 2), dtype=np.float64)
    for index, control in enumerate(controls):
        basis = math.comb(degree, index) * (1.0 - t) ** (degree - index) * t**index
        points += basis[:, None] * control

    delta = points[:, 1] - args.handoff_y
    crossings = np.flatnonzero(delta[:-1] * delta[1:] <= 0.0)
    if crossings.size == 0:
        parser.error("The spline does not cross --handoff-y")
    crossing = int(crossings[0])
    p0, p1 = points[crossing], points[crossing + 1]
    ratio = (args.handoff_y - p0[1]) / (p1[1] - p0[1])
    handoff = p0 + ratio * (p1 - p0)
    first_segment = np.vstack([points[: crossing + 1], handoff])
    second_segment = np.vstack([handoff, points[crossing + 1 :]])
    if args.start[1] < args.handoff_y:
        direction = "left_to_right"
        left_points, right_points = first_segment, second_segment
    else:
        direction = "right_to_left"
        right_points, left_points = first_segment, second_segment

    def validate(segment_points: np.ndarray, area: tuple[float, float, float, float], name: str) -> None:
        valid = (
            (segment_points[:, 0] >= area[0])
            & (segment_points[:, 0] <= area[2])
            & (segment_points[:, 1] >= area[1])
            & (segment_points[:, 1] <= area[3])
        )
        if not np.all(valid):
            bad = np.flatnonzero(~valid).tolist()
            parser.error(f"{name} segment contains points outside its operating area: {bad}")

    validate(left_points, args.left_bounds, "left")
    validate(right_points, args.right_bounds, "right")

    output_dir = args.output_dir.expanduser().resolve()
    full_bounds = (
        min(args.left_bounds[0], args.right_bounds[0]),
        min(args.left_bounds[1], args.right_bounds[1]),
        max(args.left_bounds[2], args.right_bounds[2]),
        max(args.left_bounds[3], args.right_bounds[3]),
    )
    write_json(output_dir / "full_spline.json", route_json(points, controls, full_bounds, [1.0, 0.6, 0.0], "full"))
    write_json(output_dir / "left_segment.json", route_json(left_points, controls, args.left_bounds, [1.0, 0.0, 0.0], "left"))
    write_json(output_dir / "right_segment.json", route_json(right_points, controls, args.right_bounds, [0.1, 0.3, 1.0], "right"))
    (output_dir / "handoff_xy.txt").write_text(f"{handoff[0]:.6f},{handoff[1]:.6f}\n", encoding="utf-8")
    print(
        f"[SPLIT_SPLINE] points={len(points)} left={len(left_points)} right={len(right_points)} "
        f"direction={direction} handoff=({handoff[0]:.6f},{handoff[1]:.6f}) output={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
