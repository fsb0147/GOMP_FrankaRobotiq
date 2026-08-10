#!/usr/bin/env python3
"""Generate local-space bounding boxes for a GOMP USD object manifest."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute a metric local-space AABB for every USD in a GOMP object manifest."
    )
    parser.add_argument(
        "--object-file",
        type=Path,
        default=Path("data/GOMP_USD/seen_custom.json"),
        help="Input GOMP object manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/GOMP_USD/seen_custom_bboxes.json"),
        help="Output bounding-box JSON.",
    )
    return parser.parse_args()


def _vec3(values) -> list[float]:
    return [float(values[index]) for index in range(3)]


def _scaled_range(
    minimum: list[float],
    maximum: list[float],
    scale: list[float],
) -> tuple[list[float], list[float]]:
    scaled_minimum = []
    scaled_maximum = []
    for axis in range(3):
        endpoints = (minimum[axis] * scale[axis], maximum[axis] * scale[axis])
        scaled_minimum.append(min(endpoints))
        scaled_maximum.append(max(endpoints))
    return scaled_minimum, scaled_maximum


def _compute_bbox(entry: dict) -> dict:
    usd_path = Path(entry["usd_path"]).expanduser().resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD does not exist: {usd_path}")

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    root_prim = stage.GetDefaultPrim()
    if not root_prim.IsValid():
        children = list(stage.GetPseudoRoot().GetChildren())
        if len(children) != 1:
            raise RuntimeError(
                f"USD has no default prim and does not have exactly one root prim: {usd_path}"
            )
        root_prim = children[0]

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
        ignoreVisibility=False,
    )
    aligned_range = bbox_cache.ComputeWorldBound(root_prim).ComputeAlignedRange()
    minimum_stage_units = _vec3(aligned_range.GetMin())
    maximum_stage_units = _vec3(aligned_range.GetMax())

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    minimum_meters = [value * meters_per_unit for value in minimum_stage_units]
    maximum_meters = [value * meters_per_unit for value in maximum_stage_units]

    scale = [float(value) for value in entry.get("scale") or (1.0, 1.0, 1.0)]
    if len(scale) != 3:
        raise ValueError(f"Expected three scale values for {usd_path}, got: {scale}")
    minimum, maximum = _scaled_range(minimum_meters, maximum_meters, scale)
    size = [maximum[axis] - minimum[axis] for axis in range(3)]
    center = [(minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)]
    half_extents = [value * 0.5 for value in size]

    values = minimum + maximum + size + center + half_extents
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite bounding box for {usd_path}")
    if not all(value > 0.0 for value in size):
        raise ValueError(f"Degenerate bounding box for {usd_path}: size={size}")

    return {
        "id": entry.get("id"),
        "usd_path": str(usd_path),
        "source_usd_path": entry.get("source_usd_path"),
        "scale": scale,
        "stage_meters_per_unit": meters_per_unit,
        "root_prim_path": str(root_prim.GetPath()),
        "bbox": {
            "min": minimum,
            "max": maximum,
            "size": size,
            "center": center,
            "half_extents": half_extents,
        },
    }


def main() -> None:
    try:
        args = _parse_args()
        object_file = args.object_file.expanduser().resolve()
        output_file = args.output.expanduser().resolve()

        with object_file.open("r", encoding="utf-8") as stream:
            entries = json.load(stream)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Object manifest must be a non-empty list: {object_file}")

        objects = []
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict) or "usd_path" not in entry:
                raise ValueError(f"Invalid object entry {index} in {object_file}")
            bbox_entry = _compute_bbox(entry)
            objects.append(bbox_entry)
            size = bbox_entry["bbox"]["size"]
            print(
                f"[{index:02d}/{len(entries):02d}] id={bbox_entry['id']} "
                f"size=({size[0]:.6f}, {size[1]:.6f}, {size[2]:.6f}) m"
            )

        payload = {
            "schema_version": 1,
            "units": "meters",
            "source_object_file": str(object_file),
            "object_count": len(objects),
            "objects": objects,
        }
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_file = output_file.with_suffix(f"{output_file.suffix}.tmp")
        with temporary_file.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        temporary_file.replace(output_file)
        print(f"Wrote {len(objects)} bounding boxes to {output_file}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
