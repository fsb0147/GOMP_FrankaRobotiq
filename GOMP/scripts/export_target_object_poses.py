#!/usr/bin/env python3
"""Export every cached auto-target pose as a separate referenced USDA stage."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from pxr import Gf, Sdf, Usd, UsdGeom


ROT_X_180 = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)
ROT_Z_180 = np.array(
    [[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _load_cache(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        cache = pickle.load(stream)
    if isinstance(cache, torch.Tensor):
        cache = cache.detach().cpu().numpy()
    cache = np.asarray(cache, dtype=np.float64)
    if cache.ndim != 4 or cache.shape[-2:] != (4, 4):
        raise ValueError(f"Expected cache shape (N, G, 4, 4), got {cache.shape}")
    return cache


def _source_root_prim(stage: Usd.Stage) -> Usd.Prim:
    prim = stage.GetDefaultPrim()
    if prim.IsValid():
        return prim
    roots = list(stage.GetPseudoRoot().GetChildren())
    if len(roots) != 1:
        raise RuntimeError(
            f"USD has no default prim and {len(roots)} root prims; cannot choose a reference root: "
            f"{stage.GetRootLayer().realPath}"
        )
    return roots[0]


def _load_source_points(stage: Usd.Stage) -> np.ndarray:
    points_world = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get(Usd.TimeCode.Default())
        if not points:
            continue
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        points_world.extend(transform.Transform(Gf.Vec3d(*point)) for point in points)
    if not points_world:
        raise RuntimeError(f"No mesh points found in USD: {stage.GetRootLayer().realPath}")
    return np.asarray(points_world, dtype=np.float64)


def _matrix4d_from_column_matrix(matrix: np.ndarray) -> Gf.Matrix4d:
    # Gf matrices use row-vector convention, while GOMP uses column-vector
    # homogeneous transforms. Transpose before authoring the USD xform op.
    values = matrix.T.reshape(-1).tolist()
    return Gf.Matrix4d(*values)


def _write_referenced_stage(
    output_path: Path,
    source_path: Path,
    source_prim_path: Sdf.Path,
    target_xform: np.ndarray,
    custom_data: dict,
) -> None:
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/TargetObject")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(str(source_path), source_prim_path)
    root.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(_matrix4d_from_column_matrix(target_xform))
    root.GetPrim().SetCustomData(custom_data)
    stage.GetRootLayer().Save()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply every cached GOMP auto-target pose to its source object and save separate USDA stages."
    )
    parser.add_argument("--cache", type=Path, required=True, help="Training pre_computed_*.pkl cache.")
    parser.add_argument("--objects", type=Path, required=True, help="Object metadata JSON used by the cache.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for exported object/candidate stages.")
    parser.add_argument("--table-height", type=float, default=0.116, help="Target support plane Z in metres.")
    parser.add_argument("--target-x", type=float, default=0.5, help="Representative target X for exported stages.")
    parser.add_argument("--target-y", type=float, default=0.0, help="Representative target Y for exported stages.")
    parser.add_argument("--no-mirror", action="store_true", help="Export only the original cached candidates.")
    args = parser.parse_args()

    cache_path = args.cache.resolve()
    objects_path = args.objects.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cache = _load_cache(cache_path)
    with objects_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    if cache.shape[0] < len(metadata):
        raise ValueError(f"Cache has {cache.shape[0]} envs but metadata contains {len(metadata)} objects")

    manifest = {
        "cache": str(cache_path),
        "objects": str(objects_path),
        "table_height": args.table_height,
        "representative_target_xy": [args.target_x, args.target_y],
        "note": (
            "Training/inference target XY equals each episode's initial object XY. "
            "The exported XY is a representative scene location; target rotations and support-plane Z are exact."
        ),
        "objects_exported": [],
    }

    exported_count = 0
    for object_index, meta in enumerate(metadata):
        source_path = Path(meta["usd_path"]).resolve()
        source_stage = Usd.Stage.Open(str(source_path))
        if source_stage is None:
            raise RuntimeError(f"Failed to open source USD: {source_path}")
        source_root = _source_root_prim(source_stage)
        source_points = _load_source_points(source_stage)
        scale = np.asarray(meta.get("scale") or [1.0, 1.0, 1.0], dtype=np.float64)

        original_grasps = cache[object_index]
        if args.no_mirror:
            grasps = original_grasps
        else:
            mirrored_grasps = original_grasps @ ROT_Z_180
            grasps = np.concatenate([original_grasps, mirrored_grasps], axis=0)

        object_id = meta.get("id", object_index)
        object_dir = output_dir / f"object_{int(object_id):03d}_index_{object_index:02d}"
        object_dir.mkdir(parents=True, exist_ok=True)
        object_manifest = {
            "object_id": object_id,
            "object_index": object_index,
            "cache_env_id": object_index,
            "source_usd": str(source_path),
            "scale": scale.tolist(),
            "candidates": [],
        }

        for candidate_index, grasp_to_obj in enumerate(grasps):
            target_relation = ROT_X_180 @ np.linalg.inv(grasp_to_obj)
            target_rotation = target_relation[:3, :3]
            linear_xform = target_rotation @ np.diag(scale)
            rotated_points = (linear_xform @ source_points.T).T
            target_z = float(args.table_height - rotated_points[:, 2].min())

            target_xform = np.eye(4, dtype=np.float64)
            target_xform[:3, :3] = linear_xform
            target_xform[:3, 3] = [args.target_x, args.target_y, target_z]

            mirrored = candidate_index >= original_grasps.shape[0]
            source_candidate_index = candidate_index % original_grasps.shape[0]
            kind = "mirrored" if mirrored else "original"
            file_name = f"candidate_{candidate_index:02d}_{kind}_{source_candidate_index:02d}.usda"
            output_path = object_dir / file_name
            custom_data = {
                "gomp:cacheEnvId": object_index,
                "gomp:candidateIndex": candidate_index,
                "gomp:sourceCandidateIndex": source_candidate_index,
                "gomp:mirrored": mirrored,
                "gomp:tableHeight": float(args.table_height),
            }
            _write_referenced_stage(output_path, source_path, source_root.GetPath(), target_xform, custom_data)

            object_manifest["candidates"].append(
                {
                    "candidate_index": candidate_index,
                    "source_candidate_index": source_candidate_index,
                    "mirrored": mirrored,
                    "file": str(output_path.relative_to(output_dir)),
                    "target_position": [args.target_x, args.target_y, target_z],
                    "target_rotation": target_rotation.tolist(),
                    "grasp_to_object": grasp_to_obj.tolist(),
                    "target_xform_with_scale": target_xform.tolist(),
                    "rotated_mesh_min_z_before_translation": float(rotated_points[:, 2].min()),
                }
            )
            exported_count += 1

        with (object_dir / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(object_manifest, stream, ensure_ascii=False, indent=2)
        manifest["objects_exported"].append(object_manifest)

    manifest["exported_candidate_files"] = exported_count
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(f"Exported {exported_count} candidate stages for {len(metadata)} objects to: {output_dir}")
    print(f"Manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
