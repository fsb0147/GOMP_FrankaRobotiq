#!/usr/bin/env python3
"""Export precomputed grasp poses to a colored PLY file for offline inspection."""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch
from pxr import Usd, UsdGeom


def _latest_cache(cache_dir: str) -> str:
    candidates = glob.glob(os.path.join(cache_dir, "pre_computed_*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No pre_computed_*.pkl found under {cache_dir}")
    return max(candidates, key=os.path.getmtime)


def _triangulate(face_vertex_indices, face_vertex_counts):
    face_vertex_indices = np.asarray(face_vertex_indices, dtype=np.int64)
    if face_vertex_counts is None:
        if face_vertex_indices.size % 3 != 0:
            raise ValueError("Mesh has non-triangular faces but no faceVertexCounts.")
        return face_vertex_indices.reshape(-1, 3)

    faces = []
    cursor = 0
    for count in np.asarray(face_vertex_counts, dtype=np.int64):
        indices = face_vertex_indices[cursor:cursor + count]
        cursor += count
        if count < 3:
            continue
        for i in range(1, count - 1):
            faces.append([indices[0], indices[i], indices[i + 1]])
    if cursor != face_vertex_indices.size:
        raise ValueError("faceVertexCounts do not match faceVertexIndices length.")
    return np.asarray(faces, dtype=np.int64)


def _load_usd_mesh(usd_path: str, scale):
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"Failed to open USD: {usd_path}")

    mesh_prim = None
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Mesh":
            mesh_prim = prim
            break
    if mesh_prim is None:
        raise RuntimeError(f"No Mesh found in USD: {usd_path}")

    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    faces = _triangulate(mesh.GetFaceVertexIndicesAttr().Get(), mesh.GetFaceVertexCountsAttr().Get())

    transform = np.asarray(
        UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
        dtype=np.float64,
    )
    points_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    points = (transform @ points_h.T).T[:, :3]
    points *= np.asarray(scale, dtype=np.float64)[None, :]
    return points, faces


def _load_grasps(cache_path: str, env_id: int, max_grasps: int | None):
    with open(cache_path, "rb") as f:
        grasps = pickle.load(f)
    if isinstance(grasps, torch.Tensor):
        grasps = grasps.detach().cpu().numpy()
    else:
        grasps = np.asarray(grasps)
    if grasps.ndim != 4 or grasps.shape[-2:] != (4, 4):
        raise ValueError(f"Expected grasp cache shape (N, G, 4, 4), got {grasps.shape}")
    if env_id < 0 or env_id >= grasps.shape[0]:
        raise IndexError(f"env_id {env_id} out of range for cache with {grasps.shape[0]} envs")
    env_grasps = grasps[env_id]
    if max_grasps is not None:
        env_grasps = env_grasps[:max_grasps]
    return env_grasps


def _write_ply(path: str, mesh_vertices, mesh_faces, grasps, axis_len: float):
    vertices = []
    faces = []
    edges = []

    for v in mesh_vertices:
        vertices.append((float(v[0]), float(v[1]), float(v[2]), 170, 170, 170))
    for f in mesh_faces:
        faces.append((int(f[0]), int(f[1]), int(f[2])))

    axis_colors = [(255, 30, 30), (30, 220, 30), (40, 80, 255)]
    for grasp_id, T in enumerate(grasps):
        origin = T[:3, 3]
        base_index = len(vertices)
        vertices.append((float(origin[0]), float(origin[1]), float(origin[2]), 255, 255, 255))
        for axis_id, color in enumerate(axis_colors):
            end = origin + T[:3, axis_id] * axis_len
            vertices.append((float(end[0]), float(end[1]), float(end[2]), *color))
            edges.append((base_index, base_index + axis_id + 1, *color))

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write(f"element edge {len(edges)}\n")
        f.write("property int vertex1\nproperty int vertex2\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]} {v[5]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        for edge in edges:
            f.write(f"{edge[0]} {edge[1]} {edge[2]} {edge[3]} {edge[4]}\n")


def _marker_points(grasps, axis_len: float, points_per_axis: int, origin_radius: float):
    points = []
    axis_colors = [(255, 30, 30), (30, 220, 30), (40, 80, 255)]
    offsets = np.array([
        [0.0, 0.0, 0.0],
        [origin_radius, 0.0, 0.0],
        [-origin_radius, 0.0, 0.0],
        [0.0, origin_radius, 0.0],
        [0.0, -origin_radius, 0.0],
        [0.0, 0.0, origin_radius],
        [0.0, 0.0, -origin_radius],
    ])
    for T in grasps:
        origin = T[:3, 3]
        for offset in offsets:
            p = origin + offset
            points.append((float(p[0]), float(p[1]), float(p[2]), 255, 255, 255))
        for axis_id, color in enumerate(axis_colors):
            for step in range(1, points_per_axis + 1):
                alpha = step / points_per_axis
                p = origin + T[:3, axis_id] * axis_len * alpha
                points.append((float(p[0]), float(p[1]), float(p[2]), *color))
    return points


def _write_point_cloud_ply(path: str, points):
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for point in points:
            f.write(f"{point[0]} {point[1]} {point[2]} {point[3]} {point[4]} {point[5]}\n")


def _append_octahedron(vertices, faces, center, radius: float, color):
    center = np.asarray(center, dtype=np.float64)
    offsets = np.asarray(
        [
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, -radius, 0.0],
            [0.0, 0.0, radius],
            [0.0, 0.0, -radius],
        ],
        dtype=np.float64,
    )
    base = len(vertices)
    for offset in offsets:
        p = center + offset
        vertices.append((float(p[0]), float(p[1]), float(p[2]), *color))
    faces.extend(
        [
            (base + 4, base + 0, base + 2),
            (base + 4, base + 2, base + 1),
            (base + 4, base + 1, base + 3),
            (base + 4, base + 3, base + 0),
            (base + 5, base + 2, base + 0),
            (base + 5, base + 1, base + 2),
            (base + 5, base + 3, base + 1),
            (base + 5, base + 0, base + 3),
        ]
    )


def _write_center_spheres_ply(path: str, mesh_vertices, mesh_faces, grasps, center_radius: float):
    vertices = []
    faces = []

    for v in mesh_vertices:
        vertices.append((float(v[0]), float(v[1]), float(v[2]), 170, 170, 170))
    for f in mesh_faces:
        faces.append((int(f[0]), int(f[1]), int(f[2])))

    for T in grasps:
        _append_octahedron(vertices, faces, T[:3, 3], center_radius, (255, 230, 30))

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]} {v[5]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _parse_vec3(raw: str):
    values = [float(value.strip()) for value in raw.split(",")]
    if len(values) != 3:
        raise ValueError(f"Expected three comma-separated values, got: {raw}")
    return np.asarray(values, dtype=np.float64)


def _write_offset_centers_ply(path: str, mesh_vertices, mesh_faces, grasps, offset, center_radius: float):
    vertices = []
    faces = []

    for v in mesh_vertices:
        vertices.append((float(v[0]), float(v[1]), float(v[2]), 170, 170, 170))
    for f in mesh_faces:
        faces.append((int(f[0]), int(f[1]), int(f[2])))

    for T in grasps:
        center = T[:3, 3] + T[:3, :3] @ offset
        _append_octahedron(vertices, faces, center, center_radius, (0, 230, 255))

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]} {v[5]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _write_visible_offset_centers_ply(path: str, mesh_vertices, grasps, offset, center_radius: float):
    vertices = []
    faces = []

    for v in mesh_vertices:
        vertices.append((float(v[0]), float(v[1]), float(v[2]), 170, 170, 170))

    for T in grasps:
        center = T[:3, 3] + T[:3, :3] @ offset
        _append_octahedron(vertices, faces, center, center_radius, (255, 30, 30))

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]} {v[5]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def _offset_center_point_cloud(mesh_vertices, grasps, offset, radius: float):
    points = [(float(v[0]), float(v[1]), float(v[2]), 170, 170, 170) for v in mesh_vertices]
    offsets = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [0.0, radius, 0.0],
            [0.0, -radius, 0.0],
            [0.0, 0.0, radius],
            [0.0, 0.0, -radius],
            [radius, radius, 0.0],
            [radius, -radius, 0.0],
            [-radius, radius, 0.0],
            [-radius, -radius, 0.0],
            [radius, 0.0, radius],
            [radius, 0.0, -radius],
            [-radius, 0.0, radius],
            [-radius, 0.0, -radius],
            [0.0, radius, radius],
            [0.0, radius, -radius],
            [0.0, -radius, radius],
            [0.0, -radius, -radius],
        ],
        dtype=np.float64,
    )
    for T in grasps:
        center = T[:3, 3] + T[:3, :3] @ offset
        for local_offset in offsets:
            p = center + local_offset
            points.append((float(p[0]), float(p[1]), float(p[2]), 255, 30, 30))
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=None, help="Path to pre_computed_*.pkl. Defaults to latest cache.")
    parser.add_argument("--json", default="data/GOMP_USD/seen_custom.json", help="Object metadata JSON.")
    parser.add_argument("--env-id", type=int, default=0, help="Environment index inside grasp cache.")
    parser.add_argument("--object-id", type=int, default=0, help="Object metadata index to render.")
    parser.add_argument("--max-grasps", type=int, default=100, help="Maximum number of grasp frames to draw.")
    parser.add_argument("--axis-len", type=float, default=0.04, help="Length of each grasp axis marker.")
    parser.add_argument("--points-per-axis", type=int, default=30, help="Marker points sampled on each grasp axis.")
    parser.add_argument("--origin-radius", type=float, default=0.004, help="Small cross radius around each grasp origin.")
    parser.add_argument("--out", default="debug/grasp_cache_env0_obj0.ply", help="Output PLY path.")
    parser.add_argument("--markers-out", default=None, help="Output marker-only point cloud PLY path.")
    parser.add_argument("--points-out", default=None, help="Output combined mesh-vertices plus markers point cloud PLY path.")
    parser.add_argument("--centers-out", default=None, help="Output mesh plus grasp-center geometry PLY path.")
    parser.add_argument("--center-radius", type=float, default=0.01, help="Radius for visible grasp-center geometry.")
    parser.add_argument("--tcp-offset", default="0,0,0.1034", help="Local offset from grasp frame origin to TCP marker.")
    parser.add_argument("--tcp-centers-out", default=None, help="Output mesh plus TCP-offset center geometry PLY path.")
    parser.add_argument("--only-tcp-centers", action="store_true", help="Write only mesh plus TCP-offset center geometry.")
    parser.add_argument(
        "--visible-tcp-centers",
        action="store_true",
        help="Write mesh as points plus TCP-offset center geometry so internal grasp points remain visible.",
    )
    parser.add_argument(
        "--tcp-point-cloud",
        action="store_true",
        help="Write a pure point cloud with object vertices and red TCP-offset grasp points.",
    )
    parser.add_argument("--grasp-index", type=int, default=None, help="Export only one grasp candidate by index.")
    args = parser.parse_args()

    cache = args.cache or _latest_cache("assets/grasp_cache")
    with open(args.json, "r") as f:
        meta = json.load(f)
    obj_meta = meta[args.object_id]
    vertices, faces = _load_usd_mesh(obj_meta["usd_path"], obj_meta.get("scale", [1.0, 1.0, 1.0]))
    grasps = _load_grasps(cache, args.env_id, args.max_grasps)
    if args.grasp_index is not None:
        if args.grasp_index < 0 or args.grasp_index >= grasps.shape[0]:
            raise IndexError(f"grasp-index {args.grasp_index} out of range for {grasps.shape[0]} grasps")
        grasps = grasps[args.grasp_index:args.grasp_index + 1]

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if args.tcp_point_cloud:
        point_cloud = _offset_center_point_cloud(vertices, grasps, _parse_vec3(args.tcp_offset), args.center_radius)
        _write_point_cloud_ply(out_path, point_cloud)
        print(f"cache: {cache}")
        print(f"object: {obj_meta['usd_path']}")
        print(f"mesh points: {vertices.shape[0]}")
        print(f"tcp grasp points: {grasps.shape[0]}")
        print(f"wrote pure point cloud: {out_path}")
        return

    if args.visible_tcp_centers:
        _write_visible_offset_centers_ply(
            out_path,
            vertices,
            grasps,
            _parse_vec3(args.tcp_offset),
            args.center_radius,
        )
        print(f"cache: {cache}")
        print(f"object: {obj_meta['usd_path']}")
        print(f"mesh points: {vertices.shape[0]}")
        print(f"visible tcp grasp points: {grasps.shape[0]}")
        print(f"wrote visible tcp grasp points: {out_path}")
        return

    if args.only_tcp_centers:
        _write_offset_centers_ply(out_path, vertices, faces, grasps, _parse_vec3(args.tcp_offset), args.center_radius)
        print(f"cache: {cache}")
        print(f"object: {obj_meta['usd_path']}")
        print(f"mesh: {vertices.shape[0]} vertices, {faces.shape[0]} triangles")
        print(f"tcp grasp points: {grasps.shape[0]}")
        print(f"wrote tcp grasp points: {out_path}")
        return

    _write_ply(out_path, vertices, faces, grasps, args.axis_len)

    marker_points = _marker_points(grasps, args.axis_len, args.points_per_axis, args.origin_radius)
    markers_out = args.markers_out
    if markers_out is None:
        root, _ = os.path.splitext(out_path)
        markers_out = f"{root}_markers.ply"
    markers_out = os.path.abspath(markers_out)
    os.makedirs(os.path.dirname(markers_out), exist_ok=True)
    _write_point_cloud_ply(markers_out, marker_points)

    points_out = args.points_out
    if points_out is None:
        root, _ = os.path.splitext(out_path)
        points_out = f"{root}_points.ply"
    points_out = os.path.abspath(points_out)
    mesh_points = [(float(v[0]), float(v[1]), float(v[2]), 170, 170, 170) for v in vertices]
    _write_point_cloud_ply(points_out, mesh_points + marker_points)

    centers_out = args.centers_out
    if centers_out is None:
        root, _ = os.path.splitext(out_path)
        centers_out = f"{root}_centers.ply"
    centers_out = os.path.abspath(centers_out)
    os.makedirs(os.path.dirname(centers_out), exist_ok=True)
    _write_center_spheres_ply(centers_out, vertices, faces, grasps, args.center_radius)

    tcp_centers_out = args.tcp_centers_out
    if tcp_centers_out is None:
        root, _ = os.path.splitext(out_path)
        tcp_centers_out = f"{root}_tcp_centers.ply"
    tcp_centers_out = os.path.abspath(tcp_centers_out)
    os.makedirs(os.path.dirname(tcp_centers_out), exist_ok=True)
    _write_offset_centers_ply(tcp_centers_out, vertices, faces, grasps, _parse_vec3(args.tcp_offset), args.center_radius)

    print(f"cache: {cache}")
    print(f"object: {obj_meta['usd_path']}")
    print(f"mesh: {vertices.shape[0]} vertices, {faces.shape[0]} triangles")
    print(f"grasps: {grasps.shape[0]}")
    print(f"wrote: {out_path}")
    print(f"wrote markers: {markers_out}")
    print(f"wrote points: {points_out}")
    print(f"wrote centers: {centers_out}")
    print(f"wrote tcp centers: {tcp_centers_out}")


if __name__ == "__main__":
    main()
