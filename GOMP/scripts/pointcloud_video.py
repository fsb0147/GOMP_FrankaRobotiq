"""Render pre-action Teacher/Student point clouds without resampling."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np


class PointCloudVideoRecorder:
    def __init__(self, output_dir, object_ids, fps, width=960, height=540, policy_kind="Student",
                 export_frames=False, control_dt=0.1):
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ids = object_ids
        self.size = (width, height)
        self.fps = fps
        self.policy_kind = policy_kind
        self.export_frames = export_frames
        self.control_dt = control_dt
        if export_frames:
            if not np.isfinite(control_dt) or control_dt <= 0:
                raise ValueError("control_dt must be finite and positive")
            (self.root / "pointcloud_export_info.json").write_text(json.dumps({
                "timing": "pre-action policy observations, not every physics or camera-render step",
                "sample_interval_s": control_dt,
                "coordinates": "environment-local metres, before policy-network normalization",
                "ply": "512 surface input points, unchanged; no target/centroid marker added",
                "npz": "raw_observation (512/513 x 3), points (512 x 3), finite_nonzero_mask, "
                       "centroid, target_xy, relative_target_xy, action, episode, step, elapsed_s, global_frame",
                "appended_point": "Student raw_observation[512] is an auxiliary feature, NOT a surface point",
                "mask": "finite_nonzero_mask is diagnostic only; exported points are NOT filtered/resampled",
                "policy_kind": policy_kind,
            }, indent=2) + "\n")
        self.writers = {}
        self.files = {}
        self.rows = {}
        self.counts = [0] * len(object_ids)

    def write(self, cloud, actions, episodes, steps, active, target_xy=None):
        # Copy the exact raw policy observation; normalization is deliberately
        # not applied here so axes remain in environment-local metres.
        clouds = cloud.detach().cpu().numpy()
        actions = actions.detach().cpu().numpy()
        episodes = episodes.detach().cpu().numpy()
        steps = steps.detach().cpu().numpy()
        goals = target_xy.detach().cpu().numpy() if target_xy is not None else None
        for i, object_id in enumerate(self.ids):
            if not active[i]:
                continue
            raw = clouds[i]
            if raw.shape not in ((512, 3), (513, 3)):
                raise ValueError(f"Expected 512 surface points and optional position point, got {raw.shape}")
            points = raw[:512]
            center = points.mean(axis=0)
            target = center.copy()
            if goals is not None:
                target[:2] = goals[i]
            elif raw.shape[0] == 513:
                target[:2] += raw[512, :2]
            else:
                raise ValueError("Teacher point-cloud recording requires target_xy")
            relative_target = target[:2] - center[:2]
            if self.export_frames:
                folder = (self.root / "frames" / f"object_{object_id}_env_{i:02d}"
                          / f"episode_{int(episodes[i]) + 1:03d}")
                folder.mkdir(parents=True, exist_ok=True)
                stem = folder / f"frame_{int(steps[i]):06d}"
                mask = np.isfinite(points).all(axis=1) & np.any(points != 0, axis=1)
                with stem.with_suffix(".npz").open("xb") as stream:
                    np.savez_compressed(stream, raw_observation=raw, points=points,
                                        finite_nonzero_mask=mask, centroid=center,
                                        target_xy=target[:2], relative_target_xy=relative_target,
                                        action=actions[i], episode=int(episodes[i]) + 1,
                                        step=int(steps[i]), elapsed_s=int(steps[i]) * self.control_dt,
                                        global_frame=self.counts[i])
                with stem.with_suffix(".ply").open("x") as stream:
                    stream.write("ply\nformat ascii 1.0\ncomment raw pre-action input in environment-local metres\n"
                                 "element vertex 512\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
                    np.savetxt(stream, points, fmt="%.9g")
            if i not in self.writers:
                stem = f"object_{object_id}_env_{i:02d}_pointcloud"
                writer = cv2.VideoWriter(str(self.root / f"{stem}.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create point-cloud video for {stem}")
                self.writers[i] = writer
                self.files[i] = (self.root / f"{stem}.csv").open("w", newline="")
                self.rows[i] = csv.writer(self.files[i])
                self.rows[i].writerow(["frame", "episode", "episode_step", "center_x", "center_y",
                                       "relative_target_x", "relative_target_y"] +
                                      [f"action_{j}" for j in range(actions.shape[-1])])
            frame = self.render(points, center, target, object_id,
                                int(episodes[i]) + 1, int(steps[i]), self.counts[i])
            self.writers[i].write(frame)
            self.rows[i].writerow([self.counts[i], int(episodes[i]) + 1, int(steps[i]),
                                   *center[:2], *relative_target, *actions[i]])
            self.counts[i] += 1

    def render(self, points, center, target, object_id, episode, step, frame_id):
        width, height = self.size
        image = np.full((height, width, 3), 22, dtype=np.uint8)
        cv2.putText(image, f"object {object_id} | episode {episode} step {step} | input frame {frame_id}",
                    (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1)
        cv2.putText(image, f"{self.policy_kind}: 512 raw input points | cyan: centroid | red: target XY",
                    (12, 49), cv2.FONT_HERSHEY_SIMPLEX, .43, (220, 220, 220), 1)
        # Fixed scale across objects/episodes, centred on the B601 working box.
        bounds = [(0., .85), (0., 1.4), (-.1, .65)]
        panel_width = width // 3
        for panel, (a, b, label) in enumerate([(0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ")]):
            left, top = panel * panel_width + 30, 100
            avail_w, avail_h = panel_width - 50, height - 140
            scale = min(avail_w / (bounds[a][1] - bounds[a][0]),
                        avail_h / (bounds[b][1] - bounds[b][0]))
            def project(p):
                return (int(left + (p[a] - bounds[a][0]) * scale),
                        int(height - 35 - (p[b] - bounds[b][0]) * scale))
            cv2.putText(image, label + " (m)", (left, 80), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 1)
            cv2.rectangle(image, (left, top), (left + avail_w, height - 35), (75, 75, 75), 1)
            for p in points:
                if np.isfinite(p).all():
                    x, y = project(p)
                    if left <= x <= left + avail_w and top <= y <= height - 35:
                        cv2.circle(image, (x, y), 2, (100, 210, 100), -1)
            if np.isfinite(center).all():
                cv2.drawMarker(image, project(center), (255, 255, 0), cv2.MARKER_CROSS, 12, 2)
            if panel == 0 and np.isfinite(target).all():
                cv2.drawMarker(image, project(target), (30, 30, 255), cv2.MARKER_CROSS, 16, 2)
        return image

    def close(self):
        for writer in self.writers.values():
            writer.release()
        for stream in self.files.values():
            if not stream.closed:
                stream.close()
