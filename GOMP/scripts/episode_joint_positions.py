"""Record actual joint positions after each IK/physics substep, before auto-reset."""
import csv
import json
from pathlib import Path

import numpy as np


class EpisodeJointPositionRecorder:
    def __init__(self, root, robot, scene, object_ids, physics_dt, decimation):
        if not np.isfinite(physics_dt) or physics_dt <= 0 or decimation < 1:
            raise ValueError("Invalid physics timestep/decimation")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.robot, self.scene, self.ids = robot, scene, object_ids
        self.physics_dt = physics_dt
        self.step_dt = physics_dt * decimation
        self.decimation = decimation
        self.names = [f"joint{i}" for i in range(1, 7)]
        self.indices = [robot.joint_names.index(name) for name in self.names]
        self.streams, self.writers, self.paths, self.counts = {}, {}, {}, {}
        self.closed = False
        self.awaiting = False
        self.substep = 0
        self.summary_stream = (self.root / "episode_summary.csv").open("w", newline="")
        self.summary = csv.writer(self.summary_stream)
        self.summary.writerow(["env_id", "object_id", "episode", "completed", "success",
                               "termination", "control_steps", "actual_samples", "file"])
        (self.root / "recording_info.json").write_text(json.dumps({
            "source": "robot.data.joint_pos after every physics substep's scene.update (after IK target execution), before termination/reset",
            "units": "degrees", "joints": self.names, "physics_dt_s": physics_dt,
            "decimation": decimation, "sample_interval_s": physics_dt,
            "sample_rate_hz": 1.0 / physics_dt, "policy_interval_s": self.step_dt,
            "initial_sample": "t=0, actual joint position before first policy action",
            "subsequent_samples": "t=physics_dt, 2*physics_dt, ...; actual positions, NOT joint targets",
            "coordinate_convention": "simulation joint coordinates, no sign inversion",
        }, indent=2) + "\n")
        self.original_update = scene.update
        self.hook = self._update_and_capture
        scene.update = self.hook

    def _positions(self):
        return np.rad2deg(self.robot.data.joint_pos[:, self.indices].detach().cpu().numpy())

    def begin_step(self, episodes, steps, active):
        if self.closed:
            return
        if self.awaiting:
            raise RuntimeError("Previous control step did not finish its physics substeps")
        self.episodes = episodes.detach().cpu().numpy().astype(int) + 1
        self.steps = steps.detach().cpu().numpy().astype(int) + 1
        self.active = active.detach().cpu().numpy().astype(bool)
        initial = None
        for env_id in np.flatnonzero(self.active):
            i = int(env_id)
            if i in self.streams:
                continue
            folder = self.root / f"object_{self.ids[i]}_env_{i:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"episode_{self.episodes[i]:03d}_actual_positions.csv"
            self.paths[i] = path
            self.streams[i] = path.open("x", newline="")
            self.writers[i] = csv.writer(self.streams[i])
            self.writers[i].writerow(["elapsed_s", *[f"{name}_actual_deg" for name in self.names]])
            if initial is None:
                initial = self._positions()
            self.writers[i].writerow(["0.000000000", *initial[i]])
            self.counts[i] = 1
        self.substep = 0
        self.awaiting = bool(self.active.any())

    def _update_and_capture(self, dt, *args, **kwargs):
        result = self.original_update(dt, *args, **kwargs)
        if self.closed or not self.awaiting or dt <= 0:
            return result
        self.substep += 1
        positions = self._positions()
        for env_id in np.flatnonzero(self.active):
            i = int(env_id)
            elapsed = ((self.steps[i] - 1) * self.decimation + self.substep) * self.physics_dt
            self.writers[i].writerow([f"{elapsed:.9f}", *positions[i]])
            self.counts[i] += 1
        if self.substep == self.decimation:
            # Ignore scene updates triggered by auto-reset later in env.step().
            self.awaiting = False
        return result

    def finish_episodes(self, dones, success, terms):
        for env_id in np.flatnonzero(dones.detach().cpu().numpy()):
            i = int(env_id)
            reason = "+".join(name for name, mask in terms.items() if bool(mask[i].item()))
            self._finish(i, True, bool(success[i].item()), reason)

    def _finish(self, i, completed, success, reason):
        if i not in self.streams:
            return
        self.streams.pop(i).close()
        self.summary.writerow([i, self.ids[i], self.episodes[i], int(completed), int(success),
                               reason, self.steps[i], self.counts.pop(i),
                               str(self.paths.pop(i).relative_to(self.root))])
        self.summary_stream.flush()
        self.writers.pop(i)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.scene.update = self.original_update
        for i in list(self.streams):
            self._finish(i, False, False, "interrupted")
        self.summary_stream.close()
