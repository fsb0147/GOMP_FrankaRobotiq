"""Per-episode B601 joint-position commands captured after IK, before physics."""
import csv
import json
from pathlib import Path

import numpy as np


class EpisodeJointCommandRecorder:
    def __init__(self, root, robot, action_manager, object_ids, physics_dt, sample_rate_hz=None):
        if not np.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError("physics_dt must be finite and positive")
        rate = 1.0 / physics_dt if sample_rate_hz is None else float(sample_rate_hz)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.robot = robot
        self.manager = action_manager
        self.ids = object_ids
        self.dt = physics_dt
        self.sample_dt = 1.0 / rate
        self.names = [f"joint{i}" for i in range(1, 7)]
        missing = set(self.names) - set(robot.joint_names)
        if missing:
            raise ValueError(f"Joint command recorder requires B601 joint1..joint6; missing {sorted(missing)}")
        self.indices = [robot.joint_names.index(name) for name in self.names]
        self.active = np.zeros(len(object_ids), dtype=bool)
        self.episodes = np.zeros(len(object_ids), dtype=int)
        self.streams = {}
        self.writers = {}
        self.counts = {}
        self.physics_counts = {}
        self.paths = {}
        self.control_steps = np.zeros(len(object_ids), dtype=int)
        self.summary_stream = (self.root / "episode_summary.csv").open("w", newline="")
        self.summary = csv.writer(self.summary_stream)
        self.summary.writerow(["env_id", "object_id", "episode", "completed", "success",
                               "termination", "control_steps", "command_samples", "file"])
        (self.root / "recording_info.json").write_text(json.dumps({
            "source": "robot.data.joint_pos_target after action_manager.apply_action (IK), before physics",
            "units": "degrees", "physics_dt_s": physics_dt,
            "sample_rate_hz": rate, "joints": self.names,
            "resampling": "previous-value hold on a uniform per-episode time grid; "
                          "each IK command applies over [physics_time, physics_time + physics_dt)",
            "note": "Desired joint positions, not measured positions or Cartesian policy actions.",
        }, indent=2) + "\n")
        self.original_apply = action_manager.apply_action
        self.hook = self._apply_and_capture
        action_manager.apply_action = self.hook
        self.closed = False

    def begin_step(self, episodes, steps, active):
        self.episodes = episodes.detach().cpu().numpy().astype(int) + 1
        self.control_steps = steps.detach().cpu().numpy().astype(int) + 1
        self.active = active.detach().cpu().numpy().astype(bool)

    def _apply_and_capture(self):
        result = self.original_apply()
        if not self.closed and self.active.any():
            commands = np.rad2deg(
                self.robot.data.joint_pos_target[:, self.indices].detach().cpu().numpy()
            )
            for i in np.flatnonzero(self.active):
                i = int(i)
                if i not in self.streams:
                    folder = self.root / f"object_{self.ids[i]}_env_{i:02d}"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"episode_{self.episodes[i]:03d}_commands.csv"
                    self.paths[i] = path
                    self.streams[i] = path.open("w", newline="")
                    self.writers[i] = csv.writer(self.streams[i])
                    self.writers[i].writerow(["elapsed_s"] + [f"{name}_command_deg" for name in self.names])
                    self.counts[i] = 0
                    self.physics_counts[i] = 0
                # Emit requested timestamps within the interval where this IK
                # target is held. At exact boundaries the new command wins;
                # never use a later physics command for an earlier timestamp.
                interval_end = (self.physics_counts[i] + 1) * self.dt
                while self.counts[i] * self.sample_dt < interval_end - 1e-10:
                    elapsed = self.counts[i] * self.sample_dt
                    self.writers[i].writerow([f"{elapsed:.9f}", *commands[i]])
                    self.counts[i] += 1
                self.physics_counts[i] += 1
        return result

    def finish_episodes(self, dones, success, terms):
        done_ids = np.flatnonzero(dones.detach().cpu().numpy())
        for i in done_ids:
            i = int(i)
            reason = "+".join(name for name, mask in terms.items() if bool(mask[i].item()))
            self._finish(i, True, bool(success[i].item()), reason)

    def _finish(self, i, completed, success, reason):
        if i not in self.streams:
            return
        self.streams.pop(i).close()
        self.summary.writerow([i, self.ids[i], self.episodes[i], int(completed),
                               int(success), reason, self.control_steps[i], self.counts.pop(i),
                               str(self.paths.pop(i).relative_to(self.root))])
        self.summary_stream.flush()
        self.writers.pop(i)
        self.physics_counts.pop(i)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.manager.apply_action = self.original_apply
        for i in list(self.streams):
            self._finish(i, False, False, "interrupted")
        self.summary_stream.close()
