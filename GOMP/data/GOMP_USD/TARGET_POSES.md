# Object target orientation configuration

Set `GOMP_TARGET_POSE_FILE` to a JSON file to replace the grasp-derived target
rotations. Each JSON orientation is a base orientation. At runtime it expands into
20 valid target orientations by rotating it around the world/table Z axis from
`0` through `342` degrees at fixed `18`-degree intervals. Target XY is still
sampled from `obj_operate_range`, and target Z is still computed from the rotated
point cloud so that the object's lowest point touches the table.

```bash
export GOMP_TARGET_POSE_FILE=GOMP/data/GOMP_USD/target_poses.example.json
```

Orientations are absolute rotations in the environment/world frame. Quaternion
component order is Isaac Lab's scalar-first order:

```text
[qw, qx, qy, qz]
```

Entries may match an object by `id` or by `usd_path`. A `usd_path` match takes
precedence over an `id` match, and `default` is used when neither matches. Omit
`default` to require every spawned object to have an explicit matching entry.
Quaternions are normalized when the file is loaded.

The manipulation reward measures the distance to all 20 orientations and uses
the nearest/soft-min target. Success is accepted when the object reaches any one
of the 20 orientations.

Target-pose visualization can be enabled during play with:

```bash
export GOMP_VISUALIZE_TARGET_POSITION=1
```

This draws all 20 target frames at the sampled target position. The positive X,
Y, and Z axes are red, green, and blue, respectively.

The same file can instead be selected in a derived environment configuration:

```python
target_pose_file = "GOMP/data/GOMP_USD/my_target_poses.json"
```
