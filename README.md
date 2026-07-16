# GOMP backup 3

This backup captures the current working demo state for the custom Franka/Robotiq setup with object 49.

## What is included

- `run_teacher_gui_split_49.sh`: GUI launch script for the working demo.
- `run_teacher_demo.sh`: base launch wrapper.
- `GOMP/lib/tasks/franka/franka_gomp_env_cfg.py`: custom Franka/table/Robotiq/TCP configuration.
- `GOMP/lib/tasks/gomp_rl_env.py`: object init and grasp-cache related changes.
- `GOMP/lib/tasks/gomp_env_cfg.py`: task/table/object config.
- `GOMP/scripts/*.py`: play/train runner files used by this local setup.
- `GOMP/data/GOMP_USD/unseen.json`: object list, currently using object 49.
- `GOMP/checkpoints/gomp_teacher.pt`: teacher checkpoint used for demo inference.
- `GOMP/assets/grasp_cache/`: current local grasp cache files.
- `GOMP/assets/grasp_diffusion/`: local SE(3)-Dif/grasp diffusion model weights.
- `GOMP/pytorch3d/` and `GOMP/flash_attn/`: local compatibility shims.
- `assets/franka_base/`: copied from `/home/shubao/share/Franka/base`.
- `assets/isaaclab_il_mesh_49/`: copied from `/home/shubao/OM/Mesh/isaaclab_il/49/isaaclab_il_mesh_49`.

## Current working command

From the original workspace:

```bash
cd /home/shubao/isaaclab510/IsaacLab/test_GOMP
unset GOMP_EE_OFFSET_POS
unset GOMP_EE_FRAME_OFFSET_POS
unset GOMP_OBJECT_INIT_POS
./run_teacher_gui_split_49.sh
```

## Important current settings

- Robot USD: `/home/shubao/share/Franka/base/gomp_franka.usd`
- Table USD: `/home/shubao/share/Franka/base/gomp_table_1.usd`
- Object USD: `/home/shubao/OM/Mesh/isaaclab_il/49/isaaclab_il_mesh_49/isaaclab_il_mesh_49_test.usd`
- Table height used by GOMP: `0.0`
- Robotiq closed target: `47 deg`
- End-effector/TCP relative to `panda_hand`: `(0.0, 0.0, 0.14)`

The TCP is configured as a local offset from the rigid body `/franka/panda_hand`, not as a direct `tool_center` prim, because IsaacLab `FrameTransformer` requires rigid bodies.

## Teacher training defaults on `robotiq_changeds`

- Robot USD: `/home/shubao/share/Franka/base/gomp_franka_robotiq_Damping500Stiffness5000MaxForce30TargetPosition46.usd`
- Robotiq drive: target `46 deg`, stiffness `5000`, damping `500`, max force `30`
- TCP offset from `panda_hand`: `(0.0, 0.0, 0.15)`
- Object metadata: original `data/GOMP_USD/seen.json`
- Table: original `data/GOMP_USD/Isaac/thor_table_rigid.usd`
- Logger: TensorBoard

## Notes for sharing

The launch script still uses the original absolute asset paths. If this folder is sent to another machine, either copy the assets back to the same absolute paths or override:

```bash
GOMP_ROBOT_USD=/path/to/gomp_franka.usd \
GOMP_TABLE_USD=/path/to/gomp_table_1.usd \
./run_teacher_gui_split_49.sh
```

For object 49, update `GOMP/data/GOMP_USD/unseen.json` if its path changes.
