# B601 单关节方向检查（仅仿真）

每个 CSV 只有对应关节的目标角度发生变化，其余五个关节目标为 0°。
实际角度由仿真执行器决定，不保证其他关节完全不动。

- joint1、joint4、joint5、joint6：0° → +50° → 0° → −50° → 0°。
- joint2、joint3：0° → −50° → 0°，避免超过当前模型 0° 的上限。
- 60 Hz；开始保持 1 秒；每段五次插值运动 3 秒；每个端点保持 1 秒。
- joint2、joint3 从 −50° 回到 0°的运动方向即角度增大的方向。
- 未做碰撞验证，不是经过验证的真机轨迹。

运行（将 joint1 换成 joint2～joint6 即可）：

```bash
DISPLAY=:1 GPU_ID=1 GOMP_B601_ARM_INIT_RAD="0,0,0,0,0,0" \
bash run_b601_episode_csv_step.sh "$PWD/joint_direction_tests/joint1_direction.csv"
```

按住 N 连续执行，松开停止；短按执行一行；R 重置。
不要使用 --hold_s 延长每一行，否则会改变整段测试的时长。
