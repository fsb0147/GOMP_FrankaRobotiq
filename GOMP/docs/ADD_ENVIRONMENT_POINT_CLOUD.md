# 为 GOMP Teacher 加入 `object_1/2/3` 环境点云

## 目标

将当前场景中的三个动态干扰物：

```text
object_1
object_2
object_3
```

转换到各自环境的坐标系，合并后选出距离目标物体最近的 512 个点，作为一个固定形状的 teacher observation：

```text
obs["object_state"]["environment_pcd"]: [num_envs, 512, 3]
```

这样做与 DAPL 的环境点云设计一致：网络看到的是目标物体附近、最可能发生接触的障碍物几何，而不是三个互相独立且长度可变的 observation term。

本文先实现与现有 GOMP 点云编码器兼容的 XYZ 版本。质量和速度扩展到 `[512, 7]` 放在最后单独说明。

## 当前代码为什么看不到干扰物

当前 observation 中只有：

```python
object_pcd = ObsTerm(func=mdp.object_pcd, params={"num_obj_point": 512})
```

`mdp.object_pcd()` 固定读取 `env.scene["object"]` 和 `env.obj_pcd_from_mesh`，所以只有目标物体进入 teacher。

虽然 `GOMPRLEnv` 已经维护了：

```python
self.distractor_object_names = ("object_1", "object_2", "object_3")
```

但 `_load_data()` 目前只为主目标物体生成 `self.obj_pcd_from_mesh`，没有为三个干扰物保存 local-space surface point cloud。

完整接入必须完成四步：

1. 初始化时为每个 scene object 缓存 local-space 点云；
2. 新增 `mdp.environment_pcd()` observation term；
3. 给新字段配置归一化；
4. 修改 backbone，真正编码和融合环境点云。
j_po
只完成第 2 步虽然能在 observation 中看到字段，但当前 backbone 会忽略它，PPO 的行为不会因此改变。

---

## 第一步：缓存每个物体的 local-space 点云

修改：

```text
GOMP/lib/tasks/gomp_rl_env.py
```

### 1.1 新的数据结构

在 `GOMPRLEnv.__init__()` 中，和 `self.obj_pcd_from_mesh` 放在一起新增：

```python
self.object_pcd_from_mesh: dict[str, torch.Tensor] = {}
```

最终希望它具有如下结构：

```text
self.object_pcd_from_mesh = {
    "object":   Tensor[B, 512, 3],
    "object_1": Tensor[B, 512, 3],
    "object_2": Tensor[B, 512, 3],
    "object_3": Tensor[B, 512, 3],
}
```

这里存的是物体自身局部坐标系中的点。不要在初始化时存世界坐标，因为物体在每个仿真 step 都会运动。

### 1.2 重构现有 mesh 采样代码

当前 `_load_data()` 的 751–889 行已经完成了以下工作：

1. 找到 `/World/envs/env_<id>/Object`；
2. 找到其下的 Mesh prim；
3. 应用 USD 内部的局部 transform 和 scale；
4. 使用 `trimesh.sample.sample_surface()` 采样 512 个点。

不要为干扰物另写一套不同的 mesh 解析逻辑。应把这段代码提取成一个 helper，例如：

```python
def _sample_object_local_point_cloud(
    self,
    object_name: str,
    num_points: int,
) -> torch.Tensor:
    """Return [num_envs, num_points, 3] local-space surface points."""

    prim_suffix = {
        "object": "Object",
        "object_1": "Object_1",
        "object_2": "Object_2",
        "object_3": "Object_3",
    }[object_name]

    point_clouds = []
    for env_id in range(self.num_envs):
        obj_prim_path = f"/World/envs/env_{env_id}/{prim_suffix}"

        # 将当前 _load_data() 中查找 Mesh、应用内部 transform/scale、
        # 构造 trimesh 和 sample_surface 的逻辑移到这里。
        sampled_points = ...  # numpy.ndarray[num_points, 3]

        point_clouds.append(
            torch.as_tensor(
                sampled_points,
                dtype=torch.float32,
                device=self.device,
            )
        )

    return torch.stack(point_clouds, dim=0)
```

然后在 `_load_data()` 中生成缓存：

```python
self.object_pcd_from_mesh = {
    object_name: self._sample_object_local_point_cloud(
        object_name,
        self.num_points,
    )
    for object_name in self.scene_object_names
}

# 保留旧名字，避免 reward、target generation 和 grasp 代码失效。
self.obj_pcd_from_mesh = self.object_pcd_from_mesh["object"]
```

### 1.3 必须使用实际 spawned prim

不要只根据 `seen_custom.json` 的顺序猜测 object_1/2/3 的 mesh。

当前 `_load_object()` 会对干扰物 asset list 做旋转：

```python
rotated_assets = distractor_assets[object_index:] + distractor_assets[:object_index]
```

因此最安全的来源是已经生成到 stage 中的：

```text
/World/envs/env_<id>/Object_1
/World/envs/env_<id>/Object_2
/World/envs/env_<id>/Object_3
```

这样能自动包含实际选择的 USD、内部 transform 和随机 scale。

### 1.4 初始化阶段的性能

按 1024 个环境、4 个物体逐个调用 trimesh 会增加启动时间。功能验证通过后，可以按下面的 key 做缓存：

```text
(realpath(usd_path), scale_x, scale_y, scale_z, num_points)
```

同一个 key 只采样一次，然后把点云复制到使用该资产的环境。第一版应先保证资产和 scale 映射正确，再做缓存优化。

---

## 第二步：实现固定大小的环境点云 observation

修改：

```text
GOMP/lib/tasks/mdp/observations.py
```

新增：

```python
def environment_pcd(
    env: GOMPRLEnv,
    num_env_points: int = 512,
) -> torch.Tensor:
    """Return nearby distractor surface points in the environment frame.

    The result has shape [num_envs, num_env_points, 3]. Points from all
    available distractors are merged, then the points nearest to the target
    object center are retained.
    """

    distractor_clouds = []

    for object_name in env.distractor_object_names:
        asset: RigidObject = env.scene[object_name]
        local_pcd = env.object_pcd_from_mesh[object_name]

        object_pos_e = asset.data.root_pos_w - env.scene.env_origins
        object_quat_w = asset.data.root_quat_w

        quat = object_quat_w.unsqueeze(1).repeat(
            1, local_pcd.shape[1], 1
        )
        pcd_e = math_utils.quat_apply(quat, local_pcd)
        pcd_e = pcd_e + object_pos_e.unsqueeze(1)
        distractor_clouds.append(pcd_e)

    if not distractor_clouds:
        # Observation shape must remain fixed even when clutter is disabled.
        return torch.zeros(
            (env.num_envs, num_env_points, 3),
            dtype=torch.float32,
            device=env.device,
        )

    candidates = torch.cat(distractor_clouds, dim=1)

    if candidates.shape[1] < num_env_points:
        # Repeat deterministically instead of changing the observation shape.
        repeat_count = (
            num_env_points + candidates.shape[1] - 1
        ) // candidates.shape[1]
        candidates = candidates.repeat(1, repeat_count, 1)

    target: RigidObject = env.scene["object"]
    target_center_e = target.data.root_pos_w - env.scene.env_origins

    squared_distance = torch.sum(
        (candidates - target_center_e.unsqueeze(1)) ** 2,
        dim=-1,
    )
    indices = torch.topk(
        squared_distance,
        k=num_env_points,
        dim=1,
        largest=False,
    ).indices

    batch_indices = torch.arange(
        env.num_envs,
        device=env.device,
    ).unsqueeze(1)
    return candidates[batch_indices, indices]
```

### 为什么选择“离目标最近的 512 个点”

object_1/2/3 各 512 点，直接拼接会得到 `[B,1536,3]`。保留最近 512 点有三个好处：

- shape 与当前目标点云相同；
- 优先保留可能与目标物体发生接触的几何；
- PPO rollout storage 和点云 encoder 的显存增长更可控。

这里的 `*_e` 表示 environment frame，即减去了 `env.scene.env_origins`。这和当前 `object_pcd()` 的坐标约定一致。不要使用所有并行环境共享的绝对 world coordinates。

---

## 第三步：注册 observation term 和归一化

### 3.1 注册 observation

修改：

```text
GOMP/lib/tasks/gomp_env_cfg.py
```

在 `ObjectStateAutoCfg` 中加入：

```python
environment_pcd = ObsTerm(
    func=mdp.environment_pcd,
    params={"num_env_points": 512},
)
```

修改后该组应类似：

```python
class ObjectStateAutoCfg(ObsGroup):
    object_state = ObsTerm(
        func=mdp.object_state,
        params={"include_vel": True, "record_previous": True},
    )
    object_pcd = ObsTerm(
        func=mdp.object_pcd,
        params={"num_obj_point": 512},
    )
    environment_pcd = ObsTerm(
        func=mdp.environment_pcd,
        params={"num_env_points": 512},
    )
    object_init_position = ObsTerm(
        func=mdp.object_goal_init_position,
        params={"use_relative": True},
    )
```

不需要新增 observation group。teacher 的 PPO 配置已经把整个 `object_state` group 同时交给 policy 和 critic。

### 3.2 配置归一化

修改：

```text
GOMP/lib/tasks/franka/agents/rsl_rl_ppo_cfg_gomp.py
```

在 `obs_norm_info["fix"]` 中加入：

```python
"environment_pcd": (
    (0.5, 0.0, 0.15),
    (0.4, 0.4, 0.4),
),
```

完整片段：

```python
"fix": {
    "object_pcd": (
        (0.5, 0.0, 0.15),
        (0.4, 0.4, 0.4),
    ),
    "environment_pcd": (
        (0.5, 0.0, 0.15),
        (0.4, 0.4, 0.4),
    ),
    "ee_state": (
        (0.5, 0.0, 0.15, 0, 0, 0, 0, 0, 0),
        (0.4, 0.4, 0.4, 1, 1, 1, 1, 1, 1),
    ),
},
```

第一版使用和目标点云相同的固定归一化参数，因为两个点云使用相同 environment frame。后续可以根据训练数据统计再调整。

---

## 第四步：让 backbone 真正使用环境点云

修改：

```text
GOMP/lib/learn/general_manip_actorcritic.py
```

### 推荐方案：共享点云 encoder，分别编码后融合 token

不要仅执行：

```python
torch.cat([object_pcd, environment_pcd], dim=1)
```

然后直接送入当前 ICP encoder。这样会把输入从 512 点变成 1024 点，并破坏代码中关于 16 个 object patch token 的假设，也会混淆目标物体和环境物体的语义。

推荐对两个 512 点点云分别调用同一个 `self.icp_net`：

```python
def forward(self, obs):
    hand_context = {
        "hand_state": obs["robot_state"]["ee_state"],
    }

    _, target_embed = self.icp_net(
        obs["object_state"]["object_pcd"],
        hand_context,
    )  # [B, 17, 128] = 1 hand token + 16 target tokens

    _, environment_embed = self.icp_net(
        obs["object_state"]["environment_pcd"],
        hand_context,
    )  # [B, 17, 128] = 1 hand token + 16 environment tokens

    target_tokens = target_embed[:, 1:, :]
    environment_tokens = environment_embed[:, 1:, :]

    # 只保留一个 hand token。
    scene_embed = torch.cat(
        [
            target_embed[:, :1, :],
            target_tokens,
            environment_tokens,
        ],
        dim=1,
    )  # [B, 33, 128]

    encoder_input_dict = {
        "last_action": obs["robot_state"]["last_action"],
        "robot_state": obs["robot_state"]["joint_state"].flatten(1, 2),
    }

    if self.use_goal_embed:
        # Goal/object embedding 必须只使用目标物体 token，不能混入障碍物。
        goal_pose_embed = self.goal_pose_embedding(target_tokens)
        encoder_input_dict["object_goal_embed"] = goal_pose_embed

    if self.input_position:
        encoder_input_dict["object_init_position"] = (
            obs["object_state"]["object_init_position"]
        )

    icp_embed_query = self.state_encoder(
        scene_embed,
        encoder_input_dict,
    )

    features = self.mlp0(icp_embed_query)
    features = self.mlp1(
        torch.cat(
            [features, obs["robot_state"]["last_action"]],
            dim=-1,
        )
    )

    backbone_td = {
        "features": features,
        # 保持旧字段仍代表目标物体，避免影响现有 distillation 逻辑。
        "icp_embed": target_embed,
        "z_g": target_tokens.mean(dim=1),
        # 新字段用于调试或后续 scene-level distillation。
        "scene_embed": scene_embed,
    }

    obs["backbone"] = TensorDict(
        backbone_td,
        batch_size=features.shape[0],
    )
    return obs
```

### 为什么 MLP 输入维度可以不变

`StateDependentCrossFeatNet` 中 query 数量固定为 16。增加的是 attention 的 key/value token 数量：

```text
原来：17 个 key/value token
现在：33 个 key/value token
```

attention 输出仍然是：

```text
16 query × 128 = 2048
```

再拼接相同的状态 context，所以 `mlp0` 的输入维度不需要因为 scene token 变多而修改。

### 可选：加入语义 type embedding

如果从头训练，可以进一步让网络明确区分 target 和 environment token：

```python
# __init__
self.scene_type_embedding = nn.Embedding(2, 128)

# forward
target_tokens = target_tokens + self.scene_type_embedding.weight[0]
environment_tokens = (
    environment_tokens + self.scene_type_embedding.weight[1]
)
```

如果需要加载旧 teacher checkpoint，这会增加新的 state-dict 参数。应使用 non-strict 权重迁移，或者先不加入 type embedding。

---

## 数据流和预期 shape

```text
object_1 local cloud [B,512,3] ─┐
object_2 local cloud [B,512,3] ─┼─> 当前位姿变换到 env frame
object_3 local cloud [B,512,3] ─┘
                                  │
                                  ▼
                         合并 [B,1536,3]
                                  │
                       选离 target 最近的512点
                                  │
                                  ▼
                    environment_pcd [B,512,3]
                                  │
                         shared ICP encoder
                                  │
                                  ▼
                 environment tokens [B,16,128]
                                  │
target tokens [B,16,128] ─────────┤
hand token   [B, 1,128] ──────────┘
                                  │
                                  ▼
                       scene_embed [B,33,128]
                                  │
                    state-dependent cross attention
                                  │
                                  ▼
                       backbone features [B,128]
                           ┌──────────┴──────────┐
                           ▼                     ▼
                     Actor [B,6]           Critic [B,1]
```

---

## 验证顺序

### 1. Observation shape

环境创建后检查：

```python
obs = env.get_observations()
assert obs["object_state"]["environment_pcd"].shape == (
    env.num_envs,
    512,
    3,
)
```

同时检查所有值有限：

```python
environment_pcd = obs["object_state"]["environment_pcd"]
assert torch.isfinite(environment_pcd).all()
```

### 2. 坐标系

对单个环境检查点云中心和三个 distractor root position 是否处于同一区域：

```python
env_id = 0
print(environment_pcd[env_id].mean(dim=0))
for name in env.unwrapped.distractor_object_names:
    asset = env.unwrapped.scene[name]
    print(
        name,
        asset.data.root_pos_w[env_id]
        - env.unwrapped.scene.env_origins[env_id],
    )
```

如果点云中心差了一个 `env_origin`，说明 world frame 和 environment frame 被混用了。

### 3. 动态更新

记录同一环境连续两步：

```python
pcd_t0 = obs["object_state"]["environment_pcd"][0].clone()
obs, *_ = env.step(action)
pcd_t1 = obs["object_state"]["environment_pcd"][0].clone()
print(torch.mean(torch.abs(pcd_t1 - pcd_t0)))
```

干扰物运动后点云应同步变化。local-space cache 本身不变，变化来自每一步 observation 中使用的 root pose。

### 4. Backbone shape

临时断言：

```python
assert target_embed.shape[1:] == (17, 128)
assert environment_embed.shape[1:] == (17, 128)
assert scene_embed.shape[1:] == (33, 128)
assert features.shape[-1] == 128
```

### 5. 确认 policy 真的依赖环境点云

固定其他 observation，对 `environment_pcd` 做一次置零消融，比较 deterministic actor mean：

```python
action_with_scene = policy.act_inference(obs.clone())

obs_without_scene = obs.clone()
obs_without_scene["object_state"]["environment_pcd"].zero_()
action_without_scene = policy.act_inference(obs_without_scene)

print(torch.mean(torch.abs(action_with_scene - action_without_scene)))
```

刚初始化时差异可能很小；训练一段时间后应出现稳定的非零差异。

---

## 训练和 checkpoint 注意事项

### 旧 teacher checkpoint

即使继续使用相同的 ICP encoder 参数，新 teacher 的行为输入已经改变。旧 checkpoint 可以作为初始化，但不能被视为已经学会利用 clutter。

建议：

1. 第一版共享原 ICP encoder，不加 type embedding；
2. 加载旧 checkpoint；
3. 对新增环境点云进行 PPO fine-tune；
4. 与从头训练做 success rate 和 clutter disturbance 对比。

如果加入 `scene_type_embedding`，旧 checkpoint 没有对应参数，需要 non-strict 加载并单独初始化新参数。

### Distillation

当前 student 的 policy observation 是 `robot_state + sensor`，teacher observation 是 `robot_state + object_state`。把 `environment_pcd` 放在 `object_state` 后，distillation teacher 可以自动取得它。

但是需要重新训练或 fine-tune teacher，然后再重新蒸馏 student。否则 student 的监督动作仍来自不理解环境点云的旧 teacher。

### 显存

新增一个 `[B,512,3]` float32 observation，会额外进入 PPO rollout storage。仅 observation 数据大致增加：

```text
num_envs × num_steps_per_env × 512 × 3 × 4 bytes
```

例如 1024 environments、10 steps 时约为 60 MiB，尚未包含训练过程中 encoder activation 的额外显存。共享参数不等于共享计算；分别编码 target/environment 会让点云 encoder 前向计算接近两倍。

---

## 可选的 DAPL 风格 `[512,7]` 扩展

完成 XYZ 环境点云并验证训练有效后，可以把每个点扩展为：

```text
[x, y, z, mass_per_point, vx, vy, vz]
```

其中：

```python
mass_per_point = object_mass / points_of_that_object
linear_velocity = asset.data.root_link_vel_w[:, :3]
```

注意，合并后再选择最近点时，必须同步 gather 全部 7 个通道，不能只 gather XYZ。

这不是无缝修改：当前 ICP/PointMAE checkpoint 的输入是 3D 坐标，直接改成 7 维会造成 patch encoder 权重和输入维度不匹配。因此建议分两阶段：

1. 先实现 `[512,3]` 环境几何点云，并验证 teacher 能避障/借力；
2. 再为 `[512,7]` 设计或预训练 dynamics encoder。

如果只是把质量和速度额外拼到 `StateDependentCrossFeatNet` 的全局 context，它能提供部分动力学信息，但不具备 DAPL 的逐点动力学表达能力。

---

## 最小修改清单

- [ ] `gomp_rl_env.py`：缓存 object/object_1/object_2/object_3 local point clouds；
- [ ] 保留 `self.obj_pcd_from_mesh` 作为 target cloud alias；
- [ ] `observations.py`：新增 `environment_pcd()`；
- [ ] `gomp_env_cfg.py`：注册 `environment_pcd` observation term；
- [ ] `rsl_rl_ppo_cfg_gomp.py`：添加固定归一化；
- [ ] `general_manip_actorcritic.py`：编码并融合 environment tokens；
- [ ] 保证 `goal_pose_embedding()` 只读取 target tokens；
- [ ] 保证 `z_g` 继续表示 target，而不是整个 scene；
- [ ] 验证 observation、backbone 和 action shape；
- [ ] 重新训练或 fine-tune teacher；
- [ ] teacher 稳定后重新执行 student distillation。

