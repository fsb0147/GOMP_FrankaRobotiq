import gymnasium as gym
from . import agents
from lib import learn

# Using for interactive debugging and development on workstation
gym.register(
    id="Isaac-Franka-GOMP-Tea",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp:FrankaGOMPPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-GOMP-Tea-Unseen",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPUnseenEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp:FrankaGOMPPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-GOMP-Tea-Action",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPActionCurriEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp:FrankaGOMPActionCurriPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-GOMP-Tea-Action-NVDR",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPActionCurriNVDRTeacherEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp:FrankaGOMPActionCurriPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-GOMP-Stu",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPStuEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp_stu:FrankaGOMPStuDistillRunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-GOMP-Stu-Unseen",
    entry_point="lib.tasks.gomp_rl_env:GOMPRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_gomp_env_cfg:FrankaGOMPStuUnseenEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_gomp_stu:FrankaGOMPStuDistillRunnerCfg",
    },
)
