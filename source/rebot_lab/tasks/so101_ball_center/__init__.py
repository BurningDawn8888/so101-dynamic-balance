import gymnasium as gym

gym.register(
    id="Rebot-SO101-Ball-Center-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_ball_center_env_cfg:SO101BallCenterEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101BallCenterPPORunnerCfg",
    },
)
gym.register(
    id="Rebot-SO101-Ball-Center-Real-Play-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_ball_center_env_cfg:SO101BallCenterEnvCfg_REAL_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101BallCenterPPORunnerCfg",
    },
)
gym.register(
    id="Rebot-SO101-Ball-Center-Play-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_ball_center_env_cfg:SO101BallCenterEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101BallCenterPPORunnerCfg",
    },
)
