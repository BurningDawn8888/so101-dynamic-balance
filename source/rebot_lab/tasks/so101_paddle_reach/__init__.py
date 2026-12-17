import gymnasium as gym

gym.register(
    id="Rebot-SO101-Paddle-Reach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_paddle_reach_env_cfg:SO101PaddleReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101PaddleReachPPORunnerCfg",
    },
)
gym.register(
    id="Rebot-SO101-Paddle-Reach-Play-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_paddle_reach_env_cfg:SO101PaddleReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101PaddleReachPPORunnerCfg",
    },
)
