import gymnasium as gym

gym.register(
    id="Rebot-SO101-Reach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_reach_env_cfg:SO101ReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101ReachPPORunnerCfg",
    },
)
gym.register(
    id="Rebot-SO101-Reach-Play-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_reach_env_cfg:SO101ReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SO101ReachPPORunnerCfg",
    },
)
