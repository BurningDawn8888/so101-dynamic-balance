import gymnasium as gym
for suffix,cls in [('', 'SO101DynamicBalanceEnvCfg'),('-Play','SO101DynamicBalanceEnvCfg_PLAY')]:
    gym.register(id=f'Rebot-SO101-Dynamic-Balance{suffix}-v1',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.env_cfg:{cls}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.rsl_rl_ppo_cfg:SO101DynamicBalancePPORunnerCfg'})
