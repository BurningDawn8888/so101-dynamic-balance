import gymnasium as gym

gym.register(id='Rebot-SO101-Soft-Recovery-v12',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.soft_recovery:SO101SoftRecoveryEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.soft_recovery:SO101SoftRecoveryPPORunnerCfg'})
gym.register(id='Rebot-SO101-Economical-Recovery-v11',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.economical_recovery:SO101EconomicalRecoveryEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.economical_recovery:SO101EconomicalRecoveryPPORunnerCfg'})
gym.register(id='Rebot-SO101-Wait-Recovery-v10',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.wait_recovery_finetune:SO101WaitRecoveryEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.wait_recovery_finetune:SO101WaitRecoveryPPORunnerCfg'})
gym.register(id='Rebot-SO101-Learned-Goal-Wait-v9',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.learned_goal_wait:SO101LearnedGoalWaitEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.learned_goal_wait:SO101LearnedGoalWaitPPORunnerCfg'})
gym.register(id='Rebot-SO101-Learned-Wait-v8',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.learned_wait:SO101LearnedWaitEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.learned_wait:SO101LearnedWaitPPORunnerCfg'})
gym.register(id='Rebot-SO101-Dynamic-Recovery-v7',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.dynamic_recovery:SO101DynamicRecoveryEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.dynamic_recovery:SO101DynamicRecoveryPPORunnerCfg'})
for suffix, cls in [('', 'SO101SevenRunResponseEnvCfg'), ('-Play', 'SO101SevenRunResponseEnvCfg_PLAY')]:
    gym.register(id=f'Rebot-SO101-Seven-Run-Response{suffix}-v6', entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.seven_run_response:{cls}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.rsl_rl_ppo_cfg:SO101RealResponsePPORunnerCfg'})
for suffix, cls in [('', 'SO101LongResponseEnvCfg'), ('-Play', 'SO101LongResponseEnvCfg_PLAY')]:
    gym.register(id=f'Rebot-SO101-Long-Response{suffix}-v5', entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.long_response:{cls}',
                'rsl_rl_cfg_entry_point':f'{__name__}.long_response:SO101LongResponsePPORunnerCfg'})
gym.register(id='Rebot-SO101-Center-Curriculum-v4',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.curriculum:SO101CenterCurriculumEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.curriculum:SO101CenterCurriculumPPORunnerCfg'})
gym.register(id='Rebot-SO101-RealResponse-Settling-v3',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.settling:SO101SettlingEnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.settling:SO101SettlingPPORunnerCfg'})
for suffix,cls in [('', 'SO101RealResponseEnvCfg'),('-Play','SO101RealResponseEnvCfg_PLAY')]:
    gym.register(id=f'Rebot-SO101-Dynamic-Balance-RealResponse{suffix}-v2',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.env_cfg:{cls}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.rsl_rl_ppo_cfg:SO101RealResponsePPORunnerCfg'})
