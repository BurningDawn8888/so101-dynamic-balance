# 非理想条件训练与验收

用户授权：把日志支持量级下的延迟、目标保持死区、接触摩擦变化加入训练；保留已确认机械臂姿态，训练后评估并回放。

## 固定基准与随机范围

沿用 accepted_static_20261216 的 J1–J6 参考、夹爪开度、托盘安装与碰撞模型，48维历史观测和双腕动作。旧策略 model_299 及原 v1 环境保留。

每个环境每回合独立抽样：球观测延迟 0/50/100 ms，执行目标延迟 0/25/50/75 ms，目标保持阈值 0/0.2/0.4°，接触摩擦倍率 0.5/1/2。仍限制双腕目标偏移±5°和目标变化率2°/s。实际关节速度单独评估，不能以目标限速代替。

参数依据见 ROBUSTNESS_EVIDENCE_20261216.md。它们是敏感性训练范围，不能称为已辨识硬件死区、曝光延迟或球的滚动阻力。延迟/死区处理语义须与已经验证的评估器一致，材料由物理引擎读回。网络不获得随机参数真值；从原48维历史状态学习控制。

## 训练与评估约定

从旧策略另存热启动副本，恢复适度探索，使用新优化器；不覆盖旧模型。先运行短时环境及参数检查，再进行正式训练。

训练结束以原独立评估器跑相同8组、每组8起点20秒，保持成功阈值不变。用全部组结果报告改善和退化，不只挑成功回放。重新抽样的训练条件覆盖评估条件，因此这些结果是配对回归检查，不冒充未见扰动泛化验证。

回放读取新策略真实轨迹，保留失败，不插值，显示轨迹与球速度。没有实机连接或动作。本轮完成情况和模型路径在运行后补记。

## 本轮运行

实现验收见 ROBUST_TRAINING_REVIEW_20261216.md：固定ideal及combined各400帧与旧评估一致；随机reset隔离和材质读回通过。

训练目录：`logs/rsl_rl/so101_dynamic_balance_robust_v1/2026-12-16_11-55-54_delay_deadband_friction_v1/`。

命令（仓库根目录，PowerShell）：

```powershell
$env:PYTHONIOENCODING='utf-8'
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts/train.py --task Rebot-SO101-Dynamic-Balance-Robust-v1 --num_envs 256 --max_iterations 600 --seed 20261216 --run_name delay_deadband_friction_v1 --checkpoint deploy/policies/so101_robust_warm_start_20261216.pt --no-resume_optimizer_state --visualizer none
```

热启动保留actor/critic权重，动作探索标准差重置0.2、迭代从0开始，新优化器初始学习率3e-4。CPU/GPU实现验收不等于策略性能验收。

## 完成状态

600轮已完成（退出码0），耗时923.06秒。最终模型 `model_599.pt` SHA256为 F35D2B4DAF36F9F6F8FA6C1FCA637F449451F7C4BB1F05D8FA69ED7670BCAB56。冻结姿态五文件全部保持原哈希，旧model_299也未修改。

新评估：`logs/validation/robust_candidate_20261216/`，8组64回合，离线延迟/死区链路、材料和命令限制校验通过。两种延迟叠加的末稳定由5/8提升8/8，死区由2/8提升6/8，组合条件仍0/8，其他组维持8/8。所有回合未掉盘，但不能据此称组合控制成功。详细逐例比较见 [新旧策略对照](../../output/robust_policy_comparison_20261216/comparison.md) 和 [训练结果](ROBUST_TRAINING_RESULT_20261216.md)。

回放入口 `replay_robust_trained.ps1`，默认播放新策略combined记录，20Hz不插值，带轨迹；可用 `-Profile delay` 等查看其他条件。当前交付如实展示失败，不追加未报告的训练。
