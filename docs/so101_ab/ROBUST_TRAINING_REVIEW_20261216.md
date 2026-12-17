# Robust训练实现独立验收

审查范围：独立新增`so101_dynamic_balance_robust`任务与既有`evaluate_so101_robustness.py`的语义一致性。审查agent没有修改实现agent代码，没有启动GPU或训练，没有硬件操作。CPU队列核查、主agent执行的完整GPU验收均已通过；这证明实现与已有评估语义一致，不证明尚未完成的新策略性能。

|项目|代码证据|审查结论|
|---|---|---|
|每env参数采样|robust/mdp.py:37–54|reset先复用原姿态/出生点，再仅为选中env分别均匀采样4组参数；回合内不改参数。action.reset清队列但不覆盖新参数。|
|观察延迟|robust/mdp.py:33；tensor_buffers.py:28–48|只球xy/速度4维延迟，其他观测维保持旧语义。每控制tick写一次；重复调用不推进。延迟在原manager四帧history之前，不改变48维输入顺序。|
|物理指令延迟|tensor_buffers.py:5–26|每120Hz物理步写一次环形队列，按env delay_steps读取；接受条件严格abs差>deadband；然后2°/s物理步斜坡。delay=0且deadband=0旁路斜坡，保留原20Hz目标保持。与旧评估器顺序一致。|
|部分reset隔离|tensor_buffers.py:14–16,36–44|只清所选env的command历史/接受状态；sensor仅标记所选env并用新初值补全其历史，其他env继续原队列。|
|摩擦|robust/mdp.py:55–67|首次扰动前缓存原材质；每次从原值乘倍率，仅静/动摩擦变化，rest不变。robot所有shape和ball同倍率；通过PhysX读回检查所选env。不是逐次累乘。|
|冻结姿态/任务|robust/env_cfg.py:7–21|继承已确认任务，仅替换action/observation/reset函数；原URDF、q、奖励、终止、驱动和重力补偿保留。没有更改J2–J6角度来适应训练。|

路径前缀`robust/`为`source/rebot_lab/tasks/so101_dynamic_balance_robust/`。上述是代码审查结论，不代替完整物理运行证据。

独立重跑`tools/check_so101_robust_buffers.py`：12env×1200物理步command与原deque实现逐值相同；观察延迟、重复tick和部分reset误差均0。

## 完整环境验收入口

`scripts/check_so101_robust_training.py`已准备并通过语法检查，由主agent统一启动：

- `--mode ideal`：固定(0ms,0ms,0°,1倍)，旧策略400帧对比原ideal日志。
- `--mode combined`：固定(100ms,75ms,0.4°,2倍)，同样对比原combined日志。
- 两者需`--checkpoint`与`--reference <profile>/frames.jsonl`，比较关节位置、球位置/速度和实际发送目标，任何逐值差异都要求调查，不自动放宽容差。
- `--mode random`：8env交替子集16次reset，检查未选env参数/command历史保持、选中history清零、固定参考姿态、48维输入、合法参数选项和真实材质读回。采样频次仅检查覆盖和合法性，不是均匀分布的统计证明。

每个模式用独立`--output`写JSON，固定模式另写完整frames。固定物理等价测试使用旧策略，不进行新训练。

GPU验收结果已读回：

- `logs/validation/robust_training_ideal.json`：400帧关节位置、球位置/速度、发送目标全部逐值相同，最大差异0。
- `logs/validation/robust_training_combined.json`：同样400帧全部逐值相同，最大差异0。
- `logs/validation/robust_training_random.json`：8env×16次交替子集reset通过，固定姿态与48维shape通过；robot/ball材质读回误差0。各选项均有覆盖，未reset环境参数/command历史未变。
- random日志的sample_counts是17次全体状态快照计数，含未reset环境的重复值，不是136次独立抽样。按reset_counts变化筛选为初始8次加后续64次，共72次新参数组合；仅作合法性和覆盖验收，不据此声称分布统计已充分验证。

## 保留的边界

本轮随机化是敏感性范围，不是实机辨识；目标接受死区不是物理齿隙模型，库仑摩擦倍率不是球滚动阻力。动作目标限速不约束碰撞产生的实际速度。

默认独立均匀采样共有108个组合，完全ideal仅1/108。新训练完成后必须单列ideal和combined等原8组评估，不用训练奖励上升替代理想条件退化检查。有限8起点仍不是实机泛化通过。
