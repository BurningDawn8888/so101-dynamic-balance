from pathlib import Path
import ast,re
BASE=Path(__file__).resolve().parent.parent
DEST=BASE/'english'/'figures'
translations={}
def pairs(source,target):
    a=source.split('|');b=target.split('|');assert len(a)==len(b),(len(a),len(b))
    translations.update(zip(a,b))
pairs('距中心 / mm|速度 / (mm/s)|网络保持目标|距首个控制样本 / 秒|双腕总行程 / °|只读尾段结束距中心 / mm|侧视：完整机械臂与夹盘关系|俯视：上指可见，下指被纸盘遮挡|已确认模型：侧视|已确认模型：俯视|实机探索|几何核查|响应建模|策略演进|实机复核|三段均恢复（%）|指令总行程（° / 30 秒）|关节采样总行程（° / 30 秒）|网络保持目标时间（%）|闭环|只读尾段|更新|保持|30 秒闭环轨迹|15 秒只读尾段轨迹|指令|编码器|试验开始时间（时分秒）|名义条件|压力条件|开始|结束|托盘 x / mm|托盘 y / mm',
'Center distance (mm)|Speed (mm/s)|Target memory|Time from first control sample (s)|Total wrist travel (deg)|Final tail radius (mm)|Side: complete arm and tray mounting|Top: upper finger visible, lower finger occluded|Accepted model: side view|Accepted model: top view|Hardware tests|Geometry review|Response model|Policy evolution|Hardware review|All three recoveries (%)|Command travel (deg / 30 s)|Sampled joint travel (deg / 30 s)|Target-memory hold (%)|Closed loop|Read-only tail|Update|Hold|30 s closed-loop trajectory|15 s read-only trajectory|Command|Encoder|Trial start time (hhmmss)|Nominal|Stress|Start|End|Tray x (mm)|Tray y (mm)')
pairs('小幅运动、起滚\n垫片、手工调姿|实测与模型零位\n夹爪、托盘与碰撞|短日志→长日志\n七轮数据与留出|动态恢复→等待\n软限速与动作代价|30 秒闭环\n15 秒只读尾段|相机与编码器\n位置、速度、关节|4 帧历史\n14 × 4 = 56 维|PPO 策略\n双腕目标 + 更新门|记忆目标 + 软限速\n±5°，≤2°/秒|实机电机与球\n或仿真响应模型|记录与评估\n恢复、等待、动作量',
'Small motions, onset\nLiner, manual pose|Real/model zeros\nGripper, tray, contact|Short to long logs\nSeven runs, holdout|Recovery to waiting\nSoft slew, motion cost|30 s control\n15 s read-only tail|Camera + encoders\nBall and joint states|4-frame history\n14 × 4 = 56 features|PPO policy\nWrist targets + gate|Memory + soft slew\n±5 deg, ≤2 deg/s|Real motors + ball\nor simulated response|Logging + evaluation\nRecovery, hold, travel')
pairs('仿真评估：三个窗口分别满足距离、速度及持续时间条件|时间（秒）|实机运行：末段停止策略和写入，不自动回位|只读尾段：停止网络推理和目标写入；保持扭矩；继续观察球与编码器|J4：两轮均改善|J5：两轮均退化|关节角 RMSE（°）|初始运动恢复|第一次扰动后恢复|第二次扰动后恢复|扰动|策略闭环控制：推理、目标写入、记录|只读：保持末目标、记录|网络层|更新门关闭|记忆目标不变|发送层|软限速继续执行|发送目标可能变化|电机层|存在迟滞与延迟|关节可能继续运动|滚球层|惯性、摩擦与倾斜|球可能继续移动|原响应|新候选',
'Simulation: distance, speed and duration tested in each window|Time (s)|Hardware: tail stops policy and writes, with no automatic return|Read-only tail: no inference or writes; torque retained; ball and encoders logged|J4: both runs improve|J5: both runs worsen|Joint-angle RMSE (deg)|Initial recovery|After disturbance 1|After disturbance 2|Impulse|Closed loop: infer, write, log|Read only: hold, log|Network|Gate closed|Memory unchanged|Command|Soft slew continues|Target may change|Motor|Hysteresis + delay|Joint may still move|Ball|Inertia, friction, tilt|Ball may still move|Previous|Candidate')
pairs('并行仿真环境\n球、机械臂、延迟与摩擦|策略网络（演员）\n根据历史观测输出动作|执行与反馈\n目标整形、运动、奖励|轨迹批次\n观测、动作、奖励、价值|PPO 参数更新\n优势估计与受限策略更新|更新后的策略\n再次采样与独立评估|4 帧历史观测\n每帧 14 维，共 56 维|策略网络\n128 → 128，ELU|候选双腕目标\n与更新门 z|z > 0：更新\ng ← 候选目标|z ≤ 0：保持\ng ← 上一步记忆目标|记忆目标 g → 软限速 → 发送目标 u → 电机响应',
'Parallel environments\nBall, arm, delay, friction|Actor policy\nHistory to actions|Execution + feedback\nShaping, motion, reward|Trajectory batch\nStates, actions, returns|PPO update\nAdvantage, clipped objective|Updated policy\nResample and evaluate|4 observation frames\n14 features each: 56 total|Policy network\n128 → 128, ELU|Candidate wrist targets\nand update gate z|z > 0: update\ng ← candidate target|z ≤ 0: hold\ng ← previous memory|Memory g → soft slew → sent target u → motor response')
pairs('普通限速|V12 软限速|记忆目标与发送目标之差 e（°）|单步目标增量 Δu（°）|公式曲线：Δt = 0.05 s|时间（s）|发送目标（°）|示意：固定 1° 目标的发送过程|响应拟合、制动与课程|新条件改善，旧条件可能退化|非零初速度与重复扰动|恢复仍伴随频繁动作|更新门与目标记忆|等待语义、推理采样影响结果|恢复优先 → 动作经济性|少换向不等于少物理运动|软限速 + 物理动作代价|名义改善，压力与实机仍有限',
'Hard slew limit|V12 soft slew|Memory minus sent target e (deg)|Target increment Δu (deg)|Formula: Δt = 0.05 s|Time (s)|Sent target (deg)|Fixed 1 deg target: illustration|Response fit, braking, curriculum|New gains; old conditions may worsen|Initial velocity + repeated impulses|Recovery with frequent movement|Update gate + target memory|Semantics and sampling matter|Recovery first → movement economy|Fewer reversals ≠ less motion|Soft slew + physical-motion cost|Nominal gains; transfer still limited')
pairs('56 维输入\n4 × 14 历史\n无观测标准化|演员输出 3 个均值\nμ4、μ5、μz|评论家输出 1 维\nV(s)|两个独立 MLP，不共享权重；非循环网络|演员另学习 3 个与状态无关的标准差；评论家仅用于训练|全连接 128\nELU|距中心（mm）|加权中心奖励（乘 Δt 前）|中心容差：25 mm 内等值|期望回中速率（mm/s）|回中速度随距离减小|相对期望速度的误差（mm/s）|加权速度奖励（乘 Δt 前）|速度误差容差：25 mm/s|经济性权重 E|球速（mm/s）|近中心且低速时更强调少动|更新门均值 μz|更新概率 P(z > 0)|训练后 σz≈0.238 的概率示意',
'56 inputs\n4 × 14 history\nNo normalization|Actor: 3 means\nμ4, μ5, μz|Critic: 1 value\nV(s)|Independent MLPs; no shared weights; no recurrence|Actor also learns 3 state-independent standard deviations; critic is training-only|Dense 128\nELU|Center distance (mm)|Weighted center term, before Δt|Center tolerance: 25 mm|Desired return speed (mm/s)|Slower return near the center|Desired-velocity error (mm/s)|Weighted speed term, before Δt|Speed-error tolerance: 25 mm/s|Economy weight E|Ball speed (mm/s)|Stronger economy near rest at center|Gate mean μz|Update probability P(z > 0)|Probability with learned σz≈0.238')
pairs('V12 原始训练控制台摘录（归档文本重排，非当时屏幕录像）|平均回合奖励|价值函数损失|实际关节运动奖励项（负代价）|训练掉球终止比例|PPO 更新编号',
'V12 training log excerpt (archived text, not a historical screenshot)|Mean episode reward|Value-function loss|Physical-motion reward term (cost)|Training ball-loss termination fraction|PPO update index')
class Translate(ast.NodeTransformer):
    def visit_Constant(self,n):
        if isinstance(n.value,str) and n.value in translations:n.value=translations[n.value]
        return n
for name in ['make_figures.py','make_explanatory_figures.py','expand_rl_core.py','detail_rl_math.py','add_training_media.py']:
    s=(BASE/name).read_text(encoding='utf-8').split("s=(P/'manuscript.md')")[0]
    if name=='add_training_media.py':s=s.split('def make_profile')[0];s='\n'.join(l for l in s.splitlines() if not l.startswith("(OUT/'media/training_scalars"))
    s=s.replace("OUT=Path(__file__).parent/'figures'", "OUT=Path(__file__).parent/'english/figures'")
    s=s.replace("P=Path(__file__).parent/'figures'", "P=Path(__file__).parent/'english/figures'")
    s=s.replace("P=Path(__file__).parent;ROOT=P.parents[1]", "P=Path(__file__).parent/'english';ROOT=P.parents[2]")
    s=s.replace("P=Path(__file__).parent\n", "P=Path(__file__).parent/'english'\n")
    s=s.replace("F=OUT/'figures'", "F=OUT/'english/figures'")
    s=s.replace("'font.family':font.get_name()", "'font.family':'DejaVu Sans'")
    if name in ['expand_rl_core.py','make_explanatory_figures.py','detail_rl_math.py']:
        s=s.replace('fontsize=12','fontsize=10').replace('fontsize=11','fontsize=9').replace('figsize=(10,','figsize=(12,')
    if name=='make_figures.py':
        s=s.replace('figsize=(10,3.5)','figsize=(13,3.5)').replace('figsize=(10,3.7)','figsize=(13,3.7)').replace('fontsize=13','fontsize=9').replace('fontsize=11','fontsize=9')
    tree=Translate().visit(ast.parse(s));ast.fix_missing_locations(tree)
    generated=ast.unparse(tree)
    (BASE/'english'/('en_'+name)).write_text(generated,encoding='utf-8')
    exec(compile(tree,str(BASE/name),'exec'),{'__file__':str(BASE/name),'__name__':'english_figures'})
print('English figure labels regenerated from original data.')
