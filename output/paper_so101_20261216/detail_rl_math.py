from pathlib import Path
import re,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(__file__).parent;ROOT=P.parents[1]
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False})
def save(fig,name):
    fig.savefig(P/'figures'/name,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.7));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
def box(x,y,t,c='#e6eef3'):ax.text(x,y,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc=c,ec='#537c96'),fontsize=11)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.4,color='#537c96'))
box(.12,.5,'56 维输入\n4 × 14 历史\n无观测标准化')
for y in [.77,.25]:
    box(.39,y,'全连接 128\nELU');box(.63,y,'全连接 128\nELU');arrow((.24,.5),(.30,y));arrow((.47,y),(.55,y))
box(.88,.77,'演员输出 3 个均值\nμ4、μ5、μz');box(.88,.25,'评论家输出 1 维\nV(s)');arrow((.71,.77),(.77,.77));arrow((.71,.25),(.77,.25))
ax.text(.60,.52,'两个独立 MLP，不共享权重；非循环网络',ha='center',fontsize=12,color='#326782')
ax.text(.57,.04,'演员另学习 3 个与状态无关的标准差；评论家仅用于训练',ha='center',fontsize=11)
save(fig,'21_network_exact.png')
fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
d=np.linspace(0,.115,300)
axes[0].plot(d*1000,5*np.exp(-np.maximum(d-.025,0)/.04),color='#326782');axes[0].axvline(25,ls='--',color='grey');axes[0].set(xlabel='距中心（mm）',ylabel='加权中心奖励（乘 Δt 前）',title='中心容差：25 mm 内等值')
axes[1].plot(d*1000,np.minimum(1.2*d,.07)*1000,color='#326782');axes[1].set(xlabel='距中心（mm）',ylabel='期望回中速率（mm/s）',title='回中速度随距离减小')
e=np.linspace(0,.30,300)
axes[2].plot(e*1000,-1.2*np.minimum((np.maximum(e-.025,0)/.07)**2,16),color='#b5673e');axes[2].axvline(25,ls='--',color='grey');axes[2].set(xlabel='相对期望速度的误差（mm/s）',ylabel='加权速度奖励（乘 Δt 前）',title='速度误差容差：25 mm/s')
for a in axes:a.grid(alpha=.2)
save(fig,'22_reward_shapes.png')
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
d=np.linspace(0,.115,200);v=np.linspace(0,.16,200);D,V=np.meshgrid(d,v);E=.15+.85*np.exp(-(D/.045)**2-(V/.08)**2)
im=axes[0].imshow(E,origin='lower',extent=[0,115,0,160],aspect='auto',vmin=.15,vmax=1,cmap='Blues');fig.colorbar(im,ax=axes[0],label='经济性权重 E');axes[0].set(xlabel='距中心（mm）',ylabel='球速（mm/s）',title='近中心且低速时更强调少动')
means=np.linspace(-.7,.7,300)
import math
prob=np.array([.5*(1+math.erf(x/(.2380*math.sqrt(2)))) for x in means])
axes[1].plot(means,prob,color='#326782');axes[1].axhline(.5,ls='--',color='grey');axes[1].set(xlabel='更新门均值 μz',ylabel='更新概率 P(z > 0)',title='训练后 σz≈0.238 的概率示意');axes[1].grid(alpha=.2)
save(fig,'23_wait_weight.png')
s=(P/'manuscript.md').read_text(encoding='utf-8');(P/'manuscript_v6_archive.md').write_text(s,encoding='utf-8')
def before(anchor,block):
    global s
    assert anchor in s,anchor
    s=s.replace(anchor,block+'\n\n'+anchor,1)
# Place the genuine screenshot directly in the methods chapter, without duplicating it.
shot=next(x for x in s.splitlines() if x.startswith('![13_isaac_lab_current_window.png'))
s=s.replace(shot+'\n','',1)
before('### 7.1', '''本章以最终 V12 的保存配置、奖励函数源码和 model_399.pt 为依据，逐项说明“观测—网络—动作—奖励—更新”的实现。以下公式使用米、秒和弧度；为便于阅读，图中另标毫米和角度。公式算例只解释设计，不作为新增实验结果。

'''+shot+'''

上图把方法放回完整机器人场景：四条已保存评估轨迹分别驱动对应机械臂和球的显示。它是实际 Isaac Lab 窗口截图，采用已确认的姿态与接触几何；不是历史训练现场，也没有在此画面中重新求解动力学。训练时共有 256 个并行环境，窗口只展示四个场景用于理解结构与运动。
''')
before('### 7.3', '''### 7.2.1　输入张量和两个独立网络

单帧向量按源码顺序写成 oₜ = [pₓ,pᵧ,vₓ,vᵧ,δq₄,δq₅,q̇₄,q̇₅,u₄,u₅,0,1,g₄,g₅]，共 14 维。p、v 是托盘坐标下球的平面位置与速度，δq 是相对冻结参考的腕角，u 是已应用目标偏移，g 是记忆目标偏移。两个常数特征保留原接口，不表示额外传感器。经过观测延迟处理后，四帧历史展开为 sₜ∈R⁵⁶；无 RNN/LSTM，也没有配置运行观测标准化。

![21_network_exact.png|图 21　V12 检查点验证的演员—评论家结构。演员权重矩阵形状为 128×56、128×128、3×128；评论家为 128×56、128×128、1×128。两者参数独立。]

演员按 h₁=ELU(W₁s+b₁)、h₂=ELU(W₂h₁+b₂)、μ=W₃h₂+b₃ 前向计算。ELU(x)=x（x>0），否则为 exp(x)−1。评论家用另一套同形隐藏层输出标量 Vφ(s)，估计当前状态后的折扣收益。网络结构和状态字典吻合；“两层 128”指两个隐藏层，不包括输入和输出层。

训练动作分布为 πθ(a|s)=N(μθ(s),diag(σ²))，a=(a₄,a₅,z)。std_type=scalar 表示标准差直接参数化，不是三个动作共用一个数；检查点确实包含长度为 3 的标准差向量，约为 [0.0115,0.0105,0.2380]。它们是原始动作空间的标准差，不是角度误差。配置中的初始化标准差 0.7 也不能替代热启动后或训练结束时的实际值。

### 7.2.2　从概率输出到可执行腕目标

记更新指示 bₜ=1[zₜ>0]，候选目标 cₜ=(5π/180)·clip(aₜ,₁:₂,−1,1)，则 gₜ=bₜcₜ+(1−bₜ)gₜ₋₁。uₜ 由 gₜ 经下节的软限速得到，再由响应模型驱动实际关节。网络不能绕开既定 ±5° 目标偏移和 2°/s 发送速率上限。

训练时从三维高斯采样。当前实机推理以双腕均值作为 a₄、a₅，仅采样更新门 z。由高斯分布可得 P(bₜ=1|sₜ)=Φ(μz/σz)，Φ 为标准正态分布函数；因此门均值改变的是更新概率。门均值为零时更新概率为 1/2，不是“保持”；直接将均值阈值化会改变训练时行为分布。本文已观察到推理方式影响恢复表现，但没有据此宣称随机门必然优于其他部署方式。''')
anchor=next(x for x in s.splitlines() if x.startswith('![20_version_path.png'))
before(anchor, '''### 7.3.1　V12 的完整奖励函数

保存的 env.yaml 启用 10 个奖励项，settle 项为空。令 Rₜ 为乘时间步前的加权和，Isaac Lab 奖励管理器实际返回 rₜ=Δt·Rₜ，Δt=6×(1/120)=0.05 s。完整组合为：

Rₜ = 5C − 1.2B − 0.005A − 10L − T − 0.5F − 0.2U − 0.15H − 0.2G − 0.3Q。

其中每个大写符号表示下表的非负项；中心项 C 是正收益，其余为代价。系数取自 V12 保存配置，而不是从早期父类默认值推测。双腕均值记为 meanⱼ，j∈{4,5}；θ₂=2π/180 rad，ω=2π/180 rad/s。

|符号 / 源码项|实际定义|V12 权重|
|C / center|exp(−max(d−0.025,0)/0.04)，d=‖p‖|+5|
|B / speed|min{[max(‖v−v*‖−0.025,0)/0.07]²,16}|−1.2|
|A / action_rate|‖aₜ−aₜ₋₁‖²，包含原始双腕动作和门值|−0.005|
|L / lost|越界、低于底面或非有限球位的指示量|−10|
|T / command_effort|E·meanⱼ(|Δuⱼ|/(ωΔt))|−1|
|F / reversal|双腕有效目标增量发生反向的比例|−0.5|
|U / update|bₜ，即本步是否更新记忆目标|−0.2|
|H / gate_change|1[bₜ≠bₜ₋₁]，门状态是否改变|−0.15|
|G / goal_gap|E·min(meanⱼ|gⱼ−uⱼ|/θ₂,3)|−0.2|
|Q / physical_effort|E·meanⱼ(|q̇ⱼ|/ω)，实际仿真腕速度|−0.3|

表 11　完整奖励项与权重。表中公式是在一个控制步上计算；各项均再乘 Δt。命名 physical_effort 表示速度相关动作代价，不是电能或力矩功率。

细节影响复现：F 仅把单步目标增量绝对值超过 0.015° 的方向视为有效，与上次有效方向比较；小增量不会重置方向记忆。L 的源码条件是 max(|pₓ|,|pᵧ|)>0.115 m，或 pz<−0.025 m，或球位非有限，同时也触发回合终止。它是仿真几何终止判据，不是“离中心太远就失败”。在有限状态下，lost 单步加权贡献是 −10×0.05=−0.5，而不是 −10 的一次性额外罚分。

### 7.3.2　怎样引导回中和提前刹车

期望回中速度由 v* = −1.2p·min(1,0.07/max(1.2‖p‖,10⁻⁶)) 定义。它指向中心，远处的速率限制为 70 mm/s，越接近中心，期望速率越小。速度项 B 惩罚的是与这个向量的偏差，既关心快慢，也关心方向；因此远处完全不动并不是总能得到更好奖励。

![22_reward_shapes.png|图 22　由源码公式计算的中心收益、期望回中速率和速度误差代价。各图均为机制曲线，不是实验数据；奖励纵轴尚未乘 0.05 s 控制步长。]

中心项在 d≤25 mm 内等于 1，即加权贡献均为 +5，不再为额外靠近一两毫米增加收益。速度误差在 25 mm/s 内也不继续惩罚；这给小范围运动和低速恢复留出容差。需要注意，训练中心容差 25 mm 与评价距离阈值 30 mm 不是同一个数，训练速度误差容差与评价绝对球速 40 mm/s 也不是同一个量。

一维切片可说明刹车引导。球位于 x=+40 mm 时，v*ₓ=−48 mm/s；若正以 −48 mm/s 回中，速度代价为零。若此速度保持到 x=+5 mm，期望变成 −6 mm/s，误差为 42 mm/s，B=(17/70)²≈0.059，加权速度项约 −0.071。若到中心仍以 −75 mm/s 穿越，B=(50/70)²≈0.510，加权项约 −0.612。相比之下，中心低速运动的该项可为零。网络由未来收益差异受到提前减速的引导，但奖励函数没有直接计算最优制动距离，也不能保证学到正确制动时刻。

这些数字只比较速度子项，没有隐藏其他代价，也不把总奖励为正等同于动作最优。球向外运动时与 v* 的误差更大，持续偏离又使 C 下降；这两方面共同鼓励必要的动态恢复。非零初速度与 7—11 秒随机间隔的扰动，使策略反复遇到必须重新恢复的状态，而非只学习初始静止后的靠近。

### 7.3.3　怎样鼓励等待而不鼓励一直不动

经济性权重为 E(d,s)=0.15+0.85exp[−(d/0.045)²−(s/0.08)²]，s=‖v‖。它同时作用于发送行程 T、目标欠执行量 G 和物理速度 Q。中心且低速时 E 接近 1；远离或高速时逐渐降到 0.15，使恢复动作受到的经济性惩罚相对减轻。U、H、F 和 A 没有再乘 E，不能把全部动作惩罚都说成状态相关。

![23_wait_weight.png|图 23　左：经济性权重随位置与球速变化；右：使用检查点门标准差约 0.238 绘制的更新概率。两图由已核实公式生成，分别解释动作代价和随机更新门。]

在其他条件相同且没有收益改善时，一次更新贡献 −0.2×0.05=−0.01；若同时切换门状态，另加 −0.15×0.05=−0.0075。因此不必要的更新或门抖动会降低收益。若旧记忆目标已经有利，保持可避免 U，并可能降低后续发送和物理动作消耗；若球将要偏离，更新带来的后续中心与速度收益则可能超过这些代价。这种取舍在折扣累计收益上学习，不是在程序里预设“每隔几帧等待一次”。

例如 d=20 mm、s=20 mm/s 时 E≈0.805，而 d=80 mm、s=80 mm/s 时 E≈0.163。相同归一化行程在前者受到约 4.9 倍的经济性惩罚。这里是公式算例，不是经验拟合出的最佳倍率。G 则抑制长期保留很远、尚未执行完的目标；Q 检查电机是否仍在运动，弥补仅看门保持或发送目标的不足。即便如此，已有实机结果仍出现持续往返，说明这些激励尚未保证有效等待。

### 7.3.4　奖励如何通过 PPO 改变网络参数

策略优化的对象是期望折扣回报 J(θ)=E[Σₜγᵗrₜ]，γ=0.99。评论家提供 Vφ(s)，以 δₜ=rₜ+γVφ(sₜ₊₁)−Vφ(sₜ) 构造时序差分，再以 Âₜ=Σₗ(γλ)ˡδₜ₊ₗ 估计优势，λ=0.95；真正终止与时间截断由实现中的掩码和自举处理，不能跨回合直接累加。

令 ρₜ(θ)=πθ(aₜ|sₜ)/πold(aₜ|sₜ)，PPO 的截断目标为 Lclip=E[min(ρₜÂₜ,clip(ρₜ,0.8,1.2)Âₜ)]。训练最小化 −Lclip+1.0Lvalue−0.001H(π)，使用 Adam、初始学习率 0.0003、目标 KL 0.01 的自适应调整，梯度范数上限 1.0。每轮采样 32 步、256 个环境，再以 4 个小批次优化 5 遍。价值损失启用截断；本文用 Lvalue 表示该实现中的价值误差项。

门的正负阈值虽不可微，PPO 不需要穿过该阈值对物理环境求导。它使用采样动作的对数概率和优势调整策略：若某状态下保持旧目标后取得相对更高的回报，对应门动作的概率会受到增加的倾向；反之亦然。单次轨迹不能判定某一更新是因哪项奖励而发生，需通过受控消融验证。当前只有有限开发消融，故本文把以上称为设计机制，不将它写成每个行为的已证实因果解释。

奖励函数、网络参数和输入接口的复现来源为该次训练目录 params/env.yaml、params/agent.yaml、model_399.pt，以及 learned_wait.py、economical_recovery.py、soft_recovery.py 和 tensor_soft_slew.py。保存配置确认最终权重，函数源码解释项的含义，检查点确认实际张量形状与标准差；三者缺一不可。''')
# all captions and prose references follow document order
seq=[int(x) for x in re.findall(r'^!\[[^\n]*\|图 (\d+)',s,re.M)];mp={x:i+1 for i,x in enumerate(seq)}
s=re.sub(r'图 (\d+)',lambda m:'图 '+str(mp[int(m[1])]),s)
seq=[int(x) for x in re.findall(r'^表 (\d+)　',s,re.M)];mp={x:i+1 for i,x in enumerate(seq)}
s=re.sub(r'表 (\d+)',lambda m:'表 '+str(mp[int(m[1])]),s)
(P/'manuscript.md').write_text(s,encoding='utf-8')
b=P/'build_paper.py';t=b.read_text(encoding='utf-8-sig').replace('illustrated_v6','illustrated_v7').replace("'figures':20,'tables':10","'figures':23,'tables':11")
b.write_text(t,encoding='utf-8')
