from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(__file__).parent
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':12,'axes.unicode_minus':False})
def save(fig,name):
    fig.savefig(P/'figures'/name,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
def box(ax,x,y,text):
    ax.text(x,y,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',fc='#e6eef3',ec='#537c96'),fontsize=12)
def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#537c96',lw=1.6))
fig,ax=plt.subplots(figsize=(10,4));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
for x,y,t in [(.16,.75,'并行仿真环境\n球、机械臂、延迟与摩擦'),(.5,.75,'策略网络（演员）\n根据历史观测输出动作'),(.84,.75,'执行与反馈\n目标整形、运动、奖励'),(.84,.25,'轨迹批次\n观测、动作、奖励、价值'),(.5,.25,'PPO 参数更新\n优势估计与受限策略更新'),(.16,.25,'更新后的策略\n再次采样与独立评估')]:box(ax,x,y,t)
for a,b in [((.29,.75),(.37,.75)),((.64,.75),(.73,.75)),((.84,.61),(.84,.39)),((.72,.25),(.63,.25)),((.36,.25),(.29,.25)),((.16,.39),(.16,.61))]:arrow(ax,a,b)
save(fig,'17_ppo_loop.png')
fig,ax=plt.subplots(figsize=(10,4.7));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
for x,y,t in [(.16,.8,'4 帧历史观测\n每帧 14 维，共 56 维'),(.50,.8,'策略网络\n128 → 128，ELU'),(.84,.8,'候选双腕目标\n与更新门 z'),(.29,.40,'z > 0：更新\ng ← 候选目标'),(.72,.40,'z ≤ 0：保持\ng ← 上一步记忆目标'),(.5,.10,'记忆目标 g → 软限速 → 发送目标 u → 电机响应')]:box(ax,x,y,t)
for a,b in [((.29,.8),(.39,.8)),((.61,.8),(.74,.8)),((.84,.66),(.72,.53)),((.77,.66),(.33,.53)),((.29,.27),(.39,.17)),((.72,.27),(.61,.17))]:arrow(ax,a,b)
save(fig,'18_memory_gate.png')
fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
e=np.linspace(-2,2,500);dt=.05;omega=2.;eps=.5
soft=np.sign(e)*np.minimum(abs(e),omega*dt*np.tanh(abs(e)/eps));hard=np.sign(e)*np.minimum(abs(e),omega*dt)
axes[0].plot(e,hard,label='普通限速',color='#ad8554',ls='--');axes[0].plot(e,soft,label='V12 软限速',color='#326782');axes[0].set(xlabel='记忆目标与发送目标之差 e（°）',ylabel='单步目标增量 Δu（°）',title='公式曲线：Δt = 0.05 s');axes[0].legend()
t=np.arange(0,2.05,dt);u1=[0.];u2=[0.]
for _ in t[1:]:
    err=1-u1[-1];u1.append(u1[-1]+np.sign(err)*min(abs(err),omega*dt))
    err=1-u2[-1];u2.append(u2[-1]+np.sign(err)*min(abs(err),omega*dt*np.tanh(abs(err)/eps)))
axes[1].plot(t,u1,'--',color='#ad8554',label='普通限速');axes[1].plot(t,u2,color='#326782',label='V12 软限速');axes[1].axhline(1,color='grey',lw=.7);axes[1].set(xlabel='时间（s）',ylabel='发送目标（°）',title='示意：固定 1° 目标的发送过程');axes[1].legend()
for ax in axes:ax.grid(alpha=.2)
save(fig,'19_soft_slew.png')
fig,ax=plt.subplots(figsize=(10,5.2));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
steps=[('V2—V5','响应拟合、制动与课程','新条件改善，旧条件可能退化'),('V6—V7','非零初速度与重复扰动','恢复仍伴随频繁动作'),('V8—V9','更新门与目标记忆','等待语义、推理采样影响结果'),('V10—V11','恢复优先 → 动作经济性','少换向不等于少物理运动'),('V12','软限速 + 物理动作代价','名义改善，压力与实机仍有限')]
for i,(v,change,result) in enumerate(steps):
    y=.9-i*.18
    ax.text(.1,y,v,ha='center',va='center',color='#326782',weight='bold');ax.text(.43,y,change,ha='center',va='center',fontsize=12);ax.text(.81,y,result,ha='center',va='center',fontsize=11)
    ax.axhline(y-.075,xmin=.03,xmax=.99,lw=.7,color='#d7e1e8')
    if i<4:arrow(ax,(.1,y-.04),(.1,y-.13))
save(fig,'20_version_path.png')
s=(P/'manuscript.md').read_text(encoding='utf-8');(P/'manuscript_v5_archive.md').write_text(s,encoding='utf-8')
def before(anchor,block):
    global s
    assert anchor in s
    s=s.replace(anchor,block+'\n\n'+anchor,1)
before('### 7.2', '''![17_ppo_loop.png|图 17　PPO 学习闭环示意。并行环境产生轨迹，训练器根据奖励和价值估计更新策略，再重新采样。图示为本项目训练机制说明，不是实验曲线。]

这里真正被学习的是从历史观测到动作分布的映射。演员网络决定候选腕目标与更新门，评论家估计未来累计收益，帮助判断某次动作相对预期是否更有利。训练器并没有给每个初态指定一条“正确轨迹”；策略通过尝试动作、观察球运动并累积奖励，逐步改变输出。部署时使用训练好的演员推理，实机测试过程并未在线更新网络参数。

从一次采样看，球位和速度进入观测，策略给出动作，动作经过记忆与限速环节，随后执行器和球运动产生下一帧观测及奖励。训练中保存的动作与其概率用于 PPO 更新，价值估计用于构造优势。PPO 限制的是策略更新幅度，不能保证每个新版本一定更好，也不能代替部署时的速度与行程限制。

本项目中“刹车”并不是单独输出的一条标签。网络仍输出腕目标；若提前改变托盘运动能够降低后续球速、减小超调并获得更高累计收益，这种行为才可能被强化。等待同样不是预设某个位置必须停几秒，而是通过更新门保留旧目标。最终是否学会了合适时机，需要从扰动恢复、连续球速及实际动作量共同判断。

|学习要素|本项目中的作用|需要避免的误读|
|历史观测|提供球运动、腕状态、目标及记忆信息|有限历史不能完全观测迟滞内部状态|
|动作输出|候选双腕目标和是否更新记忆目标|不直接输出球轨迹，也没有独立刹车按钮|
|奖励反馈|兼顾中心、速度、恢复及动作消耗|高奖励不自动等于实机动态平衡|
|价值估计|帮助比较动作带来的后续收益|不是未来运动的精确物理预测|
|开发评估|在固定扰动条件下比较版本|不能只看训练奖励选最终策略|

表 10　强化学习要素与实验任务的对应。这里解释已使用的方法，不提出新的 PPO 算法。''')
before('这个设计经历了失败。', '''![18_memory_gate.png|图 18　历史观测、策略网络与目标记忆的关系。V12 推理使用双腕目标均值并采样更新门；图中正负门值只决定是否覆盖记忆目标，不直接停止电机。]

例如，上一时刻记忆目标为正向 2°，限速后的发送目标只推进到正向 0.5°。此时网络选择保持，记忆仍为 2°，限速器下一步仍可能把发送目标推进到更大的正角度。这个例子只用于说明变量关系，不是实机测量。若“等待”没有把记忆目标作为观测提供给网络，同样的球位和腕角可能对应不同尚未执行完的目标，策略便难以判断接下来会发生什么。

因此，四帧历史和显式记忆解决的是部分状态信息问题。它们不能完整还原摩擦、间隙或相机时延。控制频率发生变化时，四帧覆盖的真实时间也会变化，这正是后文比较仿真与实机时序的原因。''')
before('|阶段|主要改变|', '''![19_soft_slew.png|图 19　软限速公式的数值示意。左图比较单步增量，右图给出固定 1° 记忆目标下的发送过程；采用 20 Hz、2°/s 和 ε=0.5°。曲线由公式计算，不是电机反馈或球轨迹。]

左图可见，两种执行器都限制每步最大目标变化，但软限速在目标误差较小时逐渐缩小增量。右图说明发送目标靠近终值的过程更平缓。这里没有模拟电机迟滞，不能将曲线视为实际关节响应；也不能仅凭曲线平滑就断言超调一定减少。其作用必须通过保留同一策略、只改变执行链的消融，以及重新训练后的评价来区分。

![20_version_path.png|图 20　版本演进中的“改变—反馈”关系。每一行对应一个问题阶段，右列保留未解决的限制；箭头表示开发顺序，不表示恢复率单调提高。]

版本演进的主线是逐步纠正过强假设：先纠正理想执行器，再让任务包含真实的运动与扰动，然后明确等待的语义，最后同时关注软件目标和物理动作。V11 提高保持比例却增加关节行程，推动 V12 把动作消耗放到实际运动层面。这条链路解释为何不能把后续版本简单描述为“网络更聪明”：执行模型、观测契约和执行规则也在变化。

以下表格与演进图配合阅读：图用于掌握问题之间的关系，表格保留各阶段具体修改和证据边界。''')
# Renumber figures and tables in reading order, including prose references.
seq=[int(x) for x in re.findall(r'^!\[[^\n]*\|图 (\d+)',s,re.M)]
mapping={x:i+1 for i,x in enumerate(seq)}
s=re.sub(r'图 (\d+)',lambda m:'图 '+str(mapping[int(m[1])]),s)
seq=[int(x) for x in re.findall(r'^表 (\d+)　',s,re.M)];mapping={x:i+1 for i,x in enumerate(seq)}
s=re.sub(r'表 (\d+)',lambda m:'表 '+str(mapping[int(m[1])]),s)
(P/'manuscript.md').write_text(s,encoding='utf-8')
b=P/'build_paper.py';t=b.read_text(encoding='utf-8-sig').replace('illustrated_v5','illustrated_v6').replace("'figures':16,'tables':9","'figures':20,'tables':10")
b.write_text(t,encoding='utf-8')
