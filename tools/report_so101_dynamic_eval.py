"""CPU-only descriptive comparison of eight fixed, logged simulation scenarios."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/dynamic_eval_20261216';OUT.mkdir(parents=True,exist_ok=True)
RUNS={'hold':ROOT/'logs/validation/dynamic_hold_20261216_105755',
      'policy':ROOT/'logs/validation/dynamic_policy_20261216_111243'}
START=np.array([[0,0],[35,0],[5,40],[5,-40],[30,30],[30,-30],[55,0],[55,40]])
data={};metrics={}
for name,path in RUNS.items():
    rows=[json.loads(line) for line in (path/'frames.jsonl').read_text().splitlines()]
    summary=json.loads((path/'summary.json').read_text())
    ts=np.array([r['time_s'] for r in rows]);p=np.array([r['ball_position_m'] for r in rows])*1000
    v=np.array([r['ball_velocity_m_s'] for r in rows])*1000
    distance=np.linalg.norm(p[:,:,:2],axis=-1);speed=np.linalg.norm(v[:,:,:2],axis=-1)
    good=(distance<=10)&(speed<=15)
    data[name]=(ts,p,v,distance,speed,summary)
    result=[]
    for i in range(8):
        spans=[];begin=None
        for k,ok in enumerate(good[:,i]):
            if ok and begin is None: begin=k
            if begin is not None and (not ok or k==len(ts)-1):
                end=k if ok else k-1
                if ts[end]-ts[begin]>=1-1e-8: spans.append((float(ts[begin]),float(ts[end])))
                begin=None
        direction=START[i]/np.linalg.norm(START[i]) if np.linalg.norm(START[i]) else None
        overshoot=None if direction is None else max(0.,float(-(p[:,i,:2]@direction).min()))
        result.append({'scenario':i,'start_xy_mm':START[i].tolist(),'final_xy_mm':p[-1,i,:2].tolist(),
            'final_distance_mm':float(distance[-1,i]),'final_speed_mm_s':float(speed[-1,i]),
            'sampled_stable_spans_s':spans,'final_sampled_one_second_stable':bool(good[ts>=ts[-1]-1,i].all()),
            'signed_radial_overshoot_mm':overshoot,'max_distance_mm':float(distance[:,i].max()),
            'rim_proximity_proxy':bool((np.abs(p[:,i,:2]).max(axis=-1)>=63).any())})
    metrics[name]=result
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
fig,axes=plt.subplots(2,4,figsize=(13,7),sharex=True,sharey=True)
for i,ax in enumerate(axes.flat):
    ax.add_patch(plt.Rectangle((-85,-85),170,170,fill=False,color='gray'))
    ax.add_patch(plt.Circle((0,0),10,fill=False,color='green',linestyle=':'))
    for name,color in [('hold','#999999'),('policy','#0066cc')]:
        p=data[name][1];ax.plot(p[:,i,0],p[:,i,1],color=color,label=name)
        ax.plot(*p[-1,i,:2],marker='x',color=color)
    ax.plot(*START[i],'ko',ms=3);ax.set_title(f'S{i}: start {tuple(map(int,START[i]))} mm')
    ax.set_aspect('equal');ax.set_xlim(-90,90);ax.set_ylim(-90,90);ax.grid(alpha=.2)
    ax.set_xlabel('Tray local X (mm)');ax.set_ylabel('Tray local Y (mm)')
axes[0,0].legend();fig.suptitle('Eight fixed scenarios | policy vs zero wrist offset | 20 seconds')
fig.tight_layout();fig.savefig(OUT/'trajectories.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
for col,name in enumerate(('hold','policy')):
    ts,p,v,d,s,summary=data[name]
    for i in range(8):
        axes[0,col].plot(ts,d[:,i],label=f'S{i}');axes[1,col].plot(ts,s[:,i])
    axes[0,col].axhline(10,color='black',ls=':');axes[1,col].axhline(15,color='black',ls=':')
    axes[0,col].set_title(name);axes[0,col].set_ylabel('Centre distance (mm)')
    axes[1,col].set_ylabel('Local planar speed (mm/s)');axes[1,col].set_xlabel('Time (s)')
    for ax in axes[:,col]: ax.grid(alpha=.2)
axes[0,1].legend(ncol=4);fig.tight_layout();fig.savefig(OUT/'distance_speed.png',dpi=160);plt.close(fig)
lines=['# 双腕动态回中：300迭代策略评估（2026-12-16）','',
'结论：在同一仿真基准、同一组8个固定出生点、20秒回合内，策略8/8最终连续稳定至少1秒；零腕偏移保持基线为0/8。两者均未掉球。这里的8个场景不是大样本统计，也不代表实机或随机扰动验收。','',
'稳定定义：球心距盘中心≤10 mm，盘面相对速度≤15 mm/s，连续≥1秒。官方summary按20 Hz计数；下表区间和超调由约10 Hz保存帧重建，时间精度较低。没有失败/自动重置，因此此次轨迹未受后续回合混入影响。','',
'## 训练与来源','',
'- 新训练：300迭代，1,228,800步，368.54秒；末次mean reward 93.57、mean episode length 400、action std 0.04。这些是训练统计，不能代替独立评估。',
'- 策略：`logs/rsl_rl/so101_dynamic_balance_v1/2026-12-16_10-59-39_accepted_pose_contact_v1/model_299.pt`。',
'- 训练日志：`logs/validation/dynamic_training_console.txt`。']
for name,path in RUNS.items():lines.append(f'- {name}：`{path.relative_to(ROOT).as_posix()}/summary.json` 与 `frames.jsonl`。')
lines+=['','## 每场景结果','','|场景/起点mm|模式|末位置xy mm|末距离mm|末速度mm/s|曾稳定≥1秒（采样）|末1秒稳定（采样）|径向超调mm|近框代理|','|---|---|---|---:|---:|---|---|---:|---|']
for i in range(8):
    for name in ('hold','policy'):
        m=metrics[name][i];xy=m['final_xy_mm'];over=m['signed_radial_overshoot_mm']
        lines.append(f"|S{i} {tuple(map(int,START[i]))}|{name}|({xy[0]:.2f}, {xy[1]:.2f})|{m['final_distance_mm']:.2f}|{m['final_speed_mm_s']:.2f}|{'是' if m['sampled_stable_spans_s'] else '否'}|{'是' if m['final_sampled_one_second_stable'] else '否'}|{'不定义' if over is None else f'{over:.2f}'}|{'有' if m['rim_proximity_proxy'] else '无'}|")
lines+=['','## 动作、局限与下一步','',
'策略最大腕目标偏移1.300°，最大目标变化率2.000°/s，最大实际关节速度2.067°/s。保持基线最大实际速度0.659°/s。命令限幅检查均通过；目标限速并非实际速度的严格上界。',
'径向超调定义为沿初始中心连线越过原点后的最大反向投影；它不是轨迹最大偏离，也不判断每次振荡。起点在中心的S0不定义该指标。',
'“近框代理”仅检查保存帧是否出现 max(|x|,|y|)≥63 mm，粗略计入20 mm球半径及框内缘。日志没有接触力/接触事件，不能把代理标志说成真实触框；约10 Hz采样也可能漏掉瞬时事件。夹爪接触同样不能由此表判断。',
'本轮固定理想观测、固定摩擦/恢复系数、零初始球速度、无观测延迟或外力。出生点集中于已校核自由区域；五个训练起点附近出现在评估中，两个边缘点和中心补充覆盖，不能声称完整泛化。下一步先查看静态基准下的策略回放，再按独立种子、未见位置、初速度和延迟扩展评估；实机接入仍需另行验收。','',
'![XY trajectories](../../output/dynamic_eval_20261216/trajectories.png)','',
'![Distance and speed](../../output/dynamic_eval_20261216/distance_speed.png)','',
'可复现：`python tools/report_so101_dynamic_eval.py`；数值明细 `output/dynamic_eval_20261216/metrics.json`。']
(ROOT/'docs/so101_ab/EVAL_20261216.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({name:{'final_distance_mm':[round(m['final_distance_mm'],2) for m in ms],
    'final_speed_mm_s':[round(m['final_speed_mm_s'],2) for m in ms]} for name,ms in metrics.items()},indent=2))
