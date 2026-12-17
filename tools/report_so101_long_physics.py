"""Compare old/new fitted response through actual physical PD; CPU only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'output/long_real_response_physics_20261216';out.mkdir(parents=True,exist_ok=True)
reports={name:json.loads((ROOT/f'logs/validation/long_response_physics_{name}.json').read_text()) for name in ('old','new')}
old,new=reports.values()
for key in ('source_sha256','pose_sha256','real_time_s','real_measured_offset_deg','initial_command_offset_deg','initial_measured_offset_deg','physics_dt'):
    if old[key]!=new[key]: raise AssertionError(f'Unpaired {key}')
t=np.array(new['real_time_s']);measured=np.array(new['real_measured_offset_deg'])
fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
lines=['# 长日志物理驱动响应验证','',
       '相同长日志、初始保持命令、首帧测量输出和机械臂参考。仅验证仿真，不涉及硬件。', '',
       '|关节|旧滤波RMSE|新滤波RMSE|旧物理RMSE|新物理RMSE|',
       '|---|---:|---:|---:|---:|']
for j,joint in enumerate(new['joints']):
    axes[j].plot(t,measured[:,j],color='black',label='Real measured')
    for name,r in reports.items():
        axes[j].plot(t,np.array(r['actual_at_real_times'])[:,j],label=f'{name} physical drive',lw=.8)
        axes[j].plot(t,np.array(r['buffer_at_real_times'])[:,j],label=f'{name} filter only',lw=.7,ls=':')
    axes[j].set(title=joint,ylabel='Reference-relative offset (deg)');axes[j].legend(ncol=3);axes[j].grid(alpha=.2)
    lines.append(f"|{joint}|{old['buffer_rmse_deg'][j]:.5f}°|{new['buffer_rmse_deg'][j]:.5f}°|{old['actual_rmse_deg'][j]:.5f}°|{new['actual_rmse_deg'][j]:.5f}°|")
axes[-1].set_xlabel('Seconds');fig.tight_layout();fig.savefig(out/'physical_response.png',dpi=150);plt.close(fig)
lines+=['',
        'J5 新参数在滤波器层面的改善经过下游物理 PD 后大幅缩小，不能把离线拟合误差改善直接当作仿真总响应改善。J4 全段结果更好不推翻时间留出退化的证据。训练应覆盖响应不确定性。', '',
        '时间对齐：每行实测先于该行写入。回放直接使用未移位指令，在其时间之后施加，延迟只由 ResponseFilter 实现。物理步长1/120秒。没有再人为加一个采样周期的延迟。采样边界最多仍存在一个物理步的离散误差。', '',
        '初始命令历史取手工检查的保持目标，相对目标参考为[1.84615,0.263736]°；play、滤波输出与物理腕角初态取首帧实测偏移。物理状态仅在初始化写入一次，之后由实际驱动响应。该快照不能重建未知的更早历史。已确认姿态文件未改；诊断初态的腕角偏移不写回参考参数。', '',
        '离线拟合在采样区间近似使用测量时刻目标，而本验证按120Hz积分，因此滤波RMSE不必与离线表逐位相等。物理级J5仅约0.0036°改善，不能声称可靠更优或已完全消除迟滞重复计算。', '',
        f"姿态SHA256：`{new['pose_sha256']}`。", '',
        '![物理响应对比](physical_response.png)']
(out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(out/'comparison.json').write_text(json.dumps({'paired':True,'old':old,'new':new},indent=2),encoding='utf-8')
print(out)
