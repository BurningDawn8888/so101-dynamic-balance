"""CPU-only robustness report; recorded first-episode frames, no smoothing."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
START = np.array([[0,0],[35,0],[5,40],[5,-40],[30,30],[30,-30],[55,0],[55,40]])

def crossings(values, band_mm=2.):
    """Schmitt crossings: switch only after reaching opposite +/-2 mm side."""
    side = 0
    count = 0
    for value in values:
        new = 1 if value >= band_mm else (-1 if value <= -band_mm else 0)
        if new:
            count += int(side != 0 and new != side)
            side = new
    return count

def analyze(path):
    summary = json.loads((path/'summary.json').read_text(encoding='utf-8-sig'))
    rows = [json.loads(line) for line in (path/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ts = np.array([r['time_s'] for r in rows])
    if len(ts) < 2 or np.any(np.diff(ts) <= 0):
        raise ValueError(f'{path}: timestamps need >=2 strictly increasing samples')
    p = np.array([r['ball_position_m'] for r in rows])*1000
    v = np.array([r['ball_velocity_m_s'] for r in rows])*1000
    alive = np.array([r['alive_first_episode'] for r in rows], dtype=bool)
    if p.shape[1] != summary['num_envs'] or alive.shape != p.shape[:2]:
        raise ValueError(f'{path}: scenario count or per-frame alive mask mismatch')
    if np.any(np.diff(alive.astype(int), axis=0) > 0):
        raise ValueError(f'{path}: first-episode alive mask becomes true after failure')
    failure = np.array(summary['first_failure_s'])
    # A failed step may already contain reset state; exclude it explicitly.
    valid = alive & ((failure[None,:] < 0) | (ts[:,None] < failure[None,:]-1e-9))
    joint = np.array([r['joint_deg'] for r in rows]) if all('joint_deg' in r for r in rows) else None
    target = np.array([r['joint_target_deg'] for r in rows]) if all('joint_target_deg' in r for r in rows) else None
    joint_velocity = np.array([r['joint_velocity_deg_s'] for r in rows]) if all('joint_velocity_deg_s' in r for r in rows) else None
    starts = np.array(summary.get('start_xy_mm', START.tolist()))
    result = []
    duration = float(summary['seconds'])
    for i in range(p.shape[1]):
        mask = valid[:,i]
        t,xy,vel = ts[mask],p[mask,i,:2],v[mask,i,:2]
        if not len(t):
            result.append({'scenario':i,'valid_samples':0,'failed':bool(failure[i]>=0),'final_sampled_stable':False})
            continue
        dist,speed = np.linalg.norm(xy,axis=1),np.linalg.norm(vel,axis=1)
        good = (dist<=10)&(speed<=15)
        # At control-rate logging each successful tick contributes control_dt,
        # exactly as the simulator's stable counter. Coarser logs are conservative.
        dt=float(summary['control_dt'])
        ticks=int(np.ceil(1./dt-1e-9))
        full_rate=len(t)>=ticks and np.allclose(np.diff(t[-ticks:]),dt,atol=1e-7)
        window_start = len(t)-ticks if full_rate else max(0,np.searchsorted(t,duration-1,side='right')-1)
        covered = full_rate or t[window_start]<=duration-1+1e-6
        final_ok = failure[i]<0 and t[-1]>=duration-1e-6 and covered and bool(good[window_start:].all())
        norm = np.linalg.norm(starts[i])
        projection = xy @ (starts[i]/norm) if norm>1e-6 else None
        m = {'scenario':i,'start_xy_mm':starts[i].tolist(),'valid_samples':len(t),
             'last_valid_time_s':float(t[-1]),'failed':bool(failure[i]>=0),'first_failure_s':float(failure[i]),
             'final_sampled_stable':bool(final_ok),'last_valid_xy_mm':xy[-1].tolist(),
             'last_valid_distance_mm':float(dist[-1]),'last_valid_speed_mm_s':float(speed[-1]),
             'position_rmse_mm':float(np.sqrt(np.mean(dist**2))),
             'radial_overshoot_mm':None if projection is None else max(0.,float(-projection.min())),
             'radial_crossings_hysteresis_2mm':None if projection is None else crossings(projection),
             'x_crossings_hysteresis_2mm':crossings(xy[:,0]),'y_crossings_hysteresis_2mm':crossings(xy[:,1])}
        reasons = [r.get('failure_reason',[None]*p.shape[1])[i] for r in rows if abs(r['time_s']-failure[i])<1e-6]
        m['first_failure_reason'] = reasons[0] if reasons else None
        m['dropped'] = bool('ball_lost' in reasons)
        m['final_official_stable'] = bool(summary['final_stable_one_second'][i]) if 'final_stable_one_second' in summary else None
        if joint is not None and target is not None:
            actual,command = joint[mask,i],target[mask,i]
            if actual.shape != command.shape: raise ValueError('Full joint target and actual shapes differ')
            m['joint_tracking_rmse_deg'] = np.sqrt(np.mean((actual-command)**2,axis=0)).tolist()
            m['joint_tracking_peak_error_deg'] = np.abs(actual-command).max(axis=0).tolist()
            m['joint_actual_peak_sampled_speed_deg_s'] = (np.abs(np.diff(actual,axis=0)/np.diff(t)[:,None]).max(axis=0)).tolist() if len(t)>1 else None
        if joint_velocity is not None:
            m['joint_logged_peak_velocity_deg_s'] = np.abs(joint_velocity[mask,i]).max(axis=0).tolist()
        result.append(m)
    return summary,result,(ts,p,v,valid,joint,target)

def plot_profile(out,name,data,names):
    ts,p,v,valid,joint,target = data
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for i,ax in enumerate(axes.flat):
        xy=p[valid[:,i],i,:2]
        ax.add_patch(plt.Rectangle((-85,-85),170,170,fill=False,color='gray'))
        ax.add_patch(plt.Circle((0,0),10,fill=False,color='green',ls=':'))
        if len(xy): ax.plot(xy[:,0],xy[:,1],'.-',ms=2,lw=.7);ax.plot(*xy[-1],'rx')
        ax.set(title=f'S{i}',xlabel='Tray X (mm)',ylabel='Tray Y (mm)',xlim=(-100,100),ylim=(-100,100),aspect='equal')
        ax.grid(alpha=.2)
    fig.suptitle(f'{name}: original recorded XY samples; first episode only')
    fig.tight_layout();fig.savefig(out/f'{name}_xy.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for i in range(8):
        mask=valid[:,i]
        axes[0].plot(ts[mask],np.linalg.norm(p[mask,i,:2],axis=1),label=f'S{i}',lw=.8)
        axes[1].plot(ts[mask],np.linalg.norm(v[mask,i,:2],axis=1),lw=.8)
    axes[0].axhline(10,color='black',ls=':');axes[1].axhline(15,color='black',ls=':')
    axes[0].set(ylabel='Distance (mm)',title=name);axes[1].set(ylabel='Speed (mm/s)',xlabel='Time (s)')
    axes[0].legend(ncol=8);fig.tight_layout();fig.savefig(out/f'{name}_response.png',dpi=140);plt.close(fig)
    if joint is not None and target is not None:
        fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
        for i,ax in enumerate(axes.flat):
            mask=valid[:,i]
            for j,color in [(names.index('wrist_flex'),'tab:blue'),(names.index('wrist_roll'),'tab:orange')]:
                ax.plot(ts[mask],joint[mask,i,j],color=color,label=f'J{j+1} actual',lw=.8)
                ax.plot(ts[mask],target[mask,i,j],color=color,ls='--',label=f'J{j+1} target',lw=.8)
            ax.set(title=f'S{i}',xlabel='Time (s)',ylabel='Joint angle (deg)');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7);fig.suptitle(f'{name}: original target/actual samples')
        fig.tight_layout();fig.savefig(out/f'{name}_joints.png',dpi=140);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='robustness timestamp directory containing profile directories')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();run=args.run.resolve();out=args.output or ROOT/'output'/run.name
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(p.parent for p in run.glob('*/summary.json') if (p.parent/'frames.jsonl').exists())
    if not paths: raise ValueError(f'No complete profile data in {run}')
    metrics={}; lines=['# SO101 稳健性敏感性评估','',
      '这是参数变化下的仿真敏感性测试，不是已辨识的实机模型，也不构成实机部署通过。各profile只有8个固定场景。',
      '只使用alive_first_episode为真且早于首次失败的原始帧；失败后自动重置数据排除。图表不平滑。RMSE为有效保存帧的二维中心距离均方根。',
      '稳定阈值：距离≤10 mm、盘面相对速度≤15 mm/s，末1秒连续满足。帧重建与控制频率summary分别列出。',
      '径向超调沿起点到中心方向计算；中心起点不定义。穿越用±2 mm施密特迟滞：跨至另一侧阈值才加1，不是简单数零点噪声。X/Y穿越不是“进入中心圆”次数。',
      '关节响应指标是同步目标/实际跟踪误差与采样差分速度，不把互相关猜测当作辨识延迟。失败轨迹RMSE时长较短，不能与完整20秒成功轨迹直接等价排名。','',
      '|Profile|summary末稳定率|保存帧末稳定数|首次失败/明确掉盘数|有效帧加权RMSE mm|','|---|---:|---:|---:|---:|']
    sections=[]
    for path in paths:
        summary,ms,data=analyze(path);name=path.name
        metrics[name]={'source':str(path),'summary':summary,'scenarios':ms}
        valid=[m for m in ms if m['valid_samples']]
        weighted=np.sqrt(sum(m['position_rmse_mm']**2*m['valid_samples'] for m in valid)/sum(m['valid_samples'] for m in valid)) if valid else float('nan')
        lines.append(f"|{name}|{summary.get('final_stable_one_second_fraction','missing')}|{sum(m['final_sampled_stable'] for m in ms)}/8|{sum(m['failed'] for m in ms)}/{sum(m.get('dropped',False) for m in ms)}|{weighted:.2f}|")
        sections += ['',f'## {name}','',f'来源：`{path}`。参数配置以summary/profile文件为准；首次失败是否属于掉盘必须依据termination定义。','',
          '|场景|有效帧|末稳定（帧）|首次失败s|末有效距离mm|RMSE mm|径向超调mm|径向穿越|X/Y穿越|',
          '|---|---:|---|---:|---:|---:|---:|---:|---|']
        for m in ms:
            if not m['valid_samples']:sections.append(f"|S{m['scenario']}|0|否|—|—|—|—|—|—|");continue
            def fmt(x):return '不定义' if x is None else f'{x:.2f}'
            sections.append(f"|S{m['scenario']}|{m['valid_samples']}|{'是' if m['final_sampled_stable'] else '否'}|{m['first_failure_s']:.2f}|{m['last_valid_distance_mm']:.2f}|{m['position_rmse_mm']:.2f}|{fmt(m['radial_overshoot_mm'])}|{m['radial_crossings_hysteresis_2mm']}|{m['x_crossings_hysteresis_2mm']}/{m['y_crossings_hysteresis_2mm']}|")
        sections += ['',f"配置：观测延迟有效 {summary.get('obs_delay_ms_effective')} ms；命令延迟有效 {summary.get('command_delay_ms_effective')} ms；死区参数 {summary.get('deadband_deg')}°；摩擦倍率 {summary.get('friction_scale')}。这些是敏感性假设，不是实测真值。"]
        sections += ['', f"运行summary：最大目标变化率 {summary.get('max_command_slew_deg_s',float('nan')):.3f}°/s；最大实际关节速度 {summary.get('max_actual_joint_speed_deg_s',float('nan')):.3f}°/s。目标限速不是实际速度上界；summary峰值未按首回合筛选，若发生失败须与首回合采样差分指标区分。"]
        if data[-1] is not None:
            names=summary['joint_names']
            sections += ['', '|关节|8场景最大跟踪RMSE °|最大瞬时跟踪误差 °|','|---|---:|---:|']
            for j,jname in enumerate(names):
                errors=[m for m in ms if 'joint_tracking_rmse_deg' in m]
                sections.append(f"|{jname}|{max(m['joint_tracking_rmse_deg'][j] for m in errors):.4f}|{max(m['joint_tracking_peak_error_deg'][j] for m in errors):.4f}|")
            velocity_rows=[m for m in ms if 'joint_logged_peak_velocity_deg_s' in m]
            if velocity_rows:
                sections += ['', '|关节|首回合日志实际速度峰值 °/s|','|---|---:|']
                for j,jname in enumerate(names):
                    sections.append(f"|{jname}|{max(m['joint_logged_peak_velocity_deg_s'][j] for m in velocity_rows):.4f}|")
        plot_profile(out,name,data,summary.get('joint_names',[]))
        sections += ['',f'![{name} XY]({name}_xy.png)','',f'![{name} response]({name}_response.png)']
        if data[-1] is not None: sections += ['',f'![{name} joints]({name}_joints.png)']
        else:sections += ['','未记录完整关节目标，无法计算同步跟踪误差。']
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (out/'REPORT.md').write_text('\n'.join(lines+sections)+'\n',encoding='utf-8')
    print(out/'REPORT.md')

if __name__=='__main__':main()
