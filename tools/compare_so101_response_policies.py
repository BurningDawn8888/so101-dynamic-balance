"""CPU-only paired comparison of robustness logs; no simulator imports."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_so101_robustness import analyze

PROFILES=('ideal','nominal','response_low','response_high','combined')
PAIRED_FIELDS=('seed','num_envs','seconds','control_dt','physics_dt',
    'obs_delay_ms_effective','command_delay_ms_effective','deadband_deg','friction_scale',
    'response_enabled','response_scale','response_fit_sha256','response_parameters')


def read_first(path):
    with (path/'frames.jsonl').open(encoding='utf-8-sig') as f:
        return json.loads(next(line for line in f if line.strip()))


def checks(base,candidate,br,cr):
    out={key:base.get(key) is not None and base.get(key)==candidate.get(key) for key in PAIRED_FIELDS}
    out['duration_20s']=base.get('seconds')==20 and candidate.get('seconds')==20
    # These are pre-action truth observations, unlike first post-step ball pose.
    # Verify both initial position and velocity for each environment in order.
    if 'raw_observation' in br and 'raw_observation' in cr:
        b=np.asarray(br['raw_observation']);c=np.asarray(cr['raw_observation'])
        out['initial_xy_velocity']=b.shape==c.shape and np.allclose(b[:,:4],c[:,:4],rtol=0,atol=1e-6)
        out['initial_observation_time']=br.get('observation_time_s')==cr.get('observation_time_s')
    else: out['initial_xy_velocity']=False
    for asset in ('robot','ball'):
        bv=np.asarray(base.get('materials',{}).get(asset,[]));cv=np.asarray(candidate.get('materials',{}).get(asset,[]))
        out[f'{asset}_material_readback']=bool(bv.size and bv.shape==cv.shape and np.allclose(bv,cv,rtol=0,atol=1e-7))
    return {key:bool(value) for key,value in out.items()}


def reduce_run(summary,ms,data):
    ts,p,v,valid,_,_=data
    rows=[]
    for m in ms:
        i=m['scenario'];row=dict(m)
        full=not m['failed'] and m.get('last_valid_time_s',-1)>=20-1e-6
        mask=valid[:,i]
        full &= bool(mask.all() and np.isclose(ts[0],summary['control_dt']) and np.allclose(np.diff(ts),summary['control_dt'],atol=1e-7))
        row['full_20s']=bool(full)
        row['rmse_20s_mm']=m.get('position_rmse_mm') if full else None
        row['final_20s_distance_mm']=m.get('last_valid_distance_mm') if full else None
        row['final_20s_speed_mm_s']=m.get('last_valid_speed_mm_s') if full else None
        rows.append(row)
    def mean(key):
        a=[m[key] for m in rows if m.get(key) is not None]
        return float(np.mean(a)) if a else None
    stable=summary.get('final_stable_one_second')
    return {'checkpoint':summary.get('checkpoint'),'checkpoint_sha256':summary.get('checkpoint_sha256'),
        'final_stable_count':sum(stable) if stable is not None else None,
        'sampled_final_stable_count':sum(m['final_sampled_stable'] for m in rows),
        'failed_count':sum(m['failed'] for m in rows),'confirmed_ball_lost_count':sum(m.get('dropped',False) for m in rows),
        'complete_20s_count':sum(m['full_20s'] for m in rows),
        'rmse_20s_mm':mean('rmse_20s_mm'),'final_distance_mm':mean('final_20s_distance_mm'),
        'final_speed_mm_s':mean('final_20s_speed_mm_s'),'mean_radial_overshoot_mm':mean('radial_overshoot_mm'),
        'scenarios':rows}


def fmt(value): return '不可用' if value is None else f'{value:.2f}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    missing=[str(root/profile/file) for root in (args.baseline,args.candidate) for profile in PROFILES
             for file in ('summary.json','frames.jsonl') if not (root/profile/file).exists()]
    if missing:
        (args.output/'comparison_status.json').write_text(json.dumps({'status':'waiting_for_complete_logs','missing':missing},indent=2),encoding='utf-8')
        print('候选或基线记录尚未齐全；未生成对比结论。缺失文件列表见 comparison_status.json。')
        return 2
    results={}
    for profile in PROFILES:
        bp=args.baseline/profile;cp=args.candidate/profile
        bs,bm,bd=analyze(bp);cs,cm,cd=analyze(cp)
        pair=checks(bs,cs,read_first(bp),read_first(cp))
        b=reduce_run(bs,bm,bd);c=reduce_run(cs,cm,cd)
        common=[i for i in range(8) if b['scenarios'][i]['full_20s'] and c['scenarios'][i]['full_20s']]
        results[profile]={'paired_checks':pair,'paired_conditions_pass':all(pair.values()),
            'baseline':b,'candidate':c,'common_complete_scene_ids':common,
            'common_complete_rmse_delta_mm':float(np.mean([c['scenarios'][i]['rmse_20s_mm']-b['scenarios'][i]['rmse_20s_mm'] for i in common])) if common else None}
    valid=all(r['paired_conditions_pass'] for r in results.values())
    (args.output/'comparison.json').write_text(json.dumps({'paired_conditions_pass':valid,'profiles':results},indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# 两版策略的配对仿真稳健性比较','',
        f'基线：`{args.baseline.resolve()}`；候选：`{args.candidate.resolve()}`。',
        '各profile使用相同8个固定场景，不把5×8重复场景当作40个独立样本。受扰动仿真改善不等于实机通过。',
        f'共同条件核验：{"通过" if valid else "未通过；不得将不匹配行作为公平提升结论"}。核验种子、起始真实xy/速度、时刻、控制/物理步长、评估时长、扰动参数和材质回读；细项见JSON。',
        '末稳定为20 Hz summary的末1秒连续距离≤10mm且速度≤15mm/s。失败后重置帧排除。20秒RMSE只对完整20秒首回合计算；失败场景记不可用，不拿短轨迹伪装20秒结果。整组均值若完整数不同有幸存者偏差，优先比较失败数及同一完整场景的配对差。',
        '末距离/末速度同样仅为完整20秒场景均值。径向超调使用原始有效帧沿初始位置方向的反向投影，中心起点不定义；失败时仅反映失败前窗口。它不是所有振荡或碰撞的充分指标。','',
        '|Profile|配对|策略|末稳定/8|首次失败/明确掉盘|完整20秒/8|20秒RMSE mm|末距离mm|末速mm/s|径向超调均值mm|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for profile,r in results.items():
        for label in ('baseline','candidate'):
            m=r[label];lines.append(f"|{profile}|{'是' if r['paired_conditions_pass'] else '否'}|{label}|{m['final_stable_count']}|{m['failed_count']}/{m['confirmed_ball_lost_count']}|{m['complete_20s_count']}|{fmt(m['rmse_20s_mm'])}|{fmt(m['final_distance_mm'])}|{fmt(m['final_speed_mm_s'])}|{fmt(m['mean_radial_overshoot_mm'])}|")
    lines+=['','## 按profile的变化','']
    for profile,r in results.items():
        b=r['baseline'];c=r['candidate'];bad=[k for k,v in r['paired_checks'].items() if not v]
        lines.append(f"- {profile}：末稳定 {b['final_stable_count']}→{c['final_stable_count']}/8，失败 {b['failed_count']}→{c['failed_count']}；共同完整场景 {r['common_complete_scene_ids']} 的平均RMSE差（候选−基线）{fmt(r['common_complete_rmse_delta_mm'])} mm。"+(f' 条件不匹配：{bad}。' if bad else ''))
    lines+=['','## 每场景末状态与超调','','数值为“基线→候选”；失败后的20秒末指标不填补。','',
        '|Profile/场景|20秒RMSE mm|末距离mm|末速mm/s|径向超调mm|','|---|---:|---:|---:|---:|']
    for profile,r in results.items():
        for b,c in zip(r['baseline']['scenarios'],r['candidate']['scenarios']):
            values=[f"{fmt(b.get(key))}→{fmt(c.get(key))}" for key in ('rmse_20s_mm','final_20s_distance_mm','final_20s_speed_mm_s','radial_overshoot_mm')]
            lines.append(f"|{profile}/S{b['scenario']}|"+'|'.join(values)+'|')
    lines+=['','![配对比较总图](comparison.png)','','本报告不推断真实舵机死区、曝光延迟或纸板摩擦系数。还需多种子、未见起点、初速度及独立硬件验证。']
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(16,8));x=np.arange(len(PROFILES))
    fields=[('final_stable_count','Final stable / 8'),('failed_count','First episode failures / 8'),
        ('rmse_20s_mm','Full-episode RMSE (mm)'),('final_distance_mm','Final distance (mm)'),
        ('final_speed_mm_s','Final speed (mm/s)'),('mean_radial_overshoot_mm','Radial overshoot (mm)')]
    for ax,(field,title) in zip(axes.flat,fields):
        for shift,label,color in [(-.18,'baseline','#888888'),(.18,'candidate','#0066cc')]:
            values=[results[p][label][field] for p in PROFILES]
            ax.bar(x+shift,[np.nan if v is None else v for v in values],width=.36,label=label,color=color)
        ax.set_xticks(x,PROFILES,rotation=40,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0,0].legend();fig.suptitle('Paired simulation sensitivity: 8 fixed scenarios/profile | Not real-robot qualification'+(' | CONDITION MISMATCH' if not valid else ''))
    fig.tight_layout();fig.savefig(args.output/'comparison.png',dpi=160);plt.close(fig)
    (args.output/'comparison_status.json').write_text(json.dumps({'status':'complete','paired_conditions_pass':valid},indent=2),encoding='utf-8')
    print('Saved',args.output,'paired conditions:',valid)
    return 0 if valid else 3


if __name__=='__main__': raise SystemExit(main())
