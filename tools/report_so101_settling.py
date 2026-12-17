"""CPU-only nominal settling diagnosis; geometric proximity is not contact proof."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from report_so101_robustness import analyze

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    if not (path/'frames.jsonl').exists():
        path = path/'nominal'
    summary, metrics, data = analyze(path)
    ts, positions, velocities, valid, _, _ = data
    for i, row in enumerate(metrics):
        mask = valid[:, i]
        tail = mask & (ts > float(summary['seconds'])-5)
        xy = positions[mask, i, :2]
        # Small neighborhood around a previously probed collision point. This
        # is deliberately NOT a reconstructed contact surface or safety zone.
        near = np.linalg.norm(xy-np.array([-8., 0.]), axis=1) <= 5.
        row['finger_probe_neighborhood_fraction'] = float(near.mean()) if len(near) else None
        row['finger_probe_neighborhood_seconds'] = float(near.sum()*summary['control_dt'])
        complete = bool(mask.all() and ts[-1] >= summary['seconds']-1e-6)
        row['complete_episode'] = complete
        row['last5_mean_xy_mm'] = positions[tail,i,:2].mean(0).tolist() if complete and tail.any() else None
        row['last5_std_xy_mm'] = positions[tail,i,:2].std(0).tolist() if complete and tail.any() else None
        row['last5_slow_offcenter_fraction'] = float(((np.linalg.norm(positions[tail,i,:2],axis=1)>10)&(np.linalg.norm(velocities[tail,i,:2],axis=1)<=15)).mean()) if complete and tail.any() else None
    return summary, metrics

def main():
    p=argparse.ArgumentParser()
    for name in ('baseline','candidate','output'): p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    bs,b=read(args.baseline);cs,c=read(args.candidate)
    hashes=[]
    for entry in json.loads((ROOT/'docs/so101_ab/accepted_static_20261216/source_hashes.json').read_text()):
        file=ROOT/entry['path']; actual=hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else None
        hashes.append(dict(entry,actual_sha256=actual,matches=actual is not None and actual.lower()==entry['sha256'].lower()))
    result={'baseline':str(args.baseline),'candidate':str(args.candidate),
            'scope':'Nominal first-episode recorded samples. Finger metric: within 5 mm of tray-local (-8,0) mm, geometric proximity only, NOT contact proof. Failed/reset samples excluded.',
            'pose_hashes':hashes,'pose_hashes_match':all(h['matches'] for h in hashes),
            'baseline_checkpoint':bs['checkpoint'],'candidate_checkpoint':cs['checkpoint'],
            'baseline_metrics':b,'candidate_metrics':c}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'settling.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    def number(x): return '—' if x is None else f'{x:.2f}'
    lines=['# 中心外停留与超调诊断','',result['scope'],'',
           f"已确认姿态文件哈希：{'全部一致' if result['pose_hashes_match'] else '存在不一致，请核查'}。这里只核对清单文件，不代表逐帧姿态被锁定。",'',
           '末段稳定：末1秒连续距离≤10 mm且速度≤15 mm/s。慢速中心外比例：末5秒距离>10 mm且速度≤15 mm/s的采样比例；失败回合不填。径向超调是沿初始位置方向的反向投影，中心起点无定义。','',
           '|场景|末段稳定 旧→新|末距离 mm|末速 mm/s|径向超调 mm|末5秒慢速中心外比例|探针邻域秒数|',
           '|---|---|---|---|---|---|---|']
    for old,new in zip(b,c):
        vals=[]
        for key in ('last_valid_distance_mm','last_valid_speed_mm_s','radial_overshoot_mm','last5_slow_offcenter_fraction','finger_probe_neighborhood_seconds'):
            vals.append(number(old.get(key))+'→'+number(new.get(key)))
        lines.append(f"|S{new['scenario']}|{old['final_sampled_stable']}→{new['final_sampled_stable']}|"+'|'.join(vals)+'|')
    lines+=['','探针邻域不是碰撞检测。现有实际资产静态探针证明中心可放球；(-8,0,21) mm附近有分离响应，但此表无法确认运行时接触对象、接触力或是否倚靠夹爪。不能据此改变中心坐标或几何。']
    (args.output/'settling.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(args.output),'pose_hashes_match':result['pose_hashes_match']}))

if __name__=='__main__': main()
