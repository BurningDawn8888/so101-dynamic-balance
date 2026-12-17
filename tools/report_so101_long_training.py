"""Compare arbitrary-duration paired first-episode evaluations, no hardware."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_so101_robustness import analyze
from compare_so101_response_policies import PAIRED_FIELDS,read_first

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    profiles=['old_nominal','long_j5_nominal','long_j5_high','long_j5_combined']
    for root in (args.baseline,args.candidate):
        for profile in profiles:
            for name in ('summary.json','frames.jsonl'):
                if not (root/profile/name).exists():raise ValueError(f'Missing required evaluation: {root/profile/name}')
    report={};lines=['# 长日志响应训练：配对评估','',
        '固定起点重复场景，不是独立实机验证。只比较首回合，失败后的重置数据排除。',
        '末稳定：末1秒连续距离≤10mm且速度≤15mm/s；末状态和RMSE均值仅统计完整回合。','',
        '|条件|策略|末稳定/总数|失败|完整回合末距离mm|末速度mm/s|RMSE mm|',
        '|---|---|---:|---:|---:|---:|---:|']
    for name in profiles:
        runs={};summaries={};checks={}
        for label,root in [('baseline',args.baseline),('candidate',args.candidate)]:
            s,ms,data=analyze(root/name);summaries[label]=s
            ts=data[0];expected=np.arange(1,round(s['seconds']/s['control_dt'])+1)*s['control_dt']
            if len(ts)!=len(expected) or not np.allclose(ts,expected,rtol=0,atol=1e-6):raise ValueError(f'Incomplete time grid: {root/name}')
            full=[m for m in ms if not m['failed'] and m['valid_samples']==len(expected) and m.get('last_valid_time_s',0)>=s['seconds']-1e-6]
            mean=lambda key:float(np.mean([m[key] for m in full])) if full else None
            r={'stable':sum(s['final_stable_one_second']),'total':s['num_envs'],
                'failed':sum(m['failed'] for m in ms),'complete':len(full),
                'final_distance_mm':mean('last_valid_distance_mm'),'final_speed_mm_s':mean('last_valid_speed_mm_s'),
                'rmse_mm':mean('position_rmse_mm'),'scenarios':ms,'checkpoint':s['checkpoint']}
            runs[label]=r
            fmt=lambda v:'—' if v is None else f'{v:.2f}'
            lines.append(f"|{name}|{label}|{r['stable']}/{r['total']}|{r['failed']}|{fmt(r['final_distance_mm'])}|{fmt(r['final_speed_mm_s'])}|{fmt(r['rmse_mm'])}|")
            ts,pos,vel,valid,_,_=data
            fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
            for i in range(s['num_envs']):
                mask=valid[:,i];axes[0].plot(ts[mask],np.linalg.norm(pos[mask,i,:2],axis=1),label=f'S{i}',lw=.8)
                axes[1].plot(ts[mask],np.linalg.norm(vel[mask,i,:2],axis=1),lw=.8)
            axes[0].axhline(10,color='black',ls=':');axes[1].axhline(15,color='black',ls=':')
            axes[0].set(ylabel='Distance (mm)',title=f'{name}: {label}');axes[1].set(ylabel='Speed (mm/s)',xlabel='Time (s)')
            axes[0].legend(ncol=6,fontsize=7);fig.tight_layout();fig.savefig(args.output/f'{name}_{label}.png',dpi=130);plt.close(fig)
        b,c=summaries['baseline'],summaries['candidate']
        for key in PAIRED_FIELDS:checks[key]=b.get(key) is not None and b[key]==c.get(key)
        checks['starts']=np.allclose(b['start_xy_mm'],c['start_xy_mm'],atol=1e-5,rtol=0)
        for asset in ('robot','ball'):checks[asset+'_materials']=b['materials'][asset]==c['materials'][asset]
        br,cr=read_first(args.baseline/name),read_first(args.candidate/name)
        checks['initial_observation']=np.allclose(br['raw_observation'],cr['raw_observation'],atol=1e-6,rtol=0)
        report[name]={'paired':all(checks.values()),'checks':checks,**runs}
    valid=all(r['paired'] for r in report.values())
    fig,axes=plt.subplots(1,2,figsize=(11,4));x=np.arange(len(profiles))
    for delta,label,color in [(-.18,'baseline','#888888'),(.18,'candidate','#1769aa')]:
        for ax,key,title in [(axes[0],'stable','Final stable / 11'),(axes[1],'final_distance_mm','Final distance (mm)')]:
            bars=ax.bar(x+delta,[report[n][label][key] for n in profiles],.36,label=label,color=color)
            ax.bar_label(bars,fmt='%.1f',fontsize=8);ax.set_title(title)
            ax.set_xticks(x,['Old','Long J5','High lag','Combined']);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylim(0,12.5);axes[0].legend();fig.suptitle('30-second paired simulation: improvement with a compatibility regression')
    fig.tight_layout();fig.savefig(args.output/'comparison.png',dpi=150);plt.close(fig)
    lines+=['',f'配对条件核验：{"通过" if valid else "失败，不能作为改善结论"}。',
            '完整场景数不同时，均值存在幸存者偏差，应优先比较失败数和逐场景结果。']
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines));return 0 if valid else 2
if __name__=='__main__':raise SystemExit(main())
