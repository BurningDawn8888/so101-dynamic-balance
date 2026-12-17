"""Snapshot ongoing training text log, CPU/read-only toward training process."""
import argparse,json,re
from pathlib import Path
import numpy as np

FIELDS={'Mean reward':'reward','Episode_Reward/center':'center','Episode_Reward/settle':'settle',
    'Mean action std':'action_std','Episode_Termination/ball_lost':'ball_lost','Mean episode length':'episode_length',
    'Mean value loss':'value_loss','Mean surrogate loss':'surrogate_loss'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log',type=Path,default=Path('logs/validation/robust_training_console.txt'))
    p.add_argument('--output',type=Path,default=Path('output/robust_training_monitor.json'))
    args=p.parse_args();text=args.log.read_text(encoding='utf-8-sig',errors='replace')
    records=[]
    for match in re.finditer(r'Learning iteration\s+(\d+)/(\d+)(.*?)(?=Learning iteration|\Z)',text,re.S):
        row={'iteration':int(match[1]),'planned_iterations':int(match[2])}
        for key,field in FIELDS.items():
            m=re.search(re.escape(key)+r':\s*([^\s]+)',match[3])
            if m:
                try:row[field]=float(m[1])
                except ValueError:pass
        if all(field in row for field in FIELDS.values()):records.append(row)
    if not records:raise RuntimeError('No complete metric blocks yet')
    def avg(rows):return {f:float(np.mean([r[f] for r in rows])) for f in FIELDS.values()}
    first=records[:10];last=records[-10:]
    nonfinite=[r['iteration'] for r in records if not all(np.isfinite(r[f]) for f in FIELDS.values())]
    # Heuristic only: averaged policy std does not establish behavioral diversity.
    low_std=len(last)==10 and max(r['action_std'] for r in last)<=.01
    crash=bool(re.search(r'Traceback \(most recent call last\)|RuntimeError:',text))
    result={'source':str(args.log.resolve()),'complete_blocks':len(records),'latest':records[-1],
        'first_window_iterations':[r['iteration'] for r in first],'last_window_iterations':[r['iteration'] for r in last],
        'first_window_mean':avg(first),'last_window_mean':avg(last),
        'nonfinite_metric_iterations':nonfinite,'traceback_or_runtime_error_seen':crash,
        'persistent_mean_std_at_or_below_0_01':low_std,
        'scope':'Training aggregate snapshot, not evaluation success; low std threshold is diagnostic only.',
        'records':records}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':main()
