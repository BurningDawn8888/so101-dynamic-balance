"""Reuse unchanged V7 and zero-command control trajectories with provenance."""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--baseline-policy',default='candidate');p.add_argument('--baseline-sha256',default='1c37cd6765f71577c44ee1ca08d63f301bf9d9602037ddb5895c5d13177217d7');a=p.parse_args()
for profile in ('nominal','stress'):
    for source_name,target_name in ((a.baseline_policy,'baseline'),('hold','hold')):
        source=a.source/source_name/profile;target=a.output/target_name/profile
        d=json.loads((source/'summary.json').read_text())
        assert d['seed']==20261217 and d['seconds']==30. and d['kick_times_s']==[8,18]
        assert d['pose_sha256']=='7d11130af91da932f8ae18e028c69b429bd0175ef7b283434cf1070908eec62c'
        if target_name=='baseline':assert d['checkpoint_sha256']==a.baseline_sha256
        frames=source/'frames.jsonl';target.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(frames,target/'frames.jsonl')
        d['policy']=target_name
        d['reused_control']={'source':str(source.resolve()),'frames_sha256':hashlib.sha256(frames.read_bytes()).hexdigest(),'reason':'Plant, initial states, seed, disturbance schedule and evaluation conditions unchanged. Candidate training differs.'}
        (target/'summary.json').write_text(json.dumps(d,indent=2))
        assert hashlib.sha256((target/'frames.jsonl').read_bytes()).hexdigest()==d['reused_control']['frames_sha256']
        print(target)
