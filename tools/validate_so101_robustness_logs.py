"""Pure NumPy audit of robustness logs; no simulator or hardware imports."""
import argparse,json
from pathlib import Path
from collections import deque
import numpy as np

def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def maximum(x):return float(np.max(np.abs(x))) if np.size(x) else 0.
def audit(folder):
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'));rows=read(folder/'frames.jsonl')
    dt=summary['control_dt'];physics=summary['physics_dt'];dec=round(dt/physics)
    delay=round(summary['obs_delay_ms_effective']/1000/dt);cmd_delay=round(summary['command_delay_ms_effective']/1000/physics);dead=summary['deadband_deg']
    n=summary['num_envs'];alive=np.ones(n,bool);queue=deque();accepted=np.zeros((n,2));sent=accepted.copy()
    obs_error=rest_error=command_error=accepted_error=sent_error=max_slew=maxoffset=0.;valid_count=0;boundary_cases=0
    raw=np.array([r['raw_observation'] for r in rows]);recv=np.array([r['received_observation'] for r in rows])
    for k,r in enumerate(rows):
        # Pre-action observation remains first-episode valid until this step terminates.
        obs_error=max(obs_error,maximum((recv[k,:,:4]-raw[max(0,k-delay),:,:4])[alive]))
        rest_error=max(rest_error,maximum((recv[k,:,4:]-raw[k,:,4:])[alive]))
        request=np.asarray(r['requested_wrist_offset_deg']);previous_sent=sent.copy()
        for _ in range(dec):
            queue.append(request.copy())
            while len(queue)>cmd_delay+1:queue.popleft()
            delayed=queue[0].copy() if len(queue)>cmd_delay else np.zeros_like(sent)
            distance=np.abs(delayed-accepted)
            near=(np.abs(distance-dead)<1e-6)&(dead>0)
            boundary_cases+=int((near&alive[:,None]).sum())
            # JSON degree conversion loses the exact float32 radian comparison at threshold.
            # Both branches are admissible only within 1e-6 degree of that threshold.
            choose=distance>dead
            choose=np.where(near,np.abs(delayed-np.asarray(r['accepted_wrist_offset_deg']))<1e-6,choose)
            accepted=np.where(choose,delayed,accepted)
            sent+=np.clip(accepted-sent,-2*physics,2*physics)
            if cmd_delay==0 and dead==0:sent=request.copy()
        valid=alive & ~np.asarray(r['post_auto_reset'],bool)
        command_error=max(command_error,maximum((delayed-np.asarray(r['delayed_wrist_offset_deg']))[valid]))
        accepted_error=max(accepted_error,maximum((accepted-np.asarray(r['accepted_wrist_offset_deg']))[valid]))
        sent_error=max(sent_error,maximum((sent-np.asarray(r['sent_wrist_offset_deg']))[valid]))
        actual=np.asarray(r['sent_wrist_offset_deg'])
        prev=np.asarray(rows[k-1]['sent_wrist_offset_deg']) if k else np.zeros_like(actual)
        max_slew=max(max_slew,maximum((actual-prev)[valid])/dt);maxoffset=max(maxoffset,maximum(actual[valid]));valid_count+=int(valid.sum())
        alive &= np.asarray(r['alive_first_episode'],bool)
    material_errors={}
    for key,mat in summary['materials'].items():
        expected=np.array(mat['original']);expected[...,:2]*=summary['friction_scale']
        material_errors[key]=maximum(np.array(mat['readback'])-expected)
    result={'profile':summary['profile'],'rows':len(rows),'valid_first_episode_samples':valid_count,'deadband_threshold_ambiguous_physics_comparisons':boundary_cases,'deadband_boundary_note':'Only within 1e-6 degree of threshold, accept either float-rounding branch matching logged acceptance; branch is not independently recoverable from degree JSON.','ball_observation_delay_max_error':obs_error,'undelayed_other_observation_max_error':rest_error,'delayed_command_reconstruction_max_error_deg':command_error,'deadband_acceptance_reconstruction_max_error_deg':accepted_error,'sent_slew_reconstruction_max_error_deg':sent_error,'sampled_sent_max_offset_deg':maxoffset,'sampled_sent_max_slew_deg_s':max_slew,'material_scale_max_errors':material_errors,'delay_queue_pass':obs_error<1e-6 and rest_error<1e-6,'command_chain_pass':max(command_error,accepted_error,sent_error)<1e-4,'sent_limits_pass':maxoffset<=5.0001 and max_slew<=2.0001,'material_readback_pass':max(material_errors.values())<1e-5,'limitation':'Command reconstruction checks held requests through each physics step, but output evidence is 20 Hz; this is not independent hardware or solver torque instrumentation.'}
    result['pass']=all(result[k] for k in ('delay_queue_pass','command_chain_pass','sent_limits_pass','material_readback_pass'))
    return result

def compare(ideal,reference):
    rows=read(ideal/'frames.jsonl');old=read(reference/'frames.jsonl');index={round(r['time_s'],7):r for r in rows};errors={};count=0
    for r in old:
        new=index.get(round(r['time_s'],7))
        if new is None:continue
        count+=1
        for field in ('ball_position_m','ball_velocity_m_s','joint_deg','applied_offset_deg'):
            if field in r and field in new:errors[field]=max(errors.get(field,0.),maximum(np.array(new[field])-np.array(r[field])))
    return {'reference':str(reference),'matched_times':count,'max_absolute_errors':errors,'pass':count>0 and bool(errors) and max(errors.values())<1e-6}

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    results=[audit(d) for d in sorted(args.directory.iterdir()) if d.is_dir() and (d/'summary.json').exists() and (d/'frames.jsonl').exists()]
    result={'profiles':results,'ideal_comparison':compare(args.directory/'ideal',args.reference) if args.reference else None}
    result['pass']=bool(results) and all(r['pass'] for r in results) and (result['ideal_comparison'] is None or result['ideal_comparison']['pass'])
    output=args.output or args.directory/'offline_validation.json';output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['pass'] else 2)
if __name__=='__main__':main()
