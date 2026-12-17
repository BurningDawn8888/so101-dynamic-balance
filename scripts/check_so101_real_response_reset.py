"""GPU reset/config acceptance only; no training or hardware access."""
import argparse,json,sys,hashlib,math
from pathlib import Path
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args).app
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'source'))
import torch
import warp as wp
from isaaclab.envs import ManagerBasedRLEnv
from rebot_lab.tasks.so101_dynamic_balance_real_response.env_cfg import SO101RealResponseEnvCfg
from rebot_lab.compat import t

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.inference_mode()
def main():
    cfg=SO101RealResponseEnvCfg();cfg.scene.num_envs=8;cfg.seed=20261216
    fit=Path(cfg.response_fit_path);initial_hash=digest(fit)
    env=ManagerBasedRLEnv(cfg=cfg)
    try:
        obs,_=env.reset(seed=20261216);a=env.action_manager.get_term('wrist');r=a.response
        assert list(obs['policy'].shape)==[8,48]
        assert torch.allclose(t(env.scene['robot'].data.joint_pos),a.ref,atol=1e-6)
        seen=[];material_errors=[]
        def materials():
            for name in ('robot','ball'):
                actual=wp.to_torch(env.scene[name].root_view.get_material_properties()).clone()
                expected=a.original_materials[name].clone()
                expected[...,:2]*=a.friction_scale.to(expected.device)[:,None,None]
                err=float((actual-expected).abs().max());material_errors.append(err)
                assert err<1e-6,(name,err)
        materials()
        for trial in range(20):
            for _ in range(4):
                obs,*_=env.step(torch.rand((8,2),device=env.device)*2-1)
                assert list(obs['policy'].shape)==[8,48] and torch.isfinite(obs['policy']).all()
                assert float(a._applied.abs().max())<=math.radians(5)+1e-6
                assert float(r.sent.abs().max())<=math.radians(5)+1e-6
            ids=torch.tensor([0,2,4,6] if trial%2==0 else [1,3,5,7],device=env.device)
            keep=torch.tensor([1,3,5,7] if trial%2==0 else [0,2,4,6],device=env.device)
            names=('sent','play','delayed','delay_steps','width_pos','width_neg','tau')
            before={n:getattr(r,n)[keep].clone() for n in names}
            history=r.history[:,keep].clone();scale=a.response_scale[keep].clone()
            env._reset_idx(ids)
            for n in names:assert torch.equal(before[n],getattr(r,n)[keep]),n
            assert torch.equal(history,r.history[:,keep])
            assert torch.equal(scale,a.response_scale[keep])
            assert r.history[:,ids].count_nonzero()==0
            for n in ('sent','play','delayed'):assert getattr(r,n)[ids].count_nonzero()==0
            assert torch.allclose(t(env.scene['robot'].data.joint_pos)[ids],a.ref[ids],atol=1e-6)
            choices=torch.tensor(cfg.response_scale_choices,device=env.device)
            assert ((a.response_scale[...,None]-choices).abs().amin(-1)<1e-6).all()
            assert (r.delay_steps>=0).all() and (r.delay_steps<r.capacity).all()
            seen.extend(a.response_scale.cpu().tolist());materials()
        assert digest(fit)==initial_hash
        report=dict(passed=True,partial_reset_cycles=20,shape=[8,48],fit_path=str(fit),fit_sha256=initial_hash,
                    maximum_material_readback_error=max(material_errors),scales_seen=sorted(set(v for pair in seen for v in pair)),
                    reference_pose_unchanged=True,nonreset_filter_memory_unchanged=True)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
    finally:env.close()

code=1
try:main();code=0
except Exception:
    import traceback;traceback.print_exc()
finally:app.close(exit_code=code)
