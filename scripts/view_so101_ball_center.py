#!/usr/bin/env python3
"""Static saved-encoder diagnostic viewer, not a validated physical calibration."""
import argparse, sys, traceback, time, json, math
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, help="Ignored: static geometry inspection only")
parser.add_argument("--task", default="Rebot-SO101-Ball-Center-Real-Play-v0")
parser.add_argument('--encoder-diagnostic', action='store_true', help='Show direct encoder substitution instead of the static visual-fit candidate')
parser.add_argument('--view', choices=['side','top','perspective'], default='side')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch
from isaaclab.envs import ManagerBasedRLEnv
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import rebot_lab.tasks  # noqa: F401
from rebot_lab.tasks.so101_ball_center.so101_ball_center_env_cfg import SO101BallCenterEnvCfg_REAL_PLAY

try:
    cfg = SO101BallCenterEnvCfg_REAL_PLAY()
    reference_path = ROOT / 'logs/calib/so101_manual_level_reference.json'
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    measured = dict(zip(reference['joint_names'], reference['measured_arm_deg']))
    real_measured = measured.copy()
    if not args.encoder_diagnostic:
        review_path=ROOT/'logs/calib/so101_static_side_review.json'
        review=json.loads(review_path.read_text(encoding='utf-8'))
        if review['saved_at'] != reference['saved_at'] or review['real_reference_deg'] != measured:
            raise RuntimeError('Saved real pose changed: regenerate the static review fit before viewing.')
        if review['max_error_px'] > 20:
            raise RuntimeError('Static photo fit failed; refusing to display it as a review candidate.')
        measured=review['sim_reference_deg']
    print('STATIC REVIEW ONLY: no motor commands; directions remain unverified.', flush=True)
    cfg.scene.robot.init_state.joint_pos.update({name: math.radians(value) for name, value in measured.items()})
    cfg.commands.paddle_position.debug_vis=False
    print('Static measured pose from', reference_path, measured, flush=True)
    try:
        cfg.viewer.eye = {'side':(.17,.75,.20),'top':(.17,.001,1.),'perspective':(.65,.65,.48)}[args.view]
        cfg.viewer.lookat = (.17, 0.0, 0.16)
    except Exception:
        pass
    env = ManagerBasedRLEnv(cfg=cfg)
    obs, _ = env.reset()
    from rebot_lab.compat import t, write_joint_state, write_root_state
    robot = env.scene['robot']
    fixed_pos = t(robot.data.default_joint_pos).clone()
    for name, degrees in measured.items():
        fixed_pos[:, robot.joint_names.index(name)] = math.radians(degrees)
    fixed_vel = torch.zeros_like(fixed_pos)
    write_joint_state(robot, fixed_pos, fixed_vel)
    env.sim.forward()
    env.scene.update(cfg.sim.dt)
    import numpy as np
    from rebot_lab.urdf_fk import UrdfChain
    from rebot_lab import so101_spec as spec
    chain=UrdfChain(spec.PADDLE_PROTO_URDF,'paddle')
    tray=chain.fk([math.radians(measured[n]) for n in chain.joint_names])
    ball=env.scene['ball']
    ball_state=t(ball.data.default_root_state).clone()
    # Place the display ball toward the far half, as in the supplied top photo.
    centre=tray[:3,3]+tray[:3,:3]@np.array([.035,0,.021])
    ball_state[:,:3]=torch.tensor(centre,device=ball_state.device,dtype=ball_state.dtype)+t(env.scene.env_origins)
    ball_state[:,7:]=0
    write_root_state(ball,ball_state)
    env.sim.forward()
    actual = t(robot.data.joint_pos)[0].detach().cpu().tolist()
    report = {'source': str(reference_path), 'real_measured_deg':real_measured, 'requested_deg': measured,
              'sim_deg': {n: math.degrees(v) for n,v in zip(robot.joint_names, actual)},
              'note': 'Static photo-fit review candidate. No policy or physics stepping. Not a validated motor calibration; direction remains unverified.'}
    (ROOT/'logs/calib/static_pose_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('STATIC POSE CHECK', report, flush=True)
    with torch.inference_mode():
        print("SO-101 STATIC geometry: no policy, no physics stepping.", flush=True)
        while simulation_app.is_running():
            env.sim.forward()
            env.sim.render()
            time.sleep(1.0 / 30.0)
    env.close()
except Exception:
    traceback.print_exc()
    try:
        (ROOT / "logs" / "viewer_last_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except Exception:
        pass
finally:
    time.sleep(1.0)
    simulation_app.close()
