#!/usr/bin/env python3
"""Deterministic multi-environment evaluation for dynamic SO-101 ball centering."""
import argparse, sys, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--duration", type=float, default=8.0)
parser.add_argument("--seed", type=int, default=20261215)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import mdp
from rebot_lab.tasks.so101_ball_center.so101_ball_center_env_cfg import (
    SO101BallCenterEnvCfg_PLAY, PADDLE, BALL,
)

def load_actor(path, device):
    state = torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
    indices = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight")})
    layers = []
    for n, i in enumerate(indices):
        w, b = state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"]
        layer = torch.nn.Linear(w.shape[1], w.shape[0], device=device)
        layer.weight.data.copy_(w); layer.bias.data.copy_(b); layers.append(layer)
        if n < len(indices)-1: layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()

def main():
    torch.manual_seed(args_cli.seed); np.random.seed(args_cli.seed)
    cfg = SO101BallCenterEnvCfg_PLAY(); cfg.scene.num_envs = args_cli.num_envs; cfg.seed = args_cli.seed
    env = ManagerBasedRLEnv(cfg=cfg); PADDLE.resolve(env.scene); BALL.resolve(env.scene)
    actor = load_actor(args_cli.checkpoint, env.device)
    obs, _ = env.reset(); steps = int(args_cli.duration / 0.03333333333333333)
    max_abs = torch.zeros(env.num_envs, device=env.device); tail=[]; lost=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    with torch.inference_mode():
        for step in range(steps):
            obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
            pos = mdp.ball_pos_paddle(env, PADDLE, BALL)[:, :2]
            speed = mdp.ball_vel_paddle(env, PADDLE, BALL)[:, :2].norm(dim=1)
            max_abs = torch.maximum(max_abs, pos.abs().max(dim=1).values)
            lost |= mdp.ball_out_of_tray(env, 0.095, PADDLE, BALL)
            if step >= steps - int(1.0 / 0.03333333333333333): tail.append(torch.stack((pos.norm(dim=1), speed), dim=1))
    tail = torch.stack(tail).mean(0).cpu().numpy(); m=max_abs.cpu().numpy(); l=lost.cpu().numpy()
    lines = [
        f"SO-101 dynamic ball-center evaluation: {env.num_envs} episodes, {args_cli.duration:.1f}s",
        f"checkpoint: {args_cli.checkpoint}",
        f"tail position: mean={tail[:,0].mean()*1000:.1f} mm, p95={np.quantile(tail[:,0],.95)*1000:.1f} mm",
        f"tail speed: mean={tail[:,1].mean()*1000:.1f} mm/s, p95={np.quantile(tail[:,1],.95)*1000:.1f} mm/s",
        f"max abs position: mean={m.mean()*1000:.1f} mm, p95={np.quantile(m,.95)*1000:.1f} mm",
    ]
    ok = (tail[:,0] <= .01) & (tail[:,1] <= .015) & (~l)
    lines += [f"success (tail pos<=10mm and speed<=15mm/s): {np.mean(ok)*100:.1f}%",
              f"ball out of tray: {l.mean()*100:.1f}%"]
    result = "\n".join(lines) + "\n"
    print(result, flush=True)
    (ROOT / "logs" / "rsl_rl" / "so101_ball_center_eval_latest.txt").write_text(result, encoding="utf-8")
    env.close()

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        (ROOT / "logs" / "rsl_rl" / "so101_ball_center_eval_latest.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        simulation_app.close()
