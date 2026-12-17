#!/usr/bin/env python3
"""Deterministic fixed-target evaluation for the SO-101 minimal reach policy."""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--duration", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=20261213)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402
from rebot_lab.compat import t  # noqa: E402
from rebot_lab.tasks.so101_reach.so101_reach_env_cfg import SO101ReachEnvCfg_PLAY  # noqa: E402


def load_actor(checkpoint: Path, device: str) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location=device, weights_only=False)["actor_state_dict"]
    if any("normalizer" in key for key in state):
        raise RuntimeError("evaluation expects an actor without observation normalization")
    indices = sorted({int(key.split(".")[1]) for key in state if key.startswith("mlp.") and key.endswith(".weight")})
    layers = []
    for i, index in enumerate(indices):
        weight, bias = state[f"mlp.{index}.weight"], state[f"mlp.{index}.bias"]
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0], device=device)
        linear.weight.data.copy_(weight)
        linear.bias.data.copy_(bias)
        layers.append(linear)
        if i < len(indices) - 1:
            layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers).eval()


def main() -> None:
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    cfg = SO101ReachEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.seed = args_cli.seed
    cfg.commands.ee_position.resampling_time_range = (1.0e6, 1.0e6)
    env = ManagerBasedRLEnv(cfg=cfg)
    actor = load_actor(args_cli.checkpoint, env.device)
    robot = env.scene["robot"]
    tip_id = robot.find_bodies(spec.EE_LINK)[0][0]
    gripper_id = robot.joint_names.index("gripper")
    obs, _ = env.reset()
    initial_target = env.command_manager.get_command("ee_position").clone()
    steps = int(args_cli.duration / spec.REACH.CONTROL_DT)
    tail_steps = max(1, int(1.0 / spec.REACH.CONTROL_DT))
    tail: list[torch.Tensor] = []
    max_gripper = 0.0
    final_error = None
    with torch.inference_mode():
        for step in range(steps):
            actions = actor(obs["policy"])
            obs, _, terminated, truncated, _ = env.step(actions)
            if bool((terminated | truncated).any()):
                raise RuntimeError("an environment ended during the fixed-target evaluation")
            cmd = env.command_manager.get_command("ee_position")
            target_w, _ = combine_frame_transforms(t(robot.data.root_pos_w), t(robot.data.root_quat_w), cmd[:, :3])
            final_error = torch.linalg.vector_norm(t(robot.data.body_pos_w)[:, tip_id] - target_w, dim=-1)
            if step >= steps - tail_steps:
                tail.append(final_error.clone())
            max_gripper = max(max_gripper, float(t(robot.data.joint_pos)[:, gripper_id].abs().max()))
    current_target = env.command_manager.get_command("ee_position")
    target_drift = float((current_target - initial_target).abs().max())
    if target_drift > 1.0e-7:
        raise RuntimeError(f"target changed during evaluation (max drift {target_drift})")
    final = final_error.detach().cpu().numpy()
    settled = torch.stack(tail).mean(dim=0).cpu().numpy()
    print(f"SO-101 reach fixed-target evaluation: {args_cli.num_envs} targets, seed={args_cli.seed}")
    print(f"checkpoint: {args_cli.checkpoint}")
    print(f"final error: mean={final.mean()*1000:.3f} mm, median={np.median(final)*1000:.3f} mm, "
          f"p95={np.quantile(final, 0.95)*1000:.3f} mm, max={final.max()*1000:.3f} mm")
    print(f"success: <5mm={np.mean(final < 0.005)*100:.2f}%, <10mm={np.mean(final < 0.01)*100:.2f}%, "
          f"<20mm={np.mean(final < 0.02)*100:.2f}%")
    print(f"last-1s mean per target: mean={settled.mean()*1000:.3f} mm, "
          f"median={np.median(settled)*1000:.3f} mm, p95={np.quantile(settled, 0.95)*1000:.3f} mm")
    print(f"target drift={target_drift:.3e}, max |gripper|={max_gripper:.6f} rad")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
