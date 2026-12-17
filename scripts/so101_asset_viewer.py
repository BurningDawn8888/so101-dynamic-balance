#!/usr/bin/env python3
"""Spawn and gently sweep the official SO-101 URDF in Isaac Lab."""
import argparse
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--duration", type=float, default=0.0, help="seconds; 0 keeps GUI open")
parser.add_argument("--amplitude", type=float, default=0.25, help="sweep amplitude (rad)")
parser.add_argument("--period", type=float, default=8.0, help="seconds per cycle")
parser.add_argument("--paddle_proto", action="store_true", help="load the 170 mm cardboard tray prototype")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402
from rebot_lab.so101_assets import make_so101_cfg  # noqa: E402
from rebot_lab.compat import set_joint_position_target, t  # noqa: E402


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=spec.SIM_DT, device=args_cli.device))
    if args_cli.paddle_proto:
        # A face-on view is completely occluded by the 150 mm cardboard.  Look
        # from the rear/side and farther away so both the arm and plate are visible.
        sim.set_camera_view(eye=(0.95, -1.05, 0.72), target=(0.20, 0.0, 0.20))
    else:
        sim.set_camera_view(eye=(0.65, 0.65, 0.45), target=(0.0, 0.0, 0.18))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85))
    light.func("/World/Light", light)
    cfg = make_so101_cfg(spec.PADDLE_PROTO_URDF if args_cli.paddle_proto else spec.URDF_PATH)
    if args_cli.paddle_proto:
        cfg.init_state.joint_pos["gripper"] = spec.PADDLE_GRIPPER_CLOSED
    cfg.prim_path = "/World/SO101"
    robot = Articulation(cfg)
    sim.reset()
    print("SO-101 bodies:", robot.body_names, flush=True)
    print("SO-101 Isaac joint order:", robot.joint_names, flush=True)
    missing = set(spec.JOINT_NAMES) - set(robot.joint_names)
    if missing:
        raise RuntimeError(f"Isaac import missing joints: {sorted(missing)}")
    joint_ids = [robot.joint_names.index(name) for name in spec.JOINT_NAMES]
    limits = t(robot.data.soft_joint_pos_limits)[0, joint_ids]
    elapsed = 0.0
    while simulation_app.is_running() and (args_cli.duration <= 0 or elapsed < args_cli.duration):
        target = torch.zeros((1, robot.num_joints), device=sim.device)
        for phase, joint_id in enumerate(joint_ids):
            # The paddle prototype represents a board already clamped by the
            # gripper.  Keep that joint closed instead of sweeping it with the
            # five arm joints below.
            if args_cli.paddle_proto and robot.joint_names[joint_id] == "gripper":
                continue
            value = args_cli.amplitude * math.sin(2 * math.pi * elapsed / args_cli.period + phase * 0.55)
            target[0, joint_id] = torch.clamp(torch.tensor(value, device=sim.device),
                                              limits[phase, 0], limits[phase, 1])
        if args_cli.paddle_proto:
            target[0, robot.joint_names.index("gripper")] = spec.PADDLE_GRIPPER_CLOSED
        set_joint_position_target(robot, target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(spec.SIM_DT)
        elapsed += spec.SIM_DT
    q = t(robot.data.joint_pos)[0, joint_ids].detach().cpu().numpy()
    print("final joints (LeRobot name order):", dict(zip(spec.JOINT_NAMES, q.tolist())), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
