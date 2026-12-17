#!/usr/bin/env python3
"""Cross-check SO-101 URDF FK against Isaac Lab at deterministic poses."""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--random", type=int, default=10)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import so101_spec as spec  # noqa: E402
from rebot_lab.compat import set_joint_position_target, t, to_wxyz, write_joint_state  # noqa: E402
from rebot_lab.so101_assets import make_so101_cfg  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def angle_deg(q1, q2):
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), -1, 1))))


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=spec.SIM_DT, device=args_cli.device))
    cfg = make_so101_cfg()
    cfg.prim_path = "/World/SO101"
    cfg.spawn.rigid_props.disable_gravity = True
    robot = Articulation(cfg)
    sim.reset()
    chain = UrdfChain(spec.URDF_PATH, tip_link=spec.EE_LINK)
    print("FK chain:", chain.joint_names, "->", spec.EE_LINK, flush=True)
    joint_ids = [robot.joint_names.index(name) for name in spec.JOINT_NAMES]
    tip_id = robot.find_bodies(spec.EE_LINK)[0][0]
    root_id = robot.find_bodies(spec.BASE_LINK)[0][0]
    limits = t(robot.data.soft_joint_pos_limits)[0, joint_ids].detach().cpu().numpy()
    rng = np.random.default_rng(101)
    poses = [np.zeros(6)]
    poses += [rng.uniform(limits[:, 0] * 0.7, limits[:, 1] * 0.7) for _ in range(args_cli.random)]
    worst_mm = worst_deg = 0.0
    for index, q_names in enumerate(poses):
        q_isaac = torch.zeros((1, robot.num_joints), dtype=torch.float32, device=sim.device)
        q_isaac[0, joint_ids] = torch.tensor(q_names, dtype=torch.float32, device=sim.device)
        for _ in range(5):
            write_joint_state(robot, q_isaac, torch.zeros_like(q_isaac))
            set_joint_position_target(robot, q_isaac)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(spec.SIM_DT)
        q_actual = t(robot.data.joint_pos)[0].detach().cpu().numpy()
        by_name = dict(zip(robot.joint_names, q_actual))
        q_chain = np.array([by_name[name] for name in chain.joint_names])
        expected = chain.fk(q_chain)
        positions = t(robot.data.body_pos_w)[0].detach().cpu().numpy()
        quats = to_wxyz(t(robot.data.body_quat_w)[0]).detach().cpu().numpy()
        root_r = quat_to_mat(quats[root_id])
        actual_p = root_r.T @ (positions[tip_id] - positions[root_id])
        actual_r = root_r.T @ quat_to_mat(quats[tip_id])
        mm = float(np.linalg.norm(actual_p - expected[:3, 3]) * 1000)
        deg = angle_deg(mat_to_quat_wxyz(actual_r), mat_to_quat_wxyz(expected[:3, :3]))
        worst_mm, worst_deg = max(worst_mm, mm), max(worst_deg, deg)
        print(f"pose {index:02d}: {mm:.4f} mm, {deg:.4f} deg", flush=True)
    passed = worst_mm <= 2.0 and worst_deg <= 1.0
    print(f"worst: {worst_mm:.4f} mm, {worst_deg:.4f} deg -- {'PASS' if passed else 'FAIL'}", flush=True)
    return int(not passed)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        simulation_app.close(exit_code=code)
