"""MDP terms for Stage 6: roll a ping-pong ball back to the tray centre."""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from ..compat import t, write_root_state

ROBOT = SceneEntityCfg("robot")
BALL = SceneEntityCfg("ball")


def ball_pos_paddle(env, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    robot, ball = env.scene[paddle_cfg.name], env.scene[ball_cfg.name]
    p = t(robot.data.body_pos_w)[:, paddle_cfg.body_ids[0]]
    q = t(robot.data.body_quat_w)[:, paddle_cfg.body_ids[0]]
    return quat_apply_inverse(q, t(ball.data.root_pos_w) - p)


def ball_vel_paddle(env, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    robot, ball = env.scene[paddle_cfg.name], env.scene[ball_cfg.name]
    q = t(robot.data.body_quat_w)[:, paddle_cfg.body_ids[0]]
    v = t(robot.data.body_lin_vel_w)[:, paddle_cfg.body_ids[0]]
    return quat_apply_inverse(q, t(ball.data.root_lin_vel_w) - v)


def ball_center_distance(env, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    return torch.linalg.vector_norm(ball_pos_paddle(env, paddle_cfg, ball_cfg)[:, :2], dim=-1)


def ball_centered_tanh(env, std: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    return 1.0 - torch.tanh(ball_center_distance(env, paddle_cfg, ball_cfg) / std)


def ball_planar_speed(env, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    return torch.linalg.vector_norm(ball_vel_paddle(env, paddle_cfg, ball_cfg)[:, :2], dim=-1)


def ball_out_of_tray(env, half_extent: float, paddle_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg = BALL):
    p = ball_pos_paddle(env, paddle_cfg, ball_cfg)
    return (torch.max(torch.abs(p[:, :2]), dim=-1).values > half_extent) | (p[:, 2] < -0.03) | (p[:, 2] > 0.12)


def reset_ball_on_tray(env, env_ids, home, radius: float, xy_range: float,
                       ball_cfg: SceneEntityCfg = BALL):
    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device)
        if isinstance(env_ids, slice):
            ids = ids[env_ids]
        env_ids = ids
    n = len(env_ids)
    xy = (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * xy_range
    pos = torch.zeros(n, 3, device=env.device)
    pos[:, 0] = home[0] + xy[:, 0]
    pos[:, 1] = home[1] + xy[:, 1]
    pos[:, 2] = home[2] + radius + 0.001
    pos += env.scene.env_origins[env_ids]
    ball = env.scene[ball_cfg.name]
    if hasattr(ball.data, "default_root_pose"):
        quat = ball.data.default_root_pose.torch[env_ids, 3:7]
    else:
        quat = ball.data.default_root_state[env_ids, 3:7]
    state = torch.zeros(n, 13, device=env.device)
    state[:, :3], state[:, 3:7] = pos, quat
    state[:, 7:9] = (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * 0.01
    write_root_state(ball, state, env_ids=env_ids)
