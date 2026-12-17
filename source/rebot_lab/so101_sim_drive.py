"""Explicit ideal-model gravity feedforward for simulation only.

No real robot calibration or hardware interface. Gains and effort limits are unchanged.
"""
import torch
from .compat import t
from . import so101_spec as spec

HOLD_JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','gripper')
POLICY_JOINTS=('wrist_flex','wrist_roll')

def configure_explicit_pd(cfg):
    """Disable implicit PD; unchanged original gains are applied in Python below."""
    for actuator in cfg.actuators.values():
        actuator.stiffness=0.0
        actuator.damping=0.0
    return cfg

def apply_explicit_pd_feedforward(robot, target, velocity_target=None):
    """One bounded total PD+g command, no hidden solver drive.

    Return raw, clipped and saturation mask for independent telemetry. This is
    a simulation model, not identified real servo behavior.
    """
    q=t(robot.data.joint_pos);qd=t(robot.data.joint_vel)
    make=lambda values:torch.tensor([values[n] for n in robot.joint_names],device=q.device,dtype=q.dtype)
    kp=make(spec.IMPORT_TEST_STIFFNESS);kd=make(spec.IMPORT_TEST_DAMPING)
    limits=make(spec.IMPORT_TEST_EFFORT)
    gravity=t(robot.data.gravity_compensation_forces)
    if gravity.shape!=q.shape:raise RuntimeError('Explicit PD requires fixed-base joint-only gravity forces')
    if velocity_target is None:velocity_target=torch.zeros_like(qd)
    raw=kp*(target-q)+kd*(velocity_target-qd)+gravity
    if not torch.isfinite(raw).all():raise RuntimeError('Nonfinite explicit PD+FF')
    clipped=torch.maximum(torch.minimum(raw,limits),-limits)
    if hasattr(robot,'set_joint_effort_target_index'):robot.set_joint_effort_target_index(target=clipped)
    else:robot.set_joint_effort_target(clipped)
    return raw,clipped,torch.abs(raw)>limits

def apply_gravity_feedforward(robot):
    """Add model g(q), bounded by original per-joint effort limits.

    The implicit actuator/solver retains its original configured effort limit,
    but a shared cap on solver drive PLUS external effort is not verified. This
    compensates modeled robot/tray weight, not external ball forces or friction.
    All six joints retain their physical DoFs; only the wrists receive policy offsets.
    """
    gravity=t(robot.data.gravity_compensation_forces)
    if gravity.shape[-1]!=len(robot.joint_names):
        raise RuntimeError('Gravity feedforward requires a fixed-base articulation with joint-only DoFs')
    limits=torch.tensor([spec.IMPORT_TEST_EFFORT[n] for n in robot.joint_names],device=gravity.device,dtype=gravity.dtype)
    if not torch.isfinite(gravity).all(): raise RuntimeError('Nonfinite gravity feedforward')
    command=torch.maximum(torch.minimum(gravity,limits),-limits)
    if hasattr(robot,'set_joint_effort_target_index'):
        robot.set_joint_effort_target_index(target=command)
    else:
        robot.set_joint_effort_target(command)
    return command, (torch.abs(gravity)>limits)

def apply_budgeted_gravity_feedforward(robot):
    """Reserve |FF| from each implicit drive limit before applying both.

    With |drive| <= budget and |FF| <= original limit, the triangle inequality
    bounds their sum by the original limit. Keep original implicit gains.
    This relies on PhysX max-force bounding the drive and must be backend tested.
    """
    ff,saturated=apply_gravity_feedforward(robot)
    limits=torch.tensor([spec.IMPORT_TEST_EFFORT[n] for n in robot.joint_names],device=ff.device,dtype=ff.dtype)
    budget=torch.clamp(limits-torch.abs(ff),min=0).contiguous()
    if hasattr(robot,'write_joint_effort_limit_to_sim_index'):
        robot.write_joint_effort_limit_to_sim_index(limits=budget)
    else:
        robot.write_joint_effort_limit_to_sim(budget)
    return ff,saturated,budget
