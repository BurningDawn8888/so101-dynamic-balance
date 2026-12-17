"""Audit saved encoder coordinates against URDF; never writes motor calibration."""
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
from rebot_lab import so101_spec as spec
from rebot_lab.urdf_fk import UrdfChain

pose_path = ROOT / 'logs/calib/so101_manual_level_reference.json'
cal_path = Path.home() / '.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json'
pose = json.loads(pose_path.read_text(encoding='utf-8'))
cal = json.loads(cal_path.read_text(encoding='utf-8'))
tree = ET.parse(spec.PADDLE_PROTO_URDF).getroot()
rows = []
for name, angle in zip(pose['joint_names'], pose['measured_arm_deg']):
    c = cal[name]
    mid = (c['range_min'] + c['range_max']) / 2
    joint = tree.find(f"joint[@name='{name}']")
    limit = joint.find('limit')
    rows.append(dict(name=name, measured_deg=angle,
                     reconstructed_position_ticks=mid + angle * 4095 / 360,
                     calibrated_midpoint_ticks=mid, homing_offset_ticks=c['homing_offset'],
                     range_deg=(c['range_max']-c['range_min'])*360/4095,
                     urdf_limits_deg=[math.degrees(float(limit.get(k))) for k in ('lower','upper')],
                     urdf_axis=joint.find('axis').get('xyz'),
                     physical_offset_deg=None, physical_direction=None,
                     status='unverified: no measured CAD-frame correspondence'))
chain = UrdfChain(spec.PADDLE_PROTO_URDF, 'paddle')
angles = dict(zip(pose['joint_names'], pose['measured_arm_deg']))
normal = chain.fk([math.radians(angles[n]) for n in chain.joint_names])[:3, 2]
report = dict(source=str(pose_path), saved_at=pose['saved_at'], calibration_source=str(cal_path),
              joints=rows, direct_substitution_tray_normal=normal.tolist(),
              direct_substitution_tilt_deg=math.degrees(math.acos(max(-1, min(1, normal[2])))),
              verified_physical_mapping=False,
              findings=[
                  'Saved values are encoder coordinates, not independently measured URDF joint angles.',
                  'LeRobot DEGREES uses (position - recorded range midpoint) * 360 / 4095.',
                  'Homing offsets are encoder-register offsets; adding them again to normalized angles is invalid.',
                  'J5 range 0..4095 is assigned in software, not measured mechanical stops.',
                  'A single level pose cannot identify four joint offsets and four directions.',
                  'Old joint map ties a different real reference to an ideal simulated pose; it is not a physical calibration.',
              ])
out = ROOT / 'logs/calib/so101_joint_reference_audit.json'
out.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
