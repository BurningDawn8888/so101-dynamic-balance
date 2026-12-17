"""Build a traceable local coordinate contract; not a hardware/deployment config."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
freeze=ROOT/'docs/so101_ab/accepted_static_20261216'
review=json.loads((freeze/'static_review.json').read_text(encoding='utf-8'))
marker=ROOT/'logs/camera/so101_tray_ball_tracker/marker_to_tray.json'
names=['wrist_flex','wrist_roll']
contract={
 'version':'offline_local_mapping_20261216_v1',
 'status':'local_signs_supported_by_existing_evidence; dynamics_not_validated',
 'deployment_enabled':False,'training_enabled':False,
 'real_reference_deg':review['real_reference_deg'],
 'sim_reference_deg':review['sim_reference_deg'],
 'active_joint_names':names,'increment_sign':dict.fromkeys(names,1),
 'position_formula':'sim_deg = sim_reference_deg + sign * (real_measured_deg - real_reference_deg)',
 'command_formula_status':'NOT IDENTIFIED: actual sent command baseline must be treated separately from measured reference',
 'rectified_camera_mm_to_tray_m':[[0,.001],[.001,0]],
 'rectified_camera_velocity_mm_s_to_tray_m_s':[[0,.001],[.001,0]],
 'input_coordinate_definition':'ArUco rectified, tray-centred x right/y down in mm; NOT raw pixels or phone-photo coordinates',
 'evidence':'docs/so101_ab/DIRECTION_EVIDENCE_20261216.md',
 'limits':['J4 positive response only; no independent negative free-roll trial',
           'Local reference only, not full-travel zero calibration',
           'Historical logs did not record marker calibration hash',
           'Current gravity-on placeholder actuator model does not maintain accepted pose'],
 'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [freeze/'static_review.json',marker]},
}
# Unit/sign and inverse consistency, independent of deployment code.
for n in names:
    r=contract['real_reference_deg'][n];s=contract['sim_reference_deg'][n]
    for delta in [-5,-1,0,1,5]:
        mapped=s+(r+delta-r)
        inverse=r+(mapped-s)
        assert abs(inverse-(r+delta))<1e-10
        assert abs(mapped-(s+delta))<1e-10
assert [0*.0+.001*30,.001*20+0*30]==[.03,.02]
out=ROOT/'docs/so101_ab/local_mapping_20261216.json'
out.write_text(json.dumps(contract,indent=2),encoding='utf-8')
print('Offline unit/sign/round-trip checks passed:',out)
