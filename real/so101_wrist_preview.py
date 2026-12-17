"""Offline wrist-only first-step preview. No serial or camera access."""
import json
import numpy as np
import so101_ball_center_shadow as s


def main():
    pose = json.loads((s.ROOT / "logs/calib/so101_manual_level_reference.json").read_text())
    mapping = json.loads(s.DEFAULT_JOINT_MAP.read_text())
    if any(tuple(d["joint_names"]) != s.ARM_NAMES for d in (pose, mapping)):
        raise ValueError("Joint order mismatch")
    ref = np.array(pose["measured_arm_deg"])
    q = np.array(mapping["sim_reference_rad"], np.float32)
    transform = np.array(mapping["camera_xy_to_policy_xy"])
    model = s.Policy(s.DEFAULT_POLICY.with_suffix(".pt"))
    print("Measured reference", pose["saved_at"], ref.round(3))
    print("Measured minus slider (deg)", (ref - pose["desired_arm_deg"]).round(3))
    for xy in [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30)]:
        obs = np.zeros((1, 21), np.float32)
        obs[0, :5] = q
        obs[0, 10:12] = transform @ xy / 1000
        obs[0, 12] = .021
        delta = np.degrees(s.decode_action(model(obs), q) - q) * mapping["direction"]
        if not np.isfinite(delta).all():
            raise ValueError("Invalid output")
        print(xy, "mm J4/J5 deg", delta[3:].round(3), "omitted J1-J3", delta[:3].round(3))


if __name__ == "__main__":
    main()
