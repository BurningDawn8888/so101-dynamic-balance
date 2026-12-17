"""SO-101 constants shared by import checks and Isaac Lab viewers."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "SO-ARM100"
ASSET_ROOT = UPSTREAM_ROOT / "Simulation" / "SO101"
URDF_PATH = ASSET_ROOT / "so101_new_calib.urdf"
PADDLE_PROTO_URDF = ASSET_ROOT / "so101_cardboard_paddle_proto.urdf"
PADDLE_GRIPPER_CLOSED = -0.17332894630360846  # mesh-fit closure around 2 mm tray; simulation radians
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_JOINT_NAMES = JOINT_NAMES[:-1]
EE_LINK = "gripper_frame_link"
BASE_LINK = "base_link"
DEFAULT_JOINT_POS = {name: 0.0 for name in JOINT_NAMES}
# Conservative import-test gains, not an identified STS3215 motor model.
IMPORT_TEST_STIFFNESS = {name: 12.0 for name in ARM_JOINT_NAMES} | {"gripper": 4.0}
IMPORT_TEST_DAMPING = {name: 0.6 for name in ARM_JOINT_NAMES} | {"gripper": 0.2}
IMPORT_TEST_EFFORT = {name: 3.0 for name in ARM_JOINT_NAMES} | {"gripper": 1.0}
IMPORT_TEST_VELOCITY = {name: 2.0 for name in ARM_JOINT_NAMES} | {"gripper": 1.0}
SIM_DT = 1.0 / 120.0


class REACH:
    """Deterministic simulation-only bootstrap task."""
    SAFE_LIMIT_FACTOR = 0.70
    TARGET_X = (0.259746, 0.329746)
    TARGET_Y = (-0.045, 0.045)
    TARGET_Z = (0.211769, 0.281769)
    RESAMPLE_S = 2.0
    EPISODE_S = 6.0
    EMA_ALPHA = 0.3
    RESET_RANGE = 0.12
    OBS_DIM = 18
    ACT_DIM = 5
    DECIMATION = 4
    CONTROL_DT = SIM_DT * DECIMATION


class PADDLE_REACH:
    """Simulation-only bootstrap task for a level 150 mm cardboard paddle."""
    SAFE_LIMIT_FACTOR = 0.70
    # Conservative box around the verified zero-pose paddle centre.
    TARGET_X = (0.375, 0.425)
    TARGET_Y = (-0.035, 0.035)
    TARGET_Z = (0.205, 0.245)
    RESAMPLE_S = 4.0
    EPISODE_S = 6.0
    EMA_ALPHA = 0.15
    RESET_RANGE = 0.08
    OBS_DIM = 21
    ACT_DIM = 5
    DECIMATION = 4
    CONTROL_DT = SIM_DT * DECIMATION

