"""Response-only V6 environment; no new training or geometry edits."""
from pathlib import Path
from isaaclab.utils import configclass
from .env_cfg import SO101RealResponseEnvCfg
from .long_response import LongResponseAction,reset_long_scene

DATA=Path(__file__).resolve().parents[4]/'output/seven_run_response_20261216'

@configclass
class SO101SevenRunResponseEnvCfg(SO101RealResponseEnvCfg):
    task_version='so101_seven_run_response_v6_20261216'
    response_fit_path=str(DATA/'simulation_fit.json')
    long_response_fit_path=str(DATA/'fit.json')
    j5_response_blends=(0.,.5,1.)
    randomize_held_history=True
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s=30.
        self.actions.wrist.class_type=LongResponseAction
        self.events.reset_scene.func=reset_long_scene

@configclass
class SO101SevenRunResponseEnvCfg_PLAY(SO101SevenRunResponseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs=1
        self.events.reset_scene.params['evaluation']=True
