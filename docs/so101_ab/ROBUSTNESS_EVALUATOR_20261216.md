# Robustness evaluation interface

`scripts/evaluate_so101_robustness.py` is an independent simulation audit. It does not edit task defaults, assets, policy weights or hardware. Default evaluation is eight paired zero-initial-velocity starting positions for 20 seconds. Use the same seed in all profiles.

Example (supply the accepted checkpoint path):

```powershell
& C:\PlayBall\IsaacLab3\isaaclab.bat -p scripts\evaluate_so101_robustness.py --checkpoint PATH --profiles ideal delay deadband friction_low friction_high combined --obs-delay-ms 100 --command-delay-ms 75 --deadband-deg 0.4 --friction-low 0.5 --friction-high 2 --friction-scale 2 --seed 20261216 --visualizer none
```

Optional `obs_only` and `command_only` profiles separate the two delays. Requested delays are rounded up to the relevant sample interval and effective delays appear in summary. Observation delay operates only on ball xy/vxy before observation history; other state and action history retain the original task semantics. Duplicate observation calls within one control tick do not advance the queue. Queue startup repeats the initial observation; per-environment reset clears history to its new initial observation.

The command delay is a physics-step target FIFO, followed by an acceptance deadband relative to the last accepted target, then a 2 degree/second slew. It is not policy-action delay or identified physical motor lag. The ideal path with zero command delay and zero deadband preserves the original 20 Hz held target exactly; the perturbed command path adds the stated physics-step slew. Thus its effect includes that command-chain smoothing. The original 5 degree target range, model gains and budgeted gravity feedforward remain unchanged.

Material changes scale static/dynamic Coulomb coefficients on the ball and all robot collision shapes (including tray and fingers); restitution is unchanged. PhysX get/set/get verifies readback and saves full coefficients for each profile. This is not a rolling-resistance or breakaway-friction identification model. Limited sensitivity to this scale is a valid result.

Output: root summary list plus `<profile>/summary.json` and 20 Hz `frames.jsonl`. Frames include raw/received prehistory observations, actor input history, action, requested/delayed/accepted/sent wrist offsets, full joint targets/positions, ball position/velocity, first-episode alive mask and reset flags. Termination frames are already auto-reset by the environment and explicitly flagged; failed environments cannot contribute later success. The first-failure position is not recoverable from these post-reset rows. Comparison should use the last preceding valid row and failure time, not assume the reset point was the failure point.

Only syntax validation was performed by the implementation agent. GPU validation, including ideal profile reproducing the original result and material API compatibility, is pending main-agent execution. The perturbation values above are sensitivity proxies supported by the companion evidence report; they are not precise real-servo calibration.
