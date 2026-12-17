# RealResponse v2 task implementation

Independent task `Rebot-SO101-Dynamic-Balance-RealResponse-v2` and `-Play-v2`, config class `SO101RealResponseEnvCfg`. Existing robust-v1 task is unchanged. References, geometry, torque budgets, physical drives, observation layout and requested action limits inherit the accepted configuration.

`output/real_actuator_fit_20261216/fit.json` supplies a descriptive asymmetric play operator followed by a first-order filter, with per-joint delayed input. Physics-step filter output becomes the original physical position drive target. The old command deadband/delay buffer is bypassed; no two command filters are stacked. The physical PD dynamics remain, so fitted effective lag plus PD may double-count lag: actual-command playback through physics must be checked before trusting this environment.

Per-reset, independent joint scales 0.8/1.0/1.2 multiply widths, tau and delay. Observation delays and contact friction randomization retain robust-v1 defaults. These scales express uncertainty, not measurements of an identified distribution. Fixed evaluation uses `response_scale_choices=(1.,)`. `response_enabled=False` bypasses response filter for ideal regression. The inherited 48 observation dimensions never expose sampled parameters.

CPU checks: `tools/check_so101_response_filter.py` verifies asymmetric stick/reversal, independent reset, delayed samples and exponential lag. Compile checks pass. No hardware or GPU was accessed during implementation.
