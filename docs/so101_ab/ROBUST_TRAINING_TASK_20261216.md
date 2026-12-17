# Robust dynamic balance training task

New IDs: `Rebot-SO101-Dynamic-Balance-Robust-v1` and `Rebot-SO101-Dynamic-Balance-Robust-Play-v1`.

The independent package `source/rebot_lab/tasks/so101_dynamic_balance_robust` subclasses the accepted v1 task. It retains the frozen pose, geometry, reward, termination, 48-dimensional observation history, two wrist actions, original gains and budgeted gravity feedforward. The old task and policies remain unchanged.

At every reset, each reset environment independently samples uniformly:

| Parameter | Choices |
|---|---|
| Ball xy/velocity observation delay | 0 / 50 / 100 ms |
| Physics target command delay | 0 / 25 / 50 / 75 ms |
| Target acceptance deadband | 0 / 0.2 / 0.4 degrees |
| Static/dynamic Coulomb friction scale | 0.5 / 1 / 2 |

This gives synthetic model uncertainty, not identified real servo dynamics or rolling resistance. Parameters remain fixed within an episode. A sampled all-ideal combination has probability 1/108; separate deterministic ideal evaluation is still required.

The command and observation rings are vectorized across environments. Command history is written every physics step, observation history once per control tick. Observation delay applies only to the first four ball-state components before the original four-frame observation manager history. The other components retain v1 semantics. With zero command delay and deadband the original 20 Hz held target is preserved; otherwise delayed targets pass the acceptance deadband then a 2 degree/second physics slew. All requested offsets remain within 5 degrees. A partial reset clears only the selected environments' queues, not other episodes and not newly sampled parameters.

Both ball and all robot collision shapes, including the tray and fingers, use the same per-environment sampled friction scale. The original PhysX material coefficients are cached before any perturbation. Each reset scales from this original, updates only reset environments, reads back PhysX coefficients and fails on mismatch; restitution is unchanged. Readback lives in `action.material_readback`. This API includes a CPU synchronization at reset; the per-step delay implementation has no per-environment GPU scalar extraction. The existing shared gravity-feedforward helper retains its previously reviewed API costs.

Configuration overrides for deterministic checks: `robust_obs_delay_ms`, `robust_command_delay_ms`, `robust_deadband_deg`, `robust_friction_scales` are tuples and may each be set to a single choice before environment construction. Sampled values, delay step counts and reset counts are exposed on the `wrist` action term.

Runner experiment is `so101_dynamic_balance_robust_v1`, max iterations 600, initial learning rate 3e-4 (existing adaptive schedule retained). Warm-start checkpoint handling is performed by the main training command; the package does not alter checkpoint files.

CPU validation `tools/check_so101_robust_buffers.py` passed: 12 environments over 1200 physics steps exactly match the scalar evaluation queue/deadband/slew logic; observation queue, duplicate-tick calls and partial reset checks have zero numerical discrepancy. Syntax compilation passed. GPU checks of the complete environment, fixed ideal/combined trajectory equivalence, randomization/readback and subsequent training are separate main-agent steps.
