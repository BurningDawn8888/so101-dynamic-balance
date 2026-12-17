# so101_dynamic_balance_v1_20261216

First simulation baseline, not identified real hardware dynamics. Fixed frozen reference `docs/so101_ab/accepted_static_20261216/static_review.json`. Collision-only asset `assets/so101/contact_v1/so101_contact_v1.urdf` (overridable via SO101_DYNAMIC_URDF); no fallback to old collision asset.

Control: 20 Hz, physics120 Hz, actions2, ±5° relative wrist reference, slew2°/s. Every physics substep maintains all six joint targets and applies ideal gravity compensation with each implicit drive budget reduced by abs(feedforward), bounding their summed torque by the original effort limit. Original implicit gains are preserved. The rejected 120 Hz explicit-PD variant is not used. J1–J3/J6 are not policy actions.

Observation:12×4=48, ordered ball local xy(m), ball local velocity xy(m/s), wrist reference offsets(rad), wrist velocities(rad/s), actual limited wrist targets relative reference(rad), age(s), valid. First baseline age=0/valid=1: ideal sim observations, no camera lag/randomization claim. Rotation compensation included in relative velocity.

20s episodes. No absolute level/Cartesian end-effector pose rewards. Ball friction .25/.20, restitution .05, no parameter randomization yet. Training starts from zero ball velocity; dynamic velocities emerge during rollout. Initial-speed and latency curricula remain future extensions.

Evaluation v1 has eight explicit local-XY start points in `mdp.reset_scene`, deterministic env_id modulo8. Points in mm: (0,0), (35,0), (5,40), (5,-40), (30,30), (30,-30), (55,0), (55,40). Training uses points 1�5 (zero-based) with +/-2 mm jitter. Negative-X finger centreline starts are excluded only at reset, never as a runtime proximity stop. This is smoke evaluation, not the planned200-scene multi-seed acceptance set. CPU closest-triangle checks of nominal points and +/-2 mm corner jitter found minimum sphere-to-gripper clearance 3.36 mm at centre; all eight points clear. Derived-asset PhysX free-reset probes displaced each ball less than 0.001 mm. Evidence: logs/validation/so101_collision_hulls.json and the parent contact probe report.

No old checkpoint resume. Default256 parallel envs is only configuration; main agent controls smoke/actual training launch after drive/contact acceptance.
