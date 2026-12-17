# Research snapshot contents

This repository archives the SO-101 dynamic ball-balancing project as of December 16, 2026, including unsuccessful iterations and their evidence.

## Included

- Original upstream source and history, with SO-101 extensions in `source/`, `scripts/`, `real/`, and `tools/`.
- Accepted geometry, local joint-coordinate mapping, derived collision assets, and review documents in `docs/so101_ab/` and `assets/so101/`.
- Required SO-ARM100 SO101 simulation meshes and URDFs under their original `external/SO-ARM100/Simulation/SO101/` paths, including the local cardboard-paddle derivative. See the upstream license and `docs/third_party_snapshot.json`.
- Training checkpoints, saved training configurations, TensorBoard events, calibration records, hardware logs, and evaluation records under `logs/` and `output/`.
- English illustrated paper PDF (version 9), English manuscript, build scripts, figure sources, finished figures, and replay videos in `output/paper_so101_20261216/`.
- Original hardware video and paired assembly photographs in `docs/paper_inputs/`.
- Workspace-level plans and launchers copied into `docs/workspace_archive/` for historical reference.

## Excluded from the current published version

- Chinese README, Chinese paper PDF/Word and manuscript versions, and the English paper Word export.

## Intentionally not uploaded

- Installed Isaac Lab, Python/Conda environments, application packages, credentials, and machine caches.
- Other third-party dependency checkouts; their upstream locations and exact snapshot commits are recorded in `docs/third_party_snapshot.json`.
- Repeated rendered replay frames, annotated duplicate frames, paper layout-review images, temporary files, and superseded PDF/Word builds. The source manuscripts, replay records, generation scripts, current figures, and final video exports remain available.

This is a research archive, not a machine image or a claim of portable one-click installation. Existing Windows launchers reference the original `C:/PlayBall` layout and local Python environments. Configure these paths on another machine. Hardware calibration and ports are device-specific; inspect them before operating another arm.

The accepted mechanical configuration and policy parameters are preserved. Creating this archive does not run training, connect to the arm, or change motion limits.
