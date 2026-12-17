# Sim-to-Real Dynamic Ball Balancing on a Tray Driven by a Low-Cost Robotic Arm
## An End-to-End Experimental Study of Assembly Verification, Response Identification, and Learned Waiting

Experimental research manuscript. Data cutoff: December 16, 2026. English edition translated from the illustrated Chinese manuscript, version 9.

### Abstract
Ball-on-tray control with a low-cost robotic arm is affected by joint-zero discrepancies, grasp geometry, visual latency, servo hysteresis, and surface friction. Using an SO-101 arm, this paper reconstructs the complete development process from small-motion hardware checks to neural-network-based dynamic balancing, drawing on project documents, training records, an accepted static model, and frame-level hardware logs. The study first distinguishes motor readings from physical model configurations and corrects gripper collision geometry and simulation actuation. Hardware logs then inform an effective actuator-response model, with parameters selected using entire held-out runs. Learning incorporates nonzero initial velocities, intermittent disturbances, target memory, a learned update gate, and soft slew-rate limiting to balance recovery, waiting, and movement expenditure. In the same development evaluation scenarios, V12 increases nominal-condition three-window recovery counts from 55/66 for V10 to 62/66 and reduces total commanded wrist travel from 106.09° to 61.64°. Under stress conditions, however, recovery falls from 55/66 to 53/66, so the improvement is not universal. Six complete 30 s hardware closed-loop trials followed by 15 s read-only observation show that these simulation gains have not transferred reliably: the ball continues to move back and forth, mean distance from the center during control is 45.3–55.4 mm, and the ball may settle outside the central region during the observation tail. The results show that retaining a network target does not imply a stationary motor, crossing the center does not constitute dynamic recovery, and geometric acceptance does not establish valid dynamics. The contribution is a traceable engineering evidence chain, negative results, and a verification pathway, rather than a claim that hardware dynamic balancing has been solved.

Keywords: low-cost robotic arm; dynamic balancing; reinforcement learning; sim-to-real transfer; actuator hysteresis; learned waiting

### Reader's Guide
This paper starts at the beginning of the task and retains incorrect assumptions, rejected models, and unsuccessful training outcomes. Early operator feedback is treated as qualitative observation; quantitative results come from saved logs and analysis files. Evaluation criteria changed between stages and are explicitly identified rather than merged into a continuous success-rate curve. No authors, affiliations, funding, or submission details have been invented. This is an engineering study on a single platform, not a publication claim supported by independent replication.

## 1 Research Problem: Recovering Motion Rather Than Maintaining Absolute Level

The task is to use wrist motion to tilt a tray so that a moving ball returns to a neighborhood of the center after disturbances and remains recoverable under subsequent disturbances. Temporary tray inclination is a necessary control action. A ball crossing the center often still has substantial velocity, requiring anticipatory braking or a pause while earlier actions and inertia take effect. Consequently, neither keeping the tray horizontal at all times nor reaching the center at one final instant is an adequate definition of dynamic balancing.

The project began with small hardware motions. Positive and negative J4 tests, both unloaded and with the tray, checked visible motion, direction, and return behavior. Larger ball-carrying motions then revealed important effects: returning the tray to its original pose did not return the ball to its original position, while another J5 motion sent the ball to a corner. These observations show that joint return and ball recentering are not equivalent. Without synchronized velocity measurements they cannot identify a friction coefficient, but they do reject the idea that simply restoring tray orientation solves the task.

Early development overemphasized precise homing, a stationary ball before startup, and settling within a narrow central region. This led to repeated calibration and startup refusals. Repeated clarification of the dynamic-balancing objective reframed the task around three decisions: when to correct, when to wait, and when to brake. Hardware travel, operating speed, and observation-validity constraints remain necessary; subdegree precision that low-cost servos struggle to achieve should not become the task objective. Current project rules likewise prioritize dynamic recovery over static precision. [[S01]]

![03_process.png|Figure 1. End-to-end research workflow. Arrows indicate the development sequence driven by evidence; they do not mean that every stage has passed final hardware validation.]

The evidence is organized around three questions: whether physical configuration and contact geometry support credible simulation; whether an effective model covers the nonideal responses in the logs; and whether reducing motion and learning to wait preserves recovery and transfers to hardware.

## 2 Experimental Platform, Mounting, and Initial Hardware Issues

### 2.1 Hardware and Joint Roles
The platform comprises an SO-101 arm, a rimmed cardboard tray, a ball, a surface liner, and an overhead camera. The simulation uses nominal geometry of approximately 170 mm × 170 mm for the tray, a 10 mm rim, and a 40 mm ball. These are model settings, not metrologically certified hardware measurements. J4 and J5 regulate tray motion; J1–J3 retain the reference configuration, and J6 retains the grasp configuration rather than being opened or closed by the network. Commanded target offsets remain within ±5°, with target slew rate no greater than 2°/s. [[S02]]

The tray enters the gripper from the front, with the upper and lower fingers on opposite sides of the base plate. In a top view, the upper finger is visible while the base plate hides the lower finger. Modeling must simultaneously reproduce insertion depth, upper/lower contact, and whole-arm configuration. An extra connecting strip cannot substitute for the actual mounting, and rotating only the tray cannot compensate for an incorrect wrist pose. Figure 2 shows photographs of the same pose used for assembly checks, cropped without changing the structure.

![01_real.png|Figure 2. Operator-provided side and top views of the hardware. The side view retains the complete arm; the top view emphasizes insertion of the tray base into the gripper and occlusion of the lower finger. Source: paired photographs from December 16, 2026.]

Table 1 separates measured and modeled quantities, explaining why a single angle error cannot describe every issue. Motor readings are joint coordinates, ball position is expressed in tray coordinates, and image left/right also changes with viewpoint. Any discussion of correction direction must identify its coordinate frame.

|Component|Directly recorded or configured quantity|Quantity it cannot directly replace|
|J4/J5 motors|Sent targets; encoder angles|Actual tray inclination; ball acceleration|
|Overhead camera|Images; marker IDs; detected ball center|Contact force; physical departure from the tray|
|Tray and ball|Model dimensions; ball position on the tray|Spatial friction field; cardboard deformation|
|Neural network|Target output; update gate|Actual motor standstill; successful recovery|

Table 1. Experimental quantities and their physical meanings. Subsequent analysis checks these levels separately.

### 2.2 From Coarse Adjustment to Logged Operation
An early restricted 5 s closed-loop run stopped after elbow_flex reported status 16. The log establishes a motor alarm, but the code alone does not establish a specific fault or load-related cause. Because the follower arm could lose position holding after teleoperation exited, development added a manual J2–J5 adjustment interface, angle saving, and exit with torque retained. Practical increments such as 0.5° were added instead of asking the operator to adjust by feel to within 0.1°.

These tools establish repeatable initial conditions and check available motion margins; they do not imply that there is one mandatory, absolutely level pose. A later unified interface brought connection, read-only observation, manual adjustment, and test initiation together, reducing hidden state across windows. Explicit buttons replaced repeated text confirmations. Interface complexity matters experimentally: opaque startup refusals alter how the operator places the ball or adjusts the arm, changing trial initial conditions.

### 2.3 Surface Changes and Rolling-Onset Calibration
Uneven cardboard roughness was proposed as a possible contributor, and a liner was added. After installation, the ball rolled toward the same corner from several locations, prompting releveling and a newly saved measured reference. Data before and after the surface change cannot be treated as one friction condition. Likewise, an operator check that the ball could remain approximately stationary at five locations is an initial-state check, not a dynamic-recovery test.

Three negative-J5 trials with the liner produced 353 camera frames. Rolling onset was detected when leftward displacement reached at least 5 mm in two successive frames. Alignment with the latest preceding joint feedback gave offsets of −1.14°, −0.79°, and −0.79°. These values depend on sampling and ball position: they describe joint response at onset detection, not directly the tray's rolling-onset tilt angle. [[S03]]

|Trial|Initial ball x,y (mm)|Detected offset (°)|Mean lateral speed during threshold crossing (mm/s)|Minimum radius (mm)|
|1|27.01, 3.81|−1.14|36.6|14.59|
|2|43.61, 2.24|−0.79|65.9|15.54|
|3|22.48, 8.92|−0.79|30.5|10.05|

Table 2. Three negative-J5 calibrations with the liner. Initial positions differ, so speed differences alone do not establish surface nonuniformity. Return observation lasted only about 0.52–0.53 s and cannot establish long-term return behavior.

## 3 Geometry and Joint Zeros: From Matching Numbers to Matching Physical Poses

### 3.1 Why Directly Copying Motor Angles Failed
Early simulations showed a vertical tray, incorrect gripper orientation, and J2–J5 configurations unlike the hardware. An audit found that saved motor angles and URDF joint coordinates did not inherently share physical zero positions. Substituting an early set of measured angles directly produced a tray normal about 86.1° away from vertical. This establishes a mapping problem, but does not uniquely identify which joint direction or zero is wrong. [[S04]]

Encoder normalization, mechanical installation, and CAD coordinates are distinct layers. Adding homing_offset again to normalized angles, or simply scaling recorded motor travel into URDF travel, lacked sufficient justification. Static photographs also cannot identify a joint's positive motion direction. The project therefore checked saved measured parameters against side and top photographs of the same pose, rather than accepting numerically matching angles with visibly incorrect geometry.

### 3.2 Static Review, Freezing, and Its Limits
An approximate side-projection fit using manually marked axes and tray endpoints yielded a maximum candidate-point residual of 4.393 pixels. This is an internal fitting residual, not an independently established angular calibration accuracy. A previous viewer that wrote joint readings without stepping physics could retain stale mesh positions. Static review was therefore moved to a USD scene constructed with independent forward-kinematic transforms, with policy and hardware connections disabled, followed by operator review of side and top views.

|Joint|Frozen measured reference (°)|Corresponding model reference (°)|Interpretation|
|J1|3.604|3.604|Base heading reference|
|J2|−47.429|−63.369|Different coordinate zero|
|J3|46.286|50.660|Different coordinate zero|
|J4|15.692|12.713|Local wrist reference|
|J5|88.044|2.750|Substantial wrist coordinate difference|

Table 3. Frozen configuration corresponding to parameters saved at 10:20:16 on December 16, 2026. Different coordinate values need not imply different physical poses, and equal values do not establish pose agreement.

![02_static.png|Figure 3. Side and top screenshots of the accepted static model, from the accepted_static_20261216 snapshot. Acceptance covers the displayed configuration, not full-range zeros, motion directions, or grasp mechanics.]

The subsequent local mapping is q_sim = q_sim,ref + s·(q_real − q_real,ref). Logs support local trends in both J5 directions and positive J4; no independent negative-J4 record was found. The selected signs are consistent with this evidence, not a full bidirectional calibration of every axis. The frozen static file retains its historical static-review-only status. Separate verification reports establish later eligibility for physical simulation rather than rewriting history to imply earlier approval.

## 4 From Static Appearance to a Runnable Physical Model

### 4.1 Spurious Filling of the Gripper Collision Geometry
Correct static geometry does not guarantee correct ball contact. Import inspection confirmed box collision shapes for the tray base and four rims, while gripper meshes used convex hulls by default. A convex hull filled a concave fixed-finger shell, introducing collision material where none existed. On a finite grid sampled at the base-plate midplane, the shell hull covered 411 points while the original triangle mesh covered none, identifying spurious filling rather than intended physical contact. [[S05]]

The repair replaced only the confirmed problematic fixed-finger-shell collider with 72 convex pieces, preserving visuals, joints, inertia, tray surface, and the real upper finger. On the same 12,000 random samples, falsely filled points fell from 3,016 to 119, a 96.05% reduction; none of the 1,956 samples inside true material were lost. Residual filling remains, and finite sampling cannot prove correctness throughout continuous space. PhysX probes at eight specified spawn points moved less than 0.001 mm, with base and rim responses retained, supporting further experiments at the checked starting locations.

The tray and gripper use an equivalent fixed connection representing an already secure grasp. It does not calculate clamping force through live frictional contact, so the tray staying attached is not a validation of real grasp slip resistance. Space occupied by the real upper finger must remain; deleting that collision shape to enlarge the ball's free region would be inappropriate.

### 4.2 Drive Stability and Gravity Compensation
With gravity enabled, the original drive deviated from its target. The project compared ordinary gravity feedforward, explicit PD with feedforward, and budgeted implicit PD with feedforward. At 120 Hz, the explicit approach exhibited oscillations near 114.59°/s and was rejected despite small angle errors at some instants. Steady-state angle error alone can therefore conceal serious dynamic numerical problems. [[S06]]

The selected baseline retains implicit PD, uses model gravity feedforward f = clip(g(q), −L, L), and allocates an implicit-drive budget b = max(0, L − |f|). If the backend respects that drive budget, the triangle inequality bounds combined actuator torque by L; contact impulses are excluded. A 12 s check found maximum joint speed of 0.947°/s, maximum settled-phase speed of 0.00197°/s, zero base drift, and agreement between joint-based forward kinematics and rigid-body transforms.

These checks validate numerical stability and interface consistency for the specified model. Gravity feedforward is not a real-servo mechanism identified from logs, and approximate torque telemetry is not an independent measurement of total backend torque. Hardware response must still be incorporated; otherwise replay can show unrealistically immediate movement and braking.

## 5 Evolution of Vision, Logging, and the Hardware Interface

The overhead camera establishes tray coordinates from surrounding markers and detects the ball center. Early messages such as insufficient markers, stale frame, and too close to the rim conflated different failure modes. Visible video does not establish successful marker detection, perspective mapping, and ball detection; four markers visible to a person do not mean that all four IDs were recognized in that frame. Improvements display the full image, detected and missing IDs, ball center, and position regions, while recording acquisition, detection, publication, and control-consumption stages separately. [[S07]]

A stale-frame warning means that the observation consumed by control exceeds an age threshold, not necessarily that the camera has no image. One requested 30 s run contained only 21.187 s of effective control before frame age exceeded 150 ms. A subsequent 60 s read-only camera check returned 1,651 valid frames, a maximum age of 63 ms, and no reproduced fault. There is therefore no evidence directly attributing the old fault to lighting or USB. Stage-level logs should locate the problem rather than repeated lighting changes or relaxed freshness thresholds.

Proximity to a rim must also be distinguished from leaving the tray. A rimmed tray permits ball–rim contact, while an excessively narrow central region prevents dynamic-recovery experiments. Genuine gripper occupancy, lost detection, and physical departure remain different events. One planar projection, radial distance, or missed detection does not establish that the ball crossed the rim. Corner markers should clarify coordinates rather than create opaque precision requirements.

To connect learning with hardware, development added read-only shadow inference, frame-level target and encoder logs, camera timestamps, raw network outputs, and fault-stage records. The unified interface brings observation, adjustment, and startup together. Shadow inference checks input/output contracts, not control effectiveness. Startup depends on valid observation and existing operating constraints, not absolute level or precise subdegree return.

![04_control.png|Figure 4. Learned-control and logging pipeline. Hardware uses real motors, while simulation uses fitted response; an additional simulation filter is not applied to the real hardware. The update gate retains a remembered target, while slew limiting and physical response may continue.]

## 6 Hardware Response Modeling: From Short Logs to Seven Runs

### 6.1 Effective Response and Identifiability
Idealized policy replays often brought the ball exactly to the center without the crossings, reversals, and delayed braking common on hardware. Observation delay, motor hysteresis, and friction variation were therefore introduced, followed by fitting asymmetric lost motion, delay, and first-order response to sent targets and encoder feedback. In this effective model, a direction-dependent hysteresis operator and time delay act on the sent target before first-order dynamics produce a physical drive target. Closed-loop data do not uniquely identify the motor's internal structure.

Target-reference and measured-reference increments must be computed separately. After adjustment, commanded and actual angles differ; subtracting them directly mixes in reference bias. A log's first row may already include a write, so newer records store the initial holding target before the first write, reducing uncertainty of up to one slew-limited step. On short data, delay, deadband, and time constant can compensate for one another. A parameter fitted to zero does not establish the absence of that physical effect.

For example, a target may first advance positively and then reverse. Hysteresis can make an initial portion of the reverse command invisible in the encoder, delay shifts the response in time, and first-order dynamics spread the change gradually. These effects can look similar on a short trajectory. Whole-run holdout comparisons are therefore used instead of interpreting a fitted parameter as a uniquely identified motor constant.

### 6.2 Short-Log Corrections and Degradation Revealed by Longer Logs
The first neural-policy hardware log of about 5 s motivated response refitting. Physical replay of that trajectory reduced J4 RMSE from 0.919° to 0.132° and J5 RMSE from 0.376° to 0.146°. This is reproduction of one short closed-loop response, not generalization to unseen commands. V2 subsequently completed 600 training updates, yet only one of eight fitted-condition evaluations met the then-current final-settling criterion. Correcting motor response does not automatically solve ball control. [[S08]]

Stronger braking and center rewards in V3 produced 7/8, while additional center curriculum in V4 reduced this to 5/8 and also degraded combined-disturbance performance. Newer was therefore not assumed better. The historical criterion required distance ≤10 mm and speed ≤15 mm/s over the final second. It is a settling metric and must not substitute for the later disturbance-based, time-windowed recovery evaluation. [[S09]]

Long-log-driven V5 achieved 11/11 settling under the new response but deteriorated under the old response from 10/11 for the old policy to 3/11. Adapting a model around one hardware trajectory can change compatibility with other responses. Initial positions also expanded to 11 points. Sample sizes and conditions must be reported separately rather than arranged into a monotonic improvement curve. [[S10]]

### 6.3 Whole-Run Selection Using Seven Trials
Seven hardware logs from 15:42:38–15:48:52 were subsequently used, with two entire runs selected in advance for holdout and the other five weighted equally in fitting. This reduces neighboring-sample leakage compared with dividing one curve into temporal segments. New J4 parameters improved both held-out errors and were adopted. New J5 parameters worsened both, so the earlier long-log nominal parameters were retained and the new candidate used only as an uncertainty endpoint. [[S11]]

|Joint / held-out run|Previous RMSE (°)|Candidate RMSE (°)|Selection|
|J4 / 15:43:48|0.156|0.100|Adopt candidate|
|J4 / 15:48:52|0.150|0.126|Adopt candidate|
|J5 / 15:43:48|0.155|0.165|Retain previous|
|J5 / 15:48:52|0.144|0.159|Retain previous|

Table 4. Response selection from seven runs. Because the holdout set informed parameter selection, it remains development validation rather than a final independent test set.

![14_response_selection.png|Figure 5. Actuator-response errors on two entire held-out runs, using the same data as Table 4. The new candidate reduces both J4 errors but increases both J5 errors. The horizontal axis identifies runs by start time; the vertical axis is joint-angle RMSE.]

Figure 5 makes the per-axis selection explicit. Improvement is consistent across both J4 holdouts, whereas the J5 candidate provides no benefit in the same checks. These are motor-angle tracking comparisons, not ball-trajectory errors. Even improvement on both axes would require separate validation of rolling and braking.

The J4 candidate has approximately 1.815° positive hysteresis width, reverse width fitted at the zero boundary, effective delay near 29 ms, and first-order time constant near 47 ms. Physical simulation replay of the two held-out command trajectories yields J4 RMSE of 0.113° and 0.145°, and J5 RMSE of 0.153° and 0.147°, without overwriting joint states each frame. These errors are not hardware startup tolerances and do not establish identified ball friction. Ball friction was not refitted at this stage.

## 7 Reinforcement Learning Method and Version Evolution

This chapter describes observation, network, action, reward, and update implementation using the final V12 saved configuration, reward source code, and model_399.pt. Equations use meters, seconds, and radians unless otherwise stated; figures also use millimeters and degrees for readability. Numerical examples explain the design and are not additional experimental results.

![25_isaac_grid16.png|Figure 6. A 4×4 montage of Isaac Lab screenshots replaying archived evaluation records. Scenes 01–16 appear from left to right and top to bottom, all at t=0.50 s. Each cell is a different scene, not a successive instant from one trajectory. The accepted model was rendered in the actual viewport before assembly of the montage. Script: scripts/render_so101_paper_grid16.py. Data: output/soft_recovery_v12_eval/sampled_gate/nominal/frames.jsonl.]

Figure 6 places the method in its complete robot setting. It shows joint and ball positions at one common time for the first 16 of 22 nominal-condition archived trajectories with seed 20261218. The same camera view supports comparison across initial states; the images are not repeated copies of one motion. They use the accepted configuration and contact geometry, rendered by Isaac Lab and assembled into a montage. This is not a historical training screen, and dynamics were not solved again. Training used 256 parallel environments; the 16 cells illustrate scenario differences, and one instant cannot establish complete dynamic recovery.

### 7.1 From an Idealized Baseline to a Dynamic-Recovery Task
After pose, drive, and collision checks, a new baseline used PPO to learn two-wrist actions. PPO constrains policy updates so that sampled trajectories can support multiple optimization passes. An existing implementation is used here; this paper proposes no new optimizer. [[S12]] The initial idealized baseline used 128 parallel environments, 300 updates, and 20 s episodes. Subsequent delay, deadband, and friction randomization used 256 environments and 600 updates. Dynamics randomization covers model uncertainty, consistent with prior robotic sim-to-real work, but its range still requires evidence from this platform. [[S13]]

After the seven-run response correction, the task introduced nonzero initial velocities and intermittent external disturbances and extended episodes to 30 s. Training disturbance intervals were 7–11 s; evaluation applied disturbances at fixed times of 8 and 18 s. The policy must repeatedly recover from initial motion and two later disturbances, rather than merely approach the center slowly from rest. The center reward retains tolerance to avoid continual correction for tiny position gains, while effective correction and braking remain necessary farther away.

![17_ppo_loop.png|Figure 7. PPO learning loop. Parallel environments generate trajectories; rewards and value estimates guide policy updates, followed by resampling. This diagram explains the training mechanism and is not an experimental curve.]

The learned object is a mapping from observation history to an action distribution. The actor chooses candidate wrist targets and an update gate. The critic estimates future cumulative return to help determine whether an action is better than expected. No correct trajectory is prescribed for each initial state. Outputs change through action sampling, observed ball motion, and accumulated rewards. Deployment runs the trained actor; hardware tests do not update network parameters online.

In one sampling step, ball position and velocity enter the observation, the policy produces an action, target memory and slew limiting process it, and actuator/ball motion produce the next observation and reward. Stored actions and probabilities support PPO updates; value estimates support advantage estimation. PPO constrains policy updates, but does not guarantee that every new version improves or replace deployment speed and travel limits.

Braking is not a separate output label. The network still outputs wrist targets; anticipatory changes can be reinforced if they reduce future speed and overshoot and improve cumulative return. Waiting is likewise not a prescribed dwell time at a particular location; it retains an earlier target through the update gate. Whether timing is appropriate must be judged jointly from recovery, continuous speed, and actual movement.

|Learning element|Role in this project|Interpretation to avoid|
|Observation history|Ball motion, wrist state, targets, and memory|Finite history does not fully reveal internal hysteresis|
|Action output|Candidate wrist targets and memory update decision|No direct ball trajectory output or separate brake command|
|Reward|Centering, velocity, recovery, and movement costs|High reward does not automatically mean hardware balance|
|Value estimate|Comparison of downstream returns|Not an exact physical prediction of future motion|
|Development evaluation|Version comparison under fixed disturbances|Training reward alone cannot select the final policy|

Table 5. Reinforcement-learning components and experimental roles. This describes the implemented method, not a new PPO algorithm.

### 7.2 Observations, Target Memory, and a Learned Update Gate
Early observations contained 12 features per frame: two ball positions, two ball velocities, two relative wrist angles, two wrist velocities, two applied targets, and two constants. Four frames formed 48 inputs. Target-memory versions added two remembered targets, giving 14×4=56 inputs. The network outputs two wrist targets and one update gate. A positive gate replaces the remembered target; otherwise the previous target is retained. Physical evolution continues in either case.

![18_memory_gate.png|Figure 8. Observation history, policy network, and target memory. V12 inference uses mean wrist outputs and samples the update gate. The gate sign decides whether to overwrite memory; it does not directly stop a motor.]

For illustration, suppose the remembered target is +2° but the slew-limited sent target has reached only +0.5°. If the network chooses hold, memory remains +2°, and the limiter may still advance the next sent target. This is a variable-level example, not hardware measurement. Without observing the remembered target, identical ball positions and wrist angles can correspond to different unfinished targets, making future response difficult for the policy to infer.

Four-frame history and explicit memory therefore address partial state information. They do not fully reconstruct friction, backlash, or camera delay. A change in control frequency also changes the actual time span covered by four frames, motivating the later timing comparison between simulation and hardware.

This design encountered failures. The first intermediate V8 model recovered in 20/22 nominal scenes but held for only 0.0379% of the time, nearly ignoring the waiting output. Later changes replaced holding the current slew-limited target with holding the remembered final target and exposed memory in the observation, reducing hidden execution history. In V9, directly thresholding the mean gate also caused overly long waits; sampling from the training distribution produced different recovery behavior. Inference mode is therefore part of the policy definition, and a stochastic gate cannot be replaced by a greedy gate without verification. [[S14]]

V12 inference uses deterministic wrist-target means and samples only the gate from its learned Gaussian. A common seed controls that implementation's random sequence but does not ensure identical CPU and GPU actions at every step. Hold fraction must be interpreted alongside executed motion: a closed gate means do not change target memory, not motor standstill.

### 7.2.1 Input Tensor and Two Independent Networks
In source-code order, the single-frame vector is o_t = [p_x,p_y,v_x,v_y,δq_4,δq_5,q_dot_4,q_dot_5,u_4,u_5,0,1,g_4,g_5], containing 14 features. Here p and v are planar ball position and velocity in tray coordinates; δq denotes wrist offsets from the frozen reference; u denotes applied target offsets; and g denotes remembered target offsets. The two constants preserve the original interface and do not represent extra sensors. After observation-delay processing, four frames are flattened into s_t in R^56. There is no RNN/LSTM and no configured running observation normalization.

![21_network_exact.png|Figure 9. Actor–critic architecture verified against the V12 checkpoint. Actor weight matrices have shapes 128×56, 128×128, and 3×128; critic matrices have shapes 128×56, 128×128, and 1×128. Their parameters are independent.]

Actor inference computes h_1=ELU(W_1s+b_1), h_2=ELU(W_2h_1+b_2), and μ=W_3h_2+b_3. ELU(x)=x for x>0 and exp(x)−1 otherwise. A separate critic with the same hidden-layer dimensions outputs scalar Vφ(s), estimating discounted future return. The architecture agrees with the state dictionary. Two layers of 128 refers to hidden layers, excluding input and output.

The training action distribution is πθ(a|s)=N(μθ(s),diag(σ²)), with a=(a_4,a_5,z). The setting std_type=scalar means direct standard-deviation parameterization, not one shared scalar across all three actions. The checkpoint contains a three-element vector approximately [0.0115,0.0105,0.2380]. These values are standard deviations in raw action space, not angle errors. The configured initialization value of 0.7 must not substitute for actual values after warm-starting or training.

### 7.2.2 From Probabilistic Outputs to Executable Wrist Targets
Define b_t=1[z_t>0] and candidate target c_t=(5π/180)·clip(a_t[1:2],−1,1), where a_t[1:2] denotes the two wrist components in mathematical one-based notation. Then g_t=b_tc_t+(1−b_t)g_(t-1). Soft slew limiting, described below, maps g_t to u_t; the response model then drives the physical joints. The network cannot bypass the fixed ±5° offset and 2°/s sent-target limits.

Training samples all three Gaussian dimensions. Current hardware inference uses wrist means for a_4 and a_5 and samples only z. Thus P(b_t=1|s_t)=Φ(μz/σz), where Φ is the standard-normal cumulative distribution function. The gate mean controls update probability: a zero mean gives probability 1/2, not hold. Thresholding only the mean changes the training-time behavior distribution. Inference mode has affected observed recovery, but this does not establish that stochastic gating is necessarily superior to every alternative.

### 7.3 Soft Slew Limiting and Movement Expenditure
After V11 increased movement-related penalties, reversals decreased and hold fraction increased, yet sampled physical joint travel increased. V12 therefore added continuous target shaping and a physical-motion cost. Let g be remembered target, u applied target, e=g−u, and ω the maximum rate. The per-step increment is:

Δu = sign(e) · min(|e|, ω Δt · tanh(|e| / ε)), with ω=2°/s and ε=0.5°.

This reduces target progression near small errors while retaining the original rate limit for large errors. It is a designed software execution mechanism, not a motor law identified from logs or waiting invented independently by the network. The network still chooses target direction and update timing. Ablations must distinguish target shaping from retraining. Center, velocity, updates, reversals, command travel, and joint velocity enter the reward together; optimizing one waiting percentage is insufficient.

![19_soft_slew.png|Figure 10. Numerical illustration of soft slew limiting. Left: per-step increments. Right: sent-target progression toward a fixed 1° remembered target at 20 Hz, 2°/s, and ε=0.5°. Curves are computed from the formula, not motor feedback or ball trajectories.]

Both limiters bound per-step target change; soft limiting progressively reduces the increment near the target. The right panel shows a gentler approach to the final sent target. Motor hysteresis is not simulated in these curves, so they are not actual joint responses, and smoothness alone does not prove reduced overshoot. A fixed-policy execution-chain ablation and evaluation after retraining are needed to distinguish their contributions.

### 7.3.1 Complete V12 Reward Function
The saved env.yaml enables 10 reward terms, with settle unset. Let R_t be the weighted sum before time-step scaling. Isaac Lab's reward manager returns r_t=Δt·R_t, with Δt=6×(1/120)=0.05 s. The complete expression is:

R_t = 5C − 1.2B − 0.005A − 10L − T − 0.5F − 0.2U − 0.15H − 0.2G − 0.3Q.

Each capital letter denotes the nonnegative term below. C contributes positively; the others are costs. Coefficients come from the saved V12 configuration, not inferred parent-class defaults. mean_j averages over j in {4,5}; θ_2=2π/180 rad and ω=2π/180 rad/s.

|Symbol / source term|Implemented definition|Weight|
|C / center|exp(−max(d−0.025,0)/0.04), d=‖p‖|+5|
|B / speed|min{[max(‖v−v*‖−0.025,0)/0.07]²,16}|−1.2|
|A / action_rate|‖a_t−a_(t-1)‖², including raw wrist actions and gate|−0.005|
|L / lost|Indicator for out-of-bounds, below-base, or nonfinite position|−10|
|T / command_effort|E·mean_j(abs(Δu_j)/(ωΔt))|−1|
|F / reversal|Fraction of wrists reversing effective target increments|−0.5|
|U / update|b_t: memory target updated this step|−0.2|
|H / gate_change|1[b_t≠b_(t-1)]: gate state changed|−0.15|
|G / goal_gap|E·min(mean_j abs(g_j−u_j)/θ_2,3)|−0.2|
|Q / physical_effort|E·mean_j(abs(q_dot_j)/ω), actual simulated wrist velocity|−0.3|

Table 6. Complete reward terms and weights. Every term is computed per control step and subsequently multiplied by Δt. The name physical_effort denotes a velocity-related movement cost, not electrical energy or torque power.

Implementation details matter. F counts directions only when the absolute target increment exceeds 0.015°, comparing against the previous effective direction; smaller increments do not reset direction memory. L is triggered by max(|p_x|,|p_y|)>0.115 m, pz<−0.025 m, or nonfinite position, and also terminates the episode. It is a geometric simulation termination test, not a rule that distance from the center alone means failure. For finite states, the weighted lost contribution in one step is −10×0.05=−0.5, not an additional one-time penalty of −10.

### 7.3.2 Encouraging Return and Anticipatory Braking
Desired return velocity is v* = −1.2p·min(1,0.07/max(1.2‖p‖,10^(-6))). It points toward the center, is capped at 70 mm/s far away, and decreases as the ball approaches. B penalizes deviation from this vector, accounting for both magnitude and direction. Remaining stationary far from the center is therefore not always better rewarded.

![22_reward_shapes.png|Figure 11. Center reward, desired return speed, and velocity-error cost computed from source formulas. These are mechanism curves, not experimental measurements. Reward axes are shown before multiplication by the 0.05 s control step.]

For d≤25 mm, C=1, yielding a constant weighted contribution of +5; another millimeter or two of centering earns no extra center reward. Velocity errors within 25 mm/s also incur no further penalty, leaving tolerance for small motion and slow recovery. The 25 mm training center tolerance differs from the 30 mm evaluation threshold, and desired-velocity error tolerance differs from the 40 mm/s absolute-speed evaluation threshold.

A one-dimensional example illustrates braking incentives. At x=+40 mm, v*_x=−48 mm/s; moving inward at −48 mm/s incurs no speed cost. If that speed persists to x=+5 mm, desired velocity becomes −6 mm/s, giving error 42 mm/s, B=(17/70)²≈0.059, and weighted speed term about −0.071. Crossing the center at −75 mm/s yields B=(50/70)²≈0.510 and a weighted term near −0.612. Slow central motion can instead incur zero speed cost. Future-return differences encourage earlier slowing, but the reward does not calculate an optimal braking distance or guarantee correct timing.

These examples compare only the speed subterm, without concealing other costs or equating positive total reward with optimal action. Outward motion increases error relative to v*, while sustained deviation lowers C. Together they encourage necessary recovery. Nonzero initial velocities and disturbances at random 7–11 s intervals repeatedly expose the policy to recovery states rather than only approaches from initial rest.

### 7.3.3 Encouraging Waiting Without Permanent Inaction
The economy weight is E(d,s)=0.15+0.85exp[−(d/0.045)²−(s/0.08)²], with s=‖v‖. It multiplies sent travel T, unexecuted target gap G, and physical velocity Q. Near the center at low speed, E approaches 1; farther away or at higher speed it approaches 0.15, reducing the relative economy penalty on recovery actions. U, H, F, and A are not multiplied by E, so not all movement penalties are state-dependent.

![23_wait_weight.png|Figure 12. Left: economy weight versus position and speed. Right: update probability using checkpoint gate standard deviation near 0.238. Both are generated from verified formulas and explain movement costs and stochastic gating.]

All else equal and without an improvement in return, one update contributes −0.2×0.05=−0.01; a simultaneous gate-state change adds −0.15×0.05=−0.0075. Unnecessary updates and gate chatter therefore reduce reward. If the existing target is already useful, holding avoids U and may reduce later command and physical motion. If the ball is about to depart, subsequent center and velocity gains may outweigh update costs. This tradeoff is learned through discounted return, not a programmed wait-every-N-frames schedule.

For d=20 mm and s=20 mm/s, E≈0.805; for d=80 mm and s=80 mm/s, E≈0.163. Equal normalized travel thus receives approximately 4.9 times the economy penalty in the former state. This is a formula example, not an empirically identified optimal ratio. G discourages retaining a distant unfinished target indefinitely. Q accounts for continued motor motion, addressing limitations of gate or sent-target measures alone. Nevertheless, hardware still exhibits repeated traversals, so these incentives have not guaranteed effective waiting.

### 7.3.4 How Rewards Change Network Parameters Through PPO
The objective is expected discounted return J(θ)=E[Σ_tγ^tr_t], with γ=0.99. The critic supplies Vφ(s). Temporal differences δ_t=r_t+γVφ(s_(t+1))−Vφ(s_t) produce the advantage estimate Â_t=Σ_l(γλ)^lδ_(t+l), with λ=0.95. True termination and time truncation are handled through implementation masks and bootstrapping; terms cannot simply be accumulated across episodes.

Let ρ_t(θ)=πθ(a_t|s_t)/πold(a_t|s_t). PPO uses Lclip=E[min(ρ_tÂ_t,clip(ρ_t,0.8,1.2)Â_t)]. Training minimizes −Lclip+1.0Lvalue−0.001H(π), with Adam, initial learning rate 0.0003, adaptive adjustment targeting KL 0.01, and maximum gradient norm 1.0. Each update collects 32 steps from 256 environments, then performs 5 optimization epochs with 4 minibatches. Value-loss clipping is enabled; Lvalue denotes that implementation's value-error term.

Although the gate threshold is nondifferentiable, PPO does not require differentiating through the threshold or physical environment. It uses sampled-action log probabilities and advantages. If holding an old target in a state yields relatively better return, optimization tends to increase the probability of the corresponding gate action, and conversely. A single trajectory cannot attribute an update to one reward term; controlled ablations are required. Existing development ablations are limited, so this is a design mechanism, not a proven causal explanation of every behavior.

Reproduction sources are the training directory's params/env.yaml, params/agent.yaml, and model_399.pt, plus learned_wait.py, economical_recovery.py, soft_recovery.py, and tensor_soft_slew.py. Saved configuration confirms final weights, function source explains term definitions, and the checkpoint verifies actual tensor shapes and standard deviations. All three are necessary.

![20_version_path.png|Figure 13. Changes and feedback across versions. Each row represents a problem stage, and the right column retains unresolved limitations. Arrows indicate development order, not monotonically increasing recovery.]

The progression corrects overly strong assumptions: first ideal actuation, then insufficient motion and disturbance coverage, then ambiguous waiting semantics, and finally the distinction between software targets and physical motion. V11's increased hold fraction but larger joint travel motivated V12's physical-motion cost. Later versions cannot simply be described as smarter networks because execution models, observation contracts, and execution rules also changed.

The diagram explains relationships between problems; the table preserves specific changes and evidence boundaries.

|Stage|Main change|Limitation learned|
|Ideal baseline and randomization|Frozen pose; collision repair; delay and friction variation|Ideal replay does not establish hardware effectiveness|
|V2–V5|Short-log response, braking reward, curriculum, long-log response|New-condition gains may harm old conditions|
|V6–V7|Seven-run response and dynamic disturbances|Recovery accompanied by frequent reversals|
|V8–V9|Update gate, target memory, and history|Waiting semantics must match inference sampling|
|V10|Recovery-prioritized fine-tuning|Good recovery but large commanded travel|
|V11|Stronger economy penalties|Fewer reversals do not imply less physical motion|
|V12|Soft slew limiting, physical-motion cost, and retraining|Nominal gains; stress recovery still degrades|

Table 7. Version history. These are engineering iterations, not a complete set of strictly single-factor ablations.

V12 warm-started from V10 weights with optimizer state cleared and trained 256 environments for 400 updates. Actor and critic each used two 128-unit ELU hidden layers. PPO collected 32 steps per update, with 5 optimization epochs, 4 minibatches, discount 0.99, and GAE parameter 0.95. These settings describe this configuration chain; saved run configuration and checkpoint remain authoritative for reproduction.

### 7.4 Reading the Training Process
Training does not repeatedly play one prescribed path. Parallel environments supply motion from different initial conditions and disturbances; rewards update parameters, after which new trajectories are sampled. V12 collects 256×32=8,192 environment steps per update and 3,276,800 across 400 updates. Parallel training scale is distinct from the 16 evaluation scenes selected for Figure 6.

![09_training_history.png|Figure 14. Training-event curves for all 400 V12 PPO updates, indexed 0–399. Blue lines are saved raw scalars without smoothing. Early episode-statistics warm-up contributes to the initial rise, which cannot be entirely attributed to learning. Increasing reward or zero training ball-loss terms alone do not establish recovery. Source: TensorBoard events from 2026-12-16_18-10-06_soft_slew_physical_effort.]

Four quantities should be read together: reward measures performance under the current objective; value loss measures value fitting rather than trajectory error; movement penalties express constraints on motion expenditure; and the ball-loss termination term covers only its specified events. Stable rewards and few losses can coexist with off-center settling or inadequate disturbance recovery. Fixed-scenario evaluation must follow training curves.

![10_training_log.png|Figure 15. Excerpt of the V12 completion log, typeset from archived text rather than a historical desktop screenshot. Training accumulated 3,276,800 environment steps and reported 747.72 s. Training reward is not the fixed-scenario recovery rate used in this paper.]

The completion log documents budget and completion status. The reported 747.72 s excludes earlier geometry repair, hardware collection, and development evaluation. Historical screen video was not saved. These figures therefore show event-derived curves and reformatted log text, not purported recordings of the original desktop session.

|Material|Question addressed|Interpretation boundary|
|Training curves and completion log|Did optimization finish, and how did objective terms evolve?|Do not establish hardware performance alone|
|Fixed initial-state/disturbance evaluation|Which version recovers better under matched conditions?|Repeatedly used development scenarios|
|Simulation replay images|Are actions, positions, and recovery visually consistent?|A few images cannot replace batch statistics|
|Hardware frame logs and tail|What happens during real response and after correction stops?|Unmatched initial states prevent causal improvement claims|

Table 8. Four evidence types from training to hardware. The following sections report development evaluation before using image sequences to explain specific motion.

## 8 Simulation Evaluation: Improvements, Regressions, and Ablations

### 8.1 Operational Definition of Dynamic Recovery
Each condition uses 22 fixed moving initial states: 11 positions with two opposing initial-velocity sets. Three update-gate random seeds yield 66 trajectories per condition and 132 per version, each lasting 30 s. These are not three independent training seeds or 66 independent physical initial states. Because development repeatedly reused these scenarios, the results are development evaluation rather than a final unseen-scenario benchmark. [[S15]]

Recovery requires distance below 30 mm and speed below 40 mm/s continuously for at least 0.5 s. The initial, first post-disturbance, and second post-disturbance windows are [0,8), [8,18), and [18,30] s. All three must pass for a three-window recovery. This allows motion near the center but excludes fast crossings. Nominal conditions use nominal response, 50 ms observation delay, and baseline friction. Stress conditions use 1.2× response parameters, the J5 candidate endpoint, 100 ms delay, and 1.5× friction. These settings represent coverage assumptions; not every factor has been uniquely identified from measurements.

![15_protocol.png|Figure 16. Simulation and hardware timelines. Simulation applies prescribed disturbances at 8 and 18 s and tests each recovery window separately. Hardware uses 30 s of control followed by 15 s read-only observation; natural departures are not labeled as equivalent controlled disturbances.]

Recovery combines position, speed, and duration. A ball only millimeters from the center may immediately cross it at high speed; low-speed motion within the neighborhood may qualify without absolute standstill. Requiring all three windows prevents a favorable final frame from concealing two earlier failures.

Commanded travel is the sum of absolute successive increments in sent J4/J5 targets. Physical joint travel uses the same total-variation calculation on 20 Hz angle samples. Both are angular-displacement measures, not electrical energy or torque integrals. Simulation reversal rates and downsampled hardware reversal rates use different thresholds and cannot be ranked directly against one another.

![05_sim.png|Figure 17. Matched development evaluation of V10, V11, and V12. Each condition uses 22 moving initial states × 3 update-gate seeds. Commanded and joint travel sum both wrists; waiting means retaining target memory. Source: each version's seed_comparison.json.]

### 8.2 What V12 Improves
Under nominal conditions, three-window recovery increases from 55/66 (83.3%) for V10 to 62/66 (93.9%) for V12. Commanded travel falls from 106.09° to 61.64°, approximately 41.9%, while sampled physical joint travel falls from 18.28° to 16.28°, approximately 10.9%. Mean center distance is similar: 15.32 versus 15.12 mm. The much larger reduction in software-target changes than in physical movement shows how reporting commands alone can exaggerate hardware benefits.

Under stress conditions, commanded travel decreases from 108.41° to 77.48° and physical travel from 21.65° to 19.63°. However, recovery falls from 55/66 to 53/66 (80.3%), and mean distance increases from 25.67 to 26.18 mm. Neither condition records tray departure in these evaluations, but that does not establish safety in all states or absence of hardware departure risk. Combining nominal and stress counts would conceal the stress regression.

### 8.3 More Waiting Is Not Necessarily Better
V11 nominal/stress physical travel is 21.88°/26.19°, above V10's 18.28°/21.65°, despite hold fractions near 33.2%/44.3% and fewer reversals. V12 holds less, 7.7%/16.3%, yet travels less overall. The objective is well-timed economy with recovery, not maximal hold fraction.

A single-seed ablation places V10 in the new soft-slew execution chain without retraining. Nominal/stress recovery reaches 20/22 and 19/22, with commanded travel 66.91° and 81.53°. Execution shaping therefore contributes substantially. With only one gate seed, the ablation cannot precisely allocate all benefits between shaping and retraining, and V12's gains cannot all be attributed to learned waiting.

### 8.4 Viewing the Model Across a Simulation Montage
Figure 6 is a 4×4 viewport montage created by rerunning archived Isaac Lab replay for the first 16 nominal trajectories with seed 20261218. Each cell displays the recorded state at t=0.50 s. Accepted geometry and pose mapping are retained; USD transforms replay joints and ball position without policy execution, physics solving, or training updates. The common view includes the complete arm, gripper, and tray to support spatial comparison. It adds no new experimental samples; waiting, braking, and recovery require the subsequent continuous-trajectory analysis.

### 8.5 Nominal Replay: Near the Center Does Not Mean Braked
To inspect the sequence, scene 2/22 (file index 1) is fixed in advance, with six instants near 0, 8, 9, 18, 19, and 30 s. They cover initial motion and both disturbances rather than being chosen for the most attractive outcome.

![11_replay_nominal.png|Figure 18. Six successive nominal replay screenshots, read left to right and top to bottom. The perspective view includes the arm, gripper, and tray. Overlaid values come from corresponding records. Holding target memory does not mean the motor has stopped. This is one scene; overall conclusions use 22 initial states × 3 seeds.]

At 8.05 s, this scene is about 6.6 mm from the center but still moving at 47.7 mm/s, above the recovery speed threshold. At 9.05 s, distance is about 27.0 mm, demonstrating that one central frame does not establish braking. At 18.05 and 19.05 s, distances are about 10.1 and 5.4 mm, with speeds 8.5 and 8.1 mm/s. These snapshots illustrate change, but the continuous 0.5 s condition requires frame-level logs. The final state near 29.95 s is approximately 9.6 mm and 7.5 mm/s; it does not imply that every scene settles at the center.

### 8.6 Stress Replay: Matched Instants Reveal Recovery Limits

![12_replay_stress.png|Figure 19. Six replay frames of the same scene under stress. The top view clarifies ball position and trajectory. Matching Figure 18's times does not imply matching ball states. The trajectory line visualizes recorded positions in the current tray frame; it is not a prediction.]

The stress replay uses the same scene index and times. At 9.05 s, distance is about 7.6 mm but speed is 65.9 mm/s, again a rapid crossing. Distances at 18.05 and 19.05 s are approximately 50.4 and 58.5 mm. At 29.95 s, speed is low at about 9.0 mm/s, but distance remains 41.8 mm, outside the central neighborhood. Low speed alone is insufficient: both position and velocity matter. This example explains stress-condition difficulty, not universal failure of stress trajectories.

|Time in the same scene|Nominal distance / speed|Stress distance / speed|Direct observation|
|9.05 s|27.0 mm / 20.2 mm/s|7.6 mm / 65.9 mm/s|The closer ball is moving faster|
|19.05 s|5.4 mm / 8.1 mm/s|58.5 mm / 10.3 mm/s|Both are slow, but positions differ markedly|
|29.95 s|9.6 mm / 7.5 mm/s|41.8 mm / 9.0 mm/s|Low final speed does not place both near the center|

Table 9. Selected states from continuous replay. Three instants in one scene do not replace the sustained-recovery criterion or batch statistics.

The accompanying V12_nominal_replay_30s.mp4 and V12_stress_replay_30s.mp4 each last 30 s and correspond to these image sequences. At 10 frames/s they display every other sample from the original 20 Hz record without interpolation or smoothing. They are post hoc renders of archived simulation evaluation, not training recordings.

## 9 Hardware Protocol: 30 s Control and a 15 s Read-Only Tail

Five-second trials are too short to observe repeated overshoot, slow response, and eventual resting location. Hardware closed-loop trials were therefore extended to 30 s. After normal completion, the final target and holding torque remain active, policy inference and target writes stop, and camera/encoder logging continues for 15 s. There is no automatic return or release. Events control_end, post_observation, and post_observe_end distinguish phases, with sent_deg empty during the tail, preventing policy stop from being misreported as arm release. [[S16]]

The tail observes continued ball motion after active correction ends and checks whether an existing target still drives the motors. It is neither an extension of successful policy control nor an independent randomized do-nothing control, because its initial state is produced by the preceding 30 s. Temporary invisibility must be recorded as missing, not imputed as the center. Fault-aborted trials do not forcibly complete a tail.

V12 hardware inference implements 56 inputs, 3 outputs, and target memory initialized from the actual holding command. Wrist means and gate sampling follow the policy interface. An older analysis script slicing the last 12 features would read incorrect positions or velocities; this analysis explicitly uses the final 14 features of each frame. Offline contract and simulated-bus checks support implementation correctness, not physical performance.

The batch contains six complete trials and one interruption near 6.6 s. Manual ball placement yields different initial states. Trial ordering was not strictly randomized, and old/new policies were not paired, so no percentage hardware improvement over an older policy is calculated. The full batch precedes the final-run analysis to avoid selecting only an attractive trajectory.

|Start time|Mean control distance (mm)|Network hold (%)|Command travel (°)|Encoder travel (°)|Final tail radius (mm)|
|19:11:17|50.3|11.6|87.7|37.5|33.0|
|19:12:24|45.3|14.3|90.0|37.8|91.9|
|19:13:30|53.1|19.3|86.9|43.3|92.2|
|19:14:34|55.4|14.7|85.8|41.0|74.6|
|19:16:16|54.2|20.2|88.9|44.4|41.6|
|19:17:27|53.1|15.0|86.5|39.5|37.8|

Table 10. Six complete hardware records. Travel sums J4 and J5. Encoder-sampled total variation includes quantization effects and is not exact continuous angular travel. All complete records finished the tail and logged no camera errors.

![08_batch.png|Figure 20. Batch movement and final read-only-tail positions. Repeated observations under differing initial states support continued movement and off-center resting, but do not identify a single cause.]

### 9.1 Motion in the Hardware Video
Figure 21 connects logged metrics with the real apparatus using eight equally spaced instants from the operator-provided play.mp4. The approximately 27.33 s video is sampled from 0.50 to 26.75 s at 3.75 s intervals. The images retain the arm, gripper, tray, and ball without altering positions or mechanical structure.

![24_real_video_sequence.png|Figure 21. Eight-frame hardware sequence, read left to right and top to bottom. Panels (a)–(h) correspond to 0.50, 4.25, 8.00, 11.75, 15.50, 19.25, 23.00, and 26.75 s within the video, not synchronized control-log times. Uniformly sampled original frames are assembled with labels, times, and spacing only. Source: operator-provided C:/PlayBall/play.mp4.]

Relative to the tray in each image, the ball is in the lower-left region in (a) and closer to the left edge in (b). It remains on the left in (c), then moves inward in (d). It appears lower-left again in (e), reaches the upper region near the gripper in (f), and returns to left/interior regions in (g) and (h). These sampled positions show motion back and forth among tray regions, not a monotonic path to rest at the center. The ball and tray are visible in all eight images, but sparse sampling does not establish every intervening state.

The viewpoint also changes: the first two frames are more overhead, while later frames are viewed obliquely from above. Left, up, and down here identify image regions, not fixed logged x/y axes. Motion comparisons should use each frame's tray edges and gripper as references. Pixel displacement cannot all be attributed to ball motion, and adjacent screenshots cannot establish millimeter-level distance, velocity, or acceleration.

These images illustrate the study's concern with repeated traversals, overshoot, and continuing recovery. After moving inward, the ball appears elsewhere, showing why one centered frame is insufficient. Eight frames cannot distinguish active braking from delayed effects of prior tilt, friction, or rim contact, and (h) does not establish final settling. Without gate and command records, no segment can be labeled network waiting from the video alone.

The video has not been time-synchronized with a particular one of the six logs, and its policy version has not been verified. It is qualitative hardware evidence, not a basis for attaching the next chapter's 19:17:27 speed, recovery-time, or travel values. A 27 s clip also cannot establish coverage of the entire 30 s control plus 15 s tail. Quantitative conclusions remain log-based; associating video and logs is necessary to explain individual action timing.

## 10 Final Hardware Trial: What Happens After Crossing the Center?

### 10.1 Fast Crossings and Limited Recovery
The 19:17:27 run records 30 s of control and an approximately 15.05 s tail. It includes 470 inferences, an effective rate near 15.66 Hz rather than the simulation's 20 Hz. Maximum control interval is 110 ms and maximum camera age 94 ms, with no motor alarms or camera errors. Initial radius is 41.69 mm. At approximately 2.20 s, the ball reaches 1.40 mm from center but travels near 75.48 mm/s: a fast crossing, not recovery.

Mean control-period distance is 53.07 mm, maximum distance 97.79 mm, and end distance 73.93 mm. Joint satisfaction of the distance and speed thresholds totals approximately 0.953 s. Only one interval, around 8.515–9.109 s, satisfies them continuously long enough, lasting 0.594 s. The ball then departs again without recovering before control ends. These observed departure/recovery episodes have no controlled-force labels and cannot be equated with simulation's three prescribed recovery events.

![06_real_time.png|Figure 22. Frame-level results for the final run. The vertical dashed line marks control ending at 30 s. Horizontal thresholds are 30 mm and 40 mm/s; both must hold continuously for 0.5 s. The lower panel denotes retention of target memory only. Tail speed is omitted to avoid mixing estimation conventions.]

### 10.2 Movement Continues During Waiting
Network hold totals about 4.5 s, or 15.0% of control time, with the longest interval near 0.812 s. Yet wrist commands still accumulate approximately 12.98° of change during holds because the remembered target is unfinished and soft slew limiting continues. No new network target does not mean an unchanged sent target, and neither implies motor standstill.

Total commanded wrist travel is 86.52°, with encoder-sampled travel about 39.47°. Resampling at 0.5 s intervals still yields about 38.75°, showing that large movement is not entirely frame-level quantization noise. J5 contributes about 29.63° compared with J4's 9.85°, motivating separate axis modeling. Raw wrist outputs reach the normalized clipping range in approximately 51.9% and 69.8% of samples. Execution limiting means this is not evidence of physical joint-limit violation.

![16_wait_layers.png|Figure 23. Distinct meanings of hold. Retaining network target memory can coexist with sent-target progression and continued motor tracking. After 30 s, the read-only phase stops writes while the ball retains its own motion. This is a mechanism diagram, not an additional measured curve.]

Holding network memory for 15% of the time does not establish complete arm standstill for 15%. The latter requires encoder evidence and consideration of resolution; ball recovery additionally requires camera position and velocity. Network updates, sent-target travel, and encoder travel must therefore be reported separately rather than replaced by one waiting percentage.

### 10.3 Crossing the Center After Control Ends Without Settling There
Tail logs confirm no target writes, an unchanged holding target, and no encoder angle changes. Starting at radius approximately 72.60 mm, the ball continues moving, reaches about 4.81 mm from center 1.95 s after control stops, and ultimately rests near 37.75 mm, with mean distance 37.80 mm over the final five seconds. This supports a period of favorable motion after frequent correction stops, but not the claim that inaction always returns the ball to the center.

![07_real_xy.png|Figure 24. Closed-loop and read-only-tail trajectories from the same run. The circle marks the 30 mm central neighborhood, not the rim or a safety boundary. Coordinates are mapped tray-plane coordinates from the log. The tail passes near the center and then stops outside the circle.]

Two other tails end near 92 mm, further showing that retaining the last target can leave the ball far away. Tail decay depends on final target, speed, residual tilt, friction, and contact. It should inform identification, not be selectively presented as control success because one segment passes the center.

The interrupted 19:15:38 record reports ball loss in detection while all four markers remain recognized. Valid observations subsequently age and trigger a stop. This supports loss of ball observation in the detection chain, not necessarily camera disconnection or physical tray departure. Fault-free complete runs establish only the covered intervals, not elimination of every root cause.

## 11 Discussion: Why Simulation Gains Have Not Transferred Reliably

### 11.1 Execution Timing and Hidden State
Simulation mainly runs at 20 Hz, whereas final-run hardware inference averages about 15.66 Hz with irregular intervals. Treating four historical frames as a fixed duration changes their physical time span; gate sampling, target progression, and speed estimation are also affected. Hardware uses a bounded per-step time increment to prevent large jumps after delays, but this alters execution per unit of real time. These differences are supported by logs, not yet by single-factor interventions proving that they explain all oscillation.

Internal hysteresis state depends on earlier command direction, manual adjustment, and unfinished travel. Matching one trajectory's RMSE may not cover another initial hysteresis state. The next model should replay true irregular timestamps and pre-write states, compare direction-dependent residuals separately for J4 and J5, and only then decide whether greater complexity is warranted. Additional free parameters must not conceal inadequate data.

### 11.2 Surface and Collision Uncertainty
The liner changed contact conditions without direct measurement of position-dependent friction. Cardboard may deform, projected ball/plane geometry may be imperfect, and rim/gripper contact affects motion. Without contact-force, deformation, or full-surface friction measurements, claims that uneven friction causes off-center settling or the gripper causes a particular stall remain hypotheses. The validated collision repair should be preserved; accepted pose must not be changed again to fit a dynamic trajectory.

### 11.3 The Objective Must Distinguish Three Forms of Reduced Motion
Fewer network target updates, smaller sent-target changes, and less actual motor movement are distinct. V11 and V12 already demonstrate this. Penalizing gate transitions alone can leave a large target active while motors continue moving; penalizing increments alone can sacrifice recovery; excessive velocity penalties can teach nonresponse. Evaluation should compare movement under recovery requirements, not minimize one scalar in isolation.

### 11.4 Scope of the Results
This study uses one device, limited surfaces, and development scenarios. Response holdouts informed model selection, scenarios informed policy selection, and hardware initial states differed across six runs. Independent repeated training seeds, systematic randomized hardware controls, and significance tests were not performed. Raw counts and effect directions are reported rather than treating development recovery fractions as population success probabilities. Earlier settling and later recovery also differ, so a single trend line would conceal a criterion change.

## 12 Future Work and Conclusions

### 12.1 Verifiable Next Steps
First, freeze this manuscript's data, configuration, mapping, and analysis scripts, retaining six complete records and one interruption without rewriting earlier conclusions. Next, reproduce targets, encoders, and ball states offline using actual timestamps, separating observation delay, control intervals, target shaping, and motor hysteresis, with priority on J5's greater movement. Response-model changes should first be checked on entire runs excluded from fitting. The ball–surface model requires separate validation.

Then construct limited ablations using the same training initial states and disturbances: old execution chain, soft slew limiting only, waiting gate only, and the full method. Report commanded travel, physical travel, gate hold, and prolonged deviation alongside recovery. Training should cover hardware timing and hidden response state without imposing new precise-return requirements or changing the accepted arm configuration to compensate for dynamic errors.

Only then conduct matched hardware comparisons, using recordable approximate initial position/velocity ranges, fixed policy versions, balanced trial order, and the 30 s control plus 15 s tail protocol. Report near-center waiting, far-field recovery, and braking separately. Disturbance strength and repetitions should be predetermined; no already-validated final sample size or acceptance threshold is invented here.

### 12.2 Conclusions
The central progress is not more precise decimal joint angles, but a chain of evidence connecting assembly, coordinates, collision, drive, observation, response modeling, and policy evaluation. Static review resolved incorrect configurations, collision decomposition reduced demonstrated false filling, and whole-run selection avoided indiscriminate adoption of new fits. Learned target memory and soft slew limiting reduced simulated movement and improved nominal dynamic recovery, but stress and hardware results retain substantial limitations.

Six long hardware records and their tails show repeated crossings, continued movement, and off-center resting. A centered frame, one return motion, or an attractive replay cannot establish dynamic balancing. The next step is stronger matched evidence around real timing and execution state so that the policy recovers when necessary, waits when beneficial, and brakes before overshoot, rather than reverting to absolute static level as its objective.

## Appendix A Data and Reproduction Index

Paths below are relative to C:/PlayBall/rebot-b601-pingpong. Raw logs and training files are not embedded in this document; reproduction requires the local project. Statistical figures are generated from archived records by make_figures.py, add_training_media.py, and make_explanatory_figures.py. Mechanism diagrams are explicitly identified; replay panels use actual viewport renders. Numbers are rounded appropriately. Scripts, inputs, and hashes should be archived together. This English edition regenerates figure labels while preserving the underlying data and images.

|Evidence|Relative path or locator|
|Task and stage history|SO101_SIM2REAL_PLAN.md; docs/so101_ab/|
|Frozen pose and screenshots|docs/so101_ab/accepted_static_20261216/|
|Derived collision assets|assets/so101/contact_v1/manifest.json|
|Seven-run response fit/selection|output/seven_run_response_20261216/fit.json; simulation_fit.json|
|V10, V11, V12 evaluation|seed_comparison.json under output/wait_recovery_v10_eval/, output/economical_recovery_v11_eval/, output/soft_recovery_v12_eval/|
|Latest raw hardware records|logs/real/so101_neural/live_20261216_19*.jsonl|
|Batch summary and analyzer|output/v12_real_20261216/batch.json; tools/analyze_so101_v12_real.py|
|Manuscript sources|output/paper_so101_20261216/; English edition in english/|

Table 11. Data and reproduction index.

SHA256 of frozen static_review.json: 7d11130af91da932f8ae18e028c69b429bd0175ef7b283434cf1070908eec62c.

V12 checkpoint: logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort/model_399.pt.

Checkpoint SHA256: d9fd4d10cd7ea4f3cbb7e6c79483d2df919450312695f8ce2369ef955ec15409.

Replay review index: media/media_index.json. Frame timestamps, ball states, and file hashes are stored in media/nominal/manifest.json and media/stress/manifest.json. Training scalars are in media/training_scalars.json. These media paths are relative to the parent paper directory. Figure 6 uses scripts/render_so101_paper_grid16.py and media/grid16/manifest.json to reproduce the 16-scene montage; the earlier full-window screenshot was captured after scripts/show_so101_paper_multi.py loaded archived records.

## References and Internal Evidence

[S01] Project workspace. AGENTS.md, current SO-101 objective; SO101_SIM2REAL_PLAN.md, objective constraints dated December 16, 2026.

[S02] Project workspace. TRAINING_START_20261216.md; accepted_static_20261216/README.md, platform and joint roles. Internal documents are under docs/so101_ab/ unless otherwise specified.

[S03] Project workspace. J5_LINER_20261215.md, three negative-J5 rolling-onset trials with liner and calculation conventions.

[S04] Project workspace. JOINT_ZERO_AUDIT.md; DIRECTION_EVIDENCE_20261216.md; local_mapping_20261216.json, static references and local direction evidence.

[S05] Project workspace. PHYSICS_GEOMETRY_REVIEW_20261216.md, original colliders, sampling, decomposition, and PhysX probes.

[S06] Project workspace. SIM_DRIVE_GRAVITY_FF_20261216.md, rejected explicit drive and budgeted implicit-drive results.

[S07] Project workspace. CAMERA_DIAGNOSTICS_20261216.md; UNIFIED_REAL_UI_20261216.md, observation diagnosis and unified interface.

[S08] Project workspace. REAL_RESPONSE_TRAINING_RESULT_20261216.md, short-log response and matched V2 results.

[S09] Project workspace. SETTLING_TRAINING_RESULT_20261216.md, V3/V4 improvements and regressions.

[S10] Project workspace. LONG_RESPONSE_V5_RESULT_20261216.md, long-log response, camera diagnosis, and matched V5 results.

[S11] Project workspace. SEVEN_RUN_RESPONSE_AND_TAIL_20261216.md, whole-run split, parameter selection, and read-only tail.

[S12] Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. “Proximal Policy Optimization Algorithms.” 2017. https://arxiv.org/abs/1707.06347.

[S13] Peng, Xue Bin, Marcin Andrychowicz, Wojciech Zaremba, and Pieter Abbeel. “Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.” arXiv, 2017; ICRA, 2018. https://arxiv.org/abs/1710.06537.

[S14] Project workspace. LEARNED_WAIT_V8_20261216.md; LEARNED_GOAL_WAIT_V9_20261216.md; WAIT_RECOVERY_V10_20261216.md, waiting semantics and inference modes.

[S15] Project workspace. ECONOMICAL_RECOVERY_V11_20261216.md; SOFT_RECOVERY_V12_20261216.md; three versions' seed_comparison.json, development evaluation and single-seed ablation.

[S16] Project workspace. V12_REAL_REVIEW_20261216_191727.md; output/v12_real_20261216/batch.json; corresponding raw JSONL files, six complete runs and one interruption.
