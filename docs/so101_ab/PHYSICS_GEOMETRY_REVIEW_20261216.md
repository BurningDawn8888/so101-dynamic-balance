# 静态模型转物理模型：独立代码审查

2026-12-16。只读检查现有代码和资产；未运行仿真、连接硬件或改变已验收外观。以下区分代码事实与尚待运行验证。

## 已确认的接口风险

1. **旧初始姿态不是验收模型姿态。** `source/rebot_lab/tasks/so101_ball_center/so101_ball_center_env_cfg.py:136` 将实测角度直接作为模型角度；新入口应从冻结快照 `accepted_static_20261216/static_review.json` 读取 `sim_reference_deg`。不能使用仍会被用户保存操作更新的日志作为冻结基准。
2. **软限位可能改变 reset 状态。** `source/rebot_lab/tasks/so101_paddle_reach/so101_paddle_reach_env_cfg.py:25` 设置 0.70 软限位；Isaac `source/isaaclab/isaaclab/envs/mdp/events.py:1475` 按软限位 clamp。J2 -63.369°在 ±70°内，当前基准无 J2 clamp 必然问题。J6 硬限位约 [-10°,100°]，按中点缩到 0.70 后是 [6.5°,83.5°]，会排除验收闭合值 -9.931°。**旧 reset 的 ARM 只包含前五轴，因此不能据此断言旧程序已夹断 J6**；风险在新入口误用全关节 reset。应分别记录六关节初值、reset 后值、驱动目标和实际值。
3. **旧球重置不跟随托盘。** `so101_ball_center_env_cfg.py:22` 的 HOME 是固定世界坐标；`source/rebot_lab/mdp/tray_ball.py:55` 直接按 HOME 放球。新姿态必须使用托盘实际刚体变换计算球中心与盘面法线，防止球在盘外出生被误判成动力学故障。
4. **读数更新不等于网格更新。** `scripts/view_so101_ball_center.py:54` 写关节，循环只 forward/render（:79），此前已观察到显示保持旧姿态。物理入口需要真实 step、scene update，并比较每个 link 的刚体变换与独立 FK，不仅打印 joint_pos。冻结截图对应静态 USD，其顶点已烘焙，不能作为可动机械臂载入。

## 夹持与碰撞验证范围

- `tools/make_so101_paddle_urdf.py:65` 创建固定关节，父 link 为 `gripper_frame_link`（:68），不是 moving jaw。这适用于“已稳定夹紧”的等效模型，但托盘不掉落不能证明真实夹紧力、摩擦或抗滑移已验证。
- `source/rebot_lab/so101_assets.py:31` 关闭 self_collision，articulation 同样关闭自身碰撞。因此无接触冲击不能证明夹爪与盘面/挡框没有穿透。独立几何检查仍有必要；不要为了掩盖穿透改验收姿态。
- `tools/check_so101_grip_contact.py:16` 用移动指网格局部最小高度拟合 2 mm 底板，随后打印截面和顶点范围。这是局部几何证据，未包含完整三角面碰撞、挡框碰撞或碰撞体烘焙结果。不能描述为完整接触力学验收。
- 托盘由一个底板盒与四个挡框盒组成，视觉与 collision 同源（`make_so101_paddle_urdf.py:42`, :62–64）。夹持处是否与近端挡框重叠需要实际 collision shape 检查；此处不凭外观断言发生穿透。
- **已确认导入默认是凸包。** 本机 `C:/PlayBall/IsaacLab3/source/isaaclab/isaaclab/sim/converters/urdf_converter_cfg.py:150` 默认 `collision_type="Convex Hull"`；项目 `so101_assets.py` 未覆盖，`urdf_converter.py:101` 将它传给 importer。凸包可能填平夹爪网格凹部，因此可视网格截面不足以验证实际接触空隙。需枚举导入 USD 的 collision prim、形状与 approximation，再在固定基准姿态下检查；不能未经检查就改为 decomposition 或修改外观。
- `merge_fixed_joints=False`（`so101_assets.py:31`）利于保留 paddle 单独 link 做 FK 比较。比较时务必使用 link 原点姿态而非质心姿态；托盘有非零惯性质心。

## 驱动与参数的解释

`source/rebot_lab/so101_spec.py:15–19` 明确把 stiffness/damping/effort 标为导入测试参数，非 STS3215 辨识值；重力开启。保持时的角差既可能来自驱动能力，也可能来自目标没有持续写入，必须分开日志。固定根节点由 IsaacLab3 分支 `spawn.fix_root_link=True` 设置；仍需检查运行中 base 变换恒定。

托盘质量来自旧 20 g / 150 mm 底板的密度推算（`make_so101_paddle_urdf.py:18`），再加 170 mm 底板与挡框，并非实测载荷。阶段 2 仅可验证该参数实例下的数值稳定性，不得宣称真实负载模型通过。

## 建议阶段 2 的最小交付

1. 加载冻结姿态，初次物理更新后记录六关节与 base、upper_arm、lower_arm、wrist、gripper_frame、moving_jaw、paddle 的实际 link 变换。
2. 用同一帧实测仿真关节输入独立 URDF FK，与实际 link 变换比较；另把初始姿态对冻结参考比较，区分映射/导入误差与重力跟踪误差。
3. 短时保持后仅在仿真执行 J4/J5 正负小幅轨迹，J1–J3/J6 保持基准。记录目标、实际、速度、姿态与固定装配误差，检查有限值、限位、基座漂移及回程。
4. 如自碰撞关闭，仅声明“指定模型数值稳定、FK一致”；把完整夹持碰撞/摩擦验证单列。球与挡框交互属于下一阶段，不把球保持静止当作本阶段的目标。

本审查未发现必须重新拍照或再次做整轮实机标定的依据；优先解决上述离线模型接口问题。

## 导入资产实际检查结果

主 agent 已运行 `scripts/inspect_so101_collision_asset.py`，原始报告 `logs/validation/so101_collision_asset.json` 指向缓存 `usd_20261216_104306_7982/so101_cardboard_paddle_proto/so101_cardboard_paddle_proto.usda`。已检查报告中的完整 prim 路径：

| 所属 link | 碰撞几何 | 数量 | approximation |
|---|---|---:|---|
| paddle | tray_part_0_1 到 tray_part_4_1，均为 Cube | 5 | 无 mesh approximation，原生盒体 |
| gripper_link | sts3215_03a_v1、wrist_roll_follower_so101_v1，均为 Mesh | 2 | convexHull |
| moving_jaw_so101_v1_link | moving_jaw_so101_v1，Mesh | 1 | convexHull |

八个几何 collision_enabled 均为 true。底板和四挡框作为五个独立盒体存在，没有被合成一个填满盘内空腔的大凸包。夹爪三个网格形状为 instance proxy，已经遍历到，不能因普通 traversal 看不到而误判缺失。

首版统计曾将移动指计入祖先 gripper_link，原因是按目标名称列表先匹配祖先。现已修正为从完整路径末端选择最近 link；以上 5/2/1 数量由既有报告路径重新分类得到。主 agent 可使用 `--usd` 对同一缓存重新执行，输出 `so101_collision_asset_rechecked.json`。Cube 的 local extent ±0.5 不是实际米制尺寸，必须结合变换；脚本现补充 local_to_asset_transform。

实际结果确认了凸包风险存在于夹爪 mesh，未证明发生侵入；下一步若要证明可滚动区净空，仍需按验收姿态变换后的碰撞体检查，不能用此列表代替穿透测量。

## 离线理想凸包采样（已执行，非 PhysX 烘焙结果）

`tools/check_so101_collision_hulls.py` 从 URDF collision mesh 顶点构造 scipy ConvexHull，按冻结姿态变换到托盘坐标，输出 `logs/validation/so101_collision_hulls.json`。托盘 +X 为朝外，+Z 为盘面上方；底板顶面 z=1 mm。采样点严格在凸包内才计重叠（排除表面接触容差）。

| 形状 | 底板中面重叠点（2 mm 网格） | 近端挡框重叠点 | 盘面上方占用采样包围范围（mm） |
|---|---:|---:|---|
| 夹爪电机壳 sts3215 | 0 | 0 | 无 |
| 固定指壳 wrist_roll_follower | 411；x[-84,-22], y[-20,20], z=0 | 315 | x[-80,-26], y[-20,20], z[2,22] |
| moving_jaw | 0 | 0 | x[-80,-20], y[-20,20], z[2,32] |

包围范围不是每一点都被占用；计数是采样点数，不是面积、体积或穿透深度。挡框采样 x 为 -84.5、-83.5、-82.5 mm，y 步长2 mm、z=2,4,6,8,10 mm。以上说明理想凸包在夹持区域确有与底板/近端框重叠的可能；固定连接且自身碰撞关闭时，它未必导致动力学故障，不能据此推翻用户确认的装配外观。

40 mm 球的候选球心在 z=21 mm、XY 步长4 mm，球表面每球128点采样：固定壳检测到相交的球心范围 x[-60,-24]、y[-28,28]；移动上指为 x[-60,-8]、y[-32,32]。这说明夹爪附近不是整盘自由可滚动区域。上指占用至少部分属于真实夹爪外形，当前分析没有分离“真实网格占用”与“凸包额外填充”，不能把全部占用都叫作凸包缺陷。

盘中心球心 (0,0,21) 与展示球心 (35,0,21) 未在有限球面采样中检测到相交；中央 x/y±10 mm 的上方体积采样也无凸包占用。负检测不证明连续空间绝对净空，且没有计入 PhysX cooking 简化、contactOffset/restOffset。后续应围绕近夹爪区域做实际接触回放，保持已验收视觉模型，不自动切换碰撞算法，不将整个盘面设置为禁止进入区。

## 用户授权修复后的三角网格对照

`check_so101_collision_hulls.py` 已增加原三角网格 inside 判定，三个 mesh 均 watertight。固定指壳在底板中面的411个凸包内点，真实三角网格内为0，确认该处属于凸包伪填充。

| 球心 x（y=0,z=21 mm） | 固定指壳凸包/真实网格内球面点 | 上指凸包/真实网格内球面点 |
|---|---:|---:|
| 0 | 0 / 0 | 0 / 0 |
| 35 | 0 / 0 | 0 / 0 |
| -8 | 0 / 0 | 1 / 1 |
| -24 | 4 / 0 | 11 / 6 |
| -40 | 14 / 0 | 18 / 9 |

每球128个球面点。固定指壳的伪填充可修复，上指真实占用必须保留；不能为了让球从指体里出生而删除上指碰撞。中心/展示位负检测仍只是有限采样。

主 agent 运行的 `contacts_original.json` 记录实际PhysX探针：中心/展示位无明显分离，x=-8 约1.05 mm，x=-24 约108 mm，x=-40 约100.6 mm；底板及挡框探针均有分离响应。该测试为零重力、每步恢复机械臂固定姿态的几何接触探针，不用于证明动力学控制通过。

获用户修复授权后新增 `tools/make_so101_contact_asset.py`，输出独立 `assets/so101/contact_v1/so101_contact_v1.urdf`。只对确证伪填充的固定指壳做CoACD分解，原电机、移动上指碰撞保留；所有视觉、关节、惯性、底板和挡框不改变。最初对电机通孔做过细分解导致merge耗时，已停止该CPU进程并改为只修固定指壳、关闭耗时merge；最终参数与块数以衍生目录manifest为准。新增PhysX探针入口 `scripts/check_so101_ball_contacts.py`，必须对比原资产与衍生资产再判断修复效果。

## 衍生碰撞修复结果（2026-12-16）

最终固定指壳分为72个凸块，CoACD threshold=0.05、resolution=1000、mcts_iterations=20、merge=false、seed=0；见 `assets/so101/contact_v1/manifest.json`。按XML结构并统一网格绝对路径比较，衍生与源URDF的所有visual、joint和inertial相同；仅固定指壳collision由单网格改为72块，未增加连接片。源资产与冻结参数未修改。

`tools/check_so101_contact_union.py` 将72块分别取scipy凸包并求union，与源三角壳体对照，输出 `logs/validation/so101_contact_union.json`：

- 原底板中面411个伪填采样点，在新union内为0，移除了这411个采样点的伪填。
- 同一12000个随机点，旧单凸包伪填3016点，新union伪填119点，下降96.05%。真实材质内1956个点，新union未漏掉其中任何点。
- 仍有119个伪填样本，不能宣称分解精确等于原网格；此结果不是PhysX烘焙体测量，也不能把有限采样无遗漏解释为连续几何绝无漏缝。

主agent实际运行 `scripts/check_so101_ball_contacts.py`，结果 `logs/validation/contacts_v1.json`：8个free_reset点零重力120步后位移均小于0.001 mm；底板、远框、侧框探针仍有响应（约9.47、20.25、36.59 mm）。指尖x=-8约1.05 mm，指下x=-24约108.28 mm，夹持区x=-40约100.15 mm。后两点本就与真实移动上指相交，不能把仍弹开理解为固定指伪填修复失败，也不能用终点分离距离当作初始穿透深度。该试验未读取逐碰撞对接触流形；每步锁定机械臂姿态，不能替代后续重力下的动力学验收。

最终8个出生/评估点，40 mm球心z=21 mm；对每点及±2 mm四角扰动做三角网格最近距离检查，三个夹爪网格的最小球面净空如下：

| 名义XY（mm） | 最小净空（mm） |
|---|---:|
| 0,0 | 3.36 |
| 35,0 | 34.87 |
| 5,40 | 25.03 |
| 5,-40 | 25.21 |
| 30,30 | 36.94 |
| 30,-30 | 37.05 |
| 55,0 | 54.24 |
| 55,40 | 63.02 |

数据见 `so101_collision_hulls.json` 的reset_position_triangle_checks。底板上表面为正常球接触；这些点加扰动后距挡框内面最小球面间隔仍为5 mm。训练使用索引1至5的五点，中心与外侧点用于评估；这是避免初始穿透的出生集合，不是运行时禁止进入区。PhysX的8点检查未额外包含扰动角点，角点证据目前来自CPU三角网格检查。
