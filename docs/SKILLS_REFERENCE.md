# 技能库与配置项说明（按技能）

**与 [`TASK_CONFIG_YAML.md`](TASK_CONFIG_YAML.md) 的分工**：该文档说明 **YAML 文件长什么样、如何发现/合并、顶层字段与 `task_queue` 写法**；**本文只说明每个已注册 `skill` 的语义与参数**（效果、键名、必填与备注），不重复加载与合并算法。

本文按技能名逐条说明：

- 技能效果（做什么）
- 关键参数（有哪些、含义是什么）
- 使用备注（常见搭配、前置条件）

> 约定：除特别说明外，参数均写在 `task_queue` 当前块的 `params` 中；
> 默认值可放 `skill_defaults`，场景差异放 `scene_presets.<scene>.skill_params`。
>
> 参数写法约定：
> - `字段名`（类型，默认值，必填/可选）：含义
> - 未标注“必填”时默认可选

---

## 1. 单臂技能（`single_arm.*`）

### 1.1 末端移动到指定位姿（`single_arm.move_to_pose`）

- **效果**：将末端运动到指定笛卡尔位姿（单段 MoveL），可指定参考帧与工作臂。
- **参数**：
  - **执行控制**
    - `arm`：`left|right`，必填。
  - **运动系配置**
    - `position`：目标位置 `[x, y, z]`（米），必填。
    - `orientation`：目标姿态四元数 `[x, y, z, w]`，必填。
    - `motion_frame_id`：位姿参考帧；不写则沿用任务级 `frame_id`（通常为 `arm_base`）。
    - `ee_target_frame` / `ee_command_frame` / `tf_lookup_timeout`：与 `single_arm.pick` 相同。本段位姿默认按机器人 `ee_target_frame`（如 `{arm}_eef`，夹指尖）解释，下发前用实时 TF 换成运控跟踪的 `{arm}_tcp`；段内写空字符串可关闭换算。
  - **末端系配置**
    - `gripper`：目标夹爪值，默认保持上一步结束时的状态。
- **备注**：位姿在 ``motion_frame_id`` 下给出绝对目标，非相对当前末端。若本段给的是 TCP 位姿（例如来自 `robot.cache_ee_pose` 的手工示教值），请显式写 `ee_target_frame: ""`。

### 1.1b 相对当前末端平移旋转（`single_arm.move_relative`）

- **效果**：读取当前末端位姿，变换到 ``motion_frame_id`` 后叠加位置增量并左乘姿态增量（单段 MoveL）。
- **参数**：
  - **执行控制**
    - `arm`：`left|right`，必填。
  - **运动系配置**
    - `position_delta`：`[dx, dy, dz]`（米），默认 `[0,0,0]`。**沿 ``motion_frame_id`` 的坐标轴叠加**，不是末端工具系。
    - `orientation_delta_rpy`：`[roll, pitch, yaw]`（弧度），在 ``motion_frame_id`` 下定义，左乘当前四元数；例如绕 Y 轴 +90° 为 `[0, 1.5708, 0]`。
    - `motion_frame_id`：增量解释坐标系；默认与末端反馈 frame 一致。写 `arm_base` / `base_footprint` / `base_link` 等可相对基座平移（需 TF 可达）。
    - `tf_lookup_timeout`：与任务 frame 不一致时的 TF 超时（秒）。
  - **执行控制**
    - `gripper`：可选目标夹爪值；**未写则不发夹爪指令**（保持当前开合）。
    - `arm_movel_duration`：可选；执行前写入 `arm_controller.movel_duration`（轨迹规划时长，**不是**到位等待超时；后者见 `runtime_defaults.max_stage_duration`）。
- **备注**：
  - WBC 双臂耦合（`ARMS_COUPLED`）后，通常只发左臂目标，右臂由耦合跟随：`arm: left`。
  - `arm_movel_duration` 与到位等待是两套时间；慢轨迹时请同时加大 `max_stage_duration`。
- **YAML 示例**：
  ```yaml
  - skill: single_arm.move_relative
    params:
      arm: left
      motion_frame_id: base_footprint
      position_delta: [0.2, 0.0, 0.3]
      orientation_delta_rpy: [0.0, -1.57, 0.0]
      arm_movel_duration: 4.0
      gripper: 0.0   # 需要改夹爪时才写；省略则不发夹爪指令
  ```

### 1.2 末端移动到目标物体相对位姿（`single_arm.move_to_object`）

- **效果**：基于物体位姿 + 物体系偏移，生成单个笛卡尔目标并移动到位。
- **参数**：
  - **目标物体配置**
    - `object_prim_path`：目标物体 Prim 路径（必填）。
    - `object_position_offset`：相对物体中心的偏移（物体局部坐标系；按物体当前姿态旋转后叠加）。
  - **运动系配置**
    - `ee_base_orientation`：目标末端姿态四元数 `xyzw`（直接作为到位姿态）。
    - `motion_frame_id`：目标输出坐标系（可选；不写则沿用任务 `frame_id`）。
    - `tf_lookup_timeout`：当 `motion_frame_id` 与任务坐标系不一致时的 TF 查询超时（秒）。
    - `ee_target_frame`：本段位姿属于哪个末端 link。省略则用机器人 `robot.yaml` 的 `ee_target_frame`（如 `{arm}_eef`）；机器人和本段都空则直接当运控 TCP 下发。写空字符串可关掉机器人默认换算。
    - `ee_command_frame`：运控实际跟踪的 link。省略则用机器人 `ee_command_frame`，再没有则 `{arm}_tcp`。
  - **执行控制**
    - `arm`：`left|right`（不写则沿用 `common.arm`）。
    - `arm_movel_duration`：可选；执行前写入 `arm_controller.movel_duration`。
    - `gripper`：可选；默认保持当前 `gripper_for_return_home`。

### 1.3 抓取（`single_arm.pick`）

- **效果**：执行单臂抓取序列（approach / close-in / grasp / retreat）。
- **参数**（来自 `single_arm.pick` 切片）：
  - **目标物体配置**
    - `object_prim_path`：抓取对象刚体 Prim（可与任务 `objects` 绑定补齐）。
    - `object_position_offset`：物体系抓取偏移。与 `grasp_id` / `grasp_prim_path` 同时写出时在物体系下**叠加**；仅写 offset 时走旧路径；仅写 grasp 时由 USD 局部 frame 自动解析。
    - `object_key` / `grasp_id` / `grasp_prim_path`：可选；见 [`TASK_CONFIG_YAML.md`](TASK_CONFIG_YAML.md) 物体清单。
  - **运动系配置**
    - `ee_base_orientation`：抓取姿态四元数 `xyzw`。语义为**某一标称机物相对朝向下的期望抓取方向**（可含斜抓；见 §6.2）。
    - `ee_orientation_frame`：`motion`（默认，直接用标定姿态）| `object`（按相对标称的物体姿态偏差左乘）。
    - `object_orientation_mode`：配合 `object` 帧；默认 `yaw`（仅绕竖直 Z）；亦可 `yaw_roll` / `full` / `tilt` / `pitch` / `none`。
    - `aligned_object_yaw`：标称物体 yaw。数值（弧度），或 `auto`（吸附到最近的 `k·π/2`）。详见 §6.2。
    - `aligned_object_roll`：标称物体 roll（仅 `yaw_roll` 时生效）。数值或 `auto`。详见 §6.2。
    - `motion_frame_id`：抓取目标输出坐标系（可选；不写则沿用任务 `frame_id`）。
    - `tf_lookup_timeout`：当 `motion_frame_id` 与任务坐标系不一致时的 TF 查询超时（秒）。
    - `ee_target_frame` / `ee_command_frame`：与 `move_to_object` 相同。目标位姿（含预接近、抬升、后撤）先在夹爪尖上算完，再整段换成腕部 TCP。
  - **末端系配置**
    - `pick_clearance`：闭合抓取阶段偏移（工具系位移，沿末端局部轴向解释）。
    - `prepare_offset`：预接近偏移（工具系向量，语义与 `dual_arm.carry.carry_prepare_offset` 一致）。
    - `ee_lift_offset`：抓取后抬升位移（工具系向量；按**有效**末端姿态旋转后用于抬升段）。
    - `ee_retreat_offset`：抬升后后撤位移（工具系向量；按**有效**末端姿态旋转后用于后撤段）。
    - `ee_pick_axis`：末端抓取轴向字符串（与 `ee_place_axis` 对称）；`+x/-x/+y/-y/+z/-z`，默认 `+z`。
    - `ee_pick_direction_vector`：抓取后撤等所用的方向单位向量 `[x,y,z]`（可选；非空时覆盖 `ee_pick_axis`）。
  - **执行控制**
    - `arm`：`left|right`。
    - `arm_movel_duration`：可选；执行前写入 `arm_controller.movel_duration`。
    - `hold_current_pose_on_grasp`：默认 `true`。闭爪段改为发送当前反馈位姿（避免把接近目标再命令一次导致顶开物体）；写 `false` 恢复“闭爪时重发抓取目标”的旧行为。
- **备注**：
  - 旧 YAML（仅 `object_prim_path` + `object_position_offset`）行为不变；`object_position_offset` 始终在物体系。
  - `runtime_defaults.use_object_orientation: true` 时，若未写 `ee_orientation_frame`，等价于 `object`（兼容旧字段）。
  - 机物偏航对齐推荐配置见 §6.2。

### 1.4 放置（`single_arm.place`）

- **效果**：把末端/持物送到一个**已知位姿**：`Approach → Place → Release → PostReleaseRetreat`。支持固定坐标或物体相对坐标；不做孔口实测对齐。
- **参数**（来自 `single_arm.place` 切片）：
  - **目标物体配置**
    - `object_prim_path`：放置参考物体 Prim 路径（可解析放置位）。
    - `object_key` / `grasp_id` / `grasp_prim_path`：可选；与 `single_arm.pick` 相同，偏移由 `/get_prim_attribute` 读 USD 静态局部链。
    - `object_position_offset`：相对参考物体中心的放置偏移（物体局部坐标系；会按物体当前姿态旋转后叠加到放置目标）。
  - **运动系配置**
    - `place_position`：显式放置位置（运动系坐标；当未设置 `object_prim_path` 时，直接按该坐标放置）。
    - `ee_base_orientation`：放置姿态四元数 `xyzw`（**未设置时默认保持当前末端姿态**，与 `dual_arm.place` 一致）。
    - `motion_frame_id`：放置目标输出坐标系（可选；不写则沿用任务 `frame_id`）。
    - `tf_lookup_timeout`：当 `motion_frame_id` 与任务坐标系不一致时的 TF 查询超时（秒）。
    - `ee_target_frame` / `ee_command_frame`：与 `single_arm.pick` 相同；夹指系目标下发前换成运控 TCP。
  - **末端系配置**
    - `ee_place_axis`：放置轴向（末端坐标系；使用 `+x/-x/+y/-y/+z/-z`，不设置时继承 `single_arm.pick.ee_pick_axis`）。
    - `place_insert_clearance`：放置插入量（工具系标量，沿 `ee_place_axis`）。
    - `prepare_offset`：放置预接近偏移（工具系三维向量 `[x,y,z]`；按 `ee_base_orientation` 旋转后叠加到放置目标）。
    - `ee_retreat_offset`：松爪后回撤偏移（工具系向量；按 `ee_base_orientation` 旋转后执行）。
  - **执行控制**
    - `arm`：`left|right`（不配置时默认继承 `single_arm.pick.arm`）。
    - `arm_movel_duration`：可选；执行前写入 `arm_controller.movel_duration`。
- **备注**：
  - 放置位置必须可解析；
  - 未设置 `ee_base_orientation` 时，读取当前末端姿态（`motion_frame_id` 下）作为放置姿态；
  - 未设置 `ee_place_axis` 时，默认继承 `single_arm.pick.ee_pick_axis`（默认 `+z`）。
  - 持物对准孔/槽后插入请用 `single_arm.insert`，不要在本技能里拼 AlignHole。

### 1.4b 精确插入（`single_arm.insert`）

- **效果**：持物放置的完整流程，分两段执行并由 runner 在中间重规划：
  `Approach → AlignHole → [实测补偿] → FineAlign → Insert → Release → Retreat`。
- **参数**（`skill_defaults.single_arm.insert` 或块内 `params`）：
  - **目标（孔口）配置**
    - `object_key` / `grasp_id` / `object_prim_path` / `object_position_offset`：与 `single_arm.place` 相同；`place_position` 即**孔口/对齐点**。
    - `insert_axis`：**目标物体局部系**的插入方向，`+x/-x/+y/-y/+z/-z`，默认 `-z`。轴由目标物体姿态旋转到执行系，不再写死世界竖直。
    - `insert_depth`：孔口 → 落底距离（米，`0 < d <= 0.3`），沿 `insert_axis`。
    - `approach_distance`：孔口前悬停距离（沿插入反方向，米），默认 `0.05`。
    - `align_orientation`：默认 `true`（=`axis`）；用最小旋转把手中物体轴对齐到插入轴（保留绕轴 yaw），并重算 EE 位置使物体底部落在孔口。
      - `full`：把 `held_grasp_id` 标记点完整 6D 姿态对齐到目标 `grasp_id` 标记点（含 yaw），用于箱体等非回转体，避免横插。
      - `false` / `none`：仅平移，保持当前姿态。
    - `align_symmetry_deg`：仅 `full` 生效；目标绕插入轴的对称步长（矩形箱写 `180`），自动选旋转最小的等效目标。
    - `held_axis`：手中物体的对齐轴，默认 `+z`；对齐到 `-insert_axis`（即物体 +Z 朝孔外）。
  - **持物配置**
    - `held_object_key` / `held_grasp_id`：手中物体实时位姿 + USD 局部 grasp（如 `bottom`）。
    - `held_object_prim_path`：兼容旧配置。
    - `live_align_compensate`：默认 `true`；AlignHole 后重测管底并补偿后续下探。held 位姿始终读实时服务，不走 replay。
    - `max_align_corr`：补偿上限（米），默认 `0.03`；超出直接报错，避免盲插。
    - `max_tilt_deg`：允许的姿态修正角，默认 `15`；`align_orientation=true` 时修正超过该值仅告警，关闭对齐时则告警物体轴与插入轴的夹角。
  - **姿态 / 回撤**
    - `ee_base_orientation`：可选；缺省用当前夹指反馈姿态。
    - `retreat_distance`：松爪后沿 `insert_axis` **反向**退出的距离，默认等于 `insert_depth`（即退到孔口）。
    - `gripper_open`：松爪值，默认 `common.gripper_open` / `ctx.gripper_open`。
  - **坐标系 / 执行**
    - `motion_frame_id`、`tf_lookup_timeout`、`ee_target_frame`、`ee_command_frame`：与 `single_arm.pick` 相同。
    - `arm`、`arm_movel_duration`。
- **备注**：
  - `place_position` 是**孔口**，不是最终落底；落底由 `insert_axis × insert_depth` 计算。
  - 与 `place_insert_clearance` 完全分离：后者只属于 `single_arm.place` 的工具轴插入。

#### 可选分段反馈插入

`feedback_step > 0` 时改用“接近 → 实测 → 修正/下一段 → 最终实测 → 松爪/撤手”。默认 `0` 保留原流程。要求 `use_stamped`、`hover_compensate`、`live_align_compensate`、`align_orientation` 全部开启，且服务能读取持物点和实际末端。

| 参数 | 默认 | 含义 |
|---|---:|---|
| `feedback_failure` | `abort` | `continue_nominal`：分段反馈、悬停或孔口对齐纠偏越界／不收敛后，沿最后指令完成剩余下探、松爪和回撤，不追逐掉落物体；后续编排继续 |
| `feedback_step` | 0 m | 最大下探段间距；启用后最多 20 段 |
| `feedback_gain` | 1.0 | (0,1]；只缩放测量残差，计划段位移完整保留 |
| `feedback_lateral_tolerance` | 0.002 m | 垂直插入轴的到位阈值 |
| `feedback_axial_tolerance` | 0.003 m | 沿插入轴的到位阈值 |
| `feedback_tilt_tolerance_deg` | 3° | 推进前允许的持物轴偏差 |
| `feedback_max_attempts` | 5 | 每检查点最多修正次数，整数 1–5 |
| `feedback_contact_correction` | 0.005 m | 进入孔口后允许的横向修正上限 |

反馈使用目标物体局部插入轴，不写死世界 Z。先验收当前检查点再推进；最后深度也须实测通过，才松爪。默认 `feedback_failure: abort` 时，非有限姿态、超限修正、超过 `max_tilt_deg` 或次数耗尽会抛出异常，不继续后续松爪。本项目 G1/G1D 数采显式选择 `continue_nominal`：有限但超差的任务反馈不截断动作；TF／连接丢失、非有限反馈和配置错误仍是执行故障，会明确报错。任务 runner 清理连接后向调用方传播异常，以非零退出；正常退出仍不等于物理任务成功。

降低 gain 可减小过冲，也可能增加修正次数，需结合精度和上限验收。step 大于 approach_distance + insert_depth 时只有接近点与终点两处检查，仍不会跳过终点验收。这是低频任务反馈，不是持续 world 位姿保持；参数需按目标几何、运动和等待时间验证，不以特定机器人参数作为平台默认。

### 1.4c 手中物标记点对位（`single_arm.move_held_to`）

- **效果**：实时读取 EE 与手中物体标记点（刚体假设），反算 EE 目标，使手中物体标记点
  （`held_grasp_id`）到达场景目标标记点（`grasp_id`）的位姿。典型用途：倒料
  （`black_box/mouth → hopper/pour_pre → hopper/pour_tip`），标定点在 USD 里维护，编排只引用名字。
- **参数**：
  - `arm`：`left` / `right`。
  - `held_object_key` + `held_grasp_id`（或 `held_object_prim_path`）：手中物体及其标记点。
  - `object_key` + `grasp_id`（或 `object_prim_path` / `grasp_prim_path`）：目标标记点。
  - `target_offset`：可选，目标标记点局部系的附加位移（米）。
  - `target_orientation_rpy`：可选，在目标标记点局部系右乘的附加旋转（弧度）。
  - `align_orientation`：`full`（默认，6D）/ `level`（仅对齐 +Z）/ `none`（仅平移）。
  - `align_symmetry_deg`：可选，`full` 时目标绕其 +Z 的对称步长。
  - `prepare_offset`：可选，目标标记点局部系；先到 `目标+offset`（已是最终姿态）再到目标。
  - `max_rotation_deg`：可选，所需旋转超限直接报错，防止大幅翻腕。
  - `gripper`：可选；不写则不发夹爪指令。
  - `motion_frame_id`、`arm_movel_duration`、`ee_target_frame`、`ee_command_frame`、`tf_lookup_timeout`。

### 1.5 回程缓存末端（`single_arm.goto_cache_pose`）

- **效果**：回到 `robot.cache_ee_pose` 记录的缓存末端位姿。
- **参数**：
  - **缓存与选择**
    - `key`：缓存键，默认 `saved_ee_pose`。
    - `side`：当缓存为 `which: both` 时选 `left|right`。
  - **末端系配置**
    - `gripper`：覆盖缓存中的夹爪目标。
- **备注**：
  - 单臂缓存可直接用；
  - 双臂缓存必须指定 `side` 或依赖 `common.arm` 推断。

### 1.6 抽屉（`single_arm.drawer.*`）


- **配置**：抽屉几何字段写在 **`single_arm.drawer`**，与 **`pull_open`** / **`close_push`** 共用。
- **队列**：开关抽屉在 **`task_queue` 里是两条技能**（`single_arm.drawer.pull_open` 与 `single_arm.drawer.close_push`），中间通常插入抓取、放置等其他块。
- **参数**：
  - **Prim / 拉手**
    - `object_prim_path`：抽屉分层 Prim（可与任务 `objects` 绑定补齐）。
    - `object_key` / `grasp_id` / `grasp_prim_path`：可选；与 `single_arm.pick` 相同，从 `.meta/objects` 解析拉手 frame → 物体系偏移（如 `level_1: handle_pose`）。
    - `object_position_offset`：拉手参考点在抽屉 Prim 局部系下的 `[x,y,z]`（米）；与 grasp 同时写出时在物体系下**叠加**；仅写 offset 时走旧路径。
  - **夹爪 ↔ 拉手朝向（复用 §6.2 `compose_aligned_ee_orientation`）**
    - `ee_base_orientation`：标称机物相对朝向下的期望末端 `xyzw`。决定接近轴与**张合方向**。水平把手若张合轴与杆平行会夹不住，需标定使张合大致垂直于杆长轴。
    - `orient_from`：`handle`（默认，用拉手 frame 朝向）| `drawer`（抽屉刚体朝向，旧行为）。
    - `ee_orientation_frame`：默认 `object`。
    - `object_orientation_mode`：默认 `full`（柜体跟完整 SO(3)；**不要**默认成 pick 常用的 `yaw`+`auto`）。
    - `aligned_object_yaw`：默认 `0`（恒等标称 → `q_ee = q_obj ⊗ ee_base`）。
  - **拉开 / 关抽屉专用**
    - `pull_axis_local`：拉开方向在抽屉刚体局部的轴，默认 `[0,-1,0]`；与张合对齐解耦。
    - `close_ee_delta_xyzw`：关抽屉时相对 `pull_open` 缓存姿态的固定右乘四元数。
    - `drawer_clearance`：沿末端 **+Z** 的闭合段偏移（米）。
    - `prepare_offset`：预接近（工具系）；全 0 / 省略则无 Approach 段。
    - `pull_distance`：拉开末段沿拉手拉出方向的行程（米）。
    - `ee_retreat_offset`：松爪后工具系平移；非零时：`pull_open` 在拉开 Cartesian 末尾追加松爪与撤出段，`close_push` 在到位 **`place_pose_ref`**（夹爪仍闭合）后再松爪并撤出。省略或全 0 则无上述撤出段。

**标定提示**：位置用 `grasp_id`→`handle_pose`；朝向用 `orient_from` + `ee_base_orientation`。旧硬编码 `ee_base=(0.5,0.5,0.5,-0.5)` 在水平把手场景常变成「水平张合对水平杆」。可先相对该默认绕工具 +Z 转 90°（如 `[0.7071, 0, 0, -0.7071]`）试竖直张合，再按 `handle_pose` 轴系微调。

#### 1.6.1 拉开抽屉（`single_arm.drawer.pull_open`）

- **效果**：按几何生成拉开序列；写入 **`ctx.drawer`**，更新 **`ctx.task_cfg.place`** 放置提示；不改 **`ctx.task_cfg.pick`**。
- **备注**：需有效抽屉 Prim（`object_prim_path` / `object_key`）与拉手（`grasp_id` / `grasp_prim_path` / `object_position_offset`）；臂别由 **`common.arm`** 决定。朝向走 §6.2，**不**读取 `single_arm.pick` 的朝向字段。

#### 1.6.2 关上抽屉（`single_arm.drawer.close_push`）

- **效果**：须队列中已有 **`pull_open`**。粗定位 → 关抽屉 Cartesian → 闭合到位 **`place_pose_ref`** → 按 **`ee_retreat_offset`** 配置松爪并撤出。
- **备注**：必须排在 **`pull_open`** 之后；关抽屉姿态 = 缓存 `q_ee_pull ⊗ close_ee_delta_xyzw`。



https://github.com/user-attachments/assets/3ae2fb74-8933-49fc-972e-f9ab8237a53b



---

### 1.7 沟槽抓取与箱体 prim 对齐

运行任务通过 USD Xform prim 与末端 `grasp_center` prim 实时读取位置，不加载几何 profile 文件。Isaac Sim 和 Motrix 均通过 scene backend 读取 world-space prim pose。

- `single_arm.groove.pick` 先张爪并等待张开，再从当前位置规划到预备点、接近箱体 G 点并完成闭合。闭合后记录 G 点到 `grasp_center` 的误差。`close: false` 时只入槽、不闭爪，夹爪保持张开。
- `single_arm.groove.lift_pull` 接受 `lift_position_delta` 与 `pull_position_delta` 两个参数，先抬后拉，并记录箱体 G 点的实际位移。默认只记录抬升量，不因未达到名义目标而终止。需要硬性判据时可显式设置 `min_actual_lift_mm`。前序 pick 未闭爪时，抬拉过程保持夹爪张开。
- `dual_arm.groove_pick` 用左右两侧的 `grasp_prim_path` 与 `object_position_offset` 同步规划双手抓取。
- 双手闭合后可执行 `dual_arm.groove_confirm_closed`。它读取两个 G 点和两个末端 `grasp_center` prim，输出各自实时对齐误差。闭合状态由前序 `robot.wait` 的夹爪反馈确认。

`grasp_prim_path` 应指向箱体上的 `groove_g_posx` 或 `groove_g_negx` Xform。任务参数可用 `object_position_offset` 描述箱体系偏移。运行默认值与兼容性由 task YAML 明确配置。

## 2. 双臂技能（`dual_arm.*`）

### 2.1 搬运（carry）

> 搬运统一使用单个 `dual_arm.carry`。  
> 配置主要来自 `dual_arm.carry`（即 `skill_defaults.dual_arm.carry` / `scene_presets.*.skill_params.dual_arm.carry`）。
> PoC 项目里你看到的大部分字段（如 `orientation_delta_rpy`、`ee_pregrasp_lift_offset`、`ee_lift_offset`）都属于这层配置，而不是技能块 `params`。

`dual_arm.carry` 主要字段（与 `BimanualCarryTaskConfig` 对齐）：

- **目标物体配置**
  - `object_prim_path`：被搬运物体的 Prim 路径。
  - `object_dual_arm_half_span_y`：双臂抓取的“半宽”基准（沿 motion 输出系 Y 轴）。
  - `object_position_offset`：相对物体中心的抓取偏移（物体系坐标）。

- **运动系配置**
  - `left_base_orientation` / `right_base_orientation`：左右臂基础抓取姿态（四元数 `xyzw`）。
  - `orientation_delta_rpy`：对左右臂基础姿态同时施加的 RPY 增量（弧度）。
  - `arm_merge_distance_y`：接近阶段沿 Y 的额外张开余量。
  - `motion_frame_id`：carry 目标输出坐标系（例如 `arm_base`）。
  - `tf_lookup_timeout`：当 `motion_frame_id` 需要 TF 变换时的查询超时（秒）。

- **末端系配置**
  - `carry_prepare_offset`：预闭合前的工具系偏移；为空或全 0 时可省略预接近段。
  - `ee_pregrasp_lift_offset`：**可选**；在 `CloseIn`（夹爪开）之后、`Grasp`（夹爪闭）之前插入一段抬升/平移（工具系向量）。
  - `ee_lift_offset`：抓取后抬升位移（是否生成抬升段取决于该值是否为空）。
  - `ee_retreat_offset`：抬升后后撤位移（是否生成后撤段取决于该值是否为空）。
  - `arm_movel_duration`：执行前写入臂控制器的 `movel_duration`（调节笛卡尔段时长）。

#### `dual_arm.carry`

- **效果**：一次执行完整搬运序列。
- **阶段顺序**：
  - 无 `ee_pregrasp_lift_offset`：`Approach`(可选) -> `Forward` -> `CloseIn` -> `Grasp` -> `Lift`(可选) -> `Retreat`(可选)
  - 有 `ee_pregrasp_lift_offset`：`Approach`(可选) -> `Forward` -> `CloseIn` -> `PregraspLift` -> `Grasp` -> `Lift`(可选) -> `Retreat`(可选)
- **参数**：无块级专用参数（读取 `dual_arm.carry` 配置）。

https://github.com/user-attachments/assets/1e4e9d34-e5ba-4aa7-8e70-6c5a9de7631f



### 2.2 双臂同时抓取（parallel_pick）

> 该技能从当前块 `params` 解析 `BimanualParallelPickTaskConfig`。  
> 必须提供 `left_pick` 与 `right_pick` 两个映射。

`left_pick` / `right_pick` 字段与 `single_arm.pick` 切片语义一致（每侧一套）：

- **目标物体配置**
  - `object_prim_path`：该侧抓取刚体 Prim（可与 `objects` / `active_object` 补齐）。
  - `object_position_offset`：物体系偏移；与 grasp 同时写出时**叠加**，仅写 offset 时走旧路径。
  - `object_key` / `grasp_id` / `grasp_prim_path`：可选；见任务 YAML 物体清单。

- **运动系配置**
  - `motion_frame_id`：该侧物体位姿解析后的输出坐标系（可选；不写则沿用任务 `frame_id`）。**左右两侧解析后必须相同**，否则双臂同步下发无法共用一个坐标系。
  - `tf_lookup_timeout`：TF 查询超时（秒）；本块取左右两侧的较大值用于两侧物体位姿变换。
  - `ee_orientation_frame`（块级或每侧，默认 `motion`）：`motion` 直接用标定 `ee_base_orientation`；`object` 则按相对标称的物体姿态偏差左乘。
  - `object_orientation_mode`（块级或每侧，默认 `yaw`）：配合 `ee_orientation_frame=object`。推荐 `yaw`；需拧轴对齐时用 `yaw_roll`；亦可 `full` / `tilt` / `pitch` / `none`。
  - `aligned_object_yaw`（块级或每侧，默认 `auto`）：标称物体 yaw。`auto` = 吸附到最近的 `k·π/2`（0 / ±1.57 / ±3.14）；也可写显式弧度。校正量 = `wrap(yaw_object − aligned)`。
  - `aligned_object_roll`（块级或每侧，默认 `auto`）：标称物体 roll；仅 `yaw_roll` 时生效，语义同 yaw。

- **末端系配置**
  - `ee_base_orientation`：抓取姿态四元数 `xyzw`。语义为**标称机物相对朝向下的期望抓取方向**（含导航到位后的固定转角关系）；开启 `ee_orientation_frame: object` 后只再乘相对 `aligned_object_yaw` 的偏差。
  - `pick_clearance`：闭合抓取阶段偏移（工具系，沿末端局部 +Z 解释，与 `build_single_arm_pick_sequence` 一致）。
  - `prepare_offset`：预接近偏移（工具系三维向量；全 0 或省略时可省略预接近段）。
  - `ee_lift_offset` / `ee_retreat_offset`：抬升与后撤（工具系向量；按**有效**末端姿态旋到运动系，与 `single_arm.pick` 一致）。
  - `ee_pick_axis` / `ee_pick_direction_vector`：与单臂 `QueueSlicePick` 相同（轴向或显式单位向量）。

- **执行控制**
  - `arm_movel_duration`：可选；优先取 `left_pick`，否则取 `right_pick`，写入 `arm_controller.movel_duration`。

#### `dual_arm.parallel_pick`

- **效果**：一次执行完整双臂同时抓取序列（两侧各走一条 `build_single_arm_pick_sequence`，再按阶段同步合成）。
- **参数**：读取 `left_pick` / `right_pick`（见上方字段列表）；块级 `ee_orientation_frame` / `object_orientation_mode` / `aligned_object_yaw` / `aligned_object_roll` 可两侧共用。
- **备注**：
  - 执行完成后会将 `gripper_for_return_home` 置为闭合值（与单臂 pick 行为一致）。
  - `object_position_offset` 始终在物体系；抓取点位置本身已随物体朝向变。
  - 机物偏航/滚转对齐、斜抓与 `aligned_object_yaw` / `aligned_object_roll` 用法见 **§6.2**。
  - 常用写法：
    ```yaml
    # 导航 0/90/180° 档位：自动吸附标称偏航
    dual_arm.parallel_pick:
      ee_orientation_frame: object
      object_orientation_mode: yaw
      aligned_object_yaw: auto
      left_pick: { ... ee_base_orientation: [1,0,0,0], ... }
      right_pick: { ... }


    # 叶片等需 yaw+roll 拧轴对齐
    dual_arm.parallel_pick:
      ee_orientation_frame: object
      object_orientation_mode: yaw_roll
      aligned_object_yaw: auto
      aligned_object_roll: auto
      left_pick: { ... }
      right_pick: { ... }

    # 斜向接近（如标称相对偏航 45°）：显式角度，勿用 auto
    dual_arm.parallel_pick:
      ee_orientation_frame: object
      object_orientation_mode: yaw
      aligned_object_yaw: 0.7854
      left_pick: { ... }   # ee_base_orientation 在该 45° 标称下标定（可含斜抓姿态）
      right_pick: { ... }
    ```



https://github.com/user-attachments/assets/3464ad42-e5b1-4035-9aa3-f78b69cb3029



### 2.3 放置（place）

#### `dual_arm.place`

- **效果**：执行双臂相对放置序列（同向平移 -> 松爪 -> 可选开爪后下降 -> 外张 -> 后撤）。默认按当前末端做相对位移；若提供参考物体配置（`reference_object_prim_path` / `reference_object_key` + `object_position_offset`），则会先计算目标放置点，再自动换算本次平移量。
- **默认值复用**：当未显式配置放置参数时，会复用 `dual_arm.carry` 的部分几何/节奏配置作为默认值（因此 `place` 常可只写少量参数）。
- **参数**：
  - **目标物体配置**
    - `reference_object_prim_path`（`str`）：参考物体 Prim 路径。
    - `reference_object_key` / `object_key`（`str`）：从任务 `objects` / `.meta/objects` 解析 prim（显式 prim 优先）。
    - `object_position_offset`（`[float,float,float]`）：参考物体坐标系下偏移。

  - **运动系配置**
    - `translation_xyz`（`[float,float,float]`，默认 `[0,0,0]`）：双臂同向平移位移。
    - `post_release_lower_xyz`（`[float,float,float]`）：**可选**；松爪后、外张前的同向位移（常用于“先抬后抓”的对称下降）。
    - `spread_half`（`float`，默认取前序 `dual_arm.carry.arm_merge_distance_y`；无 carry 时为 `0`）：单侧外张距离；为 `0` 时跳过外张段。
    - `retreat_xyz`（`[float,float,float]`，默认取 `dual_arm.carry.ee_retreat_offset`，否则 `[-0.2, 0.0, 0.0]`）：外张后的后撤位移。
    - `motion_frame_id` / `relative_frame_id`（`str`）：几何计算与下发坐标系。
    - `tf_lookup_timeout`（`float`，默认 `2.0`）：TF 查询超时（秒）。

  - **末端系配置**
    - `arm_movel_duration`（`float`，默认取 `dual_arm.carry.arm_movel_duration`）：覆盖笛卡尔段 movel 时长。
- **备注**：需要左右臂当前位姿可读；设置 `motion_frame_id` 时依赖 TF 变换；若未配置 `dual_arm.carry`，上述复用默认将回退到内置默认值。
  - 当未显式给 `post_release_lower_xyz` 时：
    - 若 `dual_arm.carry.ee_pregrasp_lift_offset` 存在，默认取其相反数（实现开爪后对称下降）；
    - 且若 `dual_arm.carry.ee_lift_offset` 也存在，会优先映射到**闭爪下降段**；开爪下降段会自动变为剩余位移（两段合计仍到参考 offset）；
    - 否则不生成该下降段。

### 2.4 双臂对齐

#### `dual_arm.bimanual_align`

- **效果**：保持双臂相对几何不变，整体把中点对齐到目标位置；可附加姿态增量。
- **参数**：
  - **运动系目标配置**
    - `align_position`（`[float|null, …]`）：`motion_frame_id` 下中点目标。元素为 `null` 时用「当前中点 + `position_delta`」。
    - `position_delta`（`[float,float,float]`，可选）：与 `align_position` 的 `null` 轴叠加；也可单独使用（三轴相对当前中点）。
    - `orientation_delta_rpy`（`[float,float,float]`）：在该运动系下定义的附加姿态增量（弧度）。
    - `square_yaw`（`bool`）：双手连线绕中点转正（偏航）。
    - `level_hands`（`bool`）：按当前两手高度差，把双手位置与姿态绕中点刚性转平（两手同高），
      消除单手先抬造成的箱子倾斜；相对位姿不变，可在 `ARMS_COUPLED` 下用。
      `level_hands_min_deg`（默认 0.3）以下不动，`level_hands_max_deg`（默认 10）以上只告警不动。
    - `motion_frame_id`（`str`）：对齐计算坐标系。
  - **执行控制**
    - `arm_movel_duration`（`float`）：覆盖笛卡尔段 movel 时长。
  - **示例**（底盘对称回正 + 退后抬升一次到位）：
    ```yaml
    align_position: [null, 0.0, null]
    position_delta: [-0.10, 0.0, 0.20]
    motion_frame_id: base_footprint
    ```

### 2.4b 放到托盘并推入（`dual_arm.place_on_pallet` / `dual_arm.slide_in` / `dual_arm.slide_in_finish`）

放箱的松爪、微外张、外张、后撤都在 `dual_arm.place_on_pallet` 里做完（旧的 `release: false` +
`dual_arm.release_unclamp` / `dual_arm.retreat_open` 已移除；用到旧参数会直接报错）。阶段名 `PlaceRel-*`，
每段在日志里单独计时，Stream Judge 的放置观察照常工作。

**普通放置**（邻格空着）：一个块即可。

```yaml
- {skill: dual_arm.place_on_pallet, id: place_on_pallet_01}
# skill_defaults.place_on_pallet_01: {layout, slot, layer, prepare_offset, release_unclamp_half: 0.006,
#                                     spread_half: 0.08, retreat_xyz: [-0.20, 0, 0.15], ...}
```

序列：`Prepare → TranslateClosed → ReleaseOpen（等全开）→ ReleaseUnclamp1..3（仍夹着才动）→ SpreadOpen → RetreatOpen`。
层间距取 `stack_pitch` 参数 > 物体元数据 `stack_pitch` > 元数据 `height`（旧参数 `crate_height` 等同显式 `stack_pitch`）；
第 0 层不需要，第 1 层起都没有则报错。

**推入放置**（邻格已有箱子）：双手落稳后只松内侧手；内侧手收起后，外侧手保持抓住把箱子推进槽位。

```yaml
- {skill: dual_arm.place_on_pallet, id: place_on_pallet_01}   # 偏出格落稳，只松内侧手，外侧手继续抓住
- {skill: dual_arm.slide_in,        id: slide_in}              # 内侧手收起，外侧手抓着推入
```

`dual_arm.slide_in`（基于实时位姿，不依赖 prim）：

| 阶段 | 动作 |
|------|------|
| `3-InnerClearOpen` | 内侧手向外回收 `slide_in_inner_clear` 并等到该手全开；外侧手保持抓住。放置结束时内侧爪可能还卡在沟槽里，抽出后才能张开 |
| `4-InnerRetreatOpen` | 内侧手按 `retreat_xyz` 收起，避免挡住推入（`push: base` 到此为止） |
| `5-GraspPushMid` / `6-GraspPushEnd` | 外侧手保持抓住，推 `slide_in_offset`（手已在箱侧，行程等于偏出量） |
| `6b-SeatLowerClosed` | 外侧手仍抓住，下移 25 mm，把还吊着的箱子落到托盘上。下移量要大于该块到位公差，否则不会真正下落 |
| `7-ReleaseOuterOpen` / `8-OuterClearOpen` / `9-RetreatOuterOpen` | 外侧手边松爪边外退离开沟槽，再收手。原地张开会把已到位的箱子顶回去 |

必填：`slide_in_arm`、`slide_in_offset`（须与 `place_on_pallet` 一致）、`spread_half`、`retreat_xyz`、`slide_in_margin`、
`slide_in_inner_clear`、`slide_in_bumper_z_drop`；可选 `push`（`arm` 默认 | `base`）、`body_tracking`、`motion_frame_id`、`arm_movel_duration`。
外退方向取「右→左」连线的远离对侧手方向。

**底盘跟随推入**（`push: base`，重箱 / 手臂贴近机身时用）：手固定、底盘平移，手臂不再横向大幅动作。

```yaml
- {skill: dual_arm.place_on_pallet, id: place_on_pallet_01}
- {skill: dual_arm.slide_in,        id: slide_in}                 # push: base，停在内侧手收起，外侧手仍抓住
- {skill: nav.navigate_relative,    id: slide_in_push_by_base}    # 底盘平移，外侧手抓着把箱子带进槽位
- {skill: dual_arm.slide_in_finish, id: slide_in_finish}
```

- `dual_arm.slide_in_finish`：外侧手边张开边沿 motion 系横向外退 `clear_dist`，离开沟槽后按 `retreat_xyz` + `bumper_z_rise` 收手。必填 `slide_in_arm` / `clear_dist` / `retreat_xyz` / `bumper_z_rise`；可选 `body_tracking` / `motion_frame_id` / `arm_movel_duration`。外退方向固定为 motion 系 ±Y（须用 `base_footprint` 一类 +Y 朝左的系）。
- 三个块共用的几何值（`slide_in_arm` / `slide_in_offset` / `spread_half` / `retreat_xyz` / 推板下压量）建议用 YAML 锚点只写一次，
  参考 `grasp_center_carry_yellow_04.yaml`；它们不一致时 `place_on_pallet` 与 `slide_in` 的落点会对不上。
- `place_on_pallet` 在 `slide_in_arm` + `slide_in_offset` 给出时**不会**自己把箱子推进格；忘了接 `dual_arm.slide_in` 箱子就停在格外侧（日志有提示）。

### 2.5 双臂交接物体

#### `dual_arm.handover`

- **效果**：执行双臂同步交接段（两臂同步到交接位 -> 接收侧闭合 -> 给出侧松开）。
- **参数**（来自 `skill_defaults.dual_arm.handover` / 场景覆盖）：
  - **运动系目标配置**
    - `handover_position`（`[x,y,z]`）：交接基准位置（米，`motion_frame_id` 坐标系）。
    - `left_handover_orientation` / `right_handover_orientation`（`[x,y,z,w]`）：左右臂在交接点的末端姿态四元数（xyzw）。
  - **接收侧补偿配置**
    - `receiver_handover_offset`（`[x,y,z]`，默认 `[0,0,0]`）：仅加到**接收臂**目标位；用于微调两手接触间隙（例如避免提前碰撞、补偿夹爪厚度/模型偏差）。
  - **执行控制**
    - `motion_frame_id`（`str`，可选）：交接目标输出坐标系；不写则沿用任务 `frame_id`。
    - `tf_lookup_timeout`（`float`，可选）：`motion_frame_id` 与任务坐标系不一致时的 TF 查询超时（秒）。
    - `arm_movel_duration`（`float`，可选）：执行前写入 `arm_controller.movel_duration`。
- **备注**：
  - 给出侧 / 接收侧无需单独配置：由 `single_arm.pick.arm`（合并后与 `common.arm` 一致）自动推导；抓取臂为给出侧，另一臂为接收侧。
  - 交接段仅负责“交换物体”，不包含后续放置；通常后接 `single_arm.place` 或 `dual_arm.goto_cache_pose`。



https://github.com/user-attachments/assets/db2da0f2-961a-4607-866d-6c431db5126f



### 2.6 回程

#### `dual_arm.goto_cache_pose`

- **效果**：双臂同步回到 `robot.cache_ee_pose(which=both)` 写入的左右缓存位姿。
- **参数**：
  - **缓存与选择**
    - `key`：缓存键，默认 `saved_ee_pose`。
  - **末端系配置**
    - `gripper`：统一覆盖左右夹爪。
    - `left_gripper` / `right_gripper`：按侧覆盖。
- **备注**：缓存必须是双臂结构 `{left,right}`。

---

## 3. 导航技能（`nav.*`）

导航技能共享以下底层机制（见 [`navigation.py`](../robot_action_composer/task_runtime/skills/navigation.py)）：

- **Action Server 发现等待**（`_ensure_nav_action_server_ready`）：发送目标前短暂等待 `wait_for_server` 完成 DDS 发现，避免首条目标冷启动超时。
- **激活期快速拒绝重试**（`_run_with_quick_reject_retry`）：若 Nav2 刚拉起尚未完成生命周期激活导致目标在 `< 1.5s` 内被立即拒绝，则每 `0.25s` 自动重试（最多 `12` 次，仅首次打印告警）。
- **短距闭环伺服**（`_servo_base_to_world_pose`）：短距贴靠/退离与精对准优先发布 `cmd_vel_nav`（经 Nav2 `velocity_smoother` 平滑；当 `cmd_vel_nav` 无订阅者时自动回退 `cmd_vel`），并在 `0.05s` 控制步内施加加速度斜率限制与低速退出门控（`hypot(vx, vy) <= 0.12 m/s`）。

### 3.1 `nav.send_nav_goal`

- **效果**：非阻塞发送导航目标。
- **参数**：
  - **目标位姿配置**
    - `x`（`float`，必填）：目标 X（米）。
    - `y`（`float`，必填）：目标 Y（米）。
    - `yaw`（`float`，默认 `0.0`）：目标偏航（弧度）。
    - `frame_id`（`str`，默认 `map`）：目标坐标系。

### 3.2 `nav.wait_nav_arrived`

- **效果**：阻塞等待当前导航完成，并刷新 `ctx.base_world_pos/quat`。
- **参数**：
  - **执行控制**
    - `timeout`（`float`，默认 `60.0`）：最大等待时间（秒）。
    - `poll_period`（`float`，默认 `0.1`）：轮询周期（秒）。

### 3.3 `nav.navigate_to_pose`

- **效果**：发送并等待导航到固定目标（等价 send + wait）。
- **参数**：
  - **目标位姿配置**
    - `x`（`float`，必填）：目标 X（米）。
    - `y`（`float`，必填）：目标 Y（米）。
    - `yaw`（`float`，默认 `0.0`）：目标偏航（弧度）。
    - `frame_id`（`str`，默认 `map`）：目标坐标系。
  - **执行控制**
    - `timeout`（`float`，默认 `60.0`）：最大等待时间（秒）。
    - `poll_period`（`float`，默认 `0.1`）：轮询周期（秒）。

### 3.4 `nav.navigate_to_object`

- **效果**：先查对象世界坐标，再按偏移导航到对象附近。
- **参数**：
  - **目标物体配置**
    - `object_prim_path`（`str`）：目标物体 Prim 路径。
    - `object_key`（`str`）：从任务 `objects` / `.meta/objects` 解析 prim（与 prim 二选一；显式 prim 优先）。不回退 `active_object`。
  - **目标位姿配置**
    - `approach_offset_x`（`float`，默认 `-0.20`）：导航点相对物体的**世界系** X 偏移（米）。
    - `approach_offset_y`（`float`，默认 `0.0`）：世界系 Y 偏移（米）。
    - `yaw`（`float`，默认 `0.0`）：到达时世界系偏航（弧度）。
    - `frame_id`（`str`，默认 `map`）：接近点如何换成 Nav2 目标。
      - `map`：世界接近点直接当 map 目标（仓库等「出生点≈世界原点」）。
      - `base_footprint` / `base_link` / `odom_relative`：世界接近点 → 机体系 `(dx,dy,dyaw)`，
        再以 **`map`（Isaac GT 下即 odom 相对坐标）** 发给 Nav2。
        车不在世界原点时（如 x=-2）必须用这个；不要让 Nav2 去变换 `base_footprint` 目标
        （sim/wall 时钟不一致会 ABORT status=6）。
  - **执行控制**
    - `timeout`（`float`，默认 `60.0`）：最大等待时间（秒）。
    - `poll_period`（`float`，默认 `0.1`）：轮询周期（秒）。

### 3.5 `nav.navigate_relative`

- **效果**：按基座当前朝向做相对导航位移；可选 `mode: direct` 在短距范围内直接闭环伺服移动，超限或失败时自动回退 Nav2。
- **参数**：
  - **目标位姿配置**
    - `relative_position`（`[float,float,float]`，必填）：相对运动三元组 `[dx, dy, dyaw]`。
      - `dx`：沿当前前向(+) / 后向(-)位移（米）。
      - `dy`：沿当前左向(+) / 右向(-)位移（米）。
      - `dyaw`：在当前偏航基础上叠加的旋转量（弧度）。
    - `frame_id`（`str`，默认 `map`）：目标坐标系。
  - **短距直驱与回退**
    - `mode`（`str`，默认 `"nav2"`）：`"nav2"` 走 Nav2 `navigate_to_pose`；`"direct"` 在距离 ≤ `direct_max_dist_m` 且 `|dyaw|` ≤ `direct_max_yaw_rad` 时直接通过 `_servo_base_to_world_pose` 伺服到位，否则回退 Nav2。
    - `direct_max_dist_m`（`float`，默认 `1.0`）：允许直驱的最大平移距离（米）。
    - `direct_max_yaw_rad`（`float`，默认 `π/4` ≈ `45°`）：允许直驱的最大偏航变化（弧度）。
    - `pos_tol_m`（`float`，默认 `0.03`）、`yaw_tol_rad`（`float`，默认 `0.05`）：直驱收敛容差。
    - `direct_timeout`（`float`，默认 `min(timeout, 10.0)`）：直驱超时（秒）。
    - `max_v_xy`（`float`，默认 `0.42`）、`max_w_z`（`float`，默认 `0.60`）：直驱线速度与角速度上限。
  - **执行控制**
    - `timeout`（`float`，默认 `60.0`）：最大等待时间（秒）。
    - `poll_period`（`float`，默认 `0.1`）：轮询周期（秒）。

### 3.6 `nav.navigate_to_pallet`

- **效果**：查询托盘四条边中线（`edge_mid_pos_x` / `edge_mid_neg_x` / `edge_mid_pos_y` / `edge_mid_neg_y`）构建托盘网格坐标系，导航停靠到指定货位（`slot`）外侧；支持中继路径点 `NavigateThroughPoses` 连续过点、外侧对齐→内侧直驱贴靠、以及到达后精对准。
- **参数**：
  - **目标托盘与货位**
    - `object_prim_path` / `object_key`（必填其一）：托盘根 prim 路径或对象键（不要指到边中线本身）。
    - `approach_side`（`str`，必填）：接近边 `+x` / `-x` / `+y` / `-y`。
    - `approach_distance`（`float`，必填）：最终停靠时底盘中心到所选边中线的向外距离（米）。
    - `align_distance`（`float`，可选）：先停到更外侧预对准距离（须严格大于 `approach_distance`），再接近至 `approach_distance`。
    - `layout`（`str`，必填）：网格布局，如 `2x2` 或 `3x3`。
    - `slot`（`[int, int]`，可选）：显式 `[col, row]`；省略时按 `align_object_key`（缺省为当前 `active_object`）自动推算。
    - `align_object_key`（`str`，可选）：未传 `slot` 时用于落格的物体键。
    - `yaw`（`float`，可选）：覆盖默认面向托盘边的世界系偏航（弧度）。
    - `lateral_offset_m`（`float`，可选，默认 `0.0`）：沿目标朝向 `+Y_base`（左正右负）横向平移停靠点（米）。
  - **连续过点与短距直驱**
    - `via_world_waypoints`（`list[[x, y] | [x, y, yaw]]`，可选）：世界系中继路径点；与首个托盘停靠点合并，通过 Nav2 `NavigateThroughPoses` 一次性连续通过（不可用时自动回退逐点 `NavigateToPose`）。
    - `direct_approach_max_dist_m`（`float`，默认 `0.0`）：开启后（`> 0`），当 `approach` 段位置误差 ≤ 该阈值且偏航误差 ≤ `direct_approach_max_yaw_rad` 时，跳过 Nav2 改用 `_servo_base_to_world_pose` 直驱贴靠，并免去冗余的 `fine_align`。
    - `direct_approach_max_yaw_rad`（`float`，默认 `35°` 对应弧度）、`direct_approach_max_v_xy`（`0.35`）、`direct_approach_max_w_z`（`0.55`）、`direct_approach_timeout`（`8.0`）。
  - **精对准与执行控制**
    - `fine_align_tol_m`（`float`，可选）：`> 0` 且未走直驱贴靠时，到达后用 `cmd_vel_nav`（回退 `cmd_vel`）精对准至该位置容差（米）。
    - `fine_align_yaw_tol_rad`（`float`，默认 `0.035`）、`fine_align_timeout`（`float`，默认 `4.0`）：精对准偏航容差与超时。
    - `frame_id`（`str`，默认 `map`）、`timeout`（`float`，默认 `60.0`）、`poll_period`（`float`，默认 `0.1`）：与 `nav.navigate_to_object` 相同。

---

## 3b. 灵巧手技能（`dex_hand.*`）

与夹爪 `single_arm.pick` 不同：本技能走 **HUG + 特权 UV + retarget close**，复用 `grasp_generation` 库（与 Viser / `grasp-generation auto` 同一套）。手/相机/MANO 映射写在 `robots/<Robot>/grasp_generation.yaml`，**不在**任务 YAML 重复。详见 [`GRASP_GENERATION.md`](GRASP_GENERATION.md)。

### 3b.1 `dex_hand.auto_grasp`

- **效果**：特权选物 → 头相机采帧 → UV → HUG propose → 跟腕 →（可选）retarget close。**不**清场、不移动桌面道具。成功时把摘要写入 `ctx.scratch["dex_hand.last_auto_grasp"]`；无笛卡尔 `StageTarget`（内部直接用 `ctx.interface`）。
- **参数**：
  - **机器人 / 工作区**
    - `robot_key`（`str`）：`robots/<key>/grasp_generation.yaml`；workspace 下仅一台时可省略。
    - `workspace`（`str`）：含 `robots/` 的根（默认 `cwd`，通常 `examples/IsaacSim`）。
  - **目标物体**（二选一或组合）
    - `object_key`（`str`）：`grasp_objects` 键（如 `apple`）。
    - `pose_prim` / `placement_prim` / `click_prim` / `click_offset`：任务级覆盖或内联新建条目（无 `object_key` 时用 `_task_inline`）。
  - **可选覆盖 yaml**
    - `arm`、`close_executor`、`squeeze_amount`
  - **执行控制**
    - `dry_run`（`bool`，默认 `false`）：只 propose + dry plan，不动臂。
    - `do_close`（`bool`，默认 `true`）：`false` 则只跟腕不合手。
- **备注**：常与 `nav.navigate_to_object` 串联；demo 见 `examples/IsaacSim/robots/FiveAges_W2/task_configs/dex_hand/navigate_and_dex_grasp.yaml`。
- **YAML 示例**：
  ```yaml
  - skill: nav.navigate_to_object
    id: nav_to_pick
  - skill: dex_hand.auto_grasp
    params:
      robot_key: fiveages_w2
      object_key: apple
  ```

---

## 4. 关节空间技能（`joint.*`）

### 4.1 `joint.movej_to_config`

- **效果**：合并绝对/相对目标后经 `send_coordinated_joint_positions` 下发（躯干/左臂/右臂/头任意组合），等待到位。FSM 由 `ROS2RobotInterface` 按 WBC/分体自动切换；**不**主动恢复 OCS2（后续笛卡尔 skill 会自行切换）。
- **参数**：
  - **绝对目标**（整组或局部）
    - `body_positions` / `left_arm_positions` / `right_arm_positions` / `head_positions`：绝对目标列表。
      元素可为 `null`，表示**该关节保持当前值**（部分关节设定）。
  - **相对增量**（相对**当前**关节角，rad）
    - `body_position_deltas` / `left_arm_position_deltas` / `right_arm_position_deltas` / `head_position_deltas`：与绝对列表同长；`null` = 该关节增量 0。
    - `body_joint_deltas` / `left_arm_joint_deltas` / `right_arm_joint_deltas` / `head_joint_deltas`：稀疏写法 `{关节索引: delta}`（**0-based**），便于只动一两个关节。
  - **到达判定配置**
    - `arrival_timeout`（`float`，默认 `30.0`）：关节到达超时（秒）。
    - `joint_tolerance`（`float`，默认 `0.05`）：关节到达容差（弧度）。
  - **执行控制**
    - `skip_fsm_change`（`bool`，默认 `false`）：为 true 时传 `auto_switch_fsm=False`，跳过 interface 自动 FSM。
    - `body_movej_duration`（`float`）：动态设置 body 控制器 `movej_duration`。
- **合并规则**：先读当前角；绝对目标（`null` 用当前值填）与 deltas / sparse deltas 合并为**同一组**下发目标；到位判断使用合并后的目标，且**只检查 YAML 显式写过的关节索引**（`null` 保持位不参与判到位）；旋转关节用最短角距离。
- **备注**：WBC 抓取后腰角往往不是标称 0；腰转 180° 应用相对增量，不要写死绝对角。
- **YAML 示例**：
  ```yaml
  # 只相对转动腰偏航（第 4 关节，index=3）+π
  - skill: joint.movej_to_config
    params:
      body_joint_deltas: {3: 3.1416}
      body_movej_duration: 3.0

  # 等价列表写法
  - skill: joint.movej_to_config
    params:
      body_position_deltas: [null, null, null, 3.1416]

  # 部分绝对：只把腰偏航设到 π，其余腰关节保持当前
  - skill: joint.movej_to_config
    params:
      body_positions: [null, null, null, 3.1416]
  ```

### 4.2 `joint.goto_cached_joints`

- **效果**：回到 `robot.cache_joint_state` 缓存的关节角。
- **参数**：
  - `key`（`str`，默认 `saved_joint_state`）：缓存键。
- **备注**：缓存键必须与 `robot.cache_joint_state` 对应；不主动恢复 OCS2。

---

## 5. 会话与机器人状态技能（`session.*` / `robot.*`）

### 5.1 `session.scratch_put`

- **效果**：写入会话暂存字典 `ctx.scratch`。
- **参数**：
  - **键值配置**
    - `key`（`str`，必填）：写入键。
    - `value`（`any`，必填）：写入值。

### 5.2 `session.scratch_clear`

- **效果**：清空 scratch，或按前缀删除。
- **参数**：
  - **键值配置**
    - `prefix`（`str`）：前缀删除；为空时清空全部。

### 5.3 `robot.cache_ee_pose`

- **效果**：缓存末端位姿与夹爪目标，供 `goto_cache_pose` 使用。
- **参数**：
  - **缓存与选择**
    - `key`（`str`，默认 `saved_ee_pose`）：缓存键。
    - `which`（`str`，默认 `work`）：`work|left|right|both`。
  - **末端系配置**
    - `gripper`（`float`）：默认夹爪值。
    - `left_gripper` / `right_gripper`（`float`，仅 `which=both`）：按侧覆盖夹爪值。
- **备注**：
  - `which=both` 写入 `{left,right}` 结构；
  - 单臂缓存写入 `{pose,gripper}` 结构。

### 5.4 `robot.cache_joint_state`

- **效果**：缓存当前关节角，供 `joint.goto_cached_joints` 使用。
- **参数**：
  - **缓存与采样配置**
    - `key`（`str`，默认 `saved_joint_state`）：缓存键。
    - `include_body`（`bool`，默认 `true`）：是否包含躯干关节。
    - `wait_timeout`（`float`，默认 `2.0`）：采样等待超时（秒）。
    - `poll_period`（`float`，默认 `0.05`）：采样轮询周期（秒）。
- **备注**：写入结构为 `{left,right,body}`（值为列表或 null）。

### 5.5 `robot.snapshot_state`

- **效果**：抓取关节状态、末端位姿、body target、fsm 等快照写入 scratch。
- **参数**：
  - **缓存与采样配置**
    - `key`（`str`，默认 `robot_state`）：缓存键。
    - `include_joint_state`（`bool`，默认 `true`）：是否记录关节状态。
    - `joint_state_categorized`（`bool`，默认 `false`）：是否读取分类关节结构。
    - `include_left_pose` / `include_right_pose`（`bool`，默认 `true`）：是否记录左右末端位姿。
    - `include_body_target`（`bool`，默认 `true`）：是否记录 body target。
    - `include_fsm`（`bool`，默认 `true`）：是否记录 FSM 命令值。

### 5.6 `robot.send_mode_command`

- **效果**：向 `/mode_command` 发布 WBC / 底盘模式字符串（无笛卡尔阶段，仅副作用）。
- **参数**：
  - **模式配置**
    - `command` / `mode`（`str` 或 `list`）：单条或列表。如 `ARMS_COUPLED`、`BODY_TRACKING`、`BODY_FREE`、`BODY_LOCK`、`BODY_HEAD_COUPLED`、`BASE_LOCK`、`BASE_UNLOCK`。
    - `commands`（`list`，可选）：多条模式命令，按顺序发布（适合「追踪 + 双臂耦合」）。
    - `wait_for_state`（`bool`，默认 `true`）：发完全部命令后，一次性轮询 `/ocs2_wbc_controller/current_state`，要求所有期望字段同时满足。
    - `wait_timeout`（`float`，默认 `5.0`）：整批确认超时（秒）。
    - `require_confirmed`（`bool`，默认 `false`）：为 `true` 时，未在 `wait_timeout` 内确认则抛错并中止后续队列；默认只打 WARN。
    - `settle_time`（`float`，可选）：确认后额外固定等待；接口内置约 `0.1s`，更大时补睡差额。
- **备注**：
  - 只发 `/mode_command`，不切换 FSM；后续笛卡尔 skill 会按需自动切 OCS2。
  - 开场的几条模式命令可合成一个块：`commands: [HEAD_GAZE, ARMS_INDEPENDENT, LEFT_ARM_ENABLE]`（按序发完再一次等确认；`LEFT_ARM_ENABLE` 须在 `ARMS_INDEPENDENT` 之后）。
  - `BODY_TRACKING` → `body_state==BODY_TRACKING`；`ARMS_COUPLED` → `bimanual_state==BIMANUAL_COUPLED`；多条合并检查（同字段以后者为准）。
  - 命令字符串需与底层控制器约定一致；接口对未知命令原样发布（无 current_state 映射则跳过等待）。
- **YAML 示例**：
  ```yaml
  skill_defaults:
    enable_arms_coupled:
      command: ARMS_COUPLED
    enable_tracking_and_coupled:
      commands: [BODY_TRACKING, ARMS_COUPLED]

  task_queue:
    - skill: dual_arm.parallel_pick
    - skill: robot.send_mode_command
      id: enable_arms_coupled
    - skill: single_arm.move_relative
      id: coupled_left_move_relative
  ```

### 5.7 `robot.wait`

- **效果**：只等待（仿真时间），不发任何命令。把「等多久」写进 `task_queue`，不要藏在技能内部。
- **参数**（`seconds` 与 `until` 二选一）：
  - `seconds`（`float`）：固定等待。
  - `until`（`str`）：`gripper_open` / `gripper_closed`，等实时夹爪开度满足条件。需同时给 `arm`（`left` / `right` / `both`）与 `timeout`（秒）。
  - `threshold`（`float`，可选）：开度阈值 [0,1]；默认 open≥`0.98`、closed≤`0.02`。
  - `require_confirmed`（`bool`，默认 `false`）：`until` 超时是否抛错；默认只打 WARN。
- **YAML 示例**：
  ```yaml
  task_queue:
    - skill: gripper.set
      id: right_close
    - skill: robot.wait
      id: right_close_wait
  skill_defaults:
    right_close:      {arm: right, command: close}
    right_close_wait: {until: gripper_closed, arm: right, timeout: 2.0}
  ```


---

## 6. 配置项放在哪一层（速查）

与 § 开头「约定」一致：**默认** → `skill_defaults`；**按场景覆盖** → `scene_presets.<scene>.skill_params`；**仅本块** → `task_queue` 里该块的 `params`；**与具体技能无关、整任务共用** → `runtime_defaults`（仅 `base_link_entity_path` / `max_stage_duration` / `pose_tol_pos` / `pose_tol_ori` / `on_arrival_timeout`）。  
**合并顺序、禁止项与示例**以 [`TASK_CONFIG_YAML.md`](TASK_CONFIG_YAML.md) 为准（本节不展开）。

### 6.1 笛卡尔到位判定（`runtime_defaults`）

笛卡尔 skill（pick / move_relative / parallel_pick 等）由 `runner` 调用 `execute_stage_sequence` 等待到位：

| 字段 | 含义 | 注意 |
|------|------|------|
| `max_stage_duration` | **覆盖**机器人配置里的 `arrival_timeout`，作为每段笛卡尔到位等待上限（秒） | 与 `arm_movel_duration`（轨迹规划时长）无关；慢轨迹时两者都要够大 |
| `pose_tol_pos` | 位置容差（米），传给 `check_arrival` | 直接使用 |
| `pose_tol_ori` | 姿态容差，语义为四元数距离 `1-\|dot\|`（无量纲，通常 `0.03`～`0.08`） | 运行时会换算成**度**再交给 handler；切勿把 `0.03` 当成 0.03° |
| `on_arrival_timeout` | 到位等待超时后的策略：`abort`（**默认**，抛错中止任务）｜`warn`（只告警并继续） | 可写在 `runtime_defaults`，也可写在单个块的 `params` 里覆盖；用于“松爪/回中”等容许残差的块 |

> 关节 skill（`joint.movej_to_config`）仍用块内自己的 `arrival_timeout`，不受 `max_stage_duration` 覆盖。

### 6.2 机物朝向对齐（`single_arm.pick` / `dual_arm.parallel_pick`）

实现：`motion_generation/tasks/object_orientation.py`（`compose_aligned_ee_orientation`）。

**标定语义**

- `ee_base_orientation`、`prepare_offset`、抬升/后撤等，按某一**标称机物相对朝向**标定（常见：正对、侧对 π/2，或斜向如 π/4）。
- `object_position_offset` 始终在**物体系**，抓点位置本身会随物体转。
- 开启 `ee_orientation_frame: object` 后，运行时只补偿**相对标称的偏差**，不把「导航带来的固定转角」再乘一遍。

**公式（`object_orientation_mode: yaw`）**

```text
aligned = aligned_object_yaw        # 或 auto → snap(yaw_object) 到最近的 k·π/2
yaw_corr = wrap(yaw_object − aligned)
q_ee     = R_z(yaw_corr) ⊗ ee_base
```

**公式（`object_orientation_mode: yaw_roll`）**

```text
aligned_yaw   = aligned_object_yaw    # 或 auto → snap(yaw)
aligned_pitch = aligned_object_pitch  # 默认 auto → snap(pitch)
aligned_roll  = aligned_object_roll   # 或 auto → snap(roll)
q_nom  = euler_rpy(aligned_roll, aligned_pitch, aligned_yaw)
q_corr = q_obj ⊗ conjugate(q_nom)     # R_obj · R_nom^{-1}，完整 SO(3) 相对残差
q_ee   = q_corr ⊗ ee_base
```

不要把三个角的标量残差再 `euler(roll_corr, pitch_corr, yaw_corr)` 重装：在 yaw≈π/2 时会把物体 body-pitch 拧到错误的运动系轴（日志里像「pitch→roll」）。相对四元数才能让夹爪运动轴（默认工具 +Z）继续贴住标定时对齐的那根物体 ±轴。

运行时日志会打印 `ee_pick(+z)->obj_axis=...`。例如 rotate blade 的 `ee_base=[0,1,0,0]`：工具 +Z → 运动系 −Z，与物体 **−Z** 最匹配（cos≈1）。

工具系偏移（prepare / lift / retreat）用 **有效** `q_ee` 旋到运动系。

**`aligned_object_yaw` / `aligned_object_roll` 怎么填**

| 取值 | 含义 | 适用 |
|------|------|------|
| `auto`（推荐默认） | 把物体在运动系的对应角吸附到最近的 `0 / ±π/2 / ±π` | 导航朝向落在 0°/90°/180° 档 |
| 显式弧度（如 `0.7854`、`-1.5708`） | 固定标称相对角 | 斜向接近、或不要自动吸附时 |
| `0` | 标称即机物 X 对齐（旧语义） | 无固定导航转角时 |

`aligned_object_roll` 仅在 `yaw_roll` 模式下参与合成；`yaw` 模式忽略。

**斜抓**

- **手指斜向**：写进 `ee_base_orientation`（在选定的标称相对偏航下标定）。
- **斜向接近**（标称不是 90° 网格）：`aligned_object_yaw: <弧度>`，**不要**用 `auto`（否则会吸到 0/±90/180）。

**完整示例**

```yaml
# 侧对抓取（nav yaw≈1.57）+ 自动档位
dual_arm.parallel_pick:
  ee_orientation_frame: object
  object_orientation_mode: yaw
  aligned_object_yaw: auto
  left_pick:
    object_prim_path: /World/obj
    object_position_offset: [0.0, -0.05, -0.06]
    ee_base_orientation: [1.0, 0.0, 0.0, 0.0]
  right_pick: { ... }

# 叶片等：yaw + roll 同时吸附（拧轴对齐）
dual_arm.parallel_pick:
  ee_orientation_frame: object
  object_orientation_mode: yaw_roll
  aligned_object_yaw: auto
  aligned_object_roll: auto
  left_pick: { ... }
  right_pick: { ... }

# 斜 45° 标称接近 + 斜抓姿态
single_arm.pick:
  ee_orientation_frame: object
  object_orientation_mode: yaw
  aligned_object_yaw: 0.7854
  ee_base_orientation: [<斜抓四元数>]
  object_prim_path: /World/obj
```
