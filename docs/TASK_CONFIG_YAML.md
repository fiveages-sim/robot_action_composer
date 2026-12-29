# 任务配置 YAML 指南（精简版）

本文聚焦三件事：

1. 一个任务 YAML 应该怎么组织
2. 加载与合并规则是什么
3. 写 `task_queue` 时最常用的模式有哪些

**与 [`SKILLS_REFERENCE.md`](SKILLS_REFERENCE.md) 的分工**：本文不写各 `skill` 的参数字段含义与默认值；**每个技能能填什么键、语义是什么**，以技能参考为准。

技能参数明细请看：[`SKILLS_REFERENCE.md`](SKILLS_REFERENCE.md)  
架构与代码路径请看：包根目录 [`README.md`](../README.md)（**架构与设计**）

---

## 1) YAML 结构总览

`task_configs/` 下的任务 YAML 支持三种形态（完整链式/流式机制说明见 [`CHAIN_AND_STREAM.md`](CHAIN_AND_STREAM.md)）：

- **原子队列任务**：`task_queue` + `skill_defaults` + `scene_presets`
- **声明式链式任务（`chain`）**：通过 `chain.steps` 串接多份原子任务与场景预设（与 `task_queue`、`stream` 互斥）
- **状态驱动流式任务（`stream`）**：用带 `${var}` 占位符 / `when` 条件的 `task_queue` 作为模板，配合 `stream:` 配置持续感知、调度与托盘补货

标准原子队列 YAML 通常由三块核心内容组成：

- `task_queue`：流程本身（按什么顺序跑哪些技能）
- `skill_defaults`：该任务的默认技能参数
- `scene_presets`：按场景做增量覆盖（通常只改少数字段）

最小骨架示例：

```yaml
task_key: pick_place
label: Pick Place
default_scene: scene_a

runtime_defaults:
  base_link_entity_path: /World/robot/base_link
  max_stage_duration: 2.0
  pose_tol_pos: 0.025
  pose_tol_ori: 0.08

skill_defaults:
  single_arm.pick:
    arm: right
    object_prim_path: /World/object
  single_arm.place:

task_queue:
  - skill: robot.cache_ee_pose
    params: { key: prep_pose }
  - skill: single_arm.pick
  - skill: single_arm.place
  - skill: single_arm.goto_cache_pose
    params: { key: prep_pose }

scene_presets:
  scene_a:
    skill_params:
      single_arm.pick:
        object_prim_path: /World/object_a
  scene_b:
    skill_params:
      single_arm.pick:
        object_prim_path: /World/object_b
```

实践建议：

- 先排 `task_queue`，再补 `skill_defaults`
- 场景差异放 `scene_presets.*.skill_params`，避免复制整份 YAML
- 同一技能出现多次时给块加 `id`，便于按块覆盖

---

## 2) 加载与分组规则

### 文件发现

- 递归加载 `task_configs/` 下所有 `*.yaml` / `*.yml`
- 忽略隐藏路径段（`.` 开头）与 `__pycache__`
- 返回 `TaskConfigDiscovery`：
  - `tasks`：全局 `task_key -> 配置`
  - `task_groups`：按**叶子目录**相对路径分组（posix，如 `siemens/nested`）
  - `task_group_dirs`：叶子 group -> 该叶子绝对目录（USD 项目工作区用它定位 `.meta/`）

**两种工作区**：

| 工作区 | 识别 | 任务目录 | 机器人配置 |
|--------|------|----------|------------|
| 旧式 | `robots/<Robot>/` 里有 `robot.yaml` + `task_configs/` | `robots/<Robot>/task_configs/**` | 同目录 `robot.yaml` |
| USD 项目 | 目录含 `env/` | `<项目>/task_configs/**` | 项目 `robot.yaml` 的 `extends` / `robots_root` |

USD 项目工作区里直接在项目目录运行：`cd "<项目>" && motion-generation --robot fiveages_w2 --task-key ...`。

**与 ROS2 栈启动配置的边界**：运控 / 导航启动写在叶子目录 **`.meta/ros2_stack.yaml`**（或 `robot.yaml` 的 `ros2_stack:`），**不是**任务编排文件。隐藏 `.meta/` 不会进入任务发现，也不触发叶子目录规则冲突。详见 [`ROS2_STACK.md`](ROS2_STACK.md)。

### 唯一性约束

- 同目录下，同基名不能同时有 `.yaml` 与 `.yml`
- 不同子目录可有同名文件
- 同机器人范围内，`task_key` 必须全局唯一
- **仅叶子目录可放 YAML**：若某目录既有任务 YAML，其子目录下也有任务 YAML，发现阶段报错  
  （例如同时存在 `siemens/a.yaml` 与 `siemens/nested/b.yaml` 非法；应把 YAML 只放在叶子，如仅保留 `siemens/nested/`）

### 分组交互

- 根目录文件属于 `task_groups[""]`（CLI 显示 Top level）
- `task_configs/<a>/<b>/foo.yaml` 属于分组 `a/b`（完整父目录路径）
- 有多个叶子分组时，CLI **逐级下钻**选目录（每层只显示下一段名），再到叶子后选 task；单层仅一个子节点时自动进入
- 链式任务整链锁定同一个叶子分组
- 非交互入口（例如 `--task`）仍按 `task_key` 定位

---

## 3) 字段与合并规则

### 顶层常见字段

- `task_key` / `label` / `default_scene`
- `use_stamped`
- `env_scene`（USD 项目工作区专用，见下）
- `runtime_defaults`
- `skill_defaults`
- `task_queue`（与 `chain` 互斥）
- `chain`（声明式链式编排配置；不校验进 `runtime_defaults`）
- `stream`（状态驱动流式编排配置；不校验进 `runtime_defaults`）
- `scene_presets`
- `objects` / `active_object`（可选；物体清单与默认目标，见下）

### `env_scene`（USD 项目工作区）

任务 YAML 放 `fa-project-usd/<系列>/<项目>/task_configs/` 时，用 `env_scene` 声明该任务要打开的
可运行场景（相对项目根）：

```yaml
task_key: poc_port4_bimanual_carry
default_scene: box01
env_scene: env/Anigon/default_v2.usda
```

- `motion-generation` / 录制入口在选定任务后会打印该路径，并校验文件存在；写错时列出 `env/**/*.usd(a)` 候选。
- 任务没写时回退到项目 `robot.yaml` 的 `default_env_scene`；两者都没有则提示手动打开。
- 只要求在 USD 项目工作区；旧式 `examples/IsaacSim` 布局下该字段被忽略。

### 物体清单（`objects` / `active_object`）

用于声明刚体 prim 与 USD 抓取 frame，避免每个 skill 手写 `object_position_offset`。

**任务 YAML 内联（推荐单任务）：**

```yaml
objects:
  wind_turbo_blade:
    object_prim_path: /World/scene/wind_turbo_blade/turbo_blade
    grasps:
      left: small_side/point_01   # 相对刚体的相对 path
      right: big_side/point_01
active_object: wind_turbo_blade

skill_defaults:
  dual_arm.parallel_pick:
    left_pick:
      grasp_id: left
```

**同叶子多任务复用：** 放到 `<leaf>/.meta/objects/*.yaml`（不进任务发现，同 `ros2_stack.yaml`）。单文件可写一个物体（`object_key` + `object_prim_path`），也可写多个：

```yaml
# .meta/objects/apples.yaml
apple_1:
  object_prim_path: /World/apple_01/Geometry/model_normalized_0_vis_obj
apple_2:
  object_prim_path: /World/apple_02/Geometry/model_normalized_0_vis_obj
```

或显式 `objects: { apple_1: {…}, … }`。合并顺序：

`.meta/objects` → 任务 `objects` → `scene_presets.<scene>.objects`（后写覆盖）。

物体还可以带数值元数据（米），供技能读取，不必在每个块里重复写：`height`（箱高，`groove_pick` 的 `overhead_margin` 用）、
`stack_pitch`（层间距，缺省退到 `height`，`dual_arm.place_on_pallet` 的 `layer` 堆叠用）。例如：

```yaml
# .meta/objects/crate_yellow_04.yaml
object_key: crate_yellow_04
object_prim_path: /World/default/crates/crate_yellow_04
height: 0.230
stack_pitch: 0.219
```


**链式：** 整链锁定同一叶子；每段按上式**重新合并**该段 task+scene。跨 task 共享 grasps 请用 `.meta`，不要指望 task A 内联自动出现在 task B。

**兼容：** 仅写 `object_prim_path` + `object_position_offset` 的旧 YAML 行为不变。若同时写了 `grasp_id` / `grasp_prim_path` 与 `object_position_offset`，两者在**同一物体系**下相加（grasp 自动偏移 + 额外微调）。

导航 / 放置参考物也可复用同一清单：

```yaml
# .meta/objects/bg_cube.yaml
object_key: bg_cube
object_prim_path: /World/scene/bg_1/collision/Cube

skill_defaults:
  nav_to_bg_cube:
    object_key: bg_cube          # → objects[bg_cube].object_prim_path
  place_on_cube:
    reference_object_key: bg_cube  # 同理；也可写 object_key
    object_position_offset: [0.0, 0.3, 0.2]  # 本任务放置点，仍写在 skill 上
```

显式 `object_prim_path` / `reference_object_prim_path` 仍优先。导航**不会**回退到 `active_object`（避免误导航到抓取目标）。

Newton kit 下勿对子 frame 调 `/get_entity_state` 当世界位姿；自动 offset 走 `/get_prim_attribute` 局部链。缺 `xformOp:translate`/`orient` 的中间 prim 视为恒等。

### `runtime_defaults` 允许键（严格）

`runtime_defaults`（以及 `scene_presets.<scene>` 根层中计入 runtime 的键）仅允许：

- `base_link_entity_path`
- `frame_id`
- `max_stage_duration`
- `pose_tol_pos`
- `pose_tol_ori`
- `on_arrival_timeout`（`abort` 默认 / `warn`）
- （以及实现中已支持的 `gripper_open` / `gripper_closed`）

`frame_id` 覆盖 stamped 目标 / 物体位姿使用的 TF 帧（默认取 base prim 叶子名）。写 `world` 时物体位姿保持世界坐标、不再扣减冻结基座（全身控制挪底盘时不会漂）；此时 `base_link` 与 `base_footprint` 的 +0.1114 m 差异不再参与计算。

`skill_params` / `objects` / `active_object` 可写在 scene 根层，但**不**当作 `runtime_defaults` 校验。

其他抓取/放置几何仍写在：

- `skill_defaults.<skill_or_id>`
- `scene_presets.<scene>.skill_params.<skill_or_id>`
- 对应 block 的 `params`

### 合并优先级（低 -> 高）

1. `runtime_defaults`（仅上列基础键）
2. `skill_defaults`
3. `scene_presets.<scene>.skill_params`
4. 当前块 `params`

### 运行时切片（`MergedQueueConfig`）

- `single_arm.pick` / `single_arm.place` -> 单臂切片
- `dual_arm.carry` -> `MergedQueueConfig.carry`
- `dual_arm.place` -> `MergedQueueConfig.place`
- `single_arm.drawer` -> `MergedQueueConfig.drawer`

> `carry` 与 `place` 独立合并，避免几何参数互相覆盖。

### 关键补充规则

- pick/place 都有 `arm` 时：全局主臂以 pick 为准；place 的 `arm` 只作用于其块执行。
- `base_link_entity_path` 可在 `runtime_defaults` 或场景根覆盖机器人默认 base prim。
- `pose_tol_pos` / `pose_tol_ori` / `max_stage_duration` 可在 `runtime_defaults` 或场景根配置，作用于**笛卡尔**流程级判定：
  - `max_stage_duration`：覆盖机器人默认 `arrival_timeout`，作为每段笛卡尔到位等待上限（秒）。**不等于** `arm_movel_duration`（后者只改控制器轨迹时长）。
  - `pose_tol_pos`：位置容差（米）。
  - `pose_tol_ori`：姿态容差，单位是四元数距离 `1-|dot|`（无量纲）；runner 会换算成度再交给 `check_arrival`。常见写法 `0.03`～`0.08`，**不要**当成角度度数值。
  - 关节 skill（`joint.*`）仍用块内 `arrival_timeout`，不受 `max_stage_duration` 覆盖。

### 机物偏航对齐（pick / parallel_pick）

导航到位后，机物常有固定相对偏航（如侧对 `±π/2`）。`ee_base_orientation` 按该**标称**标定；运行时只补相对偏差。细节见 [SKILLS_REFERENCE §6.2](SKILLS_REFERENCE.md)。

```yaml
# 0/90/180° 档：自动吸附
dual_arm.parallel_pick:
  ee_orientation_frame: object
  object_orientation_mode: yaw
  aligned_object_yaw: auto
  left_pick: { object_prim_path: /World/obj, ee_base_orientation: [1,0,0,0], ... }
  right_pick: { ... }

# 斜向标称（如 45°）：显式角度；斜抓姿态写在 ee_base_orientation
dual_arm.parallel_pick:
  ee_orientation_frame: object
  object_orientation_mode: yaw
  aligned_object_yaw: 0.7854
  left_pick: { ... }
  right_pick: { ... }
```

### WBC 双臂耦合示例

抓取后切耦合，再只发左臂相对移动（右臂跟随）：

```yaml
runtime_defaults:
  max_stage_duration: 8.0
  pose_tol_pos: 0.05
  pose_tol_ori: 0.03

skill_defaults:
  dual_arm.parallel_pick:
    ee_orientation_frame: object
    object_orientation_mode: yaw
    aligned_object_yaw: auto
    left_pick: { ... }
    right_pick: { ... }
  enable_arms_coupled:
    command: ARMS_COUPLED
  coupled_left_move_relative:
    arm: left
    motion_frame_id: base_footprint
    position_delta: [0.2, 0.0, 0.3]
    orientation_delta_rpy: [0.0, -1.57, 0.0]
    arm_movel_duration: 4.0
    gripper: 0.0

task_queue:
  - skill: dual_arm.parallel_pick
  - skill: robot.send_mode_command
    id: enable_arms_coupled
  - skill: single_arm.move_relative
    id: coupled_left_move_relative
```

---

## 4) `task_queue` 常用模式

### handover（推荐）

`robot.cache_ee_pose(which=both)` -> `single_arm.pick` -> `dual_arm.handover_sync` -> `single_arm.place` -> `dual_arm.goto_cache_pose`

### 导航后灵巧手 HUG 抓取

`nav.navigate_to_object` -> `dex_hand.auto_grasp`

- 物体/手/相机配置在 `robots/<Robot>/grasp_generation.yaml`（`grasp_objects` + `hand_profile`），任务 YAML 只传 `object_key` / `robot_key`。
- 与夹爪 `navigate_and_pick`（`single_arm.pick`）并行存在；demo：`dex_hand/navigate_and_dex_grasp.yaml`。
- 技能语义见 [`SKILLS_REFERENCE.md`](SKILLS_REFERENCE.md) §3b；抓取库见 [`GRASP_GENERATION.md`](GRASP_GENERATION.md)。

### 导航后回起势

`nav.navigate_backup` -> `parallel(nav.send_nav_goal + joint.movej_to_config)` -> `nav.wait_nav_arrived` -> `dual_arm.goto_cache_pose`

并行导航时如需避免 HOLD 打断 Nav2，可设：`skip_fsm_hold: true`

并行子步骤支持可选延迟（仿真时钟秒）：

```yaml
task_queue:
  - parallel:
      - skill: nav.navigate_to_object
        id: nav_to_carry
      - skill: joint.movej_to_config
        id: navigate_gesture
        start_delay_s: 2.0   # 延后 2 秒再派发该子技能
```

说明：

- `start_delay_s` 写在 **block 顶层**（与 `skill` / `id` 同级），不是 `params`。
- 该延迟使用 `sim_time.sleep(...)`，按仿真时钟推进。
- 可用于顺序块与并行子块；并行场景中通常最有用。

### 多段 / 批量执行生命周期条件（`run_on`）

在**同一会话**内连续跑多个 scene preset（`--scene __all__`）或 `chain` 多段任务时，可通过 block 顶层或 `parallel` 块顶层的 `run_on` 字段控制该步骤在哪些段位执行（默认 `always`，即每段均执行）：

```yaml
task_queue:
  - parallel:
      - skill: nav.navigate_to_object
        id: nav_to_box1
        run_on: first_of_task
      - skill: joint.movej_to_config
        id: pre_pick_movej
        run_on: first_of_task
  ...
  - parallel:
      - skill: joint.movej_to_config
        id: return_to_navigate_pose
        run_on: last           # 中间轮次跳过末尾关节复位，由下一轮开头的 nav+复位衔接
      - skill: nav.navigate_relative
        id: exit_port2_shelf1  # 每轮放货后都先退出工位
```

支持的条件取值（可写单个字符串或列表，列表按“任一满足即执行”解析）：

| 取值 | 含义 |
| --- | --- |
| `always`（默认） | 每一段都执行 |
| `first` / `last` | 仅整条批量/`chain` 的第 1 段 / 最后 1 段执行 |
| `not_first` / `not_last` | 除第 1 段 / 除最后 1 段外执行 |
| `middle` | 既不是第 1 段也不是最后 1 段时执行 |
| `first_of_task` | 首段或与前一段 `task_key` 不同步时执行（连续同 `task_key` 非首段跳过） |
| `last_of_task` | 末段或与后一段 `task_key` 不同步时执行（连续同 `task_key` 非末段跳过） |

- 单 scene、单段执行时：`first` / `last` / `first_of_task` / `last_of_task` 均为真（照常执行），仅 `not_first` / `not_last` / `middle` 会跳过。
- `parallel` 整块以及其中的子步骤均可单独设置 `run_on`。
- 兼容旧写法：`skip_when_not_first_scene: true` 为 `run_on: first_of_task` 的历史别名（二者不可同时在同一 block 上指定）。

### 声明式高层链式任务（`chain`）

除逐块写 `task_queue` 外，可以在 `task_configs/` 下直接编写 `chain` 任务 YAML，把多份已有任务与场景preset串成可共享、可 `--task-key` 一键启动的长程方案（与 `task_queue`、`stream` 互斥）：

```yaml
task_key: poc_full_demo
label: "[POC] Full Logistics Demo"
env_scene: env/Anigon/default_v2.usda
default_scene: full

chain:
  steps:
    - task_key: poc_port4_bimanual_carry
      scenes: [box01, box02]        # 展开为 box01 -> box02
    - task_key: poc_navigate_bimanual_2box
      scenes: __all__               # 展开该任务全部 scene_presets
    - task_key: poc_port7_navigate_and_carry
      scene: box01
      repeat: 2                     # 重复该步骤 2 次

scene_presets:
  full: {}
  quick_demo:
    chain:
      steps:
        - task_key: poc_port4_bimanual_carry
          scene: box01
        - task_key: poc_port7_navigate_and_carry
          scene: box01
```

- 每个 step 可指定 `scene`、`scenes`（列表或 `"__all__"`），或二者都省略以使用目标任务的 `default_scene`；支持嵌套引用其他 `chain` 任务，不可引用 `stream` 任务且禁止循环引用。
- 运行 `motion-generation` 进入交互式「多段链式」组装完成各段后，会在**开始执行前**询问是否将当前组合保存为 `chain` 任务 YAML，保存后即作为普通任务注册并支持直接运行。
- 详细展开规则、约束与运行机制见 [`CHAIN_AND_STREAM.md`](CHAIN_AND_STREAM.md)。

### 状态驱动流式编排（`stream`）

在需要围绕多箱、多托盘持续自动搬运（而非写死固定段序）时，可在任务 YAML 中配置 `stream:` 段，并将 `task_queue` / `skill_defaults` 写成带 `${var}` 占位符与 `when: "${flag}"` 条件块的模板；`scene_presets.<name>.stream` 可按档位深度覆盖 `stream` 子项（例如 `fast_cycle`、`finite_layer`）：

```yaml
task_queue:
  - skill: single_arm.pick
    id: first_pull_handle
    when: "${needs_lateral_pull}"
skill_defaults:
  first_pull_handle:
    arm: "${first_arm}"
    object_key: "${item_key}"
    grasp_id: "${first_grasp_id}"
stream:
  items: { prim_prefix: /World/default/crates, name_pattern: "crate_*", item_height: 0.23 }
  sources: [{ zone_id: pallet, object_key: pallet, layout: "2x2", max_layers: 4 }]
  sinks: [{ zone_id: pallet_01, object_key: pallet_01, layout: "2x2", max_layers: 2, recycle_at_count: 4 }]
  policy: { pick_order: top_layer_first, routing: fill_first, max_jobs: null }
  world_flow: { enabled: true }
```

`stream` 不支持 `--scene __all__`，可通过 `--max-jobs <N>` 在 CLI 覆写本次运行上限（`0` 表示无限循环）。完整字段与机制说明（`WorldStateObserver` / `WorldFlowController` / `StreamScheduler` / `StreamJobJudge` / `robot_postures`）见 [`CHAIN_AND_STREAM.md`](CHAIN_AND_STREAM.md)。

### real/object-resolution replay 中的导航跳过

real/object-resolution replay 使用交互式 task queue runner。遇到 `nav.*` 导航 skill 时，runner 会在执行前询问：

- 直接回车或输入 `r` / `run`：执行当前导航 skill。
- 输入 `s` / `skip`：跳过当前导航 skill。
- 输入 `q` / `quit`：停止当前交互队列，runner 会发送 `FSM_HOLD` 后退出。

如果导航 skill 位于 `parallel` 块中，runner 只对 `nav.*` 子 skill 逐个询问。选择跳过时只跳过该导航子 skill，parallel 块中的其它非导航子 skill 会保留，并继续按原并行逻辑执行。

已有的 `run_on`（或兼容别名 `skip_when_not_first_scene: true`）优先级更高：若某个 block / parallel 子步骤因分段生命周期条件被跳过，runner 不会再弹出导航跳过询问。

### 缓存回程

- 笛卡尔：`robot.cache_ee_pose` + `single_arm.goto_cache_pose` / `dual_arm.goto_cache_pose`
- 关节：`robot.cache_joint_state` + `joint.goto_cached_joints`

---

## 5) 类型与 YAML 书写注意

- 向量请写列表（例如 `ee_base_orientation: [0.7, 0.7, 0.0, 0.0]`）
- 数字列表加载后会规范为 tuple（供 dataclass 使用）
- `null` -> Python `None`
- 布尔值使用 `true` / `false`

---

## 6) 常看文档

- 链式与流式编排机制与配置参考：[`CHAIN_AND_STREAM.md`](CHAIN_AND_STREAM.md)
- 技能库与参数入口：[`SKILLS_REFERENCE.md`](SKILLS_REFERENCE.md)
- 运行时架构：包根 [`README.md`](../README.md)（**架构与设计**）
- 机器人配置约定：[`ROBOT_CONFIG.md`](ROBOT_CONFIG.md)

---

## 7) 示例路径

- `examples/IsaacSim/robots/DobotCR5/task_configs/pick_place.yaml`
- `examples/IsaacSim/robots/DobotCR5/task_configs/drawer_pick_place.yaml`
- `examples/IsaacSim/robots/Agibot_G1/task_configs/handover.yaml`
- `examples/IsaacSim/robots/FiveAges_W2/task_configs/bimanual_carry.yaml`
- `examples/IsaacSim/robots/FiveAges_W2/task_configs/navigate_and_carry.yaml`
- `examples/IsaacSim/robots/FiveAges_W2/task_configs/dex_hand/navigate_and_dex_grasp.yaml`

---

## 8) 对象位姿录制与回放（统一入口）

使用 `examples/IsaacSim/motion_generation.py` 作为统一入口。仿真与真机命令形式相同，实际行为由 `robot_description` 中的 ros2_control 硬件插件自动检测决定（`sim` → live，可选录制；`real` → JSON 回放）。

```bash
python examples/IsaacSim/motion_generation.py \
  --robot FiveAges_W2 \
  --task-key poc_bimanual_2box_rev \
  --scene two_box
```

说明：

- `--object-resolution-json` 为可选覆盖路径。
- 仿真环境不传该参数时，会询问是否录制 object-resolution JSON；选择 yes 后写入 `examples/IsaacSim/robots/<robot_dir>/records/` 下的默认 pretty JSON 文件。
- 真机环境不传该参数时，会从 `examples/IsaacSim/robots/<robot_dir>/records/` 中选择匹配的 JSON；找不到时提示手动输入路径。
- 回放仅替代 Isaac object pose service 查询，不替代 `object_position_offset` 与 TF 变换。
- 真机回放按交互式习惯，每个 block 前按 Enter 继续，输入 `q` 则 `FSM_HOLD` 并退出。
- `dual_arm.parallel_pick` 分别记录 `left_pick` 与 `right_pick`。
- `dual_arm.parallel_place` 按左右目标标记点（`object_key` + `grasp_id`）和实时手中物标记点（`held_object_key` + `held_grasp_id`）做刚体对齐放置，支持 `align_orientation`（`full` | `level` | `none`）、`place_clearance`、`prepare_offset`、`spread_offset`、`retreat_offset` / `retreat_xyz` 与 `body_tracking`，`scene_skill_params` 对 `left_place` / `right_place` 做深合并。

Object-resolution replay key now includes scene:

```text
(task_key, scene, block_key, arm_side, object_role)
```

When sim runs with `scene="__all__"`, the generated filename may contain `__all__`, but every JSON record stores the concrete scene, such as `two_box1` or `two_box2`.

Real replay also accepts `scene="__all__"` for a single task. It loads one `*.object_resolution.json`, expands the task's `scene_presets` in order, and replays each concrete scene interactively. JSON records must contain `scene`; old object-resolution JSON without `scene` is not supported and must be re-recorded.
