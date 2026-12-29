# 链式编排（`chain`）与流式编排（`stream`）机制说明

在单任务 `task_queue` 之外，`robot_action_composer` 提供两层更高抽象的编排机制：

- **`chain`（声明式 / 交互式多段链）**：把多份已调通的 `(task_key, scene)` 顺序组合成长程剧本，适合跨工位、多技能组合演示与一键复现。
- **`stream`（状态驱动流式编排）**：在单一机器人会话内持续观测仿真场景状态、动态规划下一趟抓取/放置 Job，并联动 `WorldFlowController` 回收满盘、补充空盘，配合 `StreamJobJudge` 进行分阶段质量评估。

---

## 1) 三种编排层级对比

| 维度 | 原子队列（`task_queue`） | 链式编排（`chain`） | 流式编排（`stream`） |
|------|--------------------------|---------------------|----------------------|
| **适用场景** | 单一工位/单个动作序列 | 跨工位、异构技能组合的长程流程 | 多层/多箱托盘连续转运与循环补货 |
| **YAML 根字段** | `task_queue` | `chain`（与 `task_queue`、`stream` 互斥） | `task_queue`（含 `${var}` / `when`）+ `stream` |
| **调度模型** | 静态队列按块顺序/并行执行 | 预展开为 `execution_chain_segments` 顺序执行 | 实时状态驱动：`observe → flow → schedule → exec → verify` |
| **会话与重置** | 每次 run 重置（`--scene __all__` 仅首段重置） | 单会话连接，仅本次 run 第 1 段执行 `reset_env` | 单会话循环，仅启动前可选 `reset_env` |
| **状态延续** | 多 scene 批跑支持 `skip_when_not_first_scene` | 连续相同 `task_key` 段自动触发 `skip_when_not_first_scene` | 全程同一会话复用 `grasp_offset_cache` |
| **允许 `--scene __all__`** | 是（按 `scene_presets` 顺序批跑） | 否（改用步内 `scene: __all__` / `scenes: __all__`） | 否（`scene_presets` 用于流式配置档位覆盖） |
| **真机回放（`real`）** | 支持（含交互式跳过导航） | 不支持 | 不支持 |
| **典型 CLI 参数** | `--task-key` `--scene` | `--task-key` `--scene` `--sim` | `--task-key` `--scene` `--max-jobs` `--sim` |

---

## 2) 链式编排（`chain`）机制

### 2.1 交互式组装 + 执行前保存闭环

不带 `--task-key` 运行 `motion-generation`，选择**「多段链式」**：

1. **锁定叶子目录**（`_prompt_chain_group`）：整条链只能选择同一个叶子 `task_configs/` 目录下的任务（避免跨场景/跨 `.meta` 混用）。
2. **逐段选择任务与场景**（`_prompt_chain_segments`）：
   - 仅列出原子 `task_queue` 任务，自动排除 `stream` 任务与已有 `chain` 任务。
   - 每段可选具体 preset，或在存在多个未使用 preset 时选 `__all__` 一次性展开。
   - 单条交互链上限 30 段。
3. **执行前询问保存**（`_maybe_save_chain_task_interactive`）：
   - 拼完所有段后、启动仿真前，询问是否保存为可复用的 `chain` 任务 YAML。
   - 若选择保存：提示输入合法且不重名的 `task_key`（默认 `chain_<首段task_key>`）与 `label`；自动将连续同 `task_key` 片段折叠为 `scenes: [...]` 或 `scenes: __all__`（`compact_chain_segments_to_steps`），继承首段 `env_scene`，写回首段所属的叶子 `task_configs/<task_key>.yaml`，同时动态注册进当前运行并记录到 `.motion_last.json`。
   - 若选择不保存：以 `mode="chain"` 直接运行本次会话并写入最近历史。

### 2.2 声明式 `chain` 任务 YAML 规范

也可以直接在 `task_configs/`（与引用目标同一个发现树下）手写或维护 `chain` 任务 YAML，通过 `motion-generation --task-key <name>` 一键启动：

```yaml
task_key: poc_full_demo
label: "[POC] Full Logistics Demo"
env_scene: env/Anigon/default_v2.usda   # 可选；省略时回退首段 env_scene 或 robot.yaml default_env_scene
default_scene: full                      # 可选；省略 scene_presets 时自动补 default: {}

chain:
  steps:
    - task_key: poc_port4_bimanual_carry
      scenes: [box01, box02]             # 显式场景列表，展开为 box01 -> box02
    - task_key: poc_navigate_bimanual_2box
      scenes: __all__                    # 展开该任务全部 scene_presets（也可写 scene: __all__）
    - task_key: poc_port7_navigate_and_carry
      scene: box01
      repeat: 2                          # 重复该步 2 次（>= 1 整数）
    - task_key: sub_chain_key            # 支持嵌套引用其他声明式 chain 任务（支持 repeat）

scene_presets:
  full: {}                               # 继承顶层 chain.steps
  quick_demo:
    chain:
      steps:
        - task_key: poc_port4_bimanual_carry
          scene: box01
        - task_key: poc_port7_navigate_and_carry
          scene: box01
```

步内字段规则（见 [`task_chain.py`](../robot_action_composer/task_chain.py)）：

- **互斥关系**：`chain` 与 `task_queue`、`stream` 互斥，不可同时定义。
- **`scene` 与 `scenes`**：二者不可同时出现在同一步中；均省略时使用目标任务的 `default_scene`（或首个 preset）。
- **引用限制**：禁止引用 `stream` 任务；当步指向嵌套 `chain` 任务时，不支持 `scene: __all__` / `scenes: __all__`。
- **发现期全量校验**：[`discover_task_configs`](../robot_action_composer/task_config_io.py) 在加载完整目录内全部 YAML 后调用 `validate_discovered_chains`，立即检查目标 `task_key` / `scene` 是否存在以及是否存在循环依赖（如 `A -> B -> A`）。

### 2.3 运行时行为

- **统一展开**：CLI 模式、交互单选声明式 `chain`、交互组装链及历史 `last_chain`，统一解析为 `execution_chain_segments`。
- **场景与 ROS 2 栈预检**：
  - `_preflight_env_scene` 优先读取 `chain` 自身的 `env_scene`，缺失时回退首段任务的 `env_scene` 与项目 `default_env_scene`。
  - `_maybe_ensure_ros2_stack` 聚合全部段涉及的 `task_queue` 检查是否包含 `nav.*`（任意后续段需要导航都会提前拉起 Nav2），并以首段任务所在的叶子目录解析 `.meta/ros2_stack.yaml`。
- **共享连接与复位**：对每轮 `run_idx` 建立一次 `ROS2RobotInterface` 连接，通过 `run_task_queue_on_connected_interface` 顺序执行各段；仅 `seg_idx == 0` 执行 `reset_env`，且前一段与当前段 `task_key` 相同时置 `consecutive_same_task_in_chain=True`，使段首 `skip_when_not_first_scene: true` 生效。

### 2.4 相关模块位置

| 文件 | 职责 |
|------|------|
| `robot_action_composer/task_chain.py` | `is_chain_task`、结构校验、循环检测、展平 `resolve_chain_segments`、折叠导出 YAML |
| `robot_action_composer/task_config_io.py` | `_STRIPPED_ROOT_KEYS` 放行 `chain`、`discover_task_configs` 校验联动 |
| `robot_action_composer/cli/motion_main.py` | 交互组装备选过滤、执行前保存提示、统一 `execution_chain_segments` 调度 |

---

## 3) 流式编排（`stream`）机制

### 3.1 执行闭环

```mermaid
flowchart LR
  OBS["WorldStateObserver.observe()"] --> WF["WorldFlowController.tick()"]
  WF -->|moved_bodies > 0| OBS
  WF --> SCH["StreamScheduler.next_job()"]
  SCH -->|job is None & blocked| PARK["navigate to park_pose_world"] --> OBS
  SCH -->|job| TPL["template.build_job_runtime()"]
  TPL --> EXEC["run_task_queue_on_connected_interface()"]
  EXEC --> VER["verify_item_in_slot + StreamJobJudge"]
  VER --> OBS
```

循环结束条件（`stop_reason`）：
- `max_jobs`：完成数达到 `stream.policy.max_jobs`（或 CLI `--max-jobs` 覆盖值；`0` / `<=0` 表示取消上限无限循环）。
- `queue_drained`：`world_flow.enabled: false` 且无可执行 Job。
- `max_idle`：`world_flow.enabled: true` 时连续空闲超过 `stream.policy.max_idle_s`。
- `judge_abort`：`StreamJobJudge` 命中 `fail_fast_on_phase_fail` 或 `short_circuit_sim_artifact`。
- `sigint`：收到 `Ctrl+C`，会在当前步骤收尾并切回 `FSM_HOLD` 后打印汇总。

### 3.2 `task_queue` 模板占位符与条件块

`stream` 任务仍使用一套参数化 `task_queue` 与 `skill_defaults` 作为 Job 模板，由 [`template.py`](../robot_action_composer/task_runtime/stream/template.py) 为每个 `StreamJob` 动态实例化：

- **精确占位符 `"${var}"`**：保持绑定的原始 Python 类型（`list` / `tuple` / `int` / `float` / `bool` / `dict`），用于传入 `body_positions: "${pre_pick_body_positions}"`、`slot: "${pick_slot}"` 等非字符串字段。
- **内联占位符 `"prefix_${var}"`**：做字符串插值。
- **条件块 `when: "${flag}"`**：解析后为假值（`False`、`0`、`""`、`"0"`、`"false"`、`"no"`、`"off"`）的块（或 `parallel` 内子块）会被裁掉；若 `parallel` 仅剩 1 个子块则自动拆包为顺序块。

`StreamScheduler` 会根据层高、货位与可用接近侧计算绑定变量，常见包括：
- 物体与托盘：`item_key`、`crate_height`、`source_object_key`、`sink_object_key`、`source_layout`、`sink_layout`、`pick_slot`、`place_slot`、`place_layer`、`pick_side`、`place_side`、`pick_approach_distance`、`place_via_waypoints`、`place_lateral_offset`、`place_slide_in_arm`、`place_slide_in_offset`（配合 [`SKILLS_REFERENCE.md`](SKILLS_REFERENCE.md) 中的 `nav.navigate_to_pallet` `via_world_waypoints`/`direct_approach_max_dist_m` 与 `nav.navigate_relative` `mode: direct`，实现连续过点与短距 `cmd_vel_nav` 直驱贴靠/退离）
- 单手先拖出 vs 双臂直抓分流：`needs_lateral_pull` / `can_bimanual_pick`、`first_arm`、`second_arm`、`first_grasp_id`、`second_grasp_id`、`left_grasp_id`、`right_grasp_id`、`*_object_offset`、`*_prepare_offset`、`first_pull_delta`、`enable_second_arm_commands`
- 机器人姿态表：`retract_*`、`pre_pick_*`、`place_fold_waist_positions`

### 3.3 `stream` 配置结构参考

以下字段与默认值均以 [`task_runtime/stream/models.py`](../robot_action_composer/task_runtime/stream/models.py) 为准；可通过 `scene_presets.<preset>.stream` 做深度合并覆盖（常用如 `fast_cycle`、`finite_layer`）。

- **`stream.items`**（至少提供 `prim_prefix` 或 `explicit_items`）：
  - `prim_prefix`：要扫描的容器 prim 前缀（支持通配扫描；依赖后端 `SimBackend.list_prims`）。
  - `explicit_items`：显式物体条目列表（字段支持 `key` / `object_key`、`prim_path` / `object_prim_path`、`category`），可在不支持 `list_prims` 的后端使用。
  - `name_pattern`（默认 `"*"`）：匹配名称模式。
  - `grasps`（映射，如 `{handle_01: handle_01, handle_02: handle_02}`）：注册到所有发现物体的局部抓取点。
  - `category_rules`（映射，子串 → 类别）：按物体名称归类（如 `gray: crate_gray`）。
  - `object_defaults`（可选 mapping）：给每个 job 的当前物体对象条目补默认字段（如 `height` / `stack_pitch`），用于没有 `.meta/objects` 条目的箱子。
  - `item_height`（默认 `0.23`）、`upright_cos_min`（默认 `0.85`）、`settled_speed_max`（默认 `0.05` m/s）。

- **`stream.sources` 与 `stream.sinks`**（每表至少 1 个 zone，解析为 `PalletZoneSpec`）：
  - `zone_id` / `object_key`：区域 ID 与托盘对象键（场景中对应 prim 需具备 `+x`/`-x`/`+y`/`-y`/`top` 标记以推算网格坐标系 `PalletFrame`）。
  - `layout`（默认 `"2x2"`）：`cols x rows` 网格。
  - `max_layers`（默认 source `4`、sink `1`）：最大堆叠层数。
  - `approach_sides`（默认 source `["+y", "-y"]`、sink `["-y", "+y"]`）：允许接近侧。
  - `accept_categories`（可选类别白名单）、`slot_order`（可选显式 `[col, row]` 填放顺序）、`grid_margin_m`（默认 `0.12`）。
  - `safety_radius_m`（默认 `1.45`）：`WorldFlow` 重置该托盘前要求的机器人最小安全距离。
  - `recycle_at_count`（sink 触发清空阈值，默认填满即 `capacity`）。
  - `replenish_below_count`（默认 `0`）与 `replenish_layers`（默认 `1`）：source 触发补货的余量阈值与补货层数。
  - `pick_slots`（source，可选 `[col, row]` 列表）：只允许从这些格取箱（机器人只能从一侧够到时用）；余量只数这些格里的箱子（`active_count`）。
  - 补货与清盘的顺序：若某个满盘只是因机器人太近而暂缓清空，本 tick 会先不补货，等机器人退到 `park_pose_world` 清盘后再用完整的回收池补，避免只补一半。

- **`stream.binding_variants`**（可选）：`{<已有绑定名>: {<取值>: {<额外绑定>: 值}}}`，调度器按 job 的绑定取值（如 `pick_side: "-y"`）把额外绑定并入模板变量，用于“同一份 YAML 随取放面切换 profile / 朝向 / 符号”。

- **`stream.policy`**（`RoutingPolicySpec`）：
  - `pick_order`：`"top_layer_first"`（默认）或 `"nearest_top_layer"`。
  - `pick_col_order`：`"asc"`（默认）或 `"right_first"`（+Y 行列号升序、-Y 行降序，使有邻箱时总是右臂先抓）。`lateral_first_arm`（`left`/`right`，可选）：需要侧拉但首抓臂不同的候选直接跳过。
  - `routing`：`"fill_first"`（默认）、`"round_robin"` 或 `"by_category"`（配合 `category_map: {<item_category>: <sink_zone_id>}`）。
  - `max_jobs`（`null` 表示无限）、`max_consecutive_failures`（默认 `3`）、`failed_item_cooldown_jobs`（默认 `3`）。
  - `verify_placement`（默认 `true`）、`verify_tol_xy`（`0.18`）、`verify_tol_z`（`0.12`）。
  - `idle_poll_s`（`0.5`）、`max_idle_s`（可选）、`park_pose_world`（可选 `[x, y, yaw]`，当 `WorldFlow` 因机器人距托盘过近受阻时先让车撤离到安全停泊点）。

- **`stream.world_flow`**（`WorldFlowSpec`）：
  - `enabled`（默认 `false`）：启用仿真侧 `WorldFlowController`，在机器人位于安全半径外时，通过 `SimBackend` 批量将满盘箱子移至停车池，并将停车池箱子按网格摆回已清空的 source 托盘。
  - `parking_origin`（默认 `[7.5, 8.0, 0.02]`）、`parking_spacing`（默认 `[0.9, 0.7]`）、`parking_cols`（默认 `4`）、`replenish_jitter_xy`（默认 `0.0`）、`settle_seconds`（默认 `0.15`）。

- **`stream.judge`**（`JudgePolicySpec`，默认开启）：
  - 记录分阶段探针（`DeterministicProbeCollector`），按阈值判定 `PASS` / `WARN` / `FAIL`，并对失败做三路归因与路由建议：
    - `AGENT_LOGIC_ERROR` → `RETRY_OR_REPLAN`
    - `WBC_OPT_CONFLICT` → `ADJUST_NAV_OR_WAIST`
    - `SIM_PHYSICS_ARTIFACT` → `ABORT_EPISODE_BLACKLIST_DR`
  - 环境变量覆盖：`RAC_JUDGE`、`RAC_JUDGE_FAIL_FAST`、`RAC_JUDGE_SHORT_CIRCUIT_ARTIFACT`、`RAC_JUDGE_REPORT`；设置 `RAC_STREAM_TRACE=1` 可打印每阶段状态追踪。

- **`stream.robot_postures`**：按 `robot_key`（或 `"default"`）覆写默认关节姿态与接近距离表，未配置时回退内置 `BUILTIN_ROBOT_POSTURES`（目前已内置 `fiveages_w2` 与 `agibot_g2`）。

### 3.4 CLI 用法与仿真后端差异

```bash
# 运行标准流式任务并指定 preset 与上限（0 = 无限循环）
motion-generation --robot fiveages_w2 --task-key stream_pallet_transfer --scene finite_layer --sim motrix
motion-generation --robot fiveages_w2 --task-key stream_pallet_transfer --scene default --max-jobs 8 --sim motrix
```

> **后端兼容性提示**：
> - `MotrixSocketBackend`（`--sim motrix` / `motrix-headless`）完整实现了 `list_prims`、批量读位姿与批量传送刚体，可直接配合 `prim_prefix` 与 `world_flow` 使用。
> - `IsaacSimBackend` 已通过 Isaac 实体服务实现 `list_prims`、`get_entity_poses_world` 与 `set_body_poses_world`；若部分简化环境缺少对应服务，仍可在 `stream.items` 中使用 `explicit_items` 显式列出箱体 prim 路径。

### 3.5 相关模块位置

| 文件 | 职责 |
|------|------|
| `task_runtime/stream/models.py` | `parse_stream_config` 及 `ItemPoolSpec` / `PalletZoneSpec` / `RoutingPolicySpec` / `WorldFlowSpec` / `JudgePolicySpec` 等数据模型 |
| `task_runtime/stream/world_state.py` | 扫描箱体、推算托盘网格占用与箱体状态 |
| `task_runtime/stream/world_flow.py` | `WorldFlowController` 满盘清理与空盘补货 |
| `task_runtime/stream/scheduler.py` | `StreamScheduler` 取放选址、单双臂策略与通行路径点计算 |
| `task_runtime/stream/template.py` | `${var}` 占位替换与 `when` 条件块裁剪 |
| `task_runtime/stream/judge.py` / `probes.py` | `StreamJobJudge` 分阶段探针与三路失败归因 |
| `task_runtime/stream/runner.py` | `run_stream_task` 主循环、`park_pose_world` 让路与汇总输出 |
