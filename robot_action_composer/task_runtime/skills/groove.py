"""Groove grasps use the live crate marker and moving gripper tip."""
from dataclasses import replace
import math
from ..object_binding import resolve_object_prim_path
from ..registry import register_skill
from robot_action_composer.motion_generation.sequence.cartesian_stages import SendMode
from ..types import SkillPlan
from .single_arm import skill_pick, skill_move_relative
from .wait import wait_gripper_state


def require_tracking_state(ctx, left):
    """左手交接要求运控处于 OCS2 跟踪状态。"""
    if left:
        from ros2_robot_interface import FSM_OCS2
        state = ctx.interface.get_fsm_state()
        if state != FSM_OCS2:
            raise RuntimeError(f'Groove motion stopped: expected OCS2, got FSM {state}')


def _arm_of(params):
    arm = params['arm']
    if arm not in ('left', 'right'):
        raise ValueError('Expected left or right arm')
    return arm


def _report_grasp_error(ctx, arm, target):
    """Print live grasp_center − G-point in the G-point frame; returns the distance or None."""
    try:
        from ros2_robot_interface.utils.quat_pose import quat_conjugate, rotate_vector_by_quat
        from robot_action_composer.sim_backend.base import get_sim_backend
        from robot_action_composer.task_runtime.placement.frames import resolve_ee_tip_pair

        pair = resolve_ee_tip_pair(ctx, arm)
        if pair is None:
            return None
        poses = get_sim_backend().get_entity_poses_world([target, pair.tip_prim])
        target_xyz, target_q = poses[target][0], poses[target][1]
        tip_xyz = poses[pair.tip_prim][0]
        delta = tuple(float(tip_xyz[i]) - float(target_xyz[i]) for i in range(3))
        local = rotate_vector_by_quat(delta, quat_conjugate(tuple(float(v) for v in target_q)))
        err = math.dist(target_xyz, tip_xyz)
        print(
            f'[groove] {arm} G-point to grasp_center error={err * 1000:.1f} mm '
            f'local=({local[0] * 1000:+.1f}, {local[1] * 1000:+.1f}, {local[2] * 1000:+.1f}) mm',
            flush=True,
        )
        return err
    except Exception as exc:
        print(f'[WARN] groove {arm} live G-point report unavailable: {exc}', flush=True)
        return None


def groove_pick_full(ctx, params):
    """Open the gripper, then align its live grasp_center prim with a crate G-point prim."""
    args = dict(params)
    arm = _arm_of(args)
    if not args.get('grasp_prim_path'):
        raise ValueError('groove.pick requires grasp_prim_path to a crate groove_g_* Xform')
    if 'groove_profile' in args:
        raise ValueError('groove.pick no longer accepts groove_profile; use grasp_prim_path')
    opened_threshold = float(args.pop('open_threshold', 0.98))
    opened_timeout = float(args.pop('open_timeout', 5.0))
    closed_threshold = float(args.pop('close_threshold', 0.12))
    closed_timeout = float(args.pop('close_timeout', 5.0))
    settle_window = float(args.pop('settle_window', 0.25))
    settle_pos_tol = float(args.pop('settle_pos_tol', 0.001))
    max_grasp_error = float(args.pop('max_grasp_error', 0.025))
    if not (math.isfinite(opened_threshold) and 0.0 <= opened_threshold <= 1.0
            and math.isfinite(opened_timeout) and opened_timeout > 0.0
            and math.isfinite(closed_threshold) and 0.0 <= closed_threshold <= 1.0
            and math.isfinite(closed_timeout) and closed_timeout > 0.0
            and math.isfinite(settle_window) and settle_window >= 0.0
            and math.isfinite(settle_pos_tol) and settle_pos_tol > 0.0
            and math.isfinite(max_grasp_error) and max_grasp_error >= 0.0):
        raise ValueError('Invalid groove.pick gripper threshold/timeout/settle parameter')
    require_tracking_state(ctx, arm == 'left')
    object_path = resolve_object_prim_path(
        args, required=True, use_active_object=True, objects=getattr(ctx, 'objects', None), active_object=getattr(ctx, 'active_object', None),
    )
    close_here = bool(args.pop('close', True))
    args['close_gripper'] = close_here
    if not close_here:
        # The dual-arm flow closes both grippers in one explicit following block.
        args['gripper_closed'] = float(ctx.gripper_open)
    open_stages, meta = skill_move_relative(ctx, {
        'arm': arm,
        'position_delta': [0.0, 0.0, 0.0],
        'motion_frame_id': args.get('motion_frame_id', 'base_footprint'),
        'gripper': float(ctx.gripper_open),
        'min_abs_delta': 0.0,
    })
    if len(open_stages) != 1:
        raise RuntimeError('groove.pick could not create its gripper-open stage')
    open_stages[0].name = 'Groove-Open'
    open_stages[0].skip_arrival_check = True

    def after_open():
        reached, elapsed = wait_gripper_state(ctx, 'gripper_open', (arm,), opened_threshold, opened_timeout)
        if not reached:
            from robot_action_composer.motion_generation.sequence.cartesian_stages import _live_gripper_open_fractions
            live = _live_gripper_open_fractions(ctx.interface)
            raise RuntimeError(f'{arm}: gripper did not open within {opened_timeout:.2f}s (live={live}, threshold={opened_threshold})')
        print(f'[groove] {arm} gripper open after {elapsed:.2f}s', flush=True)
        stages, pick_meta = skill_pick(ctx, args)
        if settle_window > 0.0:
            pick_meta = replace(pick_meta, settle_check=(settle_window, settle_pos_tol))
        for index, stage in enumerate(stages, start=1):
            stage.name = f'Groove-Pick-{index}' + ('-Above' if stage.name.endswith('-Above') else '')

        target = str(args['grasp_prim_path'])

        def record_grasp():
            reached, elapsed = wait_gripper_state(ctx, 'gripper_closed', (arm,), closed_threshold, closed_timeout)
            # Reported before the close check: a jaw stopped on the outer lip is exactly the case to diagnose.
            grasp_err = _report_grasp_error(ctx, arm, target)
            if not reached:
                raise RuntimeError(f'{arm}: gripper did not close within {closed_timeout:.2f}s')
            print(f'[groove] {arm} gripper closed after {elapsed:.2f}s', flush=True)
            if grasp_err is not None and max_grasp_error > 0.0 and grasp_err > max_grasp_error:
                raise RuntimeError(
                    f'{arm}: grasp_center is {grasp_err * 1000:.1f} mm from {target} '
                    f'(exceeds max_grasp_error={max_grasp_error * 1000:.1f} mm)'
                )
            ctx.scratch['groove_closed'] = object_path
            ctx.scratch.pop('groove_open', None)
            return []

        def record_open():
            # Jaws stay open; a later block closes both hands together.
            _report_grasp_error(ctx, arm, target)
            ctx.scratch['groove_open'] = object_path
            return []

        return SkillPlan(stages, pick_meta, record_grasp if close_here else record_open)

    return SkillPlan(open_stages, meta, after_open)


def lift_pull(ctx, params):
    """Lift and pull in sequence while reporting the crate's measured prim displacement."""
    args = dict(params)
    arm = _arm_of(args)
    if arm != 'right':
        raise ValueError('single_arm.groove.lift_pull currently requires the right arm')
    if 'groove_profile' in args:
        raise ValueError('groove.lift_pull no longer accepts groove_profile')
    lift_delta = args.pop('lift_position_delta')
    pull_delta = args.pop('pull_position_delta')
    min_actual_lift_mm = float(args.pop('min_actual_lift_mm', 0.0))
    settle_window = float(args.pop('settle_window', 0.25))
    settle_pos_tol = float(args.pop('settle_pos_tol', 0.0015))
    if not (math.isfinite(settle_window) and settle_window >= 0.0
            and math.isfinite(settle_pos_tol) and settle_pos_tol > 0.0
            and math.isfinite(min_actual_lift_mm) and min_actual_lift_mm >= 0.0):
        raise ValueError('Invalid groove.lift_pull settle or actual-lift parameter')
    frame = str(args.get('motion_frame_id', 'base_footprint'))
    root = resolve_object_prim_path(
        args, required=True, use_active_object=True, objects=getattr(ctx, 'objects', None), active_object=getattr(ctx, 'active_object', None),
    )
    jaw_closed = ctx.scratch.get('groove_closed') == root
    if not jaw_closed and ctx.scratch.get('groove_open') != root:
        raise RuntimeError('groove.lift_pull requires a preceding groove.pick on the same crate')
    if not isinstance(lift_delta, (list, tuple)) or len(lift_delta) != 3 or float(lift_delta[2]) <= 0:
        raise ValueError('lift_position_delta must be [dx, dy, positive_dz]')
    if not isinstance(pull_delta, (list, tuple)) or len(pull_delta) != 3 or float(pull_delta[2]) != 0:
        raise ValueError('pull_position_delta must be horizontal [dx, dy, 0]')
    require_tracking_state(ctx, True)
    from robot_action_composer.sim_backend.base import get_sim_backend

    backend = get_sim_backend()
    grasp_prim = str(args.get('grasp_prim_path') or '').strip()
    if not grasp_prim:
        raise ValueError('groove.lift_pull requires grasp_prim_path for live lift verification')

    def read_grasp_point(label):
        poses = backend.get_entity_poses_world([grasp_prim])
        if grasp_prim not in poses:
            raise RuntimeError(f'groove.lift_pull could not read {label} prim pose: {grasp_prim}')
        position = poses[grasp_prim][0]
        if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
            raise RuntimeError(f'groove.lift_pull received invalid {label} prim pose: {grasp_prim}')
        return tuple(float(v) for v in position)

    before = read_grasp_point('pre-lift')
    motion_keys = ('pose_tol_pos', 'pose_tol_ori', 'max_stage_duration', 'on_arrival_timeout',
                   'arm_movel_duration', 'min_abs_delta', 'gripper')
    # Keep the jaw command active during both lift and pull.  Omitting the
    # gripper target relied on the backend to hold its previous command, which
    # allowed Motrix/Isaac controller transitions to release the box.
    # An open-jaw pick (close: false) keeps the jaws open until both hands close later.
    jaw_command = (
        float(args.get('gripper_closed', ctx.gripper_closed)) if jaw_closed
        else float(ctx.gripper_open)
    )
    motion = {key: args[key] for key in motion_keys if key in args}
    motion['gripper'] = jaw_command
    lift_stages, meta = skill_move_relative(ctx, {
        **motion, 'arm': arm, 'position_delta': list(lift_delta), 'motion_frame_id': frame,
    })
    if settle_window > 0.0:
        meta = replace(meta, settle_check=(settle_window, settle_pos_tol))
    if len(lift_stages) != 1:
        raise RuntimeError('groove.lift_pull expects one lift stage')
    lift_stages[0].name = 'Groove-Lift'

    def after_lift():
        lifted = read_grasp_point('post-lift')
        actual_rise_mm = 1000.0 * (lifted[2] - before[2])
        print(f'[groove] measured G-point lift={actual_rise_mm:.1f} mm', flush=True)
        if min_actual_lift_mm and actual_rise_mm < min_actual_lift_mm:
            raise RuntimeError(
                f'groove.lift_pull stopped before pull-out: G-point rose {actual_rise_mm:.1f} mm, '
                f'required {min_actual_lift_mm:.1f} mm'
            )
        pull_stages, pull_meta = skill_move_relative(ctx, {
            **motion, 'arm': arm, 'position_delta': list(pull_delta), 'motion_frame_id': frame,
        })
        if settle_window > 0.0:
            pull_meta = replace(pull_meta, settle_check=(settle_window, settle_pos_tol))
        if len(pull_stages) != 1:
            raise RuntimeError('groove.lift_pull expects one pull stage')
        pull_stages[0].name = 'Groove-PullOut'

        def report_pull():
            pulled = read_grasp_point('post-pull')
            delta = tuple(pulled[i] - lifted[i] for i in range(3))
            print('[groove] measured G-point pull=' + ', '.join(f'{v:+.3f} m' for v in delta), flush=True)
            ctx.scratch.pop('groove_closed', None)
            ctx.scratch.pop('groove_open', None)
            return []

        return SkillPlan(pull_stages, pull_meta, report_pull)

    return SkillPlan(lift_stages, meta, after_lift)



def dual_confirm_closed(ctx, params):
    """Report each live crate G-point to its gripper center, then check the jaw openings.

    ``close_threshold`` (optional, open fraction): fail when either jaw stopped wider than
    this, i.e. it closed on the outer lip instead of inside the groove.
    """
    from robot_action_composer.task_runtime.placement.frames import resolve_ee_tip_pair
    from .wait import _live_gripper_open_fractions
    from ..types import ExecutionMeta

    if not ctx.use_stamped:
        raise ValueError('dual_arm.groove_confirm_closed requires stamped execution')
    paths = {side: str(params.get(side + '_grasp_prim_path', '')).strip() for side in ('left', 'right')}
    if not all(paths.values()):
        raise ValueError('dual_arm.groove_confirm_closed requires left and right grasp prim paths')
    threshold = params.get('close_threshold')
    threshold = None if threshold is None else float(threshold)
    if threshold is not None and not (math.isfinite(threshold) and 0.0 <= threshold <= 1.0):
        raise ValueError('dual_arm.groove_confirm_closed close_threshold must be in [0, 1]')
    require_tracking_state(ctx, True)
    from ros2_robot_interface import FSM_OCS2
    if ctx.interface.get_fsm_state() != FSM_OCS2:
        raise RuntimeError('dual_arm.groove_confirm_closed requires OCS2 tracking')
    for side, target in paths.items():
        if resolve_ee_tip_pair(ctx, side) is None:
            raise RuntimeError(f'{side}: grasp_center prim is not configured')
        _report_grasp_error(ctx, side, target)
    fractions = dict(zip(('left', 'right'), _live_gripper_open_fractions(ctx.interface)))
    print('[groove] closed jaw open fraction: ' + ', '.join(
        f"{side}={'NA' if v is None else f'{v:.3f}'}" for side, v in fractions.items()), flush=True)
    if threshold is not None:
        wide = [side for side, v in fractions.items() if v is None or v > threshold]
        if wide:
            raise RuntimeError(
                f"dual_arm.groove_confirm_closed: {'+'.join(wide)} jaw not closed in the groove "
                f"(open fraction > {threshold:.2f})"
            )
    return [], ExecutionMeta(send_mode=SendMode.STAMPED, frame_id=ctx.frame_id, warn_prefix='groove_confirm_closed')

register_skill('single_arm.groove.pick', groove_pick_full)
register_skill('single_arm.groove.lift_pull', lift_pull)


def dual_groove_pick(ctx, params):
    """Plan both arms against their crate G-point prims and dispatch paired stages.

    ``close: true`` (both arms) closes both grippers in the paired grasp stage, at the same
    moment the hands hold their live pose, exactly like ``single_arm.groove.pick``.  With
    ``close: false`` the grasp stage only re-sends the live pose; OCS2 then settles one more
    steady-state error away before a later block closes the jaws.
    """
    if not ctx.use_stamped:
        raise ValueError('Prim-target dual groove pick requires stamped dual-arm execution')
    if not all(params.get(side, {}).get('grasp_prim_path') for side in ('left', 'right')):
        raise ValueError('dual_arm.groove_pick requires grasp_prim_path on both arms')
    close_flags = {bool(params[side].get('close', False)) for side in ('left', 'right')}
    if len(close_flags) != 1:
        raise ValueError('dual_arm.groove_pick requires the same close setting on both arms')
    close_here = close_flags.pop()
    plans = {}
    shared = {key: value for key, value in params.items() if key not in {'left', 'right', 'policy'}}
    settle_window = float(shared.pop('settle_window', 0.25))
    settle_pos_tol = float(shared.pop('settle_pos_tol', 0.001))
    if not (math.isfinite(settle_window) and settle_window >= 0.0
            and math.isfinite(settle_pos_tol) and settle_pos_tol > 0.0):
        raise ValueError('Invalid dual groove pick settle parameter')
    for arm in ('left', 'right'):
        args = {**shared, **params.get('policy', {}), **params[arm]}
        args.pop('close', None)
        if args.get('arm') != arm:
            raise ValueError(f'Prim-target dual groove pick expects arm: {arm}')
        if args.get('object_key') != params['left'].get('object_key'):
            raise ValueError('Both arms must reference the same crate')
        if not close_here:
            args['gripper_closed'] = float(ctx.gripper_open)
        plans[arm] = skill_pick(ctx, args)

    left_stages, left_meta = plans['left']
    right_stages, right_meta = plans['right']
    if (len(left_stages) != len(right_stages) or left_meta.frame_id != right_meta.frame_id
            or left_meta.required_arrival != right_meta.required_arrival):
        raise RuntimeError('Prim-target dual groove pick produced mismatched arm plans')
    paired = []
    for index, (left_stage, right_stage) in enumerate(zip(left_stages, right_stages), start=1):
        if left_stage.left is None or right_stage.right is None:
            raise RuntimeError('Prim-target dual groove pick expected one arm target per plan')
        if (left_stage.frame_id != right_stage.frame_id
                or left_stage.wait_gripper_settle != right_stage.wait_gripper_settle
                or left_stage.skip_arrival_check != right_stage.skip_arrival_check):
            raise RuntimeError('Prim-target dual groove pick stages are not synchronized')
        paired.append(replace(
            left_stage,
            name=f'DualGroove-Pick-{index}',
            right=right_stage.right,
            wait_gripper_open_min=(
                0.98
                if (not close_here and left_stage.wait_gripper_settle and left_stage.wait_gripper_open_min is None)
                else left_stage.wait_gripper_open_min
            ),
        ))
    out_meta = replace(
        left_meta,
        send_mode=SendMode.DUAL_ARM_STAMPED,
        settle_check=(settle_window, settle_pos_tol) if settle_window > 0.0 else None,
    )
    return paired, out_meta


register_skill('dual_arm.groove_pick', dual_groove_pick)
register_skill('dual_arm.groove_confirm_closed', dual_confirm_closed)
