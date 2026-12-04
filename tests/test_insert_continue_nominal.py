"""Run the production feedback continuation without an Isaac/ROS connection."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from robot_action_composer.task_runtime.placement.feedback import InsertionFeedbackError
from robot_action_composer.task_runtime.runner import execute_skill_plan
from robot_action_composer.task_runtime.types import SkillPlan, BlockSpec


def continuation(error, *, index=0, mode='continue_nominal', legacy=None):
    path = Path(__file__).parents[1] / 'robot_action_composer/task_runtime/skills/single_arm.py'
    tree = ast.parse(path.read_text())
    name = '_next_feedback_phase' if legacy is None else '_next_alignment_phase'
    functions = [next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == key)
                 for key in ('_nominal_finish', name)]
    def fail():
        raise error
    env = dict(InsertionFeedbackError=InsertionFeedbackError, SkillPlan=SkillPlan,
               _feedback_phase=fail, failure_mode=mode,
               progress=NS(offsets=[-.01, .05]), command_index=index,
               last_command=(0, 0, .01 if index == 0 else -.05),
               geometry=NS(insert_dir=(0, 0, -1), deep=(0, 0, -.05)), gripper_open=1., retreat_distance=.08,
               _replan_hover=fail, _replan=fail, hover_compensate=legacy,
               vec_add=lambda a, b: tuple(x+y for x, y in zip(a, b)),
               vec_sub=lambda a, b: tuple(x-y for x, y in zip(a, b)),
               vec_scale=lambda a, b: tuple(x*b for x in a),
               _stage=lambda name, pos, grip, **kw: (name, pos, grip),
               _finalize=lambda stages: stages, meta=None)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), env)
    return env[name]


@pytest.mark.parametrize('index', [0, 1])
@pytest.mark.parametrize('legacy', [None, True, False])
def test_dropped_tube_finishes_motion_and_home(index, monkeypatch, legacy):
    from robot_action_composer.task_runtime import runner
    calls = []
    iface = NS(connect=lambda: None, disconnect=lambda: calls.append('disconnect'),
               send_fsm_command=lambda state: calls.append('HOLD'))
    monkeypatch.setattr(runner, '_make_interface', lambda cfg: iface)
    monkeypatch.setattr(runner, 'SimTimeHelper', lambda: NS(shutdown=lambda: None))
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(runner, 'build_queue_runtime_context', lambda **kw: NS())
    stages = []
    def execute(ctx, spec, **kw):
        if spec.skill == 'insert':
            next_phase = continuation(InsertionFeedbackError('tilt=89.49deg'), index=index, legacy=legacy)
            execute_skill_plan(SkillPlan([], None, next_phase),
                               lambda batch, meta, **kw: stages.extend(batch))
            calls.append('insert_finished')
        else:
            calls.append(spec.skill)
    monkeypatch.setattr(runner, '_execute_block', execute)
    runner.run_task_queue(robot_cfg=NS(), runtime=NS(single_arm=None), reset_env=False,
                          blocks=[BlockSpec('insert', {}), BlockSpec('lift', {}), BlockSpec('HOME', {})])
    assert calls == ['insert_finished', 'lift', 'HOME', 'HOLD', 'disconnect']
    names = [s[0] for s in stages]
    assert names == (['TaskQ-Insert-NominalDescent'] if index == 0 or legacy is not None else []) + [
        'TaskQ-Insert-NominalRelease', 'TaskQ-Insert-NominalRetreat']
    assert stages[-2][1] == pytest.approx((0, 0, -.05))
    assert stages[-1][1] == pytest.approx((0, 0, .03))
    assert stages[-2][2] == stages[-1][2] == 1.


@pytest.mark.parametrize('legacy', [None, True, False])
def test_control_faults_and_user_interrupt_are_not_task_outcomes(legacy):
    for error in (RuntimeError('TF unavailable'), ValueError('invalid config'), KeyboardInterrupt()):
        with pytest.raises(type(error)):
            continuation(error, legacy=legacy)()
    with pytest.raises(InsertionFeedbackError):
        continuation(InsertionFeedbackError('out of bounds'), mode='abort', legacy=legacy)()


def test_sigint_returns_interrupted_exit_code(monkeypatch):
    from robot_action_composer.task_runtime import runner
    handlers = {}
    monkeypatch.setattr(runner.signal, 'signal', lambda sig, handler: handlers.update(handler=handler))
    monkeypatch.setattr(runner, '_make_interface', lambda cfg: NS(connect=lambda: None, disconnect=lambda: None))
    monkeypatch.setattr(runner, 'SimTimeHelper', lambda: NS(shutdown=lambda: None))
    monkeypatch.setattr(runner, 'build_queue_runtime_context', lambda **kw: NS())
    monkeypatch.setattr(runner, '_execute_block', lambda *a, **kw: handlers['handler'](2, None))
    with pytest.raises(SystemExit) as exc:
        runner.run_task_queue(robot_cfg=NS(), runtime=NS(single_arm=None),
                              blocks=[BlockSpec('insert', {})], reset_env=False)
    assert exc.value.code == 130
