import pytest

from robot_action_composer.task_runtime.placement.feedback import InsertionProgress
from robot_action_composer.task_runtime.placement.feedback import damped_correction
from robot_action_composer.task_runtime.runner import execute_skill_plan
from robot_action_composer.task_runtime.types import SkillPlan


def progress(**kwargs):
    return InsertionProgress((0, 0, 0), (0, 0, -1), .05, .05, **kwargs)


def test_damping_scales_residual_but_preserves_single_descent():
    assert damped_correction((.008, 0, -.064), (0, 0, -.06), .45) == pytest.approx((.0036, 0, -.0618))
    assert damped_correction((.008, 0, -.004), (0, 0, 0), .45) == pytest.approx((.0036, 0, -.0018))
    for gain in (0, -1, 2, float('nan')):
        with pytest.raises(ValueError):
            damped_correction((0,0,0), (0,0,0), gain)


def test_task_failure_propagates_after_cleanup(monkeypatch):
    from types import SimpleNamespace as NS
    from robot_action_composer.task_runtime import runner
    from robot_action_composer.task_runtime.types import BlockSpec
    calls = []
    iface = NS(connect=lambda: calls.append('connect'), disconnect=lambda: calls.append('disconnect'))
    monkeypatch.setattr(runner, '_make_interface', lambda cfg: iface)
    monkeypatch.setattr(runner, 'SimTimeHelper', lambda: NS(shutdown=lambda: calls.append('shutdown')))
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(runner, 'build_queue_runtime_context', lambda **kw: NS())
    def fail(*a, **kw):
        raise RuntimeError('alignment did not converge')
    monkeypatch.setattr(runner, '_execute_block', fail)
    with pytest.raises(RuntimeError, match='alignment did not converge'):
        runner.run_task_queue(robot_cfg=NS(), runtime=NS(single_arm=None),
                              blocks=[BlockSpec('test', {})], reset_env=False)
    assert calls == ['connect', 'shutdown', 'disconnect']


def test_release_requires_measured_seating_not_sent_goal():
    p = progress()
    assert p.observe((.008, 0, .05), 0) == (0, 0, .05)
    assert p.index == 0
    goal = p.observe((0, 0, .05), 0)
    assert goal == pytest.approx((0, 0, .04))
    while goal is not None:
        goal = p.observe(goal, 0)
    assert p.index == 10


def test_no_descent_on_tilt_and_no_release_on_persistent_error():
    p = progress(max_attempts=2)
    for _ in range(2):
        assert p.observe((0, 0, .05), 4) == (0, 0, .05)
    with pytest.raises(RuntimeError, match="did not converge"):
        p.observe((0, 0, .05), 4)


def test_contact_limits_and_invalid_feedback_stop():
    with pytest.raises(RuntimeError, match="outside correction"):
        progress().observe((.04, 0, .05), 0)
    p = progress()
    p.index = 6
    with pytest.raises(RuntimeError, match="outside correction"):
        p.observe((.006, 0, -.01), 0)
    with pytest.raises(RuntimeError, match="nonfinite"):
        progress().observe((float('nan'), 0, 0), 0)


def test_insertion_direction_is_not_assumed_world_z():
    p = InsertionProgress((0, 0, 0), (1, 0, 0), .05, .05)
    assert p.observe((-.05, 0, 0), 0) == pytest.approx((-.04, 0, 0))
    with pytest.raises(ValueError):
        progress(step=.0001)


def test_near_rim_alignment_then_single_descent_still_verifies_seating():
    p = InsertionProgress((0, 0, 0), (0, 0, -1), .01, .05,
                          step=.10, max_attempts=2)
    assert len(p.offsets) == 2
    # Two corrections at the near-rim point, without premature descent.
    assert p.observe((.007, 0, .01), 1) == pytest.approx((0, 0, .01))
    assert p.observe((.003, 0, .01), 1) == pytest.approx((0, 0, .01))
    assert p.observe((.001, 0, .01), 1) == pytest.approx((0, 0, -.05))
    # Sending the seating goal is not proof of arrival or permission to release.
    assert p.observe((.001, 0, -.045), 1) == pytest.approx((0, 0, -.05))
    assert p.observe((.001, 0, -.049), 1) is None


def test_near_rim_persistent_error_stops_after_two_corrections():
    p = InsertionProgress((0, 0, 0), (0, 0, -1), .01, .05,
                          step=.10, max_attempts=2)
    for _ in range(2):
        p.observe((.007, 0, .01), 1)
    with pytest.raises(RuntimeError, match="no descent/release"):
        p.observe((.007, 0, .01), 1)
    assert p.index == 0


def test_chained_plans_measure_after_each_execution_and_keep_legacy_lists():
    events = []
    def next_phase():
        events.append('measure')
        return SkillPlan(['correct'], None, lambda: ['release'])
    execute_skill_plan(SkillPlan(['hover'], None, next_phase),
                       lambda stages, meta, **kw: events.extend(stages))
    assert events == ['hover', 'measure', 'correct', 'release']


def test_feedback_error_never_executes_release_and_cycle_is_bounded():
    events = []
    def fail():
        raise RuntimeError('lost feedback')
    with pytest.raises(RuntimeError, match='lost feedback'):
        execute_skill_plan(SkillPlan(['hover'], None, fail),
                           lambda stages, meta, **kw: events.extend(stages))
    assert events == ['hover']
    loop = SkillPlan([], None)
    loop.replan = lambda: loop
    with pytest.raises(RuntimeError, match='exceeded'):
        execute_skill_plan(loop, lambda *a, **kw: None, max_phases=3)
