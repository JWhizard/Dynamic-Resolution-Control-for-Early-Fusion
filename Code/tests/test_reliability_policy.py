import numpy as np
from experiments.reliability_policy import ReliabilityPolicy


def policy(**kwargs):return ReliabilityPolicy({'fixed:480':3,'fixed:640':5,'fixed:960':9},**kwargs)


def test_empty_scene_feedback_cannot_lock_out_future_detail_probes():
    p=policy();frame=np.zeros((32,32,4),np.uint8);actions=[]
    for _ in range(20):
        action=p.choose(frame,'a');actions.append(action);p.update([],action,5)
    assert actions[0]=='fixed:960'
    assert actions.count('fixed:960')>=4


def test_unaffordable_probe_is_reported_and_infeasible_budget_is_explicit():
    p=policy(budget_ms=7);frame=np.zeros((32,32,4),np.uint8)
    assert p.choose(frame,'a')=='fixed:640'
    assert p.last_decision['probe_unserved']
    p=policy(budget_ms=1)
    assert p.choose(frame,'a')=='fixed:480'
    assert not p.last_decision['budget_feasible']


def test_sequence_boundary_resets_old_feedback_and_requests_a_new_probe():
    p=policy();frame=np.zeros((32,32,4),np.uint8)
    p.update([],p.choose(frame,'a'),5)
    p.choose(frame,'a')
    assert p.choose(frame,'b')=='fixed:960'
    assert p.last_decision['empty_history']==0


def test_measured_contention_can_force_a_lower_cost_action():
    p=policy(budget_ms=10);frame=np.zeros((32,32,4),np.uint8)
    loaded_cost={'fixed:480':30,'fixed:640':50,'fixed:960':90}
    for _ in range(15):
        action=p.choose(frame,'a');p.update([],action,loaded_cost[action])
    assert not p.last_decision['budget_feasible']
    assert p.last_decision['action']=='fixed:480'
    assert p.last_decision['probe_unserved']


def test_regular_probe_period_and_no_probe_ablation():
    p=policy(probe_period=8);frame=np.zeros((32,32,4),np.uint8);probes=[]
    for i in range(20):
        action=p.choose(frame,'a');p.update([[0,0,10,10,.9,3]],action,5)
        if action=='fixed:960':probes.append(i)
    assert probes==[0,8,16]
    ablated=policy(enable_probes=False)
    for _ in range(20):
        action=ablated.choose(frame,'a');ablated.update([],action,5)
        assert action=='fixed:640'
