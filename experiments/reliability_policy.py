"""Experimental causal probing policy; settings require development validation.

Empty detections never certify an empty scene. Periodic higher-detail probes are
budget checked and unserved probes remain explicit. No labels enter this policy.
"""
import cv2
import numpy as np


class ReliabilityPolicy:
    def __init__(self,profile,budget_ms=25,probe_period=8,base='fixed:640',detail='fixed:960',low='fixed:480',person_class=3,enable_probes=True):
        if min(profile.values())<=0 or budget_ms<=0 or probe_period<1:raise ValueError('Invalid policy configuration')
        if not {base,detail,low}.issubset(profile):raise ValueError('Missing profiled action')
        self.cost=dict(profile);self.budget=budget_ms;self.period=probe_period
        self.base,self.detail,self.low=base,detail,low;self.person_class=person_class
        self.enable_probes=enable_probes
        self.sequence=None;self.previous_pixels=None;self.since_probe=probe_period;self.empty=0
        self.last_action=None;self.dwell=0;self.last_decision=None

    def choose(self,frame,sequence):
        if sequence!=self.sequence:
            self.sequence=sequence;self.previous_pixels=None;self.since_probe=self.period;self.empty=0;self.last_action=None;self.dwell=0
        thumb=cv2.resize(frame,(64,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        novelty=float(np.mean(np.abs(thumb-self.previous_pixels))) if self.previous_pixels is not None else 0.
        self.previous_pixels=thumb
        feasible={action for action,cost in self.cost.items() if cost<=self.budget*.9}
        probe=self.enable_probes and (self.since_probe>=self.period or (self.empty>=4 and self.since_probe>=4) or (novelty>.12 and self.since_probe>=4))
        preferred=self.detail if probe else self.base
        if preferred in feasible:chosen=preferred
        elif self.base in feasible:chosen=self.base
        elif self.low in feasible:chosen=self.low
        else:chosen=min(self.cost,key=self.cost.get)
        # Dwell avoids nonessential oscillation; an affordable due probe and
        # predicted budget infeasibility override it.
        if not probe and self.last_action!=self.detail and self.last_action in feasible and self.dwell<4:chosen=self.last_action
        self.last_decision=dict(action=chosen,probe_requested=probe,probe_unserved=probe and chosen!=self.detail,
            budget_feasible=chosen in feasible,novelty=novelty,empty_history=self.empty,predicted_ms=self.cost[chosen])
        return chosen

    def update(self,detections,action,service_ms):
        if action not in self.cost or not np.isfinite(service_ms) or service_ms<=0:raise ValueError('Invalid observed action/cost')
        d=np.asarray(detections,dtype=float).reshape(-1,6)
        count=int(np.count_nonzero((d[:,5]==self.person_class)&(d[:,4]>=.25)))
        self.empty=self.empty+1 if count==0 else 0
        prior=self.cost[action];ratio=float(np.clip(service_ms/prior,.5,3))
        for other in self.cost:
            if other!=action:self.cost[other]*=.9+.1*ratio
        self.cost[action]=.75*prior+.25*service_ms
        self.since_probe=1 if action==self.detail else self.since_probe+1
        self.dwell=self.dwell+1 if action==self.last_action else 1;self.last_action=action

