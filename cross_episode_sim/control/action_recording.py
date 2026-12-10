"""Exact initial state and executed commands for post-generation action replay."""
from bisect import bisect_left
import json
import mujoco
import numpy as np


def recorded_layout(c):
    """Joint and actuator order of the running model and the run-time controller settings applied to it
    (controller/runtime_settings.ControllerSettings), so visuals/saved.saved_layout_model can rebuild exactly
    this model from scene.xml."""
    m=c.model
    names=lambda n,get:[get(i).name for i in range(n)]
    grip=m.actuator(c.profile.namespace+c.profile.gripper_actuator).id
    fingers=[g for g in range(m.ngeom) if c.embodiment.is_finger(m.body(m.geom_bodyid[g]).name)
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    settings=dict(base_servo_scale=float(getattr(c.args,'base_servo_scale',1.)),
                  soft_finger=bool(fingers) and all(int(m.geom_condim[g])==6 for g in fingers),
                  grip_force=float(m.actuator_forcerange[grip,1]),
                  noslip_iterations=int(m.opt.noslip_iterations),
                  headlight_ambient=float(m.vis.headlight.ambient[0]))
    return dict(joints=names(m.njnt,m.joint),actuators=names(m.nu,m.actuator),
                nq=int(m.nq),nv=int(m.nv),nu=int(m.nu),na=int(m.na),nmocap=int(m.nmocap),neq=int(m.neq),
                robot=c.profile.name,namespace=c.profile.namespace,controller_settings=settings)


class ActionRecording:
    def __init__(self, output):
        self.output=output/'action_recording'
        self.times=[];self.commands=[];self.positions=[];self.forces=[];self.stages=[]
        self.labels=[];self.initialized=False;self.boundaries=[]

    def sample(self,c):
        if not self.initialized:
            self.output.mkdir(parents=True,exist_ok=True)
            # No compiled model.mjb (user, 2026-12-09): the episode is scene.xml + task_manifest.json plus this
            # recording; layout.json names the joint/actuator order qpos and ctrl index and the run-time settings.
            (self.output/'layout.json').write_text(json.dumps(recorded_layout(c),indent=2))
            kind=mujoco.mjtState.mjSTATE_INTEGRATION
            state=np.empty(mujoco.mj_stateSize(c.model,kind))
            mujoco.mj_getState(c.model,c.data,state,kind)
            np.savez_compressed(self.output/'initial_state.npz',state=state,state_type=int(kind))
            self.initialized=True
        t=float(c.data.time)
        # Discard commands from speculative branches restored by a checkpoint.
        if self.times and t<=self.times[-1]+1e-10:
            index=bisect_left(self.times,t-1e-10)
            for values in (self.times,self.commands,self.positions,self.forces,self.stages):del values[index:]
        label=getattr(c,'stage','initialization')
        if label not in self.labels:self.labels.append(label)
        self.times.append(t);self.commands.append(c.data.ctrl.copy())
        self.positions.append(c.data.qpos.copy());self.forces.append(c.model.actuator_forcerange.copy())
        self.stages.append(self.labels.index(label))

    def boundary(self,c,event):
        self.boundaries.append(dict(skill=event['skill'],arguments=event['arguments'],
            success=event['success'],start_time=event['start_time'],end_time=event['end_time'],
            qpos=c.data.qpos.tolist()))

    def save(self,c):
        if not self.initialized:return
        np.savez_compressed(self.output/'actions.npz',time=self.times,ctrl=self.commands,
                            qpos=self.positions,forcerange=self.forces,stage=self.stages)
        (self.output/'metadata.json').write_text(json.dumps(dict(stages=self.labels,
            calls=self.boundaries,source_success=c.report.get('success',False),
            namespace=c.profile.namespace,gripper_actuator=c.profile.gripper_actuator,
            sample_semantics='commands immediately before each physics step; no replanning during replay'),indent=2))
