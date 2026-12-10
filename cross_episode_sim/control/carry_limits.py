"""Payload motion bounds shared by oracle timing and converted demonstration replay.

These are conservative simulation defaults, not certified hardware limits.
Timing may exceed the per-skill budget to preserve the grasp.
"""
import numpy as np

CARRY_NAVIGATION_LIMITS = dict(linear_speed=.6, yaw_speed=.8,
                             linear_acceleration=.6, yaw_acceleration=1.5)
CARRY_ARM_SPEED = .3
CARRY_ARM_ACCELERATION = .6
CARRY_ARM_ANGULAR_SPEED = .8
CARRY_ARM_ANGULAR_ACCELERATION = 1.5
CARRY_JOINT_SPEED = .7
CARRY_JOINT_ACCELERATION = 1.5


def bounded_durations(delta, minimum, groups, speeds, accelerations, active=None):
    """Local time dilation on an unchanged path; bound segment velocity changes."""
    delta=np.asarray(delta,dtype=float);durations=np.broadcast_to(minimum,(len(delta),)).copy()
    if not len(delta):return durations
    if not np.isfinite(delta).all() or not np.isfinite(durations).all() or np.any(durations<=0):
        raise ValueError('Motion and interval durations must be finite; durations must be positive')
    if active is None:active=np.ones(len(delta),dtype=bool)
    active=np.asarray(active,dtype=bool)
    norms=lambda a:np.column_stack([np.linalg.norm(a[:,g],axis=1) for g in groups])
    durations=np.maximum(durations,np.where(active,np.max(norms(delta)/np.asarray(speeds),axis=1),0.))
    edges=np.r_[active[0],active[:-1]|active[1:],active[-1]]
    for _ in range(250):
        velocity=delta/durations[:,None]
        spans=np.r_[durations[0]/2,(durations[:-1]+durations[1:])/2,durations[-1]/2]
        change=np.diff(np.vstack((np.zeros_like(velocity[0]),velocity,np.zeros_like(velocity[0]))),axis=0)
        ratios=np.max(norms(change)/(spans[:,None]*np.asarray(accelerations)),axis=1)
        ratios=np.where(edges,ratios,0.)
        if ratios.max()<=1.+1e-7:return durations
        factors=np.where(ratios>1.,np.sqrt(np.maximum(1.,ratios))*1.0001,1.)
        durations*=np.maximum(factors[:-1],factors[1:])
    raise RuntimeError('Payload motion retiming failed to converge')


def retime_demonstration(model, initial, states, targets, dt=.02, payload_mask=None):
    """Offline resampling at fixed Hz. Preserve command order and gripper edges.

    Closed gripper is a conservative payload proxy, requiring no object IDs or
    task phases. Return a source-time map for comparing the physical rollout.
    """
    from cross_episode_sim.data.action_representations import eef_features,rotvec
    from cross_episode_sim.finetuning.osc import rotation
    targets=np.asarray(targets,dtype=float);states=np.asarray(states,dtype=float)
    points=np.vstack((initial,targets));points[:,2]=np.unwrap(points[:,2])
    poses,_=eef_features(model,points,points)
    rotations=[rotation(v) for v in poses[:,3:]]
    angular=np.asarray([rotvec(b@a.T) for a,b in zip(rotations[:-1],rotations[1:])])
    delta=np.column_stack((np.diff(points[:,:3],axis=0),np.diff(poses[:,:3],axis=0),angular,np.diff(points[:,3:10],axis=0)))
    active=(points[1:,10]>.5)|(points[:-1,10]>.5)
    if payload_mask is not None:
        if np.shape(payload_mask)!=active.shape:raise ValueError('Payload mask must align with source actions')
        active &= np.asarray(payload_mask,dtype=bool)
    groups=[slice(0,2),slice(2,3),slice(3,6),slice(6,9)]+[slice(i,i+1) for i in range(9,16)]
    nav=CARRY_NAVIGATION_LIMITS
    durations=bounded_durations(delta,dt,groups,
        [nav['linear_speed'],nav['yaw_speed'],CARRY_ARM_SPEED,CARRY_ARM_ANGULAR_SPEED]+[CARRY_JOINT_SPEED]*7,
        [nav['linear_acceleration'],nav['yaw_acceleration'],CARRY_ARM_ACCELERATION,CARRY_ARM_ANGULAR_ACCELERATION]+[CARRY_JOINT_ACCELERATION]*7,active)
    clock=np.r_[0.,np.cumsum(durations)]
    # Sample position commands at the end of each new interval; observations
    # remain aligned to its beginning. Gripper transitions use sample-and-hold.
    times=np.arange(int(np.ceil(clock[-1]/dt-1e-9)))*dt
    source=np.interp(times,clock,np.arange(len(clock))*dt)
    end_source=np.interp(times+dt,clock,np.arange(len(clock))*dt)
    original=np.arange(len(points))*dt
    commands=np.column_stack([np.interp(end_source,original,points[:,i]) for i in range(11)])
    observed=states.copy();observed[:,2]=np.unwrap(observed[:,2])
    observations=np.column_stack([np.interp(source,np.arange(len(states))*dt,observed[:,i]) for i in range(11)])
    idx=np.minimum(np.searchsorted(clock,times+1e-10,side='right')-1,len(targets)-1)
    commands[:,10]=targets[idx,10]
    observations[:,10]=np.r_[initial[10],commands[:-1,10]]
    return observations,commands,source,dict(original_seconds=len(targets)*dt,
        retimed_seconds=len(commands)*dt,retimed_intervals=int(np.count_nonzero(durations>dt*1.001)),
        base_limits=CARRY_NAVIGATION_LIMITS,arm_speed=CARRY_ARM_SPEED,arm_acceleration=CARRY_ARM_ACCELERATION,
        reason='closed-gripper speed/acceleration limits; no geometric shortcut or physics reset')


def limit_loaded_arm(controller,start,path,durations):
    if not getattr(controller,'holding_loaf',False):return durations
    import mujoco
    from cross_episode_sim.data.action_representations import rotvec
    c=controller;probe=mujoco.MjData(c.model);probe.qpos[:]=c.data.qpos
    ids=[int(c.model.joint(c.profile.namespace+n).qposadr[0]) for n in c.profile.arm_joints]
    site=c.model.site(c.profile.namespace+c.profile.tcp_site).id
    points=np.vstack((start,path));positions=[];rotations=[]
    for q in points:
        probe.qpos[ids]=q;mujoco.mj_kinematics(c.model,probe)
        positions.append(probe.site_xpos[site].copy());rotations.append(probe.site_xmat[site].reshape(3,3).copy())
    angular=np.asarray([rotvec(b@a.T) for a,b in zip(rotations[:-1],rotations[1:])])
    delta=np.column_stack((np.diff(positions,axis=0),angular,np.diff(points,axis=0)))
    groups=[slice(0,3),slice(3,6)]+[slice(i,i+1) for i in range(6,13)]
    result=bounded_durations(delta,durations,groups,[CARRY_ARM_SPEED,CARRY_ARM_ANGULAR_SPEED]+[CARRY_JOINT_SPEED]*7,
                             [CARRY_ARM_ACCELERATION,CARRY_ARM_ANGULAR_ACCELERATION]+[CARRY_JOINT_ACCELERATION]*7)
    c.record(carry_motion_limits=dict(kind='arm',original_seconds=float(np.sum(durations)),
             selected_seconds=float(result.sum()),tcp_speed=CARRY_ARM_SPEED,tcp_acceleration=CARRY_ARM_ACCELERATION,
             reason='retain payload; bounds override compression and per-call time budget'))
    return result
