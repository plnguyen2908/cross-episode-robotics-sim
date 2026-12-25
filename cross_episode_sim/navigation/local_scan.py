"""Bounded active perception from onboard RGB-D, SLAM and arm encoders.

No A*, translation, simulator access, or assumed free disk. Bootstrap scanning
requires a parked robot with room to rotate. A forward RGB-D camera cannot prove
rear clearance before the first turn: the depth guard is not a safety certificate.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ScanConfig:
    yaw_speed: float = .5
    yaw_acceleration: float = .8
    max_seconds: float = 30.
    sensor_timeout: float = .2
    radius: float = .45
    margin: float = .06
    height: float = 1.85
    sectors: int = 24
    min_valid_fraction: float = .12
    stowed_arm: tuple = (0.,0.,0.,-.2,0.,.6,0.)
    # Off by default. On: the first accepted pose after lost tracking (a verified keyframe relocalization; bridges
    # do not run while lost) re-anchors the heading instead of ending the scan as a pose jump. A correction (< 1 rad)
    # counts as swept (a backward one lengthens the turn); one in the turning direction marks its arc as seen (the
    # camera did sweep it; the estimate lagged). Larger corrections only re-anchor. LinearBot: a frame-to-frame bridge
    # facing a blank wall under-counted an in-place turn by 17 deg; relocalization then put it right (true -170.3,
    # relocalized -169.1) and the 0.25 rad rule ended exploration (e4_st29, 2026-12-21).
    reanchor_after_loss: bool = False
    # Off (0) by default. With re-anchoring: after this many losses at the same heading (within 15 deg) the scan
    # completes with that arc left blank. Recovery turns back to stored keyframes (the only views it can relocalize
    # on), so a scan cannot turn through a featureless wall: e7_st29 lost tracking 8 times at one heading and spent
    # the whole run's recovery budget there. A bare wall has nothing to map; exploration travels on.
    blank_arc_losses: int = 0

    def __post_init__(self):
        if self.sectors < 8 or any(not np.isfinite(x) or x <= 0 for x in
            (self.yaw_speed,self.yaw_acceleration,self.max_seconds,self.sensor_timeout,self.radius,self.margin,self.height)):
            raise ValueError('Invalid scan parameters')
        if not 0<self.min_valid_fraction<=1 or len(self.stowed_arm) not in (6,7) or not np.isfinite(self.stowed_arm).all():raise ValueError('Invalid scan sensing/posture configuration')


@dataclass(frozen=True)
class ScanDecision:
    status: str
    yaw_rps: float = 0.
    complete: bool = False
    observed_sectors: int = 0
    swept_angle: float = 0.
    nearest_obstacle_m: float | None = None


def turn_envelope(c, config):
    """Depth guard for a turn in place: (blocking reason or None, nearest radius, nearest base-frame point).

    Needs no pose estimate, so it also serves before the tracker has a map.
    """
    z=c.depth_m
    valid=c.valid_depth & np.isfinite(z) & (z>0)
    if c.robot_mask is not None:valid &= ~c.robot_mask
    if valid.mean()<config.min_valid_fraction: return 'insufficient_depth',None,None
    # Dense near-field guard; no floor, scene labels or object coordinates.
    v,u=np.where(valid); depth=z[v,u]
    p=np.column_stack(((u-c.K[0,2])*depth/c.K[0,0],(v-c.K[1,2])*depth/c.K[1,1],depth))
    T=c.T_base_optical; p=p@T[:3,:3].T+T[:3,3]
    p=p[(p[:,2]>.05)&(p[:,2]<config.height)]
    if c.robot_mask is None and getattr(c,'robot_bounds_base',()):
        from cross_episode_sim.sensors.onboard import without_robot_points
        # Only points capable of triggering this guard need self-filtering.
        near=np.linalg.norm(p[:,:2],axis=1)<config.radius+config.margin
        p=np.concatenate([p[~near],without_robot_points(p[near],c)])
    radial=np.linalg.norm(p[:,:2],axis=1)
    nearest=float(radial.min()) if len(radial) else None
    point=p[int(radial.argmin())].tolist() if len(radial) else None
    blocked=len(radial) and (radial < config.radius+config.margin).any()
    return ('obstacle_near_scan_envelope' if blocked else None),nearest,point


class LocalScanSkill:
    """Scan once, stop on stale/lost sensing, and report angular coverage.

    Successful completion means a near-full physical rotation with accepted
    visual tracking in every heading sector, not explored rooms or clear travel.
    Rejected tracking does not accumulate angle. Requires measured stowed arm.
    Call step at 50 Hz and update packet/tracking at least 10 Hz.
    """
    def __init__(self, config=ScanConfig()):
        self.config=config; self.started=None; self.last_time=None
        self.last_observation=None; self.previous_yaw=None; self.initial_yaw=None
        self.swept=0.; self.velocity=0.; self.seen=set(); self.terminal=None
        self.nearest=None; self.nearest_point=None; self.lost_since_observation=False; self.reanchors=0
        self.last_observed_at=None; self.loss_yaws=[]; self.blank_arc=None

    def _result(self,status,complete=False):
        if status!='scanning': self.velocity=0.
        return ScanDecision(status,self.velocity,complete,len(self.seen),self.swept,self.nearest)

    def _observe(self,packet,tracking):
        reason,nearest,point=turn_envelope(packet.cameras['navigation'],self.config)
        if reason=='insufficient_depth': return reason
        self.nearest=nearest; self.nearest_point=point
        if reason: return reason
        pose=np.asarray(tracking.T_map_base)
        if pose.shape!=(4,4) or not np.isfinite(pose).all():return 'invalid_pose'
        yaw=math.atan2(pose[1,0],pose[0,0])
        # Lost tracking is often handled outside the scan (the explorer's recovery look), so the scan is not stepped
        # while lost: a gap since its last observation or a relocalized status also marks re-acquisition (e5_st29).
        regained=self.lost_since_observation or getattr(tracking,'status',None)=='relocalized' or (
            self.last_observed_at is not None and packet.timestamp-self.last_observed_at>.3)
        self.last_observed_at=packet.timestamp
        if self.previous_yaw is not None and self.config.reanchor_after_loss and regained and self.config.blank_arc_losses:
            lost_at=self.previous_yaw
            same=[a for a in self.loss_yaws if abs(math.atan2(math.sin(a-lost_at),math.cos(a-lost_at)))<math.radians(15)]
            self.loss_yaws.append(lost_at)
            if len(same)+1>=self.config.blank_arc_losses:
                self.blank_arc=dict(heading=lost_at,losses=len(same)+1,swept=self.swept,sectors=len(self.seen))
                return 'scan_blank_arc'
        if self.previous_yaw is not None and self.config.reanchor_after_loss and regained:
            delta=math.atan2(math.sin(yaw-self.previous_yaw),math.cos(yaw-self.previous_yaw))
            if abs(delta)<1.:
                if self.swept*delta>0:
                    # the camera did sweep this arc (accepted bridge frames); only the estimate lagged
                    start=(self.previous_yaw-self.initial_yaw)%(2*math.pi)
                    for f in np.linspace(0.,1.,int(abs(delta)/(2*math.pi)*self.config.sectors)+2):
                        self.seen.add(int(((start+f*delta)%(2*math.pi))/(2*math.pi)*self.config.sectors)%self.config.sectors)
                self.swept+=delta   # backward: the estimate had run ahead; the turn continues by that much
            self.previous_yaw=yaw;self.reanchors+=1
        self.lost_since_observation=False
        if self.previous_yaw is not None:
            delta=math.atan2(math.sin(yaw-self.previous_yaw),math.cos(yaw-self.previous_yaw))
            if abs(delta)>.25: return 'pose_jump'
            self.swept += delta
        else:self.initial_yaw=yaw
        self.previous_yaw=yaw
        phase=(yaw-self.initial_yaw)%(2*math.pi)
        self.seen.add(int(phase/(2*math.pi)*self.config.sectors)%self.config.sectors)
        return None

    def step(self,packet,tracking,now):
        now=float(now)
        if not np.isfinite(now) or (self.last_time is not None and now<=self.last_time): raise ValueError('Control time must increase')
        dt=.02 if self.last_time is None else now-self.last_time; self.last_time=now
        if self.started is None:self.started=now
        if self.terminal:return self._result(self.terminal,self.terminal=='scan_complete')
        if now-self.started>=self.config.max_seconds:
            self.terminal='scan_budget_exhausted';return self._result(self.terminal)
        if not np.allclose(packet.arm.position,self.config.stowed_arm,atol=.05):return self._result('arm_not_stowed')
        if not tracking.accepted:
            self.lost_since_observation=True;return self._result('tracking_lost')
        if abs(packet.timestamp-tracking.timestamp)>1e-6:return self._result('unsynchronized_observation')
        if not 0<=now-packet.timestamp<=self.config.sensor_timeout:return self._result('stale_observation')
        if packet.timestamp!=self.last_observation:
            self.last_observation=packet.timestamp
            reason=self._observe(packet,tracking)
            if reason=='scan_blank_arc':
                self.terminal='scan_complete';return self._result(self.terminal,True)
            if reason:
                self.terminal=reason;return self._result(reason)
        remaining=2*math.pi-self.swept
        if remaining<=.06 and len(self.seen)==self.config.sectors:
            self.terminal='scan_complete';return self._result(self.terminal,True)
        desired=min(self.config.yaw_speed,math.sqrt(2*self.config.yaw_acceleration*max(0.,remaining)))
        self.velocity+=float(np.clip(desired-self.velocity,-self.config.yaw_acceleration*dt,self.config.yaw_acceleration*dt))
        return self._result('scanning')
