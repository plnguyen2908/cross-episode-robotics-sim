"""Length-aware live retiming; duration targets never override motion bounds."""
import numpy as np

# demo100 v3 2026-12-16 (user): the Franka base uses the TidyBot++ base_controller.py defaults: max_vel
# (0.5 m/s, 0.5 m/s, 1.57 rad/s), max_accel (0.25 m/s^2, 0.25 m/s^2, 0.79 rad/s^2). These replace the old
# simulation limits (navigation 2.8 m/s, 4.2 rad/s, 5.5 m/s^2, 16 rad/s^2; fixture 1.2, 1.8, 0.8, 3).
# User 2026-12-23: simulation keeps the old (faster) simulation limits by default -- on the real robot the velocity
# is set there and time is measured later. CES_REAL_ROBOT_LIMITS=1 restores the TidyBot++ limits above.
import os
REAL_ROBOT_LIMITS = os.environ.get('CES_REAL_ROBOT_LIMITS', '0') == '1'
BASE_LIMITS = dict(linear_speed=.5, yaw_speed=1.57,
                   linear_acceleration=.25, yaw_acceleration=.79)
if REAL_ROBOT_LIMITS:
    NAVIGATION_LIMITS = dict(BASE_LIMITS)
    FIXTURE_NAVIGATION_LIMITS = dict(BASE_LIMITS)
else:   # simulation command limits, not a specification for real robot hardware
    NAVIGATION_LIMITS = dict(linear_speed=2.8, yaw_speed=4.2, linear_acceleration=5.5, yaw_acceleration=16.)
    FIXTURE_NAVIGATION_LIMITS = dict(linear_speed=1.2, yaw_speed=1.8, linear_acceleration=.8, yaw_acceleration=3.)

def remaining_seconds(c, reserve=0.):
    start = getattr(c, '_atomic_motion_start', None)
    if start is None:
        start = float(c.data.time)
    return max(1., 15. - (float(c.data.time)-start) - reserve)


def route_durations(segments, budget, *, limits=None):
    """Retain geometry and reverse timing; bound sampled XY/yaw derivatives."""
    limits = NAVIGATION_LIMITS if limits is None else limits
    durations = np.array([s.duration for s in segments], dtype=float)
    floors = durations.copy()
    for i, s in enumerate(segments):
        if s.kind == 'reverse':
            continue
        u = np.linspace(0., 1., 501)
        poses = np.array([s.pose(x) for x in u])
        poses[:,2] = np.unwrap(poses[:,2])
        velocity = np.diff(poses, axis=0)/(s.duration/500)
        acceleration = np.diff(velocity, axis=0)/(s.duration/500)
        # Explicit simulator controller limits. Native swept checks still use
        # the unchanged geometry; executed tracking/contact checks remain on.
        ratio = max(np.linalg.norm(velocity[:,:2],axis=1).max()/limits['linear_speed'],
                    np.abs(velocity[:,2]).max()/limits['yaw_speed'],
                    np.sqrt(np.linalg.norm(acceleration[:,:2],axis=1).max()/limits['linear_acceleration']),
                    np.sqrt(np.abs(acceleration[:,2]).max()/limits['yaw_acceleration']))
        # Geometry-derived limits, not a fixed compression ceiling. Long
        # trajectories can compress more while short motions stay unchanged.
        floors[i] = s.duration*ratio*1.05
    # Allocate only the slack above each physical floor. Scaling all original
    # durations and then clamping individually can overspend the requested
    # budget even when the sum of the physical floors fits it.
    slack = np.maximum(durations,floors)-floors
    fraction = np.clip((budget-floors.sum())/max(1e-9, slack.sum()), 0., 1.)
    chosen = floors+fraction*slack
    return chosen, floors


def hinge_contact_speed(c, target, default):
    """Budget the remaining measured handle/panel arc, including release reserve."""
    if getattr(c, '_atomic_motion_start', None) is None:
        return default
    radius = np.linalg.norm(c.tcp()[:2,3]-c.data.xanchor[c.door_joint][:2])
    length = radius*abs(target-c.angle())
    return min(.24, max(default, 1.5*length/remaining_seconds(c, reserve=3.)))
