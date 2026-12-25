"""Empty-hand A* validation on a saved observed map. No map fusion or manipulation."""
import os
CROSS_ROOM_ROBOT_MASK = os.environ.get("SENSOR_CROSS_ROOM_ROBOT_MASK", "0") != "0"
print(f"CROSS_ROOM_ROBOT_MASK={CROSS_ROOM_ROBOT_MASK}", flush=True)
from cross_episode_sim.runtime import artifacts
from cross_episode_sim.recording.deferred import StateVideoRecorder
import argparse,json,time,pickle
from pathlib import Path
import numpy as np,mujoco
from cross_episode_sim.runtime.episode import episode_sensors as OnboardSensorInterface,load_checkpoint
from cross_episode_sim.slam import create_mapper
from cross_episode_sim.navigation.observed_map import ObservedNavigationMap,MapConfig
from cross_episode_sim.navigation.map_continuation import restore_observed_map
from cross_episode_sim.mapping.continuity import load_memory,save_memory
from cross_episode_sim.navigation.fixed_map import freeze_map,map_digest
from cross_episode_sim.navigation.fixed_map import FixedRoomWaypointFollower
from cross_episode_sim.navigation.house_exploration import HouseExplorationConfig
from cross_episode_sim.navigation.shaped_docking import RobotGeometry,ObservedShapeChecker,ShapedDocking
from cross_episode_sim.navigation.observed_undock import ObservedUndock
from cross_episode_sim.navigation.transit_recovery import outside_transit_region,resume_transit
from cross_episode_sim.control.onboard_base import OnboardBaseActuator
from scripts.demo_local_scan import ContactAudit


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--start',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--source-station',default=None);p.add_argument('--room',default='kitchen');p.add_argument('--receptacle',default=None);p.add_argument('--seconds',type=float,default=120);a=p.parse_args()
 memory=load_memory(a.start);goals=[np.asarray(r['position'][:2]) for r in memory['rooms'] if r['label']==a.room]
 if a.receptacle:
  from cross_episode_sim.mapping.furniture import furniture_viewpoints
  goals=furniture_viewpoints(memory,a.receptacle)
 a.output.mkdir(parents=True,exist_ok=False)
 if not goals:
  report=dict(success=False,status='exploration_required',semantic_receptacle=a.receptacle,reason='No confirmed destination in observed semantic memory; no motion executed')
  artifacts.write_text(a.output/'report.json',json.dumps(report,indent=2))
  print(json.dumps(report),flush=True)
  return 1
 m,d=load_checkpoint(a.start)
 base=OnboardBaseActuator(m,d);audit=ContactAudit(m)
 # LinearBot (2026-12-23, set-table step 5): its own collision boxes (two arms + lift, sensor frame) and the exploration's
 # LinearBot settings (footprint, SLAM relocalization limits, commanded-motion bridge). Franka keeps RobotGeometry.
 linearbot=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'robot_0/lift_joint')>=0
 if linearbot:
  from cross_episode_sim.linearbot.sensor_geometry import LinearBotGeometry
  geometry=LinearBotGeometry(m,d)
 else:geometry=RobotGeometry(m)
 cfg=MapConfig(**json.loads(artifacts.read_text(a.start/'summary.json'))['config']);grid=ObservedNavigationMap(cfg)
 support=restore_observed_map(grid,a.start);digest=freeze_map(grid);slam=create_mapper(fuse_dense=False)
 posture=tuple(base.controller.robot_view.get_move_group('arm').joint_pos)
 explored=None
 if linearbot:
  slam.max_relocalization_offset=.5;slam.relocalization_offset_per_meter=0.;slam.bridge_yaw_from_command=True   # as demo_semantic_navigation
  slam.bridge_translation_from_command=True   # bridged steps: issued translation too (set-table t12 carry, tree 122)
  # drift carried across calls (11 deg by the third transit): re-align to the frozen observed map while driving. This
  # corrects the estimated pose only; the route and obstacles stay the frozen map's (no live-depth veto).
  from cross_episode_sim.runtime.episode import current_runtime as _live
  if _live() is None:
   from cross_episode_sim.navigation.frozen_map_localization import MapCorrectedTracker,exploration_points
   explored=exploration_points(a.start);slam=MapCorrectedTracker(slam,explored,lambda:create_mapper(fuse_dense=False))
  # the LinearBot oracle's default sim base speeds (linearbot/house.py, user 2026-12-23): 0.52 m/s, 0.75 rad/s empty;
  # holding (the pick's held.pkl beside the start state) 0.30 / 0.45, a rim pinch 0.22 / 0.25
  held_=pickle.load(open(a.start/'held.pkl','rb')) if (a.start/'held.pkl').exists() else None
  if (a.start/'held_other.pkl').exists() and pickle.load(open(a.start/'held_other.pkl','rb')).get('source')=='rim':held_=dict(held_,source='rim')   # one in each hand: the slower rule
  sp_,yw_=((.22,float(__import__('os').environ.get('LB_HELD_YAW', .10))) if held_.get('source')=='rim' else (.30,.45)) if held_ else (.52,.75)
  config=HouseExplorationConfig(max_seconds=a.seconds,arm_posture=posture,speed=sp_,yaw_speed=yw_,footprint_radius=.56,center_clearance=.52,leave_depth_margin=True,scan_reanchor_after_loss=True,scan_radius=.55,scan_height=2.1,scan_blank_arc_losses=2,travel_blank_heading_losses=2,route_rechecks=3,skip_blocked_scans=True)
 else:config=HouseExplorationConfig(max_seconds=a.seconds,arm_posture=posture)
 policy=FixedRoomWaypointFollower(grid,config)
 if linearbot:policy.prefer_clearance_spare=.35   # see FixedRoomWaypointFollower._plan
 policy.set_destinations(goals)
 from cross_episode_sim.navigation.route_memory import episode_routes,record_transit
 policy.route_memory=episode_routes();policy.route_destination=a.receptacle or a.room
 policy.route_anchor=getattr(slam,'anchor',np.eye(4))
 tracking=None;checker=None;packet=None;guard_detail=None
 class DepartureDock(ShapedDocking):
  def make_checker(self,pose,q):
   return checker
 # LinearBot's base is longer than the Franka's: parked at a counter it needs ~0.45 m straight back to be clear of the
 # padded counter front (soup-station t12: 9 points left at the 0.35 m limit)
 undock_options=dict(escape_limit=.6,sideways_escape=True) if linearbot else {}
 departure=DepartureDock(grid,geometry);undock=None;departure_checked=False
 from cross_episode_sim.navigation.recorded_departure import recorded_fallback
 from cross_episode_sim.runtime.episode import current_runtime
 guided=bool(getattr(current_runtime(),'qwen_docking',False))
 from cross_episode_sim.control.execution_monitor import PlannedMotionMonitor
 execution_monitor=PlannedMotionMonitor()
 def execution_guard(forward,yaw,dt):
  nonlocal guard_detail
  ok=execution_monitor.check(packet,tracking,float(d.time),forward,yaw)
  guard_detail=execution_monitor.detail
  return ok
 base.motion_guard=execution_guard
 # OnboardBaseActuator stores the callback under motion_guard.
 arrived_near=False;status='budget_exhausted';start=d.time;wall=time.monotonic();located=None
 from cross_episode_sim.navigation.fixed_map import SeenObstacles
 seen=SeenObstacles(grid)
 # The set-table recipe keeps its qualified labelling; Qwen planners use the map.
 from cross_episode_sim.runtime.episode import current_runtime as _runtime
 from_map=getattr(_runtime(),'planner_mode','recipe')!='recipe' or os.environ.get('TRANSIT_ROOM_FROM_MAP')=='1'
 from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET
 def bridge_record(prev):
  # LinearBot (2026-12-23, soup-station t6): bound bridged SLAM steps by what the base setpoint actually did this
  # control step, not the raw command. On a stop the actuator snaps its setpoint back to the encoders and drops the
  # unexecuted lead (up to .08 rad); the raw commands still counted it, and the heading drifted +10.5 deg over one
  # transit (0.6 m position error at the next counter dock, every departure from it refused).
  dT=np.asarray(base.target,float)-prev;h=prev[2]-LINEARBOT_FRONT_YAW_OFFSET;dt_=.02
  slam.record_control((dT[0]*np.cos(h)+dT[1]*np.sin(h))/dt_,((dT[2]+np.pi)%(2*np.pi)-np.pi)/dt_,dt_,(-dT[0]*np.sin(h)+dT[1]*np.cos(h))/dt_)
 with OnboardSensorInterface(m,d) as sensors,StateVideoRecorder(m,d,a.output/'state_recording') as recording,(a.output/'progress.jsonl').open('w',buffering=1) as log:
  lost_at=None;last_yaw=0.;LOST_TURN_BACK_S=1.5
  def turn_back_step(w):
   # the execution monitor needs an accepted pose to measure progress; while lost, allow only this slow in-place
   # reversal of the turn just made (no translation), physical collisions and the contact audit unchanged
   g=base.motion_guard;base.motion_guard=lambda f,y,t:f==0. and abs(y)<=.3+1e-9
   prev=np.asarray(base.target,float).copy()
   try:base.step(0.,w,diagnostic_observer=audit.observe)
   finally:base.motion_guard=g
   if linearbot and current_runtime() is None:bridge_record(prev)
  for tick in range(round(a.seconds*50)):
   if lost_at is not None and tick%5:
    # LinearBot: localization lost -- turning back toward the last accepted view until the next SLAM update
    try:turn_back_step(turn_back)
    except RuntimeError as exc:status='live_collision_stop';guard_detail=str(exc);break
    continue
   if tick%5==0:
    packet=sensors.capture(include_robot_mask=CROSS_ROOM_ROBOT_MASK);tracking=slam.update(packet.cameras['navigation'],packet.timestamp)
    if not tracking.accepted:
     # LinearBot (2026-12-23, set-table t4): one rejected SLAM update mid-turn ended the call. Stop travelling and turn
     # back slowly the way it came (toward the last accepted view) for up to LOST_TURN_BACK_S; resume when SLAM accepts.
     if not linearbot:status='localization_lost';break
     if lost_at is None:
      lost_at=float(d.time);turn_back=-.3*(np.sign(last_yaw) if abs(last_yaw)>1e-3 else 1.)
      policy.events.append(dict(event='localization_lost_turn_back',time=lost_at,turn_back=turn_back));print(json.dumps(policy.events[-1]),flush=True)
     if float(d.time)-lost_at>LOST_TURN_BACK_S:status='localization_lost';break
     try:turn_back_step(turn_back)
     except RuntimeError as exc:status='live_collision_stop';guard_detail=str(exc);break
     continue
    if lost_at is not None:
     policy.events.append(dict(event='localization_recovered',time=float(d.time),after_s=round(float(d.time)-lost_at,2)));print(json.dumps(policy.events[-1]),flush=True)
     lost_at=None
    T=tracking.T_map_base;pose=np.r_[T[:2,3],np.arctan2(T[1,0],T[0,0])]
    if tick==0 and from_map:
     # Qwen planners: where the robot is, from its own map (station_locator.py).
     # The route start label and the already-there check use this, not a guess.
     from cross_episode_sim.navigation.station_locator import current_station
     located,where=current_station(policy,pose[:2],memory)
     policy.events.append(dict(event='current_station_from_map',**where));print(json.dumps(policy.events[-1]),flush=True)
     if located is not None and located==(a.receptacle or a.room):
      status='already_in_destination_room';break
    if linearbot and tick%25==0:seen.add(packet,tracking,pose)   # recorded for the NEXT call's map; no veto here
    if checker is None:
     checker=ObservedShapeChecker(grid,geometry.boxes(packet.arm.position),pose,support_poses=support+[pose])
    else:
     checker.boxes=geometry.boxes(packet.arm.position);checker.remember_support(pose)
    recording.record_map(grid,tracking,'transit')
   if not departure_checked:
    departure_free=policy.departure_region(packet,tracking)
    if not departure_free[policy.cell(pose[:2])]:undock=ObservedUndock(departure,**undock_options)
    departure_checked=True
   elif linearbot and undock is None and tick%5==0 and policy.goal is not None and np.linalg.norm(policy.goal-pose[:2])<.25 and outside_transit_region(policy,tracking):
    # at the destination already, a few cm inside the planning margin: a recovery route has nothing left to reach
    policy.events.append(dict(event='arrived_inside_margin',time=float(d.time),position=pose[:2].tolist(),goal=np.asarray(policy.goal).tolist()))
    print(json.dumps(policy.events[-1]),flush=True);arrived_near=True
   elif undock is None and tick%5==0 and outside_transit_region(policy,tracking):
    # Tracking/control error can leave the inflated center corridor without
    # physical contact. Reuse the same shape-checked undock as at departure;
    # do not erase obstacles or classify this as a missing room connection.
    departure_free=policy.departure_region(packet,tracking)
    undock=ObservedUndock(departure,**undock_options)
    policy.events.append(dict(event='recover_transit_region',time=float(d.time),position=pose[:2].tolist()))
    print(json.dumps(policy.events[-1]),flush=True)
   if undock is not None:
    cmd=undock.step(packet,tracking,departure_free,float(d.time))
    # Qwen docks check only the base footprint, so the full-shape undock can
    # find its own start pose blocked. Leave as the loaded carry does.
    fallback=recorded_fallback(undock,grid) if guided else None
    if fallback is not None:undock=fallback;cmd=undock.step(packet,tracking,departure_free,float(d.time))
    if undock.error:status=undock.error;guard_detail=checker.detail;break
    if cmd['status']=='undock_complete':
     undock=None;resume_transit(policy,tracking,float(d.time))
     cmd=policy._stop('departure_complete')
   elif arrived_near:cmd=dict(status='arrived_frontier',forward=0.,yaw=0.)
   else:cmd=policy.step(packet,tracking,float(d.time))
   if tick%5==0:
    row=dict(time=float(d.time-start),**cmd);log.write(json.dumps(row)+'\n')
    if tick%50==0:print(json.dumps(row),flush=True)
   last_yaw=float(cmd['yaw'])
   prev=np.asarray(base.target,float).copy()
   side=dict(lateral=cmd['lateral'],planar_motion_guard=lambda f,l,w,t:execution_guard(float(np.hypot(f,l)),w,t)) if cmd.get('lateral') else {}
   try:base.step(cmd['forward'],cmd['yaw'],diagnostic_observer=audit.observe,**side)
   except RuntimeError as exc:status='live_collision_stop';guard_detail=str(exc);break
   if linearbot and current_runtime() is None:bridge_record(prev)
   if cmd['status'] in {'arrived_frontier','known_destination_reached'}:
    status='known_room_waypoint_reached'
    for _ in range(50):
     if base.stationary():break
     base.step(0.,0.,diagnostic_observer=audit.observe)
    else:status='stop_not_settled'
    final=sensors.capture(include_robot_mask=CROSS_ROOM_ROBOT_MASK)
    if final.timestamp>slam.last_timestamp:
     tracking=slam.update(final.cameras['navigation'],final.timestamp)
     if not tracking.accepted:status='localization_lost'
    break
   if policy.terminal:status=policy.terminal;break
 # Start label: the station the map says the robot started at. Not at any
 # station (a third room, a hallway): no label, so the route is not recorded.
 record_transit(slam,located if from_map else (a.source_station if a.source_station is not None else ('dining table' if (a.receptacle or a.room)=='kitchen' else 'kitchen')),a.receptacle or a.room,status=='known_room_waypoint_reached' and map_digest(grid)==digest)
 unchanged=map_digest(grid)==digest
 cp=a.output/'private_checkpoint';cp.mkdir()
 artifacts.save_model(m,str(cp/'model.mjb'),None);spec=mujoco.mjtState.mjSTATE_INTEGRATION
 state=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,state,spec);artifacts.save_array(cp/'state.npy',state)
 report=dict(transit_obstacles='frozen_observed_map',live_depth_veto=False,robot_mask_enabled=CROSS_ROOM_ROBOT_MASK,route_events=policy.events,semantic_receptacle=a.receptacle,departure_events=departure.events,plans=policy.plans,scans=policy.scans,success=status in ('known_room_waypoint_reached','already_in_destination_room') and unchanged,status=status,fixed_map_unchanged=unchanged,initial_map_sha256=digest,final_map_sha256=map_digest(grid),wall_seconds=time.monotonic()-wall,simulated_seconds=float(d.time-start),guard_detail=guard_detail,contact_events=list(audit.events.values()),scope='empty-hand fixed-map transit via success graph or A*')
 if linearbot:
  # User decision 2026-12-23 (option 1): obstacles this transit observed with its own cameras are added to the saved
  # map for the next skill call (an open door leaf missing from the exploration map was hit twice). The transit
  # itself still planned and drove on the frozen map only (no live veto).
  report['map_carry_forward']=seen.apply(explored);report['saved_map_sha256']=map_digest(grid)
 grid.save(a.output);slam.save(a.output/'slam');save_memory(a.output,memory)
 if explored is not None:np.save(a.output/'localization_points.npy',explored)
 artifacts.write_text(a.output/'report.json',json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 return 0 if report['success'] else 1

if __name__=='__main__':raise SystemExit(main())
