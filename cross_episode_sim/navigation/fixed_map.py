"""Frozen-map transit: plan against observed geometry, without a live-depth veto."""
import hashlib
import numpy as np
from .semantic_navigation import SemanticNavigator, TargetFollower


def map_digest(grid):
    h=hashlib.sha256()
    for value in (grid.origin,grid.floor_views,grid.evidence):
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def freeze_map(grid):
    ij=np.argwhere(grid.evidence>=2)
    grid.fixed_obstacle_points=np.column_stack((
        grid.origin[0]+(ij[:,1]+.5)*grid.config.resolution,
        grid.origin[1]+(ij[:,0]+.5)*grid.config.resolution,
        grid.config.min_obstacle_height+(ij[:,2]+.5)*grid.config.height_resolution))
    for value in (grid.origin,grid.floor_views,grid.evidence,grid.fixed_obstacle_points):
        value.setflags(write=False)
    return map_digest(grid)


def live_obstacle_points(packet,tracking,stride=4):
    """Current depth endpoints only. No fusion, ray carving or persistent map."""
    if not tracking.accepted:raise ValueError('Live collision guard requires localization')
    points=[]
    for camera in packet.cameras.values():
        v,u=np.mgrid[0:camera.depth_m.shape[0]:stride,0:camera.depth_m.shape[1]:stride]
        z=camera.depth_m[::stride,::stride]
        valid=camera.valid_depth[::stride,::stride]&np.isfinite(z)&(z>0)&(z<3.)
        if camera.robot_mask is not None:valid &= ~camera.robot_mask[::stride,::stride]
        z=z[valid];u=u[valid];v=v[valid];K=camera.K
        p=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))
        p=p@camera.T_base_optical[:3,:3].T+camera.T_base_optical[:3,3]
        from cross_episode_sim.sensors.onboard import without_robot_points
        p=without_robot_points(p,camera)
        p=p[(p[:,2]>.05)&(p[:,2]<2.)&(np.linalg.norm(p[:,:2],axis=1)<2.)]
        T=tracking.T_map_base;points.append(p@T[:3,:3].T+T[:3,3])
    return np.concatenate(points) if points else np.empty((0,3))


class FrozenMapDepthPolicy:
    """Depth remains available to localization, not a second transit veto.

    A* and the route follower retain the frozen map's inflated obstacles and
    braking corridor. Fresh target geometry belongs to the local docking skill.
    """
    def _depth(self, camera):
        self.near_points = np.empty((0, 3))


class FixedTargetFollower(FrozenMapDepthPolicy, TargetFollower):
    pass


class FixedMapNavigator(SemanticNavigator):
    """Travel to an already confirmed destination; no search/confirmation dwell.

    Arrival is to a remembered stand-off, not fresh perception or manipulation
    success. The following local observation/docking stage verifies the target.
    """
    def __init__(self,grid,targets,config,preferred_distance=1.1,destination='dining table'):
        if not targets:raise ValueError('Fixed-map navigation requires an observed destination')
        super().__init__(grid,None,destination,config=config,preferred_distance=preferred_distance)
        self.destination=destination
        self.follower=FixedTargetFollower(grid,config,preferred_distance)
        self.targets.targets=targets
        self.allow_exploration=False
        self.cached_transit=None;self.cache_attempted=False;self.route_events=[]
        self.route_config=config

    def prepare_transit(self,tracking,now):
        """Bind departure and routing to the same observed station costmap.

        Keep station endpoints even when a sampled cached route needs A* repair.
        A rejected cached polyline does not erase the previously visited station.
        """
        if getattr(self,'cache_attempted',True) or not tracking.accepted:
            return
        self.cache_attempted=True
        from .route_memory import episode_routes
        from cross_episode_sim.runtime.episode import current_runtime
        memory=episode_routes();runtime=current_runtime()
        if memory is None or runtime is None or runtime.mapper is None:
            return
        stations=memory.stations.get(self.destination,[])
        if not stations:
            return
        anchor=runtime.mapper.last_result.T_map_base @ np.linalg.inv(tracking.T_map_base)
        inverse=np.linalg.inv(anchor)
        follower=FixedRoomWaypointFollower(self.grid,self.route_config)
        follower.set_destinations([(inverse @ row['pose'])[:2,3] for row in stations])
        follower.route_memory=memory;follower.route_destination=self.destination
        follower.route_anchor=anchor
        follower.layers(tracking.T_map_base[:2,3])
        follower.events.append(dict(event='observed_station_transit',
            destination=self.destination,endpoints=len(stations)))
        self.cached_transit=follower
        self.route_events=list(follower.events)

    def departure_region(self,tracking,now):
        self.prepare_transit(tracking,now)
        follower=self.cached_transit or self.follower
        follower.layers(tracking.T_map_base[:2,3])
        if hasattr(follower,'destination_component'):
            return follower.destination_component()
        return follower.free.copy()

    def observe(self,packet,tracking):
        # Do not rerun a detector or VLM while following the known route.
        return

    def step(self,packet,tracking,now):
        # Arrival remains terminal while the base physically settles. The
        # underlying frontier follower switches to scan on arrival; calling
        # it again would overwrite successful fixed-map transit with a scan error.
        if self.terminal:
            return self.follower._stop(self.terminal)
        self.prepare_transit(tracking,now)
        if getattr(self,'cached_transit',None) is not None:
            command=self.cached_transit.step(packet,tracking,now)
            self.route_events=list(self.cached_transit.events)
            if command['status']=='arrived_frontier':
                self.terminal='known_destination_reached'
                return self.follower._stop(self.terminal)
            if self.cached_transit.terminal:
                self.terminal=self.cached_transit.terminal
            return command
        command=super().step(packet,tracking,now)
        if command['status']=='at_target_standoff':
            self.terminal='known_destination_reached'
            return self.follower._stop(self.terminal)
        if command['status']=='redock_needs_observation':
            self.terminal='known_route_unavailable'
            return self.follower._stop(self.terminal)
        return command

from .hybrid_navigation import RoomWaypointFollower
from .semantic_navigation import astar_observed


class FixedRoomWaypointFollower(FrozenMapDepthPolicy, RoomWaypointFollower):
    """Choose a reachable stand-off near a visually labeled room observation.

    A room label denotes a region, not a required exact parking pose. This is
    waypoint arrival; a later task-specific observation verifies local targets.
    """
    def step(self,packet,tracking,now):
        result=super().step(packet,tracking,now)
        if (getattr(self,'following_cached_route',False) and
                result['status'] in {'local_clearance_stop','waypoint_route_changed','stalled_replan'}):
            # A sampled successful route can graze a raster corner. Reusing
            # precisely the same tiny segments at every tick cannot repair
            # that tracking failure. Replan on the unchanged map instead.
            self.cached_route_needs_repair=True;self.following_cached_route=False
            self.path=[];self.detour_turn_in_place=True
            self.events.append(dict(event='cached_route_local_repair',reason=result['status']))
        return result

    def layers(self, xy):
        # Previously occupied base footprints remain measured support, including
        # floor hidden directly under the robot. Never override obstacle cells.
        if not getattr(self, '_inherited_support_loaded', False):
            self._sync_support()
            resolution=self.grid.config.resolution
            radius=self.config.ego_support_radius
            for pose in getattr(self.grid,'inherited_support_poses',[]):
                row,col=self.cell(pose[:2]);r=int(np.ceil(radius/resolution))+1
                r0,r1=max(0,row-r),min(self.support.shape[0],row+r+1)
                c0,c1=max(0,col-r),min(self.support.shape[1],col+r+1)
                yy,xx=np.mgrid[r0:r1,c0:c1]
                points=self.grid.origin+(np.stack((xx,yy),-1)+.5)*resolution
                self.support[r0:r1,c0:c1] |= np.linalg.norm(points-pose[:2],axis=-1)<radius
            self._inherited_support_loaded=True
        out=super().layers(xy)
        margin=getattr(self,'prefer_clearance_margin',0.)
        if margin>0 and not getattr(self,'_clearance_margin_done',False):
            self._clearance_margin_done=True;self._prefer_wide(out[0],xy,margin)
        return out

    def _prefer_wide(self,distance,xy,margin):
        """LinearBot (2026-12-23): keep `margin` more clearance than the minimum where a route still exists.

        Shortest routes and their line-of-sight shortcuts ride the minimum clearance, so pose drift of ~0.2 m after
        a carry (blank-wall odometry bridges) put the mast crossbar on a door frame. The map and obstacles are
        unchanged; near the start and the destinations the normal clearance still applies. Without a wide route
        the normal free space is kept.
        """
        from scipy.ndimage import label
        free=self.free;res=self.grid.config.resolution
        rr,cc=np.indices(free.shape);pts=self.grid.origin+(np.stack((cc,rr),-1)+.5)*res
        start=np.linalg.norm(pts-np.asarray(xy,float)[:2],axis=-1)<=.8
        goals=[np.asarray(g,float)[:2] for g in self.destinations]
        memory=getattr(self,'route_memory',None)
        if memory is not None:
            goals+=[np.asarray(points[-1],float)[:2] for points,_ in memory.candidates(self.route_destination,self.route_anchor)]
        end=np.zeros(free.shape,bool)
        for g in goals:end|=np.linalg.norm(pts-g,axis=-1)<=1.
        candidate=(free&(distance>self.config.center_clearance+margin))|(free&(start|end))
        components,_=label(candidate)
        linked=set(np.unique(components[candidate&start]).tolist())&set(np.unique(components[candidate&end]).tolist())-{0}
        if linked:
            self.free=candidate
            self.events.append(dict(event='clearance_margin_applied',margin_m=margin))
        else:
            self.events.append(dict(event='clearance_margin_unavailable',margin_m=margin))

    def _search_free(self,xy):
        # Allow only the robot's current raster cell as an A* entry. Every
        # returned segment is still checked against actual geometry below.
        free=self.free;row,col=self.cell(xy)
        if (0<=row<free.shape[0] and 0<=col<free.shape[1]
                and not free[row,col] and self._line_free(xy,xy)):
            free=free.copy();free[row,col]=True
        return free

    def departure_region(self, packet, tracking):
        """Choose departure clearance from the frozen observed costmap."""
        self.layers(tracking.T_map_base[:2,3])
        return self.destination_component().copy()

    def destination_component(self):
        """Free cells connected to an accepted station/remembered route endpoint."""
        from scipy.ndimage import label
        components, _ = label(self.free)  # conservative four-connected regions
        goals = list(self.destinations)
        memory = getattr(self, 'route_memory', None)
        if memory is not None:
            goals += [points[-1] for points, _ in memory.candidates(self.route_destination, self.route_anchor)]
        nodes = np.argwhere(self.free)
        valid = set()
        if len(nodes):
            points = self.world(nodes)
            for goal in goals:
                near = np.flatnonzero(np.linalg.norm(points-goal, axis=1) <= 1.)
                for i in near:
                    valid.add(int(components[tuple(nodes[i])]))
        return self.free & np.isin(components, list(valid))

    def _cached_route(self, xy, now):
        if getattr(self,'cached_route_needs_repair',False):return False
        memory = getattr(self, 'route_memory', None)
        if memory is None:
            return False
        def connector(start, goal):
            cells=[self.cell(start),self.cell(goal)]
            if any(not (0<=r<self.free.shape[0] and 0<=c<self.free.shape[1]) for r,c in cells):return None
            path=astar_observed(self._search_free(start),*cells)
            if not path:return None
            points=np.vstack((start,self.world(path),goal))
            if any(not self._line_free(a,b) for a,b in zip(points,points[1:])):return None
            return points
        result=memory.plan(xy,self.route_destination,self.route_anchor,self._line_free,connector)
        if result is None:return False
        route=result.pop('path')
        self._recovery_destination=np.asarray(route[-1]).copy()
        # Recorded SLAM samples can lie millimetres from an inflated-cell
        # boundary. Such a route passes a center-line check but is unstable to
        # normal localization/turn drift. Prefer cell-centered A* before driving
        # into that corner, rather than discovering it at the braking guard.
        margin=min(.015,self.grid.config.resolution*.3)
        offsets=[np.array([margin,0.]),np.array([-margin,0.]),
                 np.array([0.,margin]),np.array([0.,-margin])]
        if any(not self._line_free(a+offset,b+offset)
               for a,b in zip(route,route[1:]) for offset in offsets):
            self.cached_route_needs_repair=True;self.detour_turn_in_place=True
            self.events.append(dict(event='cached_route_local_repair',reason='insufficient_tracking_margin',margin_m=margin))
            return False
        self.path=list(route)[1:]
        if not self.path:self.path=[xy.copy()]
        self.goal=self.path[-1].copy()
        # Keep the observed destination when the cached graph edge later needs
        # a local A* repair. Cached-only followers have no explicit destinations.
        self._recovery_destination=self.goal.copy()
        self.last_progress=xy.copy();self.progress_time=now
        self.following_cached_route=True
        self.events.append(dict(event='reuse_successful_route',strategy='shortest_successful_route_graph',
                                destination=self.route_destination,**result))
        return True

    def _straighten(self,route,distance,enough):
        """LinearBot (2026-12-25): join route points by straight lines wherever that gives up no clearance.

        The grid route only knows eight headings, so between them the robot weaved: 890 deg of turning on a carry that ends
        292 deg from its start (two5r211c1 t5). A held cup slides outward in the hand while the base turns and the inner
        finger wedged in its wall (8 -> 144 N). A straight piece keeps the clearance of the part it replaces, or `enough`.
        """
        res=self.grid.config.resolution;route=np.asarray(route,float)
        def clearance(a,b):
            n=max(2,int(np.ceil(np.linalg.norm(b-a)/(res*.5)))+1)
            return min(float(distance[self.cell(p)]) for p in a+(b-a)*np.linspace(0,1,n)[:,None])
        own=[float(distance[self.cell(p)]) for p in route];margin=min(.015,res*.3)
        offsets=[np.zeros(2),np.array([margin,0.]),np.array([-margin,0.]),np.array([0.,margin]),np.array([0.,-margin])]
        out=[route[0]];i=0
        while i<len(route)-1:
            best=i+1
            for j in range(len(route)-1,i+1,-1):
                if (clearance(route[i],route[j])>=min(min(own[i:j+1]),enough)-.03
                        and all(self._line_free(route[i]+o,route[j]+o) for o in offsets)):
                    best=j;break
            out.append(route[best]);i=best
        return np.asarray(out)

    def _plan(self,xy,now):
        distance=self.layers(xy)[0];self.last_plan=now;self.plans+=1
        if self._cached_route(xy,now):return None
        # LinearBot (2026-12-24): steer for more clearance wherever there is some. The all-or-nothing margin
        # (_prefer_wide) switched off for the whole route when one doorway could not give it, and the route then rode
        # the 0.52 m limit there: a 1-2 cm deviation left the free region mid-door. The limit itself is unchanged.
        spare=getattr(self,'prefer_clearance_spare',0.)
        penalty=None if spare<=0 else 6.*np.clip((self.config.center_clearance+spare-distance)/spare,0.,1.)**2
        nodes=np.argwhere(self.free)
        if not len(nodes):return 'room_route_unobserved'
        from scipy.ndimage import label
        search_free=self._search_free(xy)
        components, _ = label(search_free)
        start = self.cell(xy)
        if not (0 <= start[0] < self.free.shape[0] and 0 <= start[1] < self.free.shape[1]) or not search_free[start]:
            return 'room_route_unobserved'
        nodes = nodes[components[nodes[:,0],nodes[:,1]] == components[start]]
        points=self.world(nodes)
        destinations=list(self.destinations)
        if hasattr(self,'_recovery_destination'):destinations.insert(0,self._recovery_destination)
        for destination in destinations:
            distances=np.linalg.norm(points-destination,axis=1)
            order=distances
            if penalty is not None:
                # stop where there is room, not at the clearance limit beside a corner lamp (soup-station t8): up to 0.5 m
                # further from the label position for 0.35 m more clearance
                order=distances+.5*np.clip((self.config.center_clearance+spare-distance[nodes[:,0],nodes[:,1]])/spare,0.,1.)
            choices=np.argsort(order)
            for index in choices[:32]:
                if distances[index]>1.:
                    if penalty is None:break
                    continue
                goal=tuple(nodes[index]);path=astar_observed(search_free,self.cell(xy),goal,penalty)
                if not path:continue
                # Keep the current cell's center when needed to connect the
                # continuous robot pose to the grid route around a corner.
                route=np.vstack((xy,self.world(path)))
                if any(not self._line_free(a,b) for a,b in zip(route,route[1:])):continue
                if penalty is not None:route=self._straighten(route,distance,self.config.center_clearance+spare)
                self.path=list(route[1:]) or [points[index].copy()]
                self.goal=points[index].copy();self.last_progress=xy.copy();self.progress_time=now
                self.events.append(dict(event='observed_room_standoff',label_position=destination.tolist(),waypoint=self.goal.tolist(),offset_m=float(distances[index])))
                return None
        return 'room_route_unobserved'


# Carry a transit's own obstacle observations forward into the saved observed map (LinearBot set-table, 2026-12-23).
# 
# User decision (option 1 of three, 2026-12-23): the frozen exploration map missed the open leaf of a double door and two
# transits hit it. Transit still plans and drives on the frozen map only, with no live-depth veto (AGENTS.md, frozen-map
# transit). What its onboard cameras saw is recorded and, after the call, written into the saved map so the NEXT call plans
# around it. A voxel is added only when it was seen from two robot positions at least MIN_BASELINE_M apart: anything that
# moves with the robot (its own body, a carried object) lands in different voxels from different positions.
MIN_BASELINE_M = .3


class SeenObstacles:
    def __init__(self, grid):
        self.grid = grid
        self.first = {}        # voxel index -> robot xy of its first sighting
        self.confirmed = set()
        self.looks = 0

    def add(self, packet, tracking, pose):
        if not tracking.accepted:
            return
        try:
            pts = live_obstacle_points(packet, tracking)
        except ValueError:
            return
        if not len(pts):
            return
        g = self.grid; cfg = g.config
        col = np.floor((pts[:, 0] - g.origin[0]) / cfg.resolution).astype(int)
        row = np.floor((pts[:, 1] - g.origin[1]) / cfg.resolution).astype(int)
        k = np.floor((pts[:, 2] - cfg.min_obstacle_height) / cfg.height_resolution).astype(int)
        H, W, Z = g.evidence.shape
        ok = (row >= 0) & (row < H) & (col >= 0) & (col < W) & (k >= 0) & (k < Z)
        xy = np.asarray(pose[:2], float); self.looks += 1
        for key in set(zip(row[ok].tolist(), col[ok].tolist(), k[ok].tolist())):
            if key in self.confirmed:
                continue
            p0 = self.first.get(key)
            if p0 is None:
                self.first[key] = xy
            elif np.linalg.norm(xy - p0) >= MIN_BASELINE_M:
                self.confirmed.add(key)

    def apply(self, known_points=None, near=.2):
        g = self.grid; blurred = 0
        if known_points is not None and len(known_points) and self.confirmed:
            # a second, slightly shifted copy of a surface the exploration map already has only thickens it (doorways
            # closed up over a chain of drives); keep what is really new, e.g. a door leaf that has moved
            from scipy.spatial import cKDTree
            keys = np.array(sorted(self.confirmed)); cfg = g.config
            xyz = np.c_[g.origin[0] + (keys[:, 1] + .5) * cfg.resolution, g.origin[1] + (keys[:, 0] + .5) * cfg.resolution,
                        cfg.min_obstacle_height + (keys[:, 2] + .5) * cfg.height_resolution]
            new = cKDTree(known_points).query(xyz, distance_upper_bound=near)[0] > near
            blurred = int((~new).sum()); self.confirmed = set(map(tuple, keys[new].tolist()))
        if not self.confirmed:
            return dict(looks=self.looks, voxels_seen=len(self.first), voxels_added=0, voxels_already_mapped=blurred)
        ev = np.array(g.evidence, copy=True)
        idx = np.array(sorted(self.confirmed))
        new = ev[idx[:, 0], idx[:, 1], idx[:, 2]] < 2
        ev[idx[:, 0], idx[:, 1], idx[:, 2]] = np.maximum(ev[idx[:, 0], idx[:, 1], idx[:, 2]], 2)
        g.evidence = ev
        return dict(looks=self.looks, voxels_seen=len(self.first), voxels_confirmed=len(self.confirmed), voxels_added=int(new.sum()), voxels_already_mapped=blurred,
                    rule=f'seen from two robot positions >= {MIN_BASELINE_M} m apart')
