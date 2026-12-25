"""Shared RB-Y1 navigation policy with robot-supplied map and collision probe."""

from types import SimpleNamespace

import numpy as np

from cross_episode_sim.navigation.local_astar import forward_route, heading_route


def plan_same_room_route(start, final, on_floor, pose_clear, reverse=0.0):
    """RB-Y1's local physical A* and exact swept-pose verification."""
    start = np.asarray(start, dtype=float)
    final = np.asarray(final, dtype=float)

    def local_floor(pose):
        xy = np.asarray(pose[:2], dtype=float)
        return (np.linalg.norm(xy-start[:2]) <= .30 or
                np.linalg.norm(xy-final[:2]) <= .30 or on_floor(pose))

    # demo100 2026-12-13: a fixed short reverse left no room to turn a held bowl/meal box between two sites on one
    # counter (Franka Office Storage 0/2, Cold Storage 1/2). Longer reverses are tried only after the default fails.
    departures=((reverse,)+tuple(d for d in (.35,.50,.70) if d>reverse)) if reverse else (0.,.15,.25,.35,.50,.70)
    original=None
    for distance in departures:
        try:
            path,metrics=forward_route(start,final,local_floor,pose_clear,reverse=distance)
            if distance:metrics['reverse_undock_m']=distance
            break
        except RuntimeError as exc:
            if original is None:original=exc
    else:
        # A valid dock may have no space to turn there. Turn in open space,
        # then enter along the final heading; never slide sideways into it.
        accepted=None
        for approach in (.25,.40,.60):
            staging=final.copy()
            staging[:2]-=approach*np.array([np.cos(final[2]),np.sin(final[2])])
            samples=np.linspace(0.,1.,int(np.ceil(approach/.025))+1)
            if not all(local_floor(staging+u*(final-staging)) and
                       pose_clear(staging+u*(final-staging)) for u in samples):
                continue
            for distance in departures:
                try:
                    path,metrics=forward_route(start,staging,local_floor,pose_clear,reverse=distance)
                except RuntimeError:
                    continue
                endpoint=final.copy();endpoint[2]=path[-1][2]
                path.append(endpoint)
                metrics.update(reverse_undock_m=distance,straight_docking_approach_m=approach)
                accepted=(path,metrics)
                break
            if accepted is not None:break
        if accepted is None and 'swept clearance' in str(original):
            # Turning straight toward the goal is blocked at one end: search turns and steps together.
            for distance in departures[:4]:
                try:
                    path,metrics=heading_route(start,final,local_floor,pose_clear,reverse=distance)
                except RuntimeError:
                    continue
                if distance:metrics['reverse_undock_m']=distance
                accepted=(path,metrics)
                break
        if accepted is None:raise original
        path,metrics=accepted
    for index in range(1, len(path)):
        if np.linalg.norm(path[index][:2]-path[index-1][:2]) < .001:
            path[index] = np.asarray(path[index], dtype=float).copy()
            path[index][:2] = path[index-1][:2]
    metrics['route_method'] = 'local physical A* within room'
    return path, metrics


def make_cross_room_planner(scene_xml, reach_map):
    from molmo_spaces.planner.astar_planner import AStarPlanner, AStarPlannerConfig
    planner = AStarPlanner(AStarPlannerConfig(), scene_xml)
    planner._map = reach_map
    planner._grid_spacing = planner._downscaled_grid = None
    planner._dt = planner._graph = None
    return planner


def plan_cross_room_route(scene_xml, reach_map, start, final, pose_clear,
                          planner=None, path_clear=None):
    """RB-Y1's clearance-weighted A* with 25 mm sweeps and eight replans."""
    start = np.asarray(start, dtype=float)
    final = np.asarray(final, dtype=float)
    if planner is None:
        planner = make_cross_room_planner(scene_xml, reach_map)
    base = SimpleNamespace(pose=np.eye(4))
    base.pose[:2, 3] = start[:2]
    view = SimpleNamespace(base=base)

    def poses_from_waypoints(points):
        points = np.asarray(points, dtype=float)
        if np.linalg.norm(points[0]-start[:2]) > 1e-4:
            points = np.vstack([start[:2], points])
        if np.linalg.norm(points[-1]-final[:2]) > 1e-4:
            points = np.vstack([points, final[:2]])
        poses = [start.copy()]
        def append_pose(xy, heading):
            # The base yaw accumulates complete turns during execution. Sweep
            # the shortest equivalent turn, matching the navigation controller,
            # rather than rotating through obstacles on the long way round.
            previous = poses[-1][2]
            heading = previous + np.arctan2(np.sin(heading-previous),
                                            np.cos(heading-previous))
            poses.append(np.array([*xy, heading]))
        for point in points[1:]:
            delta = point-poses[-1][:2]
            if np.linalg.norm(delta) < 1e-4:
                continue
            heading = float(np.arctan2(delta[1], delta[0]))
            append_pose(poses[-1][:2], heading)
            append_pose(point, heading)
        append_pose(final[:2], final[2])
        return [p for i, p in enumerate(poses)
                if i == 0 or np.linalg.norm(p-poses[i-1]) > 1e-7]

    def swept_failure(path):
        for a, b in zip(path, path[1:]):
            samples = max(1, int(np.ceil(np.linalg.norm(b[:2]-a[:2])/.025)),
                          int(np.ceil(abs(b[2]-a[2])/np.radians(5))))
            for u in np.linspace(0., 1., samples+1):
                pose = a+u*(b-a)
                if not pose_clear(pose):
                    return pose
        return None

    def other_way_departure(path, failed):
        """Retry a blocked first turn-in-place in the opposite direction.

        The shortest first turn can sweep the mast or base into a fixture
        front (stove/cabinet door) while the other direction is clear. The
        executor takes each heading change the short way, so the reversed
        turn is split into steps of at most 60 degrees, which it follows
        exactly. Every pose is swept-checked as before; later headings shift
        by the same full turn so continuity is preserved.
        Default on; CES_ALT_TURN=0 disables (2026-11-17).
        """
        import os
        if os.environ.get('CES_ALT_TURN', '1') == '0' or len(path) < 2:
            return None
        a, b = np.asarray(path[0], float), np.asarray(path[1], float)
        if (np.linalg.norm(b[:2]-a[:2]) > 1e-6 or np.linalg.norm(failed[:2]-a[:2]) > 1e-6
                or abs(b[2]-a[2]) < np.radians(90)):
            return None
        delta = b[2] - a[2]
        alternative = delta - np.sign(delta) * 2 * np.pi
        steps = int(np.ceil(abs(alternative) / np.radians(60)))
        turn = [np.array([a[0], a[1], a[2] + alternative * i / steps]) for i in range(1, steps + 1)]
        shift = alternative - delta
        rest = [np.array([p[0], p[1], p[2] + shift]) for p in path[2:]]
        candidate = [a.copy(), *turn, *rest]
        if swept_failure(candidate) is None or (path_clear is not None and path_clear(candidate)):
            return candidate
        return None

    for attempt in range(8):
        waypoints = planner.motion_plan(np.array([final[0], final[1], 0.]), view)
        if waypoints is None:
            import os, sys
            if os.environ.get('CES_DEBUG_ESCAPE') == '1':  # diagnostics only
                print(f'[route-debug] attempt {attempt} from {np.round(start,2).tolist()}: A* found no XY path',
                      file=sys.stderr, flush=True)
            break
        path = poses_from_waypoints(waypoints)
        failed = swept_failure(path)
        # Holonomic execution can slide out of a tight dock before turning.
        # Let its exact swept-segment validator test that alternative before
        # blacklisting an otherwise usable XY route.
        if failed is None or (path_clear is not None and path_clear(path)):
            return path, dict(
                map_replans=attempt,
                route_method='clearance-weighted A* on robot physics reach map',
                astar_waypoints=int(len(waypoints)))
        reversed_turn = other_way_departure(path, failed)
        if reversed_turn is not None:
            return reversed_turn, dict(
                map_replans=attempt,
                route_method='clearance-weighted A* on robot physics reach map; first turn taken the other way',
                departure_turn_reversed=True,
                astar_waypoints=int(len(waypoints)))
        import os, sys
        if os.environ.get('CES_DEBUG_ESCAPE') == '1':  # diagnostics only
            print(f'[route-debug] attempt {attempt} from {np.round(start,2).tolist()} to {np.round(final,2).tolist()}: '
                  f'swept collision at {np.round(failed,3).tolist()}', file=sys.stderr, flush=True)
        point = np.array([failed[0], failed[1], 0.], dtype=float)
        # apply_black_list de-duplicates by grid cell, so re-blocking a cell that
        # is already blocked leaves the A* map unchanged and every remaining
        # replan would return this same path and the same collision. Stop now:
        # identical outcome, without up to seven futile replans (2026-11-16).
        cell = tuple(planner.discretize_location(point))
        if any(tuple(planner.discretize_location(old)) == cell for old in planner.blacklist):
            break
        planner.blacklist.append(point)
        planner.apply_black_list()
    raise RuntimeError('A* found no full-body swept-clear route')


def plan_cross_room_escape(scene_xml, reach_map, start, final, pose_clear, on_floor,
                           *, allow_lateral=True):
    """Leave a tight dock with a checked straight segment before turning.

    Keep the departure orientation and check the whole robot/payload every
    25 mm. This only plans a prefix; no base movement occurs until a complete
    route from the escape endpoint has passed the same swept checks.
    """
    start = np.asarray(start, dtype=float)
    forward = np.array([np.cos(start[2]), np.sin(start[2])])
    sideways = np.array([-forward[1], forward[0]])
    directions = (-forward, forward, sideways, -sideways) if allow_lateral else (-forward, forward)
    checked = 0
    import os, sys
    debug = os.environ.get('CES_DEBUG_ESCAPE') == '1'  # diagnostics only; no behaviour change
    for distance in (.20, .35, .50, .65):
        for direction in directions:
            escaped = start.copy()
            escaped[:2] += distance * direction
            samples = np.linspace(0., 1., int(np.ceil(distance / .025)) + 1)
            # Manipulation docks can lie outside the eroded reach map. As in
            # local routing, permit a short connector from the measured start;
            # the full robot must still clear every physical swept sample.
            if not all((np.linalg.norm(u * (escaped-start)[:2]) <= .30 or
                        on_floor(start + u * (escaped-start))) and
                       pose_clear(start + u * (escaped-start)) for u in samples):
                if debug:
                    bad = next(u for u in samples if not (
                        (np.linalg.norm(u * (escaped-start)[:2]) <= .30 or on_floor(start + u * (escaped-start)))
                        and pose_clear(start + u * (escaped-start))))
                    pose = start + bad * (escaped-start)
                    why = 'off reach map' if not (np.linalg.norm(bad*(escaped-start)[:2]) <= .30 or on_floor(pose)) else 'collision'
                    print(f'[escape-debug] start={np.round(start,3).tolist()} dir={np.round(direction,2).tolist()} '
                          f'd={distance} blocked at {bad*distance:.3f} m: {why}', file=sys.stderr, flush=True)
                continue
            checked += 1
            try:
                path, metrics = plan_cross_room_route(scene_xml, reach_map, escaped, final, pose_clear)
            except RuntimeError as exc:
                if debug:
                    print(f'[escape-debug] start={np.round(start,3).tolist()} dir={np.round(direction,2).tolist()} '
                          f'd={distance} segment clear; route to {np.round(final,2).tolist()} failed: {exc}',
                          file=sys.stderr, flush=True)
                continue
            metrics.update(departure_escape_m=distance, departure_escape_candidates=checked,
                           route_method='checked local departure then cross-room A*',
                           departure_direction=direction.tolist(),
                           reverse_undock_m=distance if np.dot(direction, forward) < -.99 else 0.)
            return [start.copy(), *path], metrics
    raise RuntimeError('No swept-clear local departure with a complete cross-room route')
