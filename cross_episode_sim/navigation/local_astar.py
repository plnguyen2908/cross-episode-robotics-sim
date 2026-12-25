"""Map search followed by swept full-robot checks for whole-house oracle tests."""
import heapq
import math
import numpy as np


def forward_route(start, goal, on_floor, pose_clear, reverse=.2, step=.1, max_attempts=8):
    """Plan in a cheap 2D map; accept only a swept collision-free SE(2) route.

    No physics rollout or live-state writes. A failed swept check excludes that
    map cell on the next attempt. This is deliberately conservative at corners.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    undocked = start.copy()
    undocked[:2] -= reverse * np.array([np.cos(start[2]), np.sin(start[2])])
    checked = {}

    def clear(pose):
        key = tuple(np.round(pose, 5))
        if key not in checked:
            checked[key] = bool(on_floor(pose) and pose_clear(pose))
        return checked[key]

    def swept(a, b):
        n = max(1, math.ceil(np.linalg.norm(b[:2]-a[:2])/.025),
                math.ceil(abs(b[2]-a[2])/math.radians(5)))
        for fraction in np.linspace(0., 1., n+1):
            pose = a + fraction * (b-a)
            if not clear(pose):
                return pose
        return None

    for name, pose in (('departure', start), ('undocked', undocked), ('docking', goal)):
        if not clear(pose):
            raise RuntimeError(f'Navigation {name} pose lacks clearance: {pose.tolist()}')
    if swept(start, undocked) is not None:
        raise RuntimeError('Reverse undocking lacks swept clearance')
    origin = undocked[:2]
    target = tuple(np.rint((goal[:2]-origin)/step).astype(int))
    blocked = set()
    free = {}
    expanded_total = 0

    def xy(cell):
        return origin + step * np.asarray(cell)

    def free_cell(cell):
        if cell in blocked:
            return False
        if cell not in free:
            # The native map bounds the search to actual house floor.
            free[cell] = bool(on_floor([*xy(cell), 0.]))
        return free[cell]

    def to_poses(points):
        poses = [start.copy()]
        if reverse:
            poses.append(undocked.copy())
        for point in points[1:]:
            delta = np.asarray(point)-poses[-1][:2]
            if np.linalg.norm(delta) < .001:
                continue
            heading = poses[-1][2] + float(np.arctan2(
                np.sin(np.arctan2(delta[1], delta[0])-poses[-1][2]),
                np.cos(np.arctan2(delta[1], delta[0])-poses[-1][2])))
            if abs(heading-poses[-1][2]) > 1e-6:
                poses.append(np.array([*poses[-1][:2], heading]))
            poses.append(np.array([*point, heading]))
        final_yaw = poses[-1][2] + float(np.arctan2(
            np.sin(goal[2]-poses[-1][2]), np.cos(goal[2]-poses[-1][2])))
        if abs(final_yaw-poses[-1][2]) > 1e-6:
            poses.append(np.array([*goal[:2], final_yaw]))
        return poses

    for attempt in range(max_attempts):
        queue = [(0., 0., (0, 0))]
        cost = {(0, 0): 0.}; parent = {}
        found = False
        while queue:
            _, distance, cell = heapq.heappop(queue)
            if distance > cost[cell]+1e-9:
                continue
            expanded_total += 1
            if cell == target:
                found = True; break
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),
                           (1,1),(1,-1),(-1,1),(-1,-1)):
                neighbor = (cell[0]+dx, cell[1]+dy)
                if not free_cell(neighbor):
                    continue
                candidate = distance + step * math.hypot(dx, dy)
                if candidate >= cost.get(neighbor, float('inf')):
                    continue
                cost[neighbor] = candidate; parent[neighbor] = cell
                priority = candidate + float(np.linalg.norm(xy(neighbor)-goal[:2]))
                heapq.heappush(queue, (priority, candidate, neighbor))
        if not found:
            raise RuntimeError('No route through native house map')
        cells = [target]
        while cells[-1] != (0,0):
            cells.append(parent[cells[-1]])
        cells.reverse()
        # Merge collinear grid steps. Keep real turns at their checked locations.
        points = [xy(cells[0])]
        for i in range(1, len(cells)-1):
            if tuple(np.subtract(cells[i],cells[i-1])) != tuple(np.subtract(cells[i+1],cells[i])):
                points.append(xy(cells[i]))
        points.extend([xy(cells[-1]), goal[:2]])
        poses = to_poses(points)
        failed = None
        for a, b in zip(poses, poses[1:]):
            failed = swept(a, b)
            if failed is not None:
                break
        if failed is None:
            return poses, {'map_states_expanded': expanded_total, 'swept_pose_checks': len(checked),
                           'map_replans': attempt, 'route_method': 'native map A* then full robot/payload swept checks'}
        cell = tuple(np.rint((failed[:2]-origin)/step).astype(int))
        if cell in ((0,0),target):
            raise RuntimeError('Start or docking turn lacks loaded swept clearance '
                               f'at {np.round(failed, 2).tolist()} (goal {np.round(goal, 2).tolist()})')
        # A single blocked grid point makes A* repeatedly graze the same
        # full-body obstacle. Exclude a 20 cm neighborhood so the next
        # attempt produces a materially different swept route.
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if dx*dx + dy*dy <= 4:
                    blocked.add((cell[0]+dx, cell[1]+dy))
    raise RuntimeError('No swept-clear route after bounded map replanning')


def heading_route(start, goal, on_floor, pose_clear, reverse=.2, step=.1, max_expand=6000):
    """Fallback for ``forward_route``: search position and heading together (8 headings, forward steps, 45 deg turns).

    v3 2026-12-25: beside a stove the camera mast blocks turning straight toward the goal, but the robot can turn
    45 deg, drive out and finish the turn in the open (Franka Game Night, Painting Station). Every turn and step is
    checked with the full robot and payload, as in ``forward_route``.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    undocked = start.copy()
    undocked[:2] -= reverse * np.array([np.cos(start[2]), np.sin(start[2])])
    origin = undocked[:2]
    checked = {}

    def wrap(a):
        return float(np.arctan2(np.sin(a), np.cos(a)))

    def clear(x, y, yaw):
        key = (round(float(x), 4), round(float(y), 4), round(wrap(yaw), 4))
        if key not in checked:
            pose = np.array([x, y, yaw])
            checked[key] = bool(on_floor(pose) and pose_clear(pose))
        return checked[key]

    def swept(a, b):
        turn = wrap(b[2]-a[2])
        n = max(1, math.ceil(np.linalg.norm(b[:2]-a[:2])/.025), math.ceil(abs(turn)/math.radians(5)))
        return all(clear(*(a[:2]+u*(b[:2]-a[:2])), a[2]+u*turn) for u in np.linspace(0., 1., n+1))

    if not (clear(*start) and clear(*goal) and swept(start, undocked)):
        raise RuntimeError('No heading-aware route: start or goal pose lacks clearance')
    moves = ((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))

    def pose(state):
        return np.array([*(origin+step*np.array(state[:2])), state[2]*math.pi/4])

    def ahead(state):
        return float(np.linalg.norm(pose(state)[:2]-goal[:2]))

    queue, cost, parent = [], {}, {}
    for h in range(8):
        state = (0, 0, h)
        if swept(undocked, pose(state)):
            cost[state] = .2*abs(wrap(pose(state)[2]-undocked[2])); parent[state] = None
            heapq.heappush(queue, (cost[state]+ahead(state), cost[state], state))
    expanded = 0
    while queue and expanded < max_expand:
        _, distance, state = heapq.heappop(queue)
        if distance != cost[state]:
            continue
        expanded += 1
        here = pose(state)
        delta = goal[:2]-here[:2]
        gap = float(np.linalg.norm(delta))
        if gap < 1.5*step:
            last = here if gap < 1e-6 else np.array([*goal[:2], math.atan2(delta[1], delta[0])])
            turned = np.array([*here[:2], last[2]])
            if swept(here, turned) and swept(turned, last) and swept(last, goal):
                chain = [state]
                while parent[chain[-1]] is not None:
                    chain.append(parent[chain[-1]])
                raw = [undocked] + [pose(s) for s in reversed(chain)] + [turned, last, goal]
                poses = [start.copy()] + ([undocked.copy()] if reverse else [])
                for p in raw[1:]:
                    p = np.array([*p[:2], poses[-1][2]+wrap(p[2]-poses[-1][2])])
                    if np.linalg.norm(p-poses[-1]) < 1e-6:
                        continue
                    if len(poses) > (2 if reverse else 1):
                        a, b = poses[-1]-poses[-2], p-poses[-1]
                        straight = abs(a[2]) < 1e-6 and abs(b[2]) < 1e-6 and abs(a[0]*b[1]-a[1]*b[0]) < 1e-9
                        turning = np.linalg.norm(a[:2]) < 1e-6 and np.linalg.norm(b[:2]) < 1e-6 and a[2]*b[2] > 0
                        if straight or turning:
                            poses[-1] = p; continue
                    poses.append(p)
                return poses, {'map_states_expanded': expanded, 'swept_pose_checks': len(checked), 'map_replans': 0,
                               'route_method': 'position and heading A* with full robot/payload swept checks'}
        x, y, h = state
        for new, extra in (((x+moves[h][0], y+moves[h][1], h), step*math.hypot(*moves[h])),
                           ((x, y, (h+1) % 8), .16), ((x, y, (h-1) % 8), .16)):
            value = distance+extra
            if value >= cost.get(new, float('inf')) or not swept(here, pose(new)):
                continue
            cost[new] = value; parent[new] = state
            heapq.heappush(queue, (value+ahead(new), value, new))
    raise RuntimeError('No heading-aware route')
