"""Private datagen validation for the all-open dataset; never execution inputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np


def distant_dining(layout, minimum_crossings=2):
    """Assign dining to a distant connected room before furnishing.

    This graph estimate selects candidates only. Final acceptance uses furnished
    floor-path distances, so centroid/door distances cannot certify the split.
    """
    import heapq
    from .base_layout import paths_between
    result = deepcopy(layout)
    rooms = {room['name']: room for room in result['rooms']}
    edges = result['connections']
    distance = {'kitchen': 0.}
    queue = [(0., 'kitchen')]
    while queue:
        cost, name = heapq.heappop(queue)
        if cost != distance[name]:
            continue
        for edge in edges:
            if name not in edge['rooms']:
                continue
            other = next(n for n in edge['rooms'] if n != name)
            doorway = np.asarray(edge['center'])
            weight = sum(np.linalg.norm(np.asarray(rooms[n]['center'])-doorway) for n in (name, other))
            new = cost+weight
            if new < distance.get(other, float('inf')):
                distance[other] = new
                heapq.heappush(queue, (new, other))
    choices = [name for name in rooms if name != 'kitchen' and
               min(map(len, paths_between(edges, 'kitchen', name)))-1 >= minimum_crossings]
    if not choices:
        raise ValueError('No dining room with required doorway separation')
    chosen = max(choices, key=lambda name: (distance[name], name))
    if chosen != 'dining':
        old = rooms['dining']
        new = rooms[chosen]
        old['name'], old['room_type'], old['furnishing_variant'] = chosen, new['room_type'], new['furnishing_variant']
        new['name'], new['room_type'], new['furnishing_variant'] = 'dining', 'dining', 'dining'
        mapping = {chosen: 'dining', 'dining': chosen}
        for edge in edges:
            edge['rooms'] = [mapping.get(name, name) for name in edge['rooms']]
    result['kitchen_dining_paths'] = paths_between(edges, 'kitchen', 'dining')
    result['dining_assignment'] = dict(method='weighted_door_graph_candidate_only', original_room=chosen)
    return result


def floor_distances(free, anchors, metres_per_cell):
    """8-connected shortest paths, with no diagonal cuts through blocked cells."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    free = np.asarray(free, bool)
    ids = np.full(free.shape, -1, dtype=np.int32)
    ids[free] = np.arange(free.sum())
    rows, cols, weights = [], [], []
    h, w = free.shape
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), min(h, h-dr)
        c0, c1 = max(0, -dc), min(w, w-dc)
        a = ids[r0:r1, c0:c1]
        b = ids[r0+dr:r1+dr, c0+dc:c1+dc]
        valid = (a >= 0) & (b >= 0)
        if dr and dc:
            valid &= free[r0+dr:r1+dr, c0:c1] & free[r0:r1, c0+dc:c1+dc]
        rows.extend((a[valid], b[valid])); cols.extend((b[valid], a[valid]))
        weight = np.full(int(valid.sum()), np.hypot(dr, dc)*metres_per_cell)
        weights.extend((weight, weight))
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(int(free.sum()),)*2).tocsr()
    for point in anchors.values():
        if not free[tuple(point)]:
            raise ValueError('Room anchor is not in traversable space')
    values, previous = dijkstra(graph, indices=int(ids[tuple(anchors['kitchen'])]), return_predecessors=True)
    distances = {name: float(values[ids[tuple(cell)]]) for name, cell in anchors.items()}
    if not all(np.isfinite(list(distances.values()))):
        raise ValueError('Disconnected room anchors')
    end = int(ids[tuple(anchors['dining'])]); path = [end]
    while previous[path[-1]] >= 0:
        path.append(int(previous[path[-1]]))
    cells = np.argwhere(free)[path[::-1]]
    return distances, cells


def validate_distances(nav, clearance, layout, policy, output):
    """Check the final furnished map; save anchors, distances and dining route."""
    free = clearance >= .35
    # Reduce 50 cells/m to 10 cells/m conservatively: every source cell is free.
    stride = 5
    h, w = free.shape
    h, w = h//stride*stride, w//stride*stride
    coarse = free[:h, :w].reshape(h//stride, stride, w//stride, stride).all(axis=(1, 3))
    cells = np.argwhere(coarse)
    source_cells = cells*stride+(stride-1)/2
    points = np.c_[source_cells, np.ones(len(cells))] @ nav.map_to_world.T
    anchors = {}
    for room in layout['rooms']:
        ids = [i for i, name in nav.room_ids_to_name.items() if name == room['floor_body'] or
               room['name'] == 'kitchen' and name == 'floor_backing_room_main']
        center_cells = source_cells.astype(int)
        eligible = np.flatnonzero(np.isin(nav.room_map[center_cells[:, 0], center_cells[:, 1]], ids))
        if not len(eligible):
            raise ValueError('No distant-dining room anchor: '+room['name'])
        index = eligible[np.argmin(np.linalg.norm(points[eligible, :2]-room['center'], axis=1))]
        anchors[room['name']] = cells[index]
    scale = float(np.linalg.norm(nav.map_to_world[:2, 0]))*stride
    distances, route = floor_distances(coarse, anchors, scale)
    minimum = float(policy.get('minimum_distance_m', 0.))
    passed = distances['dining'] >= minimum
    if policy.get('farthest'):
        passed &= distances['dining'] >= max(distances.values())-scale
    result = dict(valid=bool(passed), metric='shortest_traversable_floor_path_m',
                  distances=distances, minimum_distance_m=minimum, farthest_required=bool(policy.get('farthest')),
                  anchors={name: cell.tolist() for name, cell in anchors.items()},
                  route_world=(np.c_[route*stride+(stride-1)/2, np.ones(len(route))] @ nav.map_to_world.T)[:, :2].tolist(),
                  cell_size_m=scale, footprint_clearance_m=.35)
    (Path(output)/'distance_audit.json').write_text(json.dumps(result, indent=2))
    if not passed:
        raise ValueError('Final dining distance requirement failed: '+str(distances))
    return result


def static_fingerprint(model, object_roots):
    """Hash compiled static/fixture/robot geometry, excluding replaceable props.

    Colors/materials and dynamic joint positions are deliberately excluded.
    Initial room-door angles and robot start pose are checked separately.
    """
    import mujoco
    excluded = set()
    for i in range(model.nbody):
        body = i
        while body:
            if model.body(body).name in object_roots:
                excluded.add(i); break
            body = int(model.body_parentid[body])
    rows = []
    for i in range(model.nbody):
        if i not in excluded:
            rows.append(['body', model.body(i).name, model.body(int(model.body_parentid[i])).name,
                         model.body_pos[i].round(7).tolist(), model.body_quat[i].round(7).tolist()])
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) in excluded:
            continue
        row = ['geom', model.geom(i).name, model.body(int(model.geom_bodyid[i])).name,
               int(model.geom_type[i]), model.geom_pos[i].round(7).tolist(), model.geom_quat[i].round(7).tolist(),
               model.geom_size[i].round(7).tolist(), int(model.geom_contype[i]), int(model.geom_conaffinity[i])]
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[i]; a = model.mesh_vertadr[mid]; n = model.mesh_vertnum[mid]
            f = model.mesh_faceadr[mid]; count = model.mesh_facenum[mid]
            row.append(hashlib.sha256(model.mesh_vert[a:a+n].tobytes()+model.mesh_face[f:f+count].tobytes()).hexdigest())
        rows.append(row)
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def verify_episode(env, config):
    """Verify the actual compiled starting scene before any policy executes."""
    from .room_door_bindings import room_door_bindings
    m, d = env.controller.model, env.controller.data
    bindings = room_door_bindings(m)
    angles = {key: float(d.joint(item['joint']).qpos[0]) for key, item in bindings.items()}
    all_open = bool(bindings) and all(abs(angles[key]-item['open_position']) < np.radians(2)
                                    for key, item in bindings.items())
    fingerprint = static_fingerprint(m, {item['body'] for item in env.manifest['bindings']})
    parent = config['scene'].get('geometry_reference', config['scene'].get('matched_scene'))
    matches = True
    start = np.asarray(env.controller.base_pose()).tolist()
    matches_start = True
    if parent:
        expected = json.loads((Path(parent)/'all_open_validation.json').read_text())
        matches = fingerprint == expected['static_geometry_fingerprint']
        if not config['scene'].get('allow_start_variation'):
            matches_start = bool(np.allclose(start, expected['robot_start_pose'], atol=1e-5, rtol=0))
    result = dict(all_room_doors_open=all_open, room_count=len(env.manifest['room_graph']['rooms']),
                  static_geometry_fingerprint=fingerprint, matches_parent_geometry=matches,
                  matches_parent_start=matches_start, robot_start_pose=start,
                  parent_episode=parent, room_door_angles=angles)
    extra = {}
    if config['scene'].get('fixed_house'):
        from .fixed_houses import digest
        from shapely.geometry import Point, Polygon
        fixed = json.loads((env.output/'fixed_house.json').read_text())
        index = config['scene']['start_room_index']
        room = env.manifest['room_graph']['rooms'][index]
        extra = dict(fixed_house_matches=digest(env.output/'static_native_scene.xml') == fixed.get('modified_house_id', fixed['house_id']),
                     starts_in_requested_room=bool(Polygon(room['floor_polygon']).covers(Point(start[:2]))))
        result.update(extra, start_room_index=index, start_room=room['name'], house_id=fixed['house_id'])
        scene_identity = dict(house_id=fixed['house_id'], start=np.round(start, 3).tolist(),
            appearance=env.manifest.get('appearance'),
            objects=[dict(role=i['role'], asset=i.get('key', i.get('asset', i['category'])),
                          position=np.round(d.body(i['body']).xpos, 3).tolist())
                     for i in env.manifest['bindings']])
        result['scene_identity'] = hashlib.sha256(json.dumps(scene_identity, sort_keys=True).encode()).hexdigest()
    (env.output/'all_open_validation.json').write_text(json.dumps(result, indent=2))
    return dict(**extra, all_room_doors_open=all_open, matches_parent_geometry=matches, matches_parent_start=matches_start)
