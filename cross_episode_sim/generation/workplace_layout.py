"""Office and classroom layouts (2-5 rooms) on the house room sampler, furnished with THOR/RoboTHOR prefabs.

The architecture (room geometry, walls, doorways, the authored RoboCasa kitchen kept as a break room / pantry)
comes from the same samplers as the houses. Rooms get workplace programs instead of house furniture: desk rows
with office chairs, a conference table, a classroom of student desks facing a whiteboard, a lunch room, an art
room, a library. Floors and walls use workplace finishes, and each layout takes a different RoboCasa kitchen
texture style, so offices and classrooms look unlike the houses and unlike each other.
"""
import glob
import re
import json
import os
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon, box

from cross_episode_sim.paths import PREFAB_INDEX, local_roots, localize, mlspaces_cache_dir, portable, robocasa_dir_or_default  # noqa: E402
THOR = mlspaces_cache_dir()/'objects/thor/20251117'
ROBOTHOR = THOR/'RoboTHOR Objects/RoboTHOR_Assets_Furniture'
CATEGORIES = {
    'desk': [THOR/'Living Room and Bedroom Objects/Desk', ROBOTHOR/'Desk'],
    'office_chair': [ROBOTHOR/'OfficeChair'],
    'chair': [THOR/'Common Objects/Chair'],
    'table': [THOR/'Common Objects/DiningTable', ROBOTHOR/'DiningTable'],
    'shelf': [THOR/'Common Objects/ShelvingUnit', ROBOTHOR/'ShelvingUnit'],
    'armchair': [THOR/'Living Room Objects/Armchair'],
    'plant': [THOR/'Living Room Objects/HousePlant'],
    'tvstand': [THOR/'Living Room Objects/TVStand'],
    'television': [THOR/'Living Room Objects/Television'],
    'coffeetable': [THOR/'Living Room and Bedroom Objects/CoffeeTable'],
    'sidetable': [THOR/'Common Objects/SideTable'],
    'stool': [THOR/'Common Objects/Stool'],
    'desktop': [THOR/'Bedroom Objects/Desktop'],
    'garbage': [THOR/'Kitchen Objects/GarbageCan'],
    # demo100 layouts v2 (2026-12-13): room-specific decor
    'walldecor': [ROBOTHOR/'WallDecor'],
    'sofa': [THOR/'Living Room Objects/Sofas'],
    'floorlamp': [THOR/'Living Room Objects/FloorLamp'],
    'box': [THOR/'Living Room and Bedroom Objects/Box_Full'],
}
# Room programs per layout type and room count. Index 0 is the authored kitchen; 'dining' is the room the
# samplers place far from the kitchen; the rest follow the sampler's order (living_*, bedroom).
PROGRAMS = {
    # the house 'dining' room (task placement room) is the lunch room; with 2 rooms the main room carries the big table
    'office': {2: ['break_room', 'lunch_room'], 3: ['break_room', 'lunch_room', 'open_office'],
               4: ['break_room', 'lunch_room', 'open_office', 'meeting_room'],
               5: ['break_room', 'lunch_room', 'open_office', 'meeting_room', 'private_office']},
    'classroom': {2: ['pantry', 'lunch_room'], 3: ['pantry', 'lunch_room', 'classroom'],
                  4: ['pantry', 'lunch_room', 'classroom', 'art_room'],
                  5: ['pantry', 'lunch_room', 'classroom', 'art_room', 'library']},
}
TEX = robocasa_dir_or_default()/'models/assets/textures'
FINISHES = {   # floor texture, floor tint, wall tint (per layout type, a few variants)
    # offices: polished concrete or flat commercial carpet (RoboCasa 'concrete_tiles' is the house wood-plank floor)
    'office': [('others/concrete.png', '.80 .80 .82 1', '.90 .91 .92 1'), ('flat/blue_gray.png', '.55 .60 .68 1', '.92 .92 .90 1'),
               ('flat/dark_gray.png', '.75 .75 .78 1', '.86 .89 .92 1'), ('others/concrete.png', '.70 .68 .64 1', '.95 .94 .90 1')],
    'classroom': [('tiles/white_square_tiles.png', '.93 .92 .86 1', '.96 .91 .76 1'), ('tiles/diamond_white_tiles.png', '.88 .92 .90 1', '.80 .89 .95 1'),
                  ('tiles/orange_square_tiles.png', '.95 .88 .80 1', '.93 .95 .86 1'), ('tiles/white_tiles.png', '.86 .90 .96 1', '.97 .93 .85 1')],
}


class Prefabs:
    """Measured THOR prefabs by category (Y-up meshes; placed upright with a +90 deg X rotation)."""

    def __init__(self, cache=PREFAB_INDEX):
        # Model paths are stored with ${MLSPACES_CACHE_DIR} tokens (paths.portable) so the index works on any machine.
        self.cache = cache
        self.index = json.loads(localize(cache.read_text())) if cache.exists() else {}
        for cat in CATEGORIES:
            if cat not in self.index:
                self.index[cat] = self._measure(cat)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(portable(json.dumps(self.index), local_roots()))

    def _measure(self, cat):
        import mujoco
        rows = []
        for root in CATEGORIES[cat]:
            for x in sorted(glob.glob(str(root/'Prefabs/*/*.xml'))):
                name = Path(x).stem
                if name != Path(x).parent.name:
                    continue
                try:
                    m = mujoco.MjModel.from_xml_path(x); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
                except Exception:
                    continue
                lo, hi = [], []
                for g in range(m.ngeom):
                    a = m.geom_aabb[g]; r = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g]+r@a[:3]; h = np.abs(r)@a[3:]
                    lo.append(c-h); hi.append(c+h)
                lo = np.min(lo, 0); hi = np.max(hi, 0)
                # upright: world x = x, world y = -z, world z = y
                rows.append(dict(name=name, file=x, x=[float(lo[0]), float(hi[0])], y=[float(-hi[2]), float(-lo[2])], z=[float(lo[1]), float(hi[1])]))
        return rows

    def pick(self, cat, rng, w=None, d=None, h=None):
        """A random prefab whose footprint/height fits the limits (metres; None = any)."""
        ok = [r for r in self.index[cat] if (w is None or r['x'][1]-r['x'][0] <= w) and (d is None or r['y'][1]-r['y'][0] <= d)
              and (h is None or r['z'][1]-r['z'][0] <= h)]
        if not ok:   # nothing that small: the three smallest of the category
            ok = sorted(self.index[cat], key=lambda r: (r['x'][1]-r['x'][0])*(r['y'][1]-r['y'][0]))[:3]
        return ok[int(rng.integers(len(ok)))]


class Placer:
    """Adds prefabs to a scene tree and keeps their world footprints."""

    def __init__(self, root):
        self.root = root; self.world = root.find('worldbody'); self.asset = root.find('asset')
        self.loaded = {}; self.count = 0; self.footprints = {}; self.base_z = {}

    def _assets(self, item):
        if item['file'] in self.loaded:
            return self.loaded[item['file']]
        src = ET.parse(item['file']).getroot(); base = Path(item['file']).parent
        tag = f"wp{len(self.loaded)}_"
        rename = {}
        for kind in ('texture', 'material', 'mesh'):
            for node in src.find('asset').findall(kind):
                new = deepcopy(node); new.attrib.pop('class', None)
                rename[(kind, node.get('name'))] = tag+node.get('name'); new.set('name', tag+node.get('name'))
                if new.get('file'):
                    new.set('file', str((base/new.get('file')).absolute()))
                if kind == 'material' and new.get('texture'):
                    new.set('texture', rename[('texture', new.get('texture'))])
                self.asset.append(new)
        body = src.find('worldbody').find('body')
        self.loaded[item['file']] = (body, rename)
        return self.loaded[item['file']]

    def add(self, room, cat, item, x, y, yaw, z=0.0, label=None):
        body, rename = self._assets(item)
        b = deepcopy(body); self.count += 1
        unique = f"wp_{room}_{label or cat}_{self.count}"
        for node in list(b.iter()):
            for child in list(node):
                if child.tag in ('joint', 'freejoint', 'site', 'inertial'):
                    node.remove(child)
            if node.get('name'):
                node.set('name', f"{unique}_{node.get('name')}")
            cls = node.attrib.pop('class', ''); node.attrib.pop('childclass', None)
            if node.tag == 'geom':
                visual = 'VISUAL' in cls
                node.set('group', '1' if visual else '0'); node.set('contype', '0' if visual else '1'); node.set('conaffinity', '0' if visual else '1')
                for kind in ('mesh', 'material'):
                    if node.get(kind):
                        node.set(kind, rename[(kind, node.get(kind))])
                if not visual:
                    node.attrib.pop('material', None)
        b.attrib.pop('pos', None); b.attrib.pop('quat', None)
        up = ET.Element('body', name=unique+'_up', quat='0.7071068 0.7071068 0 0'); up.append(b)
        wrap = ET.Element('body', name=unique, pos=f"{x} {y} {z - item['z'][0] + .003}", quat=f"{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}")
        wrap.append(up); self.world.append(wrap)
        self.footprints[unique] = footprint(item, x, y, yaw); self.base_z[unique] = z + .003
        return unique

    def box(self, name, xyz, half, rgba, yaw=0.0, collide=True):
        body = ET.SubElement(self.world, 'body', name=name, pos=' '.join(map(str, xyz)), quat=f"{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}")
        ET.SubElement(body, 'geom', name=name+'_g', type='box', size=' '.join(map(str, half)), rgba=rgba, group='1',
                      contype='1' if collide else '0', conaffinity='1' if collide else '0')
        return body


def footprint(item, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [(c*px - s*py + x, s*px + c*py + y) for px in item['x'] for py in item['y']]
    xs, ys = zip(*pts)
    return box(min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------- room programs
def _walls(room, layout):
    """Room walls (side, inward normal, segment) ordered by how free they are of doorways."""
    x0, y0, x1, y1 = room['furnishing_bounds']
    walls = {'south': ((x0, y0), (x1, y0), (0, 1)), 'north': ((x0, y1), (x1, y1), (0, -1)),
             'west': ((x0, y0), (x0, y1), (1, 0)), 'east': ((x1, y0), (x1, y1), (-1, 0))}
    doors = [e['center'] for e in layout['connections'] if room['name'] in e['rooms']]
    def doorness(item):
        (a, b, n) = item[1]
        return sum(1 for d in doors if abs((d[0]-a[0]) if n[0] else (d[1]-a[1])) < .3)
    return sorted(walls.items(), key=lambda kv: (doorness(kv), -np.hypot(kv[1][1][0]-kv[1][0][0], kv[1][1][1]-kv[1][0][1])))


def _along(seg, t):
    (a, b, n) = seg
    return np.array(a)+t*(np.array(b)-np.array(a))


def _yaw_facing(n):
    """Yaw that turns a prefab's front (-y in the upright frame) towards the inward wall normal n."""
    return float(np.arctan2(n[1], n[0]) - np.pi/2) + np.pi


class Room:
    def __init__(self, room, layout, placer, prefabs, rng):
        self.r = room; self.layout = layout; self.p = placer; self.pf = prefabs; self.rng = rng
        self.poly = Polygon(room['floor_polygon'])
        self.doors = [box(e['center'][0]-1.1, e['center'][1]-1.1, e['center'][0]+1.1, e['center'][1]+1.1)
                      for e in layout['connections'] if room['name'] in e['rooms']]
        self.items = []
        # 1.3 m walkways: doorway to doorway, plus a 1.6 m approach straight into the room at each doorway
        from shapely.geometry import LineString, Point
        from shapely.ops import unary_union
        lines = []
        conns = [e for e in layout['connections'] if room['name'] in e['rooms']]
        for e in conns:
            c = np.array(e['center'], float); axis = int(e['wall'][0])
            for sign in (-1, 1):
                q = c.copy(); q[axis] += sign*1.6
                if self.poly.covers(Point(q)):
                    lines.append(LineString([c, q]))
        cs = [tuple(e['center']) for e in conns]
        lines += [LineString([a, b]) for i, a in enumerate(cs) for b in cs[i+1:]]
        self.walkway = unary_union([l.buffer(.65) for l in lines]) if lines else None

    def free(self, fp, margin=.05):
        return (self.poly.buffer(-.02).covers(fp) and not any(fp.intersects(d) for d in self.doors)
                and (self.walkway is None or not fp.intersects(self.walkway))
                and not any(fp.buffer(margin).intersects(self.p.footprints[i]) for i in self.items)
                and not any(fp.intersects(r) for r in getattr(self, 'reserved', ())))

    def try_add(self, cat, item, x, y, yaw, margin=.05, label=None, z=0.):
        fp = footprint(item, x, y, yaw)
        if not self.free(fp, margin):
            return None
        name = self.p.add(self.r['name'], cat, item, x, y, yaw, z=z, label=label)
        self.items.append(name)
        return name

    def against(self, seg, cat, item, t, gap=.04, label=None):
        """Item centred at fraction t of a wall, back to the wall, front facing into the room."""
        (a, b, n) = seg; yaw = _yaw_facing(n)
        depth = item['y'][1]-item['y'][0]
        p = _along(seg, t)+np.array(n)*(gap+depth/2+.03)
        cy = (item['y'][0]+item['y'][1])/2; c, s = np.cos(yaw), np.sin(yaw)
        off = np.array([-s*cy, c*cy]); cx = (item['x'][0]+item['x'][1])/2; off += np.array([c*cx, s*cx])
        return self.try_add(cat, item, *(p-off), yaw, label=label)

    def wall_length(self, seg):
        return float(np.hypot(seg[1][0]-seg[0][0], seg[1][1]-seg[0][1]))


def whiteboard(room, seg, name, width=2.0):
    (a, b, n) = seg; p = _along(seg, .5); yaw = float(np.arctan2(n[1], n[0]))
    nx, ny = n; pos = [p[0]+nx*.06, p[1]+ny*.06]
    room.p.box(f'{name}_board', [*pos, 1.45], [.015, width/2, .6], '.97 .97 .97 1', yaw=yaw, collide=False)
    room.p.box(f'{name}_frame', [pos[0]-nx*.005, pos[1]-ny*.005, 1.45], [.012, width/2+.03, .63], '.55 .57 .6 1', yaw=yaw, collide=False)
    room.p.box(f'{name}_tray', [pos[0]+nx*.04, pos[1]+ny*.04, .83], [.04, width/2*.8, .012], '.6 .62 .65 1', yaw=yaw, collide=False)


def furnish_room(kind, room, rng, big_table=False):
    walls = _walls(room.r, room.layout)
    front = walls[0][1]; side_a = walls[1][1]; side_b = walls[2][1]; back = walls[3][1]
    x0, y0, x1, y1 = room.r['furnishing_bounds']; cx, cy = (x0+x1)/2, (y0+y1)/2
    W, D = x1-x0, y1-y0
    pf = room.pf
    same = {}

    def unit(cat, **lim):
        """Repeated furniture in one room uses one model (rows of identical desks and chairs)."""
        key = (cat, tuple(sorted(lim.items())))
        if key not in same:
            if cat == 'desk' and lim.get('w', 0) >= 1.5:
                ok = [r for r in pf.index[cat] if 1.15 <= r['x'][1]-r['x'][0] <= lim['w'] and .55 <= r['y'][1]-r['y'][0] <= lim.get('d', 9)
                      and .68 <= r['z'][1]-r['z'][0] <= .85] or [pf.pick(cat, rng, **lim)]
                same[key] = ok[int(rng.integers(len(ok)))]
            elif cat == 'office_chair':
                ok = [r for r in pf.index[cat] if r['z'][1]-r['z'][0] > .9] or pf.index[cat]
                same[key] = ok[int(rng.integers(len(ok)))]
            else:
                same[key] = pf.pick(cat, rng, **lim)
        return same[key]
    computer_ok = bool(pf.index.get('desktop'))

    def monitor_on(desk_name, d, x, y, yaw):
        """Monitor on the desk top: centred on the desk's real footprint, toward its back edge, facing the chair."""
        if not computer_ok:
            return
        mon = pf.pick('desktop', rng, w=1.0, d=.5)
        dw, dd = d['x'][1]-d['x'][0], d['y'][1]-d['y'][0]
        mw, md = mon['x'][1]-mon['x'][0], mon['y'][1]-mon['y'][0]
        if mw > dw-.1 or md > dd-.1:
            return                                   # desk too small for this monitor: leave it bare
        c0 = np.array(room.p.footprints[desk_name].centroid.coords[0])
        front = np.array([np.cos(yaw-np.pi/2), np.sin(yaw-np.pi/2)])     # direction the desk (and chair) face
        q = c0 - front*(dd/2-md/2-.06)
        c, s_ = np.cos(yaw), np.sin(yaw); ox, oy = (mon['x'][0]+mon['x'][1])/2, (mon['y'][0]+mon['y'][1])/2
        q = q - np.array([c*ox-s_*oy, s_*ox+c*oy])                         # prefab origin is not its bbox centre
        room.p.add(room.r['name'], 'desktop', mon, *q, yaw, z=d['z'][1]-d['z'][0], label='monitor')

    def desk_row(seg, n_max, chair='office_chair', desk_w=1.6, computer=True):
        L = room.wall_length(seg); k = max(1, min(n_max, int((L-.6)//(desk_w+.2))))
        for i in range(k):
            t = (i+.5)/k
            d = unit('desk', w=desk_w, d=.9, h=.85)
            name = room.against(seg, 'desk', d, t, label='desk')
            if name is None:
                continue
            (a, b, n) = seg; depth = d['y'][1]-d['y'][0]
            if computer:
                q = _along(seg, t)+np.array(n)*(.07+depth*.35)
                monitor_on(name, d, *q, _yaw_facing(n))
            p = _along(seg, t)+np.array(n)*(depth+.55)
            ch = unit(chair, w=.75, d=.75)
            room.try_add(chair, ch, *p, _yaw_facing(n)+np.pi, margin=-.15, label='chair')

    def desk_pods(along_x, max_pairs=2):
        """Back-to-back desk pairs in the open floor, chairs on both sides, 1.1 m aisles."""
        d0 = unit('desk', w=1.5, d=.8, h=.85); dw = d0['x'][1]-d0['x'][0]; dd = d0['y'][1]-d0['y'][0]
        if along_x:
            xs = np.arange(x0+2.2, x1-2.2+1e-6, dw+.05) if x1-x0 > 4.4 else []
            ys = [cy]
        else:
            ys = np.arange(y0+2.2, y1-2.2+1e-6, dw+.05) if y1-y0 > 4.4 else []
            xs = [cx]
        pairs = [(x, y) for x in xs for y in ys]
        if len(pairs) > max_pairs:
            mid = len(pairs)//2; pairs = pairs[mid-max_pairs//2: mid-max_pairs//2+max_pairs]
        for x, y in pairs:
                for side in (-1, 1):
                    yaw = (0. if along_x else np.pi/2) + (np.pi if side > 0 else 0)   # desk fronts face out of the pod
                    off = np.array([0, side*dd/2]) if along_x else np.array([-side*dd/2, 0])
                    p = np.array([x, y])+off
                    name = room.try_add('desk', d0, *p, yaw, margin=.0, label='pod_desk')
                    if name:
                        monitor_on(name, d0, *(np.array([x, y])+off*.35), yaw)
                        room.try_add('office_chair', unit('office_chair'), *(np.array([x, y])+off*(1+1.0/dd)), yaw+np.pi, margin=-.15, label='chair')

    def group_spot(t, chair_depth, near=None):
        """Position/yaw nearest the room centre (or `near`) for a table with chairs on its local -y side.
        The table plus chair strip must be fully free; the 0.9 m robot-access strip on the +y side only needs to be
        inside the room and clear of furniture (it may overlap a doorway walkway, which the robot uses anyway)."""
        target = np.array(near if near is not None else (cx, cy)); best = None
        for yaw in (0., np.pi/2, np.pi, 3*np.pi/2):
            for gx in np.arange(x0+.5, x1-.5, .2):
                for gy in np.arange(y0+.5, y1-.5, .2):
                    body = dict(t, x=[t['x'][0]-.1, t['x'][1]+.1], y=[t['y'][0]-chair_depth, t['y'][1]])
                    if not room.free(footprint(body, gx, gy, yaw), .05):
                        continue
                    strip = footprint(dict(t, y=[t['y'][1], t['y'][1]+.9]), gx, gy, yaw)
                    if not room.poly.buffer(-.02).covers(strip) or any(strip.intersects(room.p.footprints[i]) for i in room.items):
                        continue
                    dist = np.hypot(gx-target[0], gy-target[1])
                    if best is None or dist < best[0]:
                        best = (dist, gx, gy, yaw)
        return best

    def table_group(t, per_side, chair, label, near=None):
        spot = group_spot(t, .75, near)
        if spot is None:
            return None
        _, gx, gy, yaw = spot
        name = room.try_add('table', t, gx, gy, yaw, label=label)
        if name:
            chairs_around(gx, gy, t['x'][1]-t['x'][0], t['y'][1]-t['y'][0], yaw, per_side, chair=chair)
        return name

    def chairs_around(cx, cy, tw, td, yaw, per_side, chair='office_chair'):
        """Chairs along one long side only (at most 3); the other long side stays open so the robot can reach the table."""
        c, s = np.cos(yaw), np.sin(yaw); per_side = min(per_side, 3); placed = 0
        for side in (-1,):
            for i in range(per_side):
                ch = unit(chair, w=.7, d=.7); cyaw = yaw + (np.pi if side < 0 else 0)   # seat faces the table
                u = (i+.5)/per_side*tw - tw/2; v = side*(td/2+(ch['y'][1]-ch['y'][0])/2-.12)   # seat slightly under the table edge
                x = cx + c*u - s*v; y = cy + s*u + c*v
                ox, oy = (ch['x'][0]+ch['x'][1])/2, (ch['y'][0]+ch['y'][1])/2; cc, ss = np.cos(cyaw), np.sin(cyaw)
                x -= cc*ox-ss*oy; y -= ss*ox+cc*oy                                                  # bbox centre, not prefab origin
                ok_ = room.try_add(chair, ch, x, y, cyaw, margin=-.15, label='chair')
                placed += bool(ok_)
                if not ok_ and os.environ.get('WP_DEBUG'):
                    fp = footprint(ch, x, y, yaw + (0 if side < 0 else np.pi))
                    print('chair fail', room.r['name'], ch['name'], 'poly', room.poly.buffer(-.02).covers(fp), 'door', any(fp.intersects(d) for d in room.doors),
                          'walk', room.walkway is not None and fp.intersects(room.walkway), 'items', [i for i in room.items if fp.buffer(-.15).intersects(room.p.footprints[i])])

    def table_center(w_max, d_max, label='table'):
        t = pf.pick('table', rng, w=w_max, d=d_max)
        yaw = 0. if W >= D else np.pi/2
        return t, yaw, room.try_add('table', t, cx, cy, yaw, label=label)

    def main_table():
        """Big placement table like the house dining table (1.7-2.3 m), chairs on one side, other side open."""
        big = [r for r in pf.index['table'] if 1.7 <= r['x'][1]-r['x'][0] <= 2.3 and .85 <= r['y'][1]-r['y'][0] <= 1.3
               and .7 <= r['z'][1]-r['z'][0] <= .82]
        order = [big[i] for i in rng.permutation(len(big))]
        for t in order:
            if table_group(t, 3, 'chair', 'main_table'):
                return True
        return False

    if big_table and kind != 'lunch_room':
        main_table()
    if kind == 'open_office':
        desk_row(front, 3); desk_row(side_a, 2)
        desk_pods(W >= D, max_pairs=2)
        room.against(back, 'shelf', pf.pick('shelf', rng, w=1.4), .25, label='shelf')
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .9, label='plant')
        room.against(side_b, 'garbage', pf.pick('garbage', rng, w=.5, d=.5), .15, label='bin')
    elif kind == 'meeting_room':
        big = sorted(pf.index['table'], key=lambda r: -(r['x'][1]-r['x'][0]))
        big = [r for r in big if r['x'][1]-r['x'][0] <= min(3.0, max(W, D)-2.4) and r['y'][1]-r['y'][0] <= 1.4][:4]
        first = int(rng.integers(len(big)))
        small = sorted(pf.index['table'], key=lambda r: -(r['x'][1]-r['x'][0]))
        small = [r for r in small if 1.2 <= r['x'][1]-r['x'][0] < 1.9 and r['y'][1]-r['y'][0] <= 1.1 and r['z'][1]-r['z'][0] < .85]
        for t in [big[first]] + big[:first] + big[first+1:] + small[:4]:
            if table_group(t, max(2, int((t['x'][1]-t['x'][0])//.8)), 'office_chair', 'conference_table'):
                break
        # TV on a low stand: try every wall and several spots; otherwise mount it on the wall (no floor footprint)
        tv = pf.pick('tvstand', rng, w=1.6, d=.6, h=.8); screen = pf.pick('television', rng, w=1.4, d=.4)
        sx, sy = (screen['x'][0]+screen['x'][1])/2, (screen['y'][0]+screen['y'][1])/2
        def put_screen(seg, t, z, out):
            (a_, b_, n_) = seg; yw = _yaw_facing(n_); c_, s_ = np.cos(yw), np.sin(yw)
            q = _along(seg, t)+np.array(n_)*(out+(screen['y'][1]-screen['y'][0])/2) - np.array([c_*sx-s_*sy, s_*sx+c_*sy])
            room.p.add(room.r['name'], 'television', screen, *q, yw, z=z, label='tv')
        placed_tv = False
        for seg in (front, side_b, back, side_a):
            for t in (.5, .35, .65, .2, .8):
                if room.against(seg, 'tvstand', tv, t, label='tv_stand'):
                    put_screen(seg, t, tv['z'][1]-tv['z'][0], .07); placed_tv = True; break
            if placed_tv:
                break
        if not placed_tv:
            put_screen(front, .5, 1.0, .02)
        whiteboard(room, side_a, f"wb_{room.r['name']}", 1.8)
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .1, label='plant')
        room.against(back, 'sidetable', pf.pick('sidetable', rng, w=.9, d=.6), .9, label='credenza')
    elif kind == 'private_office':
        desk_row(front, 1, desk_w=1.9)
        room.against(side_a, 'shelf', pf.pick('shelf', rng, w=1.2), .3, label='shelf')
        room.against(side_a, 'shelf', pf.pick('shelf', rng, w=1.2), .75, label='shelf')
        room.against(back, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .3, label='armchair')
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .8, label='plant')
    elif kind == 'supply_room':
        for seg, ts in ((front, (.2, .5, .8)), (side_a, (.25, .75)), (side_b, (.3, .7))):
            for t in ts:
                room.against(seg, 'shelf', pf.pick('shelf', rng, w=1.3), t, label='shelf')
        spot = group_spot(t := pf.pick('table', rng, w=1.8, d=1.0), .1)
        if spot:
            room.try_add('table', t, spot[1], spot[2], spot[3], label='work_table')
    elif kind == 'classroom':
        whiteboard(room, front, f"wb_{room.r['name']}", 2.4)
        (a, b, n) = front; n = np.array(n); along = np.array(b)-np.array(a); L = np.linalg.norm(along); u = along/L
        teacher = _along(front, .82)+n*1.0
        room.try_add('desk', pf.pick('desk', rng, w=1.5, d=.8, h=.9), *teacher, _yaw_facing(-n), label='teacher_desk')
        depth = abs(np.dot([W, D], np.abs(n)))
        legged = [r for r in pf.index['desk'] if r['name'].startswith('RoboTHOR_desk') and r['x'][1]-r['x'][0] <= 1.1 and r['y'][1]-r['y'][0] <= .6]
        if 'student_desk' not in same:
            same['student_desk'] = legged[int(rng.integers(len(legged)))] if legged else unit('desk', w=.95, d=.6, h=.9)
        sd = same['student_desk']; dw = sd['x'][1]-sd['x'][0]
        slim = [r for r in pf.index['chair'] if r['x'][1]-r['x'][0] <= .5 and r['y'][1]-r['y'][0] <= .7]
        if 'student_chair' not in same:
            same['student_chair'] = slim[int(rng.integers(len(slim)))] if slim else unit('chair', w=.5, d=.8)
        # two desk blocks with a 1.3 m centre aisle; keep a 1.4 m strip along the back wall for the walkway
        rows = max(1, min(2, int((depth-2.2-1.4)//1.4)+1))
        per_block = max(1, min(2, int((L/2-.65-.35)//(dw+.5))))
        for r_ in range(rows):
            for side in (-1, 1):
                for c_ in range(per_block):
                    t = L/2 + side*(.65+(c_+.5)*(dw+.5))
                    p = np.array(a)+u*t+n*(2.2+r_*1.6)
                    if room.try_add('desk', sd, *p, _yaw_facing(-n), margin=.02, label='student_desk'):
                        room.try_add('chair', same['student_chair'], *(p+n*.5), _yaw_facing(-n), margin=-.2, label='student_chair')
        room.against(back, 'shelf', pf.pick('shelf', rng, w=1.4), .3, label='cubby')
        room.against(back, 'shelf', pf.pick('shelf', rng, w=1.4), .7, label='cubby')
        room.against(side_a, 'plant', pf.pick('plant', rng, w=.6, d=.6), .9, label='plant')
    elif kind == 'lunch_room':
        main_table()
        room.against(front, 'garbage', pf.pick('garbage', rng, w=.5, d=.5), .1, label='bin')
        room.against(front, 'sidetable', pf.pick('sidetable', rng, w=1.2, d=.6), .6, label='serving_counter')
    elif kind == 'art_room':
        n_t = 1
        yaw = 0. if W >= D else np.pi/2
        for i in range(n_t):
            off = (i-(n_t-1)/2)*(W if W >= D else D)/n_t*.9
            x, y = (cx+off, cy) if W >= D else (cx, cy+off)
            t = unit('table', w=1.8, d=1.1)
            table_group(t, 2, 'stool', 'art_table', near=(x, y))
        room.against(front, 'shelf', pf.pick('shelf', rng, w=1.4), .3, label='supply_shelf')
        room.against(front, 'shelf', pf.pick('shelf', rng, w=1.4), .7, label='supply_shelf')
        room.against(side_a, 'sidetable', pf.pick('sidetable', rng, w=1.0, d=.6), .5, label='side_table')
    elif kind == 'library':
        for seg, ts in ((front, (.2, .5, .8)), (side_a, (.3, .7))):
            for t in ts:
                room.against(seg, 'shelf', pf.pick('shelf', rng, w=1.3), t, label='bookshelf')
        room.against(back, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .25, label='armchair')
        room.against(back, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .55, label='armchair')
        table_group(pf.pick('table', rng, w=1.6, d=1.0), 1, 'chair', 'reading_table')
    return room.items


def restyle_finishes(root, layout_type, variant):
    floor_tex, floor_rgba, wall_rgba = FINISHES[layout_type][variant % len(FINISHES[layout_type])]
    asset = root.find('asset')
    ET.SubElement(asset, 'texture', name='wp_floor_tex', type='2d', file=str(TEX/floor_tex))
    ET.SubElement(asset, 'material', name='wp_floor', texture='wp_floor_tex', texrepeat='2 2', texuniform='true', rgba=floor_rgba, reflectance='0.05')
    ET.SubElement(asset, 'material', name='wp_wall', rgba=wall_rgba)
    for body in root.find('worldbody').findall('body'):
        name = body.get('name', '')
        if name.startswith('floor_') and name != 'floor_room_main':
            for g in body.findall('geom'):
                g.set('material', 'wp_floor'); g.attrib.pop('rgba', None)
        elif re.match(r'^\d+_.+_room_main_\d+$', name):     # walls authored by base_layout.build_scene
            for g in body.findall('geom'):
                g.set('material', 'wp_wall'); g.attrib.pop('rgba', None)
    return dict(floor=floor_tex, floor_rgba=floor_rgba, wall_rgba=wall_rgba)


# ================================================================ demo100 layouts v2 (user, 2026-12-13)
# Room-themed tasks happen in their own room, and each room type must look like itself: its own floor and wall
# finish, its own chairs at the task table, and its own fittings. Wall-hung items (whiteboards, paintings) go on the
# real walls -- the floor polygon's edges -- not on the furnishing rectangle, which lies inside L-shaped rooms
# (v1 boards stood 0.9-1.8 m out in office 4/5 and classroom 5).
ROOM_FINISH = {   # program -> (floor texture, floor tint, wall tint)
    'lunch_room': ('wood/warm_wood_planks.png', '.95 .92 .88 1', '.97 .93 .84 1'),
    'meeting_room': ('flat/dark_blue.png', '.55 .60 .72 1', '.84 .86 .90 1'),
    'open_office': ('others/concrete.png', '.82 .82 .84 1', '.94 .95 .96 1'),
    'private_office': ('wood/walnut_wood_grain.png', '.90 .88 .86 1', '.90 .87 .80 1'),
    'art_room': ('tiles/checkers.png', '.95 .95 .95 1', '.99 .90 .72 1'),
    'classroom': ('tiles/white_square_tiles.png', '.92 .94 .88 1', '.80 .91 .82 1'),
    'library': ('flat/green.png', '.55 .70 .55 1', '.90 .84 .72 1'),          # green carpet (lunch room is wood)
    'supply_room': ('flat/gray.png', '.70 .70 .70 1', '.78 .80 .82 1'),
    'lounge': ('flat/cream.png', '.92 .86 .74 1', '.78 .87 .90 1'),           # cream carpet
}
TABLE_CHAIR = {'lunch_room': 'chair', 'meeting_room': 'office_chair', 'open_office': 'office_chair',
               'art_room': 'stool', 'classroom': 'chair', 'library': 'chair', 'lounge': 'chair', 'supply_room': None,
               'private_office': 'office_chair'}


def wall_spots(room, width, depth=.14, clear=.15):
    """Spots on the real walls (floor-polygon edges = wall centre lines) where a flat item `width` wide fits: clear
    of doorways (opening plus 0.25 m), of floor furniture standing against that wall, and of other wall-hung items.
    Returns [(centre_xy, inward_normal, edge_index)] ordered longest edge first."""
    from shapely.geometry import LineString, Point
    poly = room.poly
    pts = [np.array(p, float) for p in room.r['floor_polygon']]
    doors = [(np.array(e['center'], float), e.get('clear_width_m', 1.0))
             for e in room.layout['connections'] if room.r['name'] in e['rooms']]
    hung = getattr(room, 'hung', [])
    out = []
    edges = sorted(range(len(pts)), key=lambda i: -np.linalg.norm(pts[(i+1) % len(pts)]-pts[i]))
    for i in edges:
        a, b = pts[i], pts[(i+1) % len(pts)]
        L = float(np.linalg.norm(b-a))
        if L < width + 2*clear:
            continue
        u = (b-a)/L; n = np.array([-u[1], u[0]])
        if not poly.covers(Point(*((a+b)/2 + n*.1))):
            n = -n
        for t in sorted(np.arange(width/2+clear, L-width/2-clear+1e-6, .1), key=lambda t: abs(t-L/2)):
            c = a + u*t
            span = LineString([c-u*width/2, c+u*width/2])
            if any(span.distance(Point(*d)) < w/2 + .25 for d, w in doors):
                continue
            strip = span.buffer(depth, cap_style=2).intersection(poly)
            if any(strip.intersects(room.p.footprints[k]) for k in room.items):
                continue
            if any(span.buffer(.1).intersects(h) for h in hung):
                continue
            out.append((c, n, i))
    return out


def hang(room, spot, width):
    from shapely.geometry import LineString
    c, n, _ = spot; u = np.array([n[1], -n[0]])
    room.hung = getattr(room, 'hung', []) + [LineString([c-u*width/2, c+u*width/2])]


def whiteboard_v2(room, name, width=2.0, prefer=None):
    spots = wall_spots(room, width + .1)
    if prefer is not None:
        spots = sorted(spots, key=lambda s: s[2] != prefer)
    if not spots:
        return False
    c, n, i = spots[0]; hang(room, spots[0], width + .1)
    yaw = float(np.arctan2(n[1], n[0]))
    pos = c + n*.042          # wall half-thickness .025 + board half-depth .015 (+2 mm)
    room.p.box(f'{name}_board', [*pos, 1.45], [.015, width/2, .6], '.97 .97 .97 1', yaw=yaw, collide=False)
    room.p.box(f'{name}_frame', [*(pos-n*.005), 1.45], [.012, width/2+.03, .63], '.55 .57 .6 1', yaw=yaw, collide=False)
    room.p.box(f'{name}_tray', [*(pos+n*.04), .83], [.04, width/2*.8, .012], '.6 .62 .65 1', yaw=yaw, collide=False)
    return True


def painting(room, rng, label='painting', bottom=1.15):
    item = room.pf.pick('walldecor', rng, w=1.4, h=1.2)
    w = item['x'][1]-item['x'][0]; depth = item['y'][1]-item['y'][0]
    spots = wall_spots(room, w + .2)
    if not spots:
        return None
    spot = spots[int(rng.integers(min(3, len(spots))))]
    c, n, _ = spot; hang(room, spot, w + .2)
    yaw = _yaw_facing(n); cs, sn = np.cos(yaw), np.sin(yaw)
    p = c + n*(.028 + depth/2)
    cx, cy = (item['x'][0]+item['x'][1])/2, (item['y'][0]+item['y'][1])/2
    p = p - np.array([cs*cx - sn*cy, sn*cx + cs*cy])
    return room.p.add(room.r['name'], 'walldecor', item, *p, yaw, z=bottom, label=label)


# 2026-12-13 (user): a big dining table in an art room / office / library looks fake. Themed task rooms use a
# room-native surface against a wall instead (front open to the room, kept clear 1.6 m deep for the robot);
# meeting and lunch rooms keep their big table, which belongs there.
NATIVE_SURFACE = {   # tables at most 0.78 m deep (a basket at the back of a 0.9 m desk was out of reach)
    'art_room': ('work_table', [('table', 1.1, 1.45, .65, .78)]),
    'classroom': ('teacher_desk', [('table', 1.1, 1.45, .65, .78)]),
    'library': ('reading_table', [('table', 1.1, 1.45, .65, .78)]),
    'open_office': ('desk', [('table', 1.1, 1.45, .65, .78)]),
    'supply_room': ('packing_bench', [('table', 1.1, 1.45, .65, .78)]),
    'lounge': ('console', [('sidetable', 1.0, 1.3, .55, .78), ('table', 1.1, 1.45, .65, .78)]),
}


def _native_surface(room, rng, program):
    label, specs = NATIVE_SURFACE[program]
    walls = _walls(room.r, room.layout)
    if program in ('classroom', 'lounge'):     # the front wall holds the board + student rows / the sofa
        walls = walls[1:]+walls[:1]
    for cat, lo, hi, dlo, dhi in specs:
        rows = [r for r in room.pf.index.get(cat, []) if lo <= r['x'][1]-r['x'][0] <= hi and dlo <= r['y'][1]-r['y'][0] <= dhi
                and .68 <= r['z'][1]-r['z'][0] <= .85]
        for t_ in [rows[i] for i in rng.permutation(len(rows))]:
            w = t_['x'][1]-t_['x'][0]; dpt = t_['y'][1]-t_['y'][0]
            for _, seg in walls:
                (a, b, n) = seg; n_ = np.array(n, float)
                for frac in (.5, .35, .65, .2, .8):
                    c = _along(seg, frac)+n_*(.07+dpt)          # front-edge centre
                    u = np.array([-n_[1], n_[0]])
                    corners = [c+u*(w/2+.4), c-u*(w/2+.4), c-u*(w/2+.4)+n_*1.6, c+u*(w/2+.4)+n_*1.6]
                    strip = Polygon(corners)
                    if not room.poly.buffer(-.02).covers(strip) or any(strip.intersects(room.p.footprints[i]) for i in room.items):
                        continue
                    name = room.against(seg, cat, t_, frac, label=label)
                    if name:
                        room.task_table = dict(name=name, yaw=_yaw_facing(n), outward=[float(n_[0]), float(n_[1])])
                        room.reserved = [strip]
                        return True
    return False


def furnish_room_v2(program, room, rng, task_room=False):
    """Room furniture for layouts v2. The task room gets the big placement table first (chairs on one long side,
    the other side open for the robot) with chairs of its own kind, then the program's fittings."""
    walls = _walls(room.r, room.layout)
    front = walls[0][1]; side_a = walls[1][1]; side_b = walls[2][1]; back = walls[3][1]
    x0, y0, x1, y1 = room.r['furnishing_bounds']; W, D = x1-x0, y1-y0
    pf = room.pf
    room.task_table = None

    def big_table():
        big = [r for r in pf.index['table'] if 1.7 <= r['x'][1]-r['x'][0] <= 2.3 and .85 <= r['y'][1]-r['y'][0] <= 1.3
               and .7 <= r['z'][1]-r['z'][0] <= .82]
        chair = TABLE_CHAIR.get(program, 'chair')
        for t in [big[i] for i in rng.permutation(len(big))]:
            spot = _group_spot(room, t, .75 if chair else .1)
            if spot is None:
                continue
            _, gx, gy, yaw = spot
            name = room.try_add('table', t, gx, gy, yaw, label='main_table')
            if name:
                if chair:
                    _chairs_one_side(room, rng, gx, gy, t, yaw, chair)
                room.task_table = dict(name=name, yaw=yaw, outward=[float(-np.sin(yaw)), float(np.cos(yaw))])
                # 2026-12-13: keep the robot-access side clear of furniture placed later (a student desk and a desk
                # chair landed there in classroom-2/classroom and office-4/open_office: 'No floor route' to the dock).
                # 1.6 m deep and 0.6 m past each end: LinearBot found no route into a 1.17 m gap (classroom-3) -- it
                # must drive in and turn to face the table.
                room.reserved = [footprint(dict(t, x=[t['x'][0]-.6, t['x'][1]+.6], y=[t['y'][1], t['y'][1]+1.6]), gx, gy, yaw)]
                return True
        return False

    if task_room and not (_native_surface(room, rng, program) if program in NATIVE_SURFACE else big_table()):
        return None
    p = program
    if p == 'meeting_room':
        if not task_room:
            big_table()
        tv = pf.pick('tvstand', rng, w=1.6, d=.6, h=.8); screen = pf.pick('television', rng, w=1.4, d=.4)
        for seg in (front, side_b, back, side_a):
            placed = False
            for t in (.5, .35, .65):
                name = room.against(seg, 'tvstand', tv, t, label='tv_stand')
                if name:
                    (a_, b_, n_) = seg; yw = _yaw_facing(n_); c_, s_ = np.cos(yw), np.sin(yw)
                    sx, sy = (screen['x'][0]+screen['x'][1])/2, (screen['y'][0]+screen['y'][1])/2
                    q = _along(seg, t)+np.array(n_)*(.07+(screen['y'][1]-screen['y'][0])/2) - np.array([c_*sx-s_*sy, s_*sx+c_*sy])
                    room.p.add(room.r['name'], 'television', screen, *q, yw, z=tv['z'][1]-tv['z'][0], label='tv')
                    placed = True; break
            if placed:
                break
        whiteboard_v2(room, f"wb_{room.r['name']}", 1.8)
        room.against(back, 'sidetable', pf.pick('sidetable', rng, w=1.2, d=.5), .8, label='credenza')
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .1, label='plant')
    elif p == 'art_room':
        for k in range(3):
            painting(room, rng, label=f'painting')
        room.against(front, 'shelf', pf.pick('shelf', rng, w=1.4), .25, label='supply_shelf')
        room.against(front, 'shelf', pf.pick('shelf', rng, w=1.4), .75, label='supply_shelf')
        room.against(side_a, 'sidetable', pf.pick('sidetable', rng, w=1.0, d=.6), .5, label='drying_table')
        room.against(side_b, 'garbage', pf.pick('garbage', rng, w=.5, d=.5), .2, label='bin')
    elif p == 'classroom':
        whiteboard_v2(room, f"wb_{room.r['name']}", 2.4)
        (a, b, n) = front; n = np.array(n)
        if not task_room:
            room.try_add('desk', pf.pick('desk', rng, w=1.5, d=.8, h=.9), *(_along(front, .82)+n*1.0), _yaw_facing(-n), label='teacher_desk')
        legged = [r for r in pf.index['desk'] if r['name'].startswith('RoboTHOR_desk') and r['x'][1]-r['x'][0] <= 1.1 and r['y'][1]-r['y'][0] <= .6]
        sd = legged[int(rng.integers(len(legged)))] if legged else pf.pick('desk', rng, w=.95, d=.6, h=.9)
        slim = [r for r in pf.index['chair'] if r['x'][1]-r['x'][0] <= .5 and r['y'][1]-r['y'][0] <= .7]
        sc = slim[int(rng.integers(len(slim)))] if slim else pf.pick('chair', rng, w=.5, d=.8)
        u = np.array(b)-np.array(a); L = np.linalg.norm(u); u = u/L
        for t in (.3, .5, .7):
            q = np.array(a)+u*L*t+n*2.2
            if room.try_add('desk', sd, *q, _yaw_facing(-n), margin=.02, label='student_desk'):
                room.try_add('chair', sc, *(q+n*.5), _yaw_facing(-n), margin=-.2, label='student_chair')
        room.against(back, 'shelf', pf.pick('shelf', rng, w=1.4), .3, label='cubby')
        room.against(side_a, 'plant', pf.pick('plant', rng, w=.6, d=.6), .9, label='plant')
    elif p == 'library':
        for seg, ts in ((front, (.2, .5, .8)), (side_a, (.3, .7)), (side_b, (.5,))):
            for t in ts:
                room.against(seg, 'shelf', pf.pick('shelf', rng, w=1.3), t, label='bookshelf')
        room.against(back, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .25, label='armchair')
        room.against(back, 'floorlamp', pf.pick('floorlamp', rng, w=.5, d=.5), .45, label='lamp')
    elif p == 'open_office':
        for seg, k in ((front, 3), (side_a, 2)):
            Lw = room.wall_length(seg); kk = max(1, min(k, int((Lw-.6)//1.8)))
            for i in range(kk):
                d = pf.pick('desk', rng, w=1.6, d=.9, h=.85)
                name = room.against(seg, 'desk', d, (i+.5)/kk, label='desk')
                if name:
                    (a, b, n) = seg; depth = d['y'][1]-d['y'][0]
                    room.try_add('office_chair', pf.pick('office_chair', rng), *(_along(seg, (i+.5)/kk)+np.array(n)*(depth+.55)),
                                 _yaw_facing(n)+np.pi, margin=-.15, label='chair')
                    _monitor(room, rng, name, d, _yaw_facing(n))
        room.against(back, 'shelf', pf.pick('shelf', rng, w=1.4), .3, label='shelf')
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .9, label='plant')
    elif p == 'supply_room':
        for seg, ts in ((front, (.2, .5, .8)), (side_a, (.25, .75)), (side_b, (.3, .7))):
            for t in ts:
                room.against(seg, 'shelf', pf.pick('shelf', rng, w=1.3), t, label='shelf')
        for t in (.2, .45):
            room.against(back, 'box', pf.pick('box', rng, w=.7, d=.6, h=.7), t, label='carton')
    elif p == 'lounge':
        room.against(front, 'sofa', pf.pick('sofa', rng, w=2.2, d=1.0), .5, label='sofa')
        tv = pf.pick('tvstand', rng, w=1.6, d=.6, h=.8)
        room.against(back, 'tvstand', tv, .5, label='tv_stand')
        room.against(side_a, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .3, label='armchair')
        room.against(side_a, 'floorlamp', pf.pick('floorlamp', rng, w=.5, d=.5), .7, label='lamp')
        room.against(side_b, 'plant', pf.pick('plant', rng, w=.7, d=.7), .5, label='plant')
        painting(room, rng); painting(room, rng)
    elif p == 'private_office':
        room.against(front, 'desk', pf.pick('desk', rng, w=1.9, d=.9), .5, label='desk')
        room.against(side_a, 'shelf', pf.pick('shelf', rng, w=1.2), .3, label='shelf')
        room.against(back, 'armchair', pf.pick('armchair', rng, w=1.0, d=1.0), .3, label='armchair')
        room.against(back, 'plant', pf.pick('plant', rng, w=.7, d=.7), .8, label='plant')
        painting(room, rng)
    elif p == 'lunch_room':
        if not task_room:
            big_table()
        room.against(front, 'garbage', pf.pick('garbage', rng, w=.5, d=.5), .1, label='bin')
        room.against(front, 'sidetable', pf.pick('sidetable', rng, w=1.2, d=.6), .6, label='serving_counter')
        room.against(side_a, 'plant', pf.pick('plant', rng, w=.7, d=.7), .5, label='plant')
    return room.items


def _group_spot(room, t, chair_depth):
    """Table position/yaw nearest the room centre with a free chair strip on local -y and a 0.9 m robot strip
    on local +y (inside the room and clear of furniture). Same rule as v1 group_spot."""
    x0, y0, x1, y1 = room.r['furnishing_bounds']; target = np.array([(x0+x1)/2, (y0+y1)/2]); best = None
    for yaw in (0., np.pi/2, np.pi, 3*np.pi/2):
        for gx in np.arange(x0+.5, x1-.5, .2):
            for gy in np.arange(y0+.5, y1-.5, .2):
                body = dict(t, x=[t['x'][0]-.1, t['x'][1]+.1], y=[t['y'][0]-chair_depth, t['y'][1]])
                if not room.free(footprint(body, gx, gy, yaw), .05):
                    continue
                strip = footprint(dict(t, y=[t['y'][1], t['y'][1]+.9]), gx, gy, yaw)
                if not room.poly.buffer(-.02).covers(strip) or any(strip.intersects(room.p.footprints[i]) for i in room.items):
                    continue
                dist = np.hypot(gx-target[0], gy-target[1])
                if best is None or dist < best[0]:
                    best = (dist, gx, gy, yaw)
    return best


def _chairs_one_side(room, rng, cx, cy, t, yaw, chair, per_side=3):
    tw, td = t['x'][1]-t['x'][0], t['y'][1]-t['y'][0]
    per_side = max(2, min(per_side, int(tw//.7)))
    c, s = np.cos(yaw), np.sin(yaw)
    ok = [r for r in room.pf.index[chair] if (chair != 'office_chair' or r['z'][1]-r['z'][0] > .9)
          and r['x'][1]-r['x'][0] <= .7 and r['y'][1]-r['y'][0] <= .75] or room.pf.index[chair]
    ch = ok[int(rng.integers(len(ok)))]
    for i in range(per_side):
        cyaw = yaw + np.pi
        u = (i+.5)/per_side*tw - tw/2; v = -(td/2+(ch['y'][1]-ch['y'][0])/2-.12)
        x = cx + c*u - s*v; y = cy + s*u + c*v
        ox, oy = (ch['x'][0]+ch['x'][1])/2, (ch['y'][0]+ch['y'][1])/2; cc, ss = np.cos(cyaw), np.sin(cyaw)
        room.try_add(chair, ch, x-(cc*ox-ss*oy), y-(ss*ox+cc*oy), cyaw, margin=-.15, label='chair')


def _monitor(room, rng, desk_name, d, yaw):
    if not room.pf.index.get('desktop'):
        return
    mon = room.pf.pick('desktop', rng, w=1.0, d=.5)
    dw, dd = d['x'][1]-d['x'][0], d['y'][1]-d['y'][0]
    mw, md = mon['x'][1]-mon['x'][0], mon['y'][1]-mon['y'][0]
    if mw > dw-.1 or md > dd-.1:
        return
    c0 = np.array(room.p.footprints[desk_name].centroid.coords[0])
    front = np.array([np.cos(yaw-np.pi/2), np.sin(yaw-np.pi/2)])
    q = c0 - front*(dd/2-md/2-.06)
    c, s_ = np.cos(yaw), np.sin(yaw); ox, oy = (mon['x'][0]+mon['x'][1])/2, (mon['y'][0]+mon['y'][1])/2
    q = q - np.array([c*ox-s_*oy, s_*ox+c*oy])
    room.p.add(room.r['name'], 'desktop', mon, *q, yaw, z=d['z'][1]-d['z'][0], label='monitor')


def restyle_rooms(root, layout):
    """Per-room floor and wall finish by program (v2). The kitchen keeps its authored look."""
    asset = root.find('asset'); made = {}
    report = {}
    for r in layout['rooms']:
        prog = r.get('program')
        if r['name'] == 'kitchen' or prog not in ROOM_FINISH:
            continue
        if prog not in made:
            tex, frgba, wrgba = ROOM_FINISH[prog]
            ET.SubElement(asset, 'texture', name=f'v2_{prog}_floor_tex', type='2d', file=str(TEX/tex))
            ET.SubElement(asset, 'material', name=f'v2_{prog}_floor', texture=f'v2_{prog}_floor_tex', texrepeat='2 2', texuniform='true', rgba=frgba, reflectance='0.05')
            ET.SubElement(asset, 'material', name=f'v2_{prog}_wall', rgba=wrgba)
            made[prog] = True
        for body in root.find('worldbody').findall('body'):
            name = body.get('name', '')
            if name == f"floor_{r['name']}_room_main":
                for g in body.findall('geom'):
                    g.set('material', f'v2_{prog}_floor'); g.attrib.pop('rgba', None)
            elif re.match(rf"^\d+_{re.escape(r['name'])}_room_main_\d+$", name):
                for g in body.findall('geom'):
                    g.set('material', f'v2_{prog}_wall'); g.attrib.pop('rgba', None)
        report[r['name']] = dict(program=prog, finish=ROOM_FINISH[prog])
    return report


def ground_bodies(scene_xml, tree, base_z, rename=None, footprints=None):
    """2026-12-13 (user: 'this sofa seems to be floating'): the prefab index z bounds do not match the compiled
    geometry for many prefabs (up to 0.33 m off). Compile the scene, measure each placed body's lowest geom point
    and move the body so it rests at its intended height (floor, or the top of the desk/stand it sits on)."""
    import mujoco
    from cross_episode_sim.generation.appearance import solid_vertices
    tree.write(scene_xml)
    m = mujoco.MjModel.from_xml_path(str(scene_xml)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    low = {}; high = {}
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b and m.body_parentid[b] != 0:
            b = m.body_parentid[b]
        nm = m.body(b).name
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            # without THOR's stray ~1 mm slivers, which sit up to 40 cm below the model (every bin floated 10 cm)
            w = solid_vertices(m, d, g)
            if not len(w):
                continue
            z, zt = float(w[:, 2].min()), float(w[:, 2].max())
        else:
            a = m.geom_aabb[g]; R = d.geom_xmat[g].reshape(3, 3); z = float(d.geom_xpos[g][2] + (R@a[:3])[2] - (np.abs(R)@a[3:])[2])
            zt = float(d.geom_xpos[g][2] + (R@a[:3])[2] + (np.abs(R)@a[3:])[2])
        low[nm] = min(low.get(nm, z), z)
        high[nm] = max(high.get(nm, zt), zt)
    rename = rename or {}; world = tree.getroot().find('worldbody'); moved = {}; footprints = footprints or {}
    # floor pieces first, then pieces standing on another piece (monitor on a desk, tv on a stand): those rest on
    # the support's measured top after the support moved
    order = sorted(base_z, key=lambda k: base_z[k] > .01)
    for name in order:
        want = base_z[name]; cur = rename.get(name, name)
        body = world.find(f"body[@name='{cur}']")
        if body is None or cur not in low:
            continue
        if want > .01 and name in footprints:
            c = footprints[name].centroid
            sup = [k for k, fp in footprints.items() if k != name and base_z.get(k, 1) <= .01 and fp.contains(c)]
            if sup:
                sc = rename.get(sup[0], sup[0])
                if sc in high:
                    want = high[sc] + moved.get(sc, 0.) + .003
        dz = want - low[cur]
        if abs(dz) > .002:
            pos = [float(v) for v in body.get('pos').split()]; pos[2] += dz
            body.set('pos', ' '.join(f'{v:.6g}' for v in pos)); moved[cur] = round(dz, 3)
    return moved
