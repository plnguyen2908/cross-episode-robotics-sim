"""Build and render office / classroom layout previews (2-5 rooms), one per (layout type, room count).

  ROBOCASA_DIR=... python scripts/preview_workplace_layouts.py --out /nobackup3/le/layouts/preview --only office:3
"""
import argparse, importlib.util, json, os, sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cross_episode_sim.generation.workplace_layout import PROGRAMS, Prefabs, Placer, Room, furnish_room, restyle_finishes
from cross_episode_sim.generation.base_layout import kitchen_bounds, build_scene
from cross_episode_sim.generation.circulation import validate_room_circulation

from cross_episode_sim.paths import RUNS_DIR  # noqa: E402
V4 = RUNS_DIR
KITCHENS = {2: V4/'all_open_fixed_v3/houses/fine_tuning/rooms_2/candidates/000000/authored_kitchen.xml',
            3: V4/'all_open_fixed_v4/houses/test_new_map/rooms_3/candidates/000000/authored_kitchen.xml',
            4: V4/'all_open_fixed_v4/houses/dev_new_map/rooms_4/candidates/000000/authored_kitchen.xml',
            5: V4/'all_open_fixed_v4/houses/test_new_map/rooms_5/candidates/000000/authored_kitchen.xml'}
STYLE = {('office', 2): 2, ('office', 3): 3, ('office', 4): 4, ('office', 5): 5,
         ('classroom', 2): 6, ('classroom', 3): 7, ('classroom', 4): 8, ('classroom', 5): 9}
# v4 test-split restyle script (appearance-split worktree, not on main); only needed to re-render previews.
RESTYLE = os.environ.get('CES_RESTYLE_SCRIPT', str(Path(__file__).with_name('v4_restyle_test_same_map.py')))


def kitchen_style(root, style):
    spec = importlib.util.spec_from_file_location('restyle', RESTYLE); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.retexture(root, style)


def sample(kind, n, seed, bounds):
    from cross_episode_sim.generation.growth_layout import sample_growth_layout
    from cross_episode_sim.generation.two_room_layout import sample_two_room_layout
    rng = np.random.default_rng(seed)
    for attempt in range(60):
        s = int(rng.integers(0, 2**31-1))
        try:
            layout = sample_two_room_layout(s, bounds, room_area=44.) if n == 2 else sample_growth_layout(s, bounds, n, 5., .15, room_area=44.)
        except ValueError:
            continue
        rooms = layout['rooms']; prog = PROGRAMS[kind][n]
        rooms[0]['program'] = prog[0]
        doors = lambda r: sum(1 for e in layout['connections'] if r['name'] in e['rooms'])
        # main room (open office / classroom) = fewest doorways, then largest; hub rooms take through-traffic programs
        main = {'office': 'open_office', 'classroom': 'classroom'}[kind]
        others = sorted(rooms[1:], key=lambda r: (doors(r), -Polygon_area(r)))
        if 'lunch_room' in prog:
            # lunch room (the placement room) = the room farthest from the kitchen by doorway hops;
            # with 3+ rooms it must not share a doorway with the kitchen
            hops = {'kitchen': 0}; frontier = ['kitchen']
            while frontier:
                nxt = []
                for a in frontier:
                    for e in layout['connections']:
                        if a in e['rooms']:
                            b = [x for x in e['rooms'] if x != a][0]
                            if b not in hops:
                                hops[b] = hops[a]+1; nxt.append(b)
                frontier = nxt
            if n >= 3 and max(hops.values()) < 2:
                continue
            # walking distance kitchen centre -> doorways -> room centre (Dijkstra over doorway centres)
            from shapely.geometry import Polygon as _P
            poly = {r['name']: _P(r['floor_polygon']) for r in rooms}
            cen = {k: np.array(v.representative_point().coords[0]) for k, v in poly.items()}
            dist = {'kitchen': (0., cen['kitchen'])}; todo = ['kitchen']
            while todo:
                todo.sort(key=lambda k: dist[k][0]); a_ = todo.pop(0)
                for e in layout['connections']:
                    if a_ in e['rooms']:
                        b_ = [x for x in e['rooms'] if x != a_][0]; c = np.array(e['center'])
                        d_ = dist[a_][0] + np.linalg.norm(dist[a_][1]-c)
                        if b_ not in dist or d_ < dist[b_][0]:
                            dist[b_] = (d_, c); todo.append(b_)
            walk = {k: v[0]+np.linalg.norm(v[1]-cen[k]) for k, v in dist.items()}
            touches = {k for k, v in poly.items() if k != 'kitchen' and v.buffer(.3).intersection(poly['kitchen'].buffer(.3)).area > .3}
            far = [r for r in rooms[1:] if not (n >= 4 and r['name'] in touches)]
            if not far:
                continue                                  # 4-5 rooms: lunch room must not touch the kitchen at all
            dining = max(far, key=lambda r: walk.get(r['name'], 0))
            dining['program'] = 'lunch_room'; others = [r for r in others if r is not dining]
            prog = [p for p in prog if p != 'lunch_room']
        order = [main] + [p for p in prog[1:] if p != main]
        quiet = {'private_office': 0, 'art_room': 0, 'meeting_room': 1, 'library': 2, 'supply_room': 3, 'lunch_room': 3}
        order = [main] + sorted(order[1:], key=lambda p: quiet.get(p, 1))
        for r, p in zip(others, order):
            r['program'] = p
        for r in rooms:
            r['room_type'] = r['program']           # skip house furnishing in build_scene
        layout['layout_type'] = kind; layout['accepted_seed'] = s
        layout['lunch_room'] = next(r['name'] for r in rooms if r['program'] == 'lunch_room'); layout['lunch_hops'] = hops.get(layout['lunch_room'], 1) if n >= 2 else 1; layout['lunch_walk_m'] = round(float(walk.get(layout['lunch_room'], 0)), 1) if 'walk' in dir() else None; layout['lunch_touches_kitchen'] = layout['lunch_room'] in touches if 'touches' in dir() else True
        return layout
    raise ValueError('no layout')


def Polygon_area(r):
    from shapely.geometry import Polygon
    return Polygon(r['floor_polygon']).area


def build(kind, n, out, prefabs, seed):
    src = KITCHENS[n]; bounds = kitchen_bounds(src)
    rng = np.random.default_rng(seed)
    for attempt in range(25):
        layout = sample(kind, n, int(rng.integers(1 << 30)), bounds)
        folder = out/f'{kind}_rooms_{n}'; folder.mkdir(parents=True, exist_ok=True)
        build_scene(src, folder/'scene.xml', layout)
        tree = ET.parse(folder/'scene.xml'); root = tree.getroot(); world = root.find('worldbody')
        for b in list(world.findall('body')):   # the house dining set; workplaces get their own furniture
            nm = b.get('name', '')
            if '_dining_room_' in nm and nm.startswith(('dining_table_', 'table_leg_', 'dining_leg_', 'chair_')):
                world.remove(b)
        placer = Placer(root); report = dict(rooms=[])
        ok = True
        for r in layout['rooms']:
            if r['name'] == 'kitchen':
                report['rooms'].append(dict(name=r['name'], program=r['program'], furniture=[])); continue
            room = Room(r, layout, placer, prefabs, np.random.default_rng(seed+hash(r['name']) % 997))
            items = furnish_room(r['program'], room, room.rng, big_table=r['program'] == 'lunch_room')
            if r['program'] == 'lunch_room' and not any('_main_table_' in i for i in items):
                ok = False; report['reject'] = f"no space for the big table in {r['name']}"; break
            dropped = []
            while True:   # same doorway/circulation check as houses; drop the last-placed pieces until it passes
                try:
                    circ = validate_room_circulation(r, layout['connections'], [placer.footprints[i] for i in items]); break
                except ValueError as e:
                    if len(items) <= 4:
                        circ = None; report['reject'] = str(e); break
                    gone = items.pop(); dropped.append(gone)
                    body = world.find(f"body[@name='{gone}']")
                    if body is not None:
                        world.remove(body)
                    for extra in [b for b in world.findall('body') if b.get('name', '').startswith(f"wp_{r['name']}_monitor")]:
                        pass
            if circ is None:
                ok = False; break
            r['furniture'] = items
            report['rooms'].append(dict(name=r['name'], program=r['program'], furniture=items, dropped=dropped, circulation=circ))
        if not ok:
            print('reject', kind, n, report['reject'], flush=True); continue
        report['finishes'] = restyle_finishes(root, kind, n)
        report['kitchen_style'] = kitchen_style(root, STYLE[(kind, n)])['kitchen_texture_style']
        tree.write(folder/'scene.xml')
        (folder/'base_layout.json').write_text(json.dumps(layout, indent=1))
        (folder/'preview_report.json').write_text(json.dumps(report, indent=1, default=str))
        return folder, layout, report
    raise ValueError(f'{kind} {n}: no layout passed circulation')


def render(folder, layout):
    import mujoco, cv2
    from cross_episode_sim.robot.observations import onboard_scene_option
    if os.environ.get('CES_VISUALS', 'baked') != 'plain' and os.environ.get('CES_BAKED_DIR'):
        # Blender-baked look (ambient occlusion), from a private cache; missing parts are baked on first load
        from cross_episode_sim.visuals.baked import apply_baked_visuals
        spec = mujoco.MjSpec.from_file(str(folder/'scene.xml')); m = spec.compile()
        rep = apply_baked_visuals(spec, m); m = spec.compile()
        (folder/'bake_report.json').write_text(json.dumps(rep, default=str, indent=1))
    else:
        m = mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    m.vis.global_.offwidth = 1600; m.vis.global_.offheight = 1200
    opt = onboard_scene_option()
    pts = np.array([p for r in layout['rooms'] for p in r['floor_polygon']]); lo, hi = pts.min(0), pts.max(0)
    shots = {}
    with mujoco.Renderer(m, 1200, 1600) as R:
        cam = mujoco.MjvCamera(); cam.lookat[:] = [*(lo+hi)/2, 0]; cam.elevation = -90; cam.azimuth = 90
        fov = np.radians(m.vis.global_.fovy); ext = hi-lo
        cam.distance = float(max(ext[0]/(1600/1200), ext[1])/2/np.tan(fov/2)*1.08)
        R.update_scene(d, cam, opt)
        # hide ceilings/upper walls for the plan view by clipping: render from above is fine with open tops
        shots['plan'] = R.render()[..., ::-1]
    with mujoco.Renderer(m, 720, 1080) as R:
        for r in layout['rooms']:
            x0, y0, x1, y1 = r['furnishing_bounds']; c = np.array([(x0+x1)/2, (y0+y1)/2])
            # eye inside the room, high in the corner farthest from its doorways, looking at the room centre
            doors = [np.array(e['center']) for e in layout['connections'] if r['name'] in e['rooms']]
            corners = [np.array([x, y]) for x in (x0+.35, x1-.35) for y in (y0+.35, y1-.35)]
            eye = max(corners, key=lambda q: min([np.linalg.norm(q-dd) for dd in doors] or [9]))
            eye3 = np.array([*eye, 2.45]); look = np.array([*c, .45]); v = look-eye3
            cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = float(np.linalg.norm(v))
            cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0]))); cam.elevation = float(np.degrees(np.arcsin(v[2]/np.linalg.norm(v))))
            R.update_scene(d, cam, opt); shots[r['name']] = R.render()[..., ::-1]
    for k, img in shots.items():
        cv2.imwrite(str(folder/f'view_{k}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return shots


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--only', nargs='*'); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--render-only', action='store_true', help='re-render existing layout folders (e.g. with CES_BAKED_DIR set)')
    a = ap.parse_args(); prefabs = Prefabs()
    for kind in ('office', 'classroom'):
        for n in (2, 3, 4, 5):
            if a.only and f'{kind}:{n}' not in a.only:
                continue
            if a.render_only:
                folder = a.out/f'{kind}_rooms_{n}'
                render(folder, json.loads((folder/'base_layout.json').read_text())); print(kind, n, 'rendered', flush=True); continue
            folder, layout, report = build(kind, n, a.out, prefabs, a.seed + 100*n + (0 if kind == 'office' else 50))
            render(folder, layout)
            print(kind, n, folder, [(r['program'], len(r['furniture'])) for r in report['rooms']], flush=True)


if __name__ == '__main__':
    main()
