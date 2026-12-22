"""demo100 layouts v2 (user, 2026-12-13): one variant per (approved office/classroom architecture, task room).

The approved architectures (runs/layouts, 2026-12-12: room shapes, doorways, kitchen) stay. The task room -- the
room named 'dining' after scripts/demo100_house_folders.py, i.e. the approved lunch room, farthest walk from the
kitchen -- is furnished as the theme room (art room, meeting room, ...) or as the lunch room, with the big
placement table renamed to the support body datagen resolves ('dining_table_dining_room_main'). Every room gets the
finish and fittings of its program (workplace_layout.furnish_room_v2 / restyle_rooms); wall-hung items go on real
walls. The open table side is saved as base_layout['dining_outward'] for the configs.

  python scripts/demo100_layouts_v2.py --out <data>/datagen/layouts [--only office:4:meeting_room] [--render]
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import zlib
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO/'scripts'))
from cross_episode_sim.generation.workplace_layout import ground_bodies, Prefabs, Placer, Room, furnish_room_v2, restyle_rooms  # noqa: E402
from cross_episode_sim.generation.base_layout import build_scene  # noqa: E402
from cross_episode_sim.generation.circulation import validate_room_circulation  # noqa: E402
from cross_episode_sim.generation.demo100_tasks import THEME_KIND  # noqa: E402
from preview_workplace_layouts import KITCHENS, STYLE, kitchen_style, render  # noqa: E402
from demo100_house_folders import route  # noqa: E402

from cross_episode_sim.paths import DATAGEN_DIR  # noqa: E402
APPROVED = DATAGEN_DIR/'layouts_v1'   # the 8 office/classroom layouts approved 2026-12-12
FILES = ('static_native_scene.xml', 'base_layout.json', 'room_graph.json', 'base_layout_validation.json',
         'resolved_route.json', 'room_doors.json', 'dining_transforms.json')


def programs_for(kind):
    return ['lunch_room'] + [p for p, k in THEME_KIND.items() if k == kind]


def build(kind, n, program, out, prefabs, tries=12):
    src_folder = APPROVED/kind/f'rooms_{n}'
    base = json.loads((src_folder/'base_layout.json').read_text())
    folder = out/kind/f'rooms_{n}'/program
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        layout = deepcopy(base)
        for r in layout['rooms']:
            if r['name'] == 'dining':
                r['program'] = program
            elif r.get('program') == program:
                r['program'] = 'lunch_room'          # the theme room moved into the task room
            r['room_type'] = r.get('program', 'break_room')
        build_scene(KITCHENS[n], folder/'scene.xml', layout)
        tree = ET.parse(folder/'scene.xml'); root = tree.getroot(); world = root.find('worldbody')
        for b in list(world.findall('body')):   # the house dining set; workplaces get their own furniture
            nm = b.get('name', '')
            if '_dining_room_' in nm and nm.startswith(('dining_table_', 'table_leg_', 'dining_leg_', 'chair_')):
                world.remove(b)
        placer = Placer(root); report = dict(rooms=[], attempt=attempt); ok = True; table = None
        for r in layout['rooms']:
            if r['name'] == 'kitchen':
                continue
            seed = zlib.crc32(f"{kind}:{n}:{program}:{r['name']}:{attempt}".encode())
            room = Room(r, layout, placer, prefabs, np.random.default_rng(seed))
            items = furnish_room_v2(r['program'], room, room.rng, task_room=r['name'] == 'dining')
            if items is None:
                ok = False; report['reject'] = f"no space for the task table in {r['name']}"; break
            if r['name'] == 'dining':
                table = room.task_table
            dropped = []
            while True:   # doorway/circulation check as in v1; drop the last-placed pieces (never the task table)
                try:
                    circ = validate_room_circulation(r, layout['connections'], [placer.footprints[i] for i in items]); break
                except ValueError as e:
                    if len(items) <= 1 or (table and items[-1] == table['name']):
                        circ = None; report['reject'] = str(e); break
                    gone = items.pop(); dropped.append(gone)
                    body = world.find(f"body[@name='{gone}']")
                    if body is not None:
                        world.remove(body)
            if circ is None:
                ok = False; break
            r['furniture'] = items
            report['rooms'].append(dict(name=r['name'], program=r['program'], furniture=items, dropped=dropped,
                                        hung=len(getattr(room, 'hung', [])), circulation=circ))
        if not ok:
            print('reject', kind, n, program, report.get('reject'), flush=True); continue
        report['finishes'] = restyle_rooms(root, layout)
        report['kitchen_style'] = kitchen_style(root, STYLE[(kind, n)])['kitchen_texture_style']
        body = world.find(f"body[@name='{table['name']}']")
        body.set('name', 'dining_table_dining_room_main')
        report['grounded'] = ground_bodies(folder/'scene.xml', tree, placer.base_z, {table['name']: 'dining_table_dining_room_main'}, placer.footprints)
        tree.write(folder/'scene.xml'); tree.write(folder/'static_native_scene.xml')
        layout['dining_outward'] = table['outward']; layout['task_room_program'] = program
        layout['layouts_v2'] = dict(source=str(src_folder), note='refurnished 2026-12-13 (room themes, real-wall boards)')
        (folder/'base_layout.json').write_text(json.dumps(layout, indent=1))
        (folder/'room_graph.json').write_text(json.dumps(layout, indent=1))
        (folder/'preview_report.json').write_text(json.dumps(report, indent=1, default=str))
        (folder/'base_layout_validation.json').write_text(json.dumps(
            {'accepted_seed': layout.get('accepted_seed'), 'layout_type': kind,
             'base_circulation': [r.get('circulation') for r in report['rooms'] if r.get('circulation')]}, indent=1, default=str))
        (folder/'resolved_route.json').write_text(json.dumps(route(layout)))
        (folder/'dining_transforms.json').write_text('[]')
        shutil.copyfile(src_folder/'room_doors.json', folder/'room_doors.json')
        sha = {f: hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in FILES}
        (folder/'accepted.json').write_text(json.dumps({
            'room_names': [r['name'] for r in layout['rooms']], 'candidate': str(folder), 'file_sha256': sha,
            'static_validation': True, 'physical_task_success': False, 'house_id': sha['static_native_scene.xml'],
            'layout_type': kind, 'task_room_program': program}, indent=2))
        print('built', kind, n, program, 'attempt', attempt, 'outward', np.round(table['outward'], 2).tolist(), flush=True)
        return folder, layout
    raise ValueError(f'{kind} {n} {program}: no variant passed')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--only', nargs='*')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args(); prefabs = Prefabs()
    for kind in ('office', 'classroom'):
        for n in (2, 3, 4, 5):
            for program in programs_for(kind):
                if a.only and not any(re.fullmatch(o.replace('*', '.*'), f'{kind}:{n}:{program}') for o in a.only):
                    continue
                try:
                    folder, layout = build(kind, n, program, a.out, prefabs)
                except ValueError as e:
                    print('FAIL', e, flush=True); continue
                if a.render:
                    render(folder, layout)


if __name__ == '__main__':
    main()
