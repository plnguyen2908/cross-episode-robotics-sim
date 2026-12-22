"""Write fixed-house datagen files for the approved office/classroom layouts (runs/layouts, 2026-12-12).

Geometry is unchanged. The lunch room (big-table placement room) is renamed to the datagen room name
'dining' (the room that had that name takes the lunch room's old name), and the lunch table's wrapper body
becomes 'dining_table_dining_room_main', the support body datagen resolves for 'dining_table'. Support and
contact lookups use the whole body subtree, so the prefab's nested bodies stay as they are.

  python scripts/demo100_house_folders.py runs/layouts
"""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

FILES = ('static_native_scene.xml', 'base_layout.json', 'room_graph.json', 'base_layout_validation.json',
         'resolved_route.json', 'room_doors.json', 'dining_transforms.json')


def swapper(a, b):
    """Swap room names a <-> b where they appear as name tokens (bounded by _ / quotes / string ends)."""
    if a == b:
        return lambda s: s
    pat = re.compile(r'(?<![A-Za-z0-9])(' + re.escape(a) + '|' + re.escape(b) + r')(?![A-Za-z0-9])')
    return lambda s: pat.sub(lambda m: b if m.group(1) == a else a, s)


def swap_json(obj, f):
    if isinstance(obj, dict):
        return {f(k): swap_json(v, f) for k, v in obj.items()}
    if isinstance(obj, list):
        return [swap_json(v, f) for v in obj]
    return f(obj) if isinstance(obj, str) else obj


def route(layout):
    graph = {}
    for e in layout['connections']:
        a, b = e['rooms']
        graph.setdefault(a, []).append((b, e)); graph.setdefault(b, []).append((a, e))
    prev = {'kitchen': None}; todo = ['kitchen']
    while todo:
        a = todo.pop(0)
        for b, e in graph.get(a, []):
            if b not in prev:
                prev[b] = (a, e); todo.append(b)
    rooms, doors = ['dining'], []
    while prev[rooms[-1]]:
        a, e = prev[rooms[-1]]; rooms.append(a); doors.append(e['door'])
    rooms.reverse(); doors.reverse()
    return {'strategy': 'default', 'rooms': rooms, 'doors': doors,
            'initial_states': {d: 'open' for d in doors}, 'blocked_shortcut': None, 'doors_to_open': []}


def convert(folder):
    layout = json.loads((folder/'base_layout.json').read_text())
    if (folder/'accepted.json').exists():
        print(folder, 'already converted'); return
    lunch = layout['lunch_room']
    f = swapper(lunch, 'dining')
    tree = ET.parse(folder/'scene.xml'); root = tree.getroot()
    for node in root.iter():
        for k, v in list(node.attrib.items()):
            if k != 'file':
                node.set(k, f(v))
    tables = [b for b in root.iter('body') if re.fullmatch(r'wp_dining_main_table_\d+', b.get('name', ''))]
    assert len(tables) == 1, [b.get('name') for b in tables]
    tables[0].set('name', 'dining_table_dining_room_main')
    tree.write(folder/'static_native_scene.xml')
    layout = swap_json(layout, f); layout['lunch_room'] = 'dining'; layout['lunch_room_original_name'] = lunch
    (folder/'base_layout.json').write_text(json.dumps(layout, indent=2))
    (folder/'room_graph.json').write_text(json.dumps(layout, indent=2))
    report = json.loads((folder/'preview_report.json').read_text())
    report = swap_json(report, f)
    (folder/'preview_report.json').write_text(json.dumps(report, indent=1))
    (folder/'base_layout_validation.json').write_text(json.dumps(
        {'accepted_seed': layout.get('accepted_seed'), 'layout_type': layout.get('layout_type'),
         'base_circulation': [r.get('circulation') for r in report['rooms'] if r.get('circulation')]}, indent=1, default=str))
    (folder/'resolved_route.json').write_text(json.dumps(route(layout)))
    (folder/'dining_transforms.json').write_text('[]')
    sha = {n: hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in FILES}
    (folder/'accepted.json').write_text(json.dumps({
        'room_names': [r['name'] for r in layout['rooms']], 'candidate': str(folder), 'file_sha256': sha,
        'static_validation': True, 'physical_task_success': False, 'house_id': sha['static_native_scene.xml'],
        'layout_type': layout.get('layout_type')}, indent=2))
    print(folder, 'lunch', lunch, '-> dining; route', route(layout)['rooms'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root', type=Path)
    a = ap.parse_args()
    for kind in ('office', 'classroom'):
        for n in (2, 3, 4, 5):
            convert(a.root/kind/f'rooms_{n}')


if __name__ == '__main__':
    main()
