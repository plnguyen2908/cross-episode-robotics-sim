"""Independent shared-scene construction for physical composite episodes."""
import copy
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from cross_episode_sim.paths import GRASP_SWEEP_DIR
from cross_episode_sim.tasks.breakfast.scene import (
    OUTWARD,
    SUPPORTS,
    allocate_sites,
    category,
    merge_object,
    read_qualified,
    support_bounds,
)

CATEGORIES = {
    'cup': {'cup', 'mug', 'glass_cup'}, 'bowl': {'bowl'},
    'pot': {'pot'}, 'food_container': {'tupperware'},
    'drink_bottle': {'juice', 'bottle'}, 'snack_box': {'cracker_box', 'cereal'},
    'basket': {'basket'},
    'mug': {'mug'},   # demo100 (2026-12-12): mugs as their own category; 'cup' keeps its old pool
}


DRAWER_START_MAX_HEIGHT = .105


def select_assets(specification, params, rows=None, rejected=None):
    """Select repeatable instances; do not relabel unrelated assets as groceries."""
    if rows is None:
        rows = json.loads((GRASP_SWEEP_DIR / 'current_results.json').read_text())
    requests = dict(specification['objects'])
    for cat, count in specification.get('extra_objects', {}).items():
        requests.update({f'extra_{cat}_{i+1:02d}': dict(category=cat, support='kitchen_counter')
                         for i in range(count)})
    selected = {}
    pools = {}
    for cat in sorted({o['category'] for o in requests.values()}):
        stove_cookware = cat == 'pot' and {'burner_1', 'burner_2'} <= set(specification.get('fixtures', []))
        allowed = {'pot', 'pan', 'saucepan', 'kettle'} if stove_cookware else CATEGORIES[cat]
        requested = params.get('asset_categories', {}).get(cat)
        if requested is not None:
            if requested not in allowed:
                raise ValueError(f'{requested} is not a supported asset type for {cat}')
            allowed = {requested}
        pool = [r for r in rows if r.get('placement_passes', 0) > 0
                and category(r) in allowed]
        # demo100: the cookware that failed loaded transport is excluded for every pot, not only stove tasks
        # (Pot057 slipped out of LinearBot's two-hand pinch, 2026-12-12).
        if cat == 'pot' and params.get('demo100') is not None:
            pool = [r for r in pool if r['asset'].split('/')[-1] not in {'Pot057', 'Pan_8', 'Pan_28'}]
            if str(params['demo100'].get('task_id', '')).startswith('linearbot_'):
                # LinearBot's two-hand pinch held the MolmoSpaces pots (user's warm-pots pass, Pot_19) but dropped
                # RoboCasa Pot057/Pot064 in transit (2026-12-12).
                pool = [r for r in pool if r['asset'].split('/')[-1] in {'Pot_19', 'Pot_22'}]
        if (cat == 'cup' and params.get('demo100') is not None
                and str(params['demo100'].get('task_id', '')).startswith('linearbot_')):
            # Glass cups slip out of LinearBot's pinch; once the drawer height limit sorted cups by height the
            # short GlassCup022 was chosen for every drawer task and dropped (2026-12-12).
            pool = [r for r in pool if category(r) != 'glass_cup']
        if stove_cookware:
            retained = []
            for row in pool:
                reason = None
                if 'lid' in row['asset'].lower():
                    reason = 'lid is not stovetop cookware'
                elif row['asset'].split('/')[-1] in {'Pot057', 'Pan_8', 'Pan_28'}:
                    reason = 'failed stove grasp or loaded transport qualification'
                elif category(row) == 'kettle' and row['source'] != 'robocasa':
                    reason = 'not verified as a non-electric stovetop kettle'
                if reason:
                    if rejected is not None: rejected.append(dict(key=row['key'], reason=reason))
                else:
                    retained.append(row)
            pool = retained
        from cross_episode_sim.generation.asset_suitability import top_down_geometry
        geometry = {}
        for row in pool:
            try:
                geometry[row['key']] = top_down_geometry(row['source'], row['asset'], row['key'])
            except (OSError,ValueError) as exc:
                if isinstance(exc,ValueError) and 'Error opening file' not in str(exc):
                    raise
                failure=dict(key=row['key'],reason=str(exc))
                if rejected is not None:rejected.append(failure)
                print('Skipping unavailable qualified asset: '+row['key']+' | '+str(exc),flush=True)
                geometry[row['key']] = (0,(0.,0.,0.))
        pool.sort(key=lambda r: r['key'])
        random.Random(params['seed']).shuffle(pool)
        pool = [r for r in pool if geometry[r['key']][0] > 0]
        if cat == 'pot' and {'burner_1', 'burner_2'} <= set(specification.get('fixtures', [])):
            from cross_episode_sim.generation.asset_suitability import two_pot_span_limit
            limit = two_pot_span_limit()
            fitting = []
            for row in pool:
                span = max(geometry[row['key']][1][:2])
                if span <= limit:
                    fitting.append(row)
                elif rejected is not None:
                    rejected.append(dict(key=row['key'], reason='pot exceeds paired burner clearance',
                                         footprint_span_m=span, maximum_span_m=limit))
            pool = fitting
        # Prefer objects with successful cross-room transport over stationary tests.
        pool.sort(key=lambda r: not bool(r.get('cross_room_passes', 0)))
        # A low counter-top grasp leaves vertical room for the pregrasp. Prefer
        # compact instances before committing GPU time to a physical rollout.
        short_fridge_cup = cat == 'cup' and any(
            o['category']=='cup' and o['support']=='fridge' for o in requests.values())
        if cat in ('pot', 'drink_bottle', 'food_container') or short_fridge_cup or requested == 'mug':
            pool.sort(key=lambda r: geometry[r['key']][1][2])
        if cat == 'food_container':
            pool.sort(key=lambda r: max(geometry[r['key']][1][:2]))
        if any(o['category'] == cat and (o['support'] == 'cup_drawer' or r in specification.get('drawer_roles', ()))
               for r, o in requests.items()):
            # v4 drawer starts: the drawer must slide shut and open again over the
            # object. Clear-and-store closes it over 10.4 cm mugs; an 11.7 cm bowl jammed.
            short = [r for r in pool if geometry[r['key']][1][2] <= DRAWER_START_MAX_HEIGHT]
            for r in pool:
                if r not in short and rejected is not None:
                    rejected.append(dict(key=r['key'], reason='too tall to start inside the drawer',
                                         height_m=float(geometry[r['key']][1][2]),
                                         maximum_m=DRAWER_START_MAX_HEIGHT))
            pool = sorted(short, key=lambda r: geometry[r['key']][1][2])
        if (cat == 'cup' and params.get('demo100') is not None
                and str(params['demo100'].get('task_id', '')).startswith('linearbot_')):
            # demo100, 2026-12-13: LinearBot's rim grasp on a 21 cm cup puts the hand at 1.23 m, under the wall
            # cabinets at the counter end; the arm had no IK there in five tasks. Keep LinearBot cups <= 15 cm.
            pool = [r for r in pool if geometry[r['key']][1][2] <= .15] or pool
        if (cat in ('cup', 'mug') and params.get('demo100') is not None
                and str(params['demo100'].get('task_id', '')).startswith('linearbot_')):
            # 2026-12-13: Mug_3 slipped from LinearBot's pinch in 44 failed runs vs 12 passes (cup slips were the
            # largest LinearBot failure group). Prefer other cups.
            # Same count over all LinearBot runs (13:25): Mug_2 35 slips/14 passes, Cup_17 10/1, Cup_16 7/0.
            pool = [r for r in pool if not r['key'].endswith(('Mug_3', 'Mug_2', 'Cup_16', 'Cup_17'))] or pool
        if cat == 'bowl' and 'kitchen_cabinet' in specification.get('fixtures', []):
            pool.sort(key=lambda r: max(geometry[r['key']][1][:2]))
        if stove_cookware:
            # Prefer cookware with full two-burner task success. Other qualified
            # candidates remain available for explicit diagnostic selection.
            preference = {'Pot_19': 0, 'Pot_22': 1}
            pool.sort(key=lambda r: preference.get(r['asset'].split('/')[-1], 3))
        if not pool and cat in ('snack_box', 'basket'):
            pools[cat] = [None]
            continue
        if not pool:
            raise ValueError(f'No grasp-qualified {cat} asset in {GRASP_SWEEP_DIR}')
        if params['asset_instance_set'] == 'same_category_alternatives':
            if len(pool) < 2 and params.get('demo100') is None:
                raise ValueError(f'No alternative qualified instance for {cat}')
            # demo100 2026-12-13: only one cup fits a drawer start (Desk Reset 0); keep it rather than fail setup.
            pool = pool[1:] + pool[:1]
        pools[cat] = pool
    overrides = params.get('asset_keys', {})
    unknown = set(overrides) - set(requests)
    if unknown:
        raise ValueError(f'Unknown asset override roles: {sorted(unknown)}')
    for role, item in requests.items():
        pool = pools[item['category']]
        if role in overrides:
            pool = [row for row in pool if row is not None and row['key'] == overrides[role]]
            if not pool:
                raise ValueError(f'Asset override fails qualification/fit checks: {role}={overrides[role]}')
        selected[role] = dict(item, asset_row=pool[0],
                              task_object=role in specification['objects'])
    return selected


def ground_furniture(scene, prefixes=('furn_', 'sofa_', 'armchair_')):
    """Move every top-level furniture body down (never up) so its lowest collision point rests on the floor top."""
    import os
    import re
    import mujoco
    import xml.etree.ElementTree as ET
    scene = Path(scene); cwd = os.getcwd(); os.chdir(scene.parent)
    try:
        m = mujoco.MjModel.from_xml_path(scene.name); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    finally:
        os.chdir(cwd)

    def low(g):
        r = d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            return float((v @ r.T + d.geom_xpos[g])[:, 2].min())
        a = m.geom_aabb[g]
        return float(d.geom_xpos[g][2] + (r @ a[:3])[2] - (np.abs(r) @ a[3:])[2])

    floor = max(d.geom_xpos[g][2] + m.geom_size[g][2] for g in range(m.ngeom)
                if re.match(r'floor_.*room', m.geom(g).name or '') and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                and (m.geom_contype[g] or m.geom_conaffinity[g]))
    drops = {}
    for b in range(1, m.nbody):
        name = m.body(b).name
        if m.body_parentid[b] != 0 or not name.startswith(prefixes):
            continue
        col = [low(g) for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if col and min(col) - floor > .005:
            drops[name] = min(col) - floor - .001
    if drops:
        tree = ET.parse(scene)
        for body in tree.getroot().find('worldbody').findall('body'):
            if body.get('name') in drops:
                p = np.array([float(v) for v in body.get('pos', '0 0 0').split()]); p[2] -= drops[body.get('name')]
                body.set('pos', ' '.join(map(str, p)))
        tree.write(scene)
    return drops


def native_house(output, params):
    import os
    import subprocess
    if params.get('fixed_house'):
        from .fixed_houses import copy_house
        result = copy_house(Path(params['fixed_house']), output)
        if params.get('ground_furniture'):
            # demo100 v3 (user 2026-12-16): house sofas/armchairs/beds stood 18-35 cm above the floor (collision
            # and visual alike). Lower each furniture body onto the floor before objects and routes are planned.
            for name in ('static_native_scene.xml', 'scene.xml'):
                ground_furniture(output/name)
        furnish_seed = params.get('furnish', params.get('house_furnish'))
        if furnish_seed is not None:
            # demo100 v3 (user 2026-12-16): real furniture (TV stand, shelves, plants, nightstands, dresser, sideboard)
            # that the robot must avoid, placed before objects, start poses and routes; doorways stay reachable.
            from cross_episode_sim.generation.appearance import furnish_rooms
            for name in ('static_native_scene.xml', 'scene.xml'):
                if (output/name).exists():
                    result_furnish = furnish_rooms(output/name, int(furnish_seed))
            (output/'furnish.json').write_text(json.dumps(result_furnish, indent=1))
        if params.get('ground_furniture') or furnish_seed is not None:
            # the house as deliberately modified here; the setup check compares against this (still catches any
            # other change to the static scene)
            from .fixed_houses import digest
            record = json.loads((output/'fixed_house.json').read_text())
            record['modified_house_id'] = digest(output/'static_native_scene.xml')
            (output/'fixed_house.json').write_text(json.dumps(record, indent=1))
        return result
    if params.get('matched_scene'):
        # Copy the accepted physical scene; a repeated RNG seed is insufficient.
        import shutil
        parent=Path(params['matched_scene'])
        for name in ('static_native_scene.xml','base_layout.json','room_graph.json',
                     'base_layout_validation.json','resolved_route.json','room_doors.json',
                     'dining_transforms.json'):
            shutil.copy2(parent/name,output/name)
        shutil.copy2(output/'static_native_scene.xml',output/'scene.xml')
        return output/'scene.xml',json.loads((output/'dining_transforms.json').read_text())
    params_path = output/'scene_parameters.json'
    native_params = dict(params)
    if params.get('base_layout'):
        native_params.update(furniture={}, room_doors={}, room_count=3, furniture_set='baseline')
    params_path.write_text(json.dumps(native_params, indent=2))
    from cross_episode_sim.generation.environment_factory import native_python
    python = native_python()
    subprocess.run([python, '-u', '-m', 'cross_episode_sim.generation.household_native_scene',
                    '--params', str(params_path), '--output', str(output)], check=True,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    if params.get('base_layout'):
        from .sampled_house import build_sampled_house
        transforms=build_sampled_house(output/'scene.xml',params)
        (output/'dining_transforms.json').write_text(json.dumps(transforms,indent=2))
    if params.get('all_open_dataset'):
        # Base builder has already made external asset paths absolute.
        import shutil
        shutil.copy2(output/'scene.xml',output/'static_native_scene.xml')
    return output/'scene.xml', json.loads((output/'dining_transforms.json').read_text())


def meal_counter_fractions(fractions, low_x, high_x, microwave_x):
    def x(f):return low_x+f*(high_x-low_x)
    return sorted((f for f in fractions if low_x+.45 <= x(f) <= high_x-.45),
                  key=lambda f:(not low_x+.65 <= x(f) <= high_x-.65,
                                -abs(x(f)-microwave_x)))


def build_scene(output, params, specification):
    """Retry sampled geometry failures before starting any robot actions.

    Preserve task controls/assets and the native kitchen seed. Only the sampled
    house seed changes; every rejected attempt remains inspectable.
    """
    from copy import deepcopy
    import shutil
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = params.get('base_layout')
    limit = 1 if params.get('matched_scene') or params.get('fixed_house') else int(settings.get('setup_attempts', 3)) if settings else 1
    if not 1 <= limit <= 10:
        raise ValueError('setup_attempts must be between 1 and 10')
    rng = np.random.default_rng(settings['seed']) if settings else None
    attempts = []
    retryable = ('No valid sampled house after ',
                 'No separated supported accessible site:',
                 'Furniture blocks room-local doorway route:',
                 'Furniture intersects door sweep:')
    for attempt in range(limit):
        current = deepcopy(params)
        if attempt:
            current['base_layout']['seed'] = int(rng.integers(0, 2**31-1))
        record = dict(attempt=attempt+1, base_layout=current.get('base_layout'))
        try:
            result = _build_scene_once(output, current, specification)
        except ValueError as exc:
            record.update(success=False, reason=str(exc))
            attempts.append(record)
            (output/'scene_setup_attempts.json').write_text(json.dumps(attempts, indent=2))
            if not settings or not str(exc).startswith(retryable):
                raise
            archive = output/'rejected_setups'/f'{attempt+1:02d}'
            archive.mkdir(parents=True, exist_ok=True)
            for name in ('scene.xml', 'base_layout.json', 'base_layout_validation.json',
                         'resolved_route.json', 'asset_selection.json'):
                if (output/name).exists():
                    shutil.copy2(output/name, archive/name)
            if attempt+1 == limit:
                raise
            print(f'Scene setup rejected {attempt+1}/{limit}: {exc}; sampling another house', flush=True)
        else:
            record['success'] = True
            attempts.append(record)
            (output/'scene_setup_attempts.json').write_text(json.dumps(attempts, indent=2))
            return result


def _build_scene_once(output, params, specification):
    from cross_episode_sim.manipulation.edge_placement import install_edge_scene
    from cross_episode_sim.manipulation.robocasa import export_initial_scene
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rejected=[]
    assets = select_assets(specification, params,rejected=rejected)
    (output/'asset_selection.json').write_text(json.dumps(dict(unavailable=rejected,
        selected={role:item['asset_row']['key'] if item['asset_row'] else 'authored/'+item['category']
                  for role,item in assets.items()}),indent=2))
    scene, furniture = native_house(output, params)
    appliance_placement = None
    if 'microwave' in specification.get('fixtures', []):
        from cross_episode_sim.generation.appliance_setup import place_countertop_microwave
        placement = place_countertop_microwave(scene, reserve_counter=True)
        appliance_placement = placement
        (output/'appliance_placement.json').write_text(json.dumps(placement, indent=2))
    tree = ET.parse(scene)
    root = tree.getroot()
    infos = []
    support_aliases = {'kitchen_counter': 'kitchen', 'dining_table': 'dining'}
    for role, item in assets.items():
        row = item['asset_row']
        if row is None:
            from cross_episode_sim.generation.household_props import add_prop
            info = add_prop(root, output, role, item, params['asset_instance_set'])
        else:
            recording, setup, annotation, evidence = read_qualified(row, output, role)
            imported, obj, table, _ = export_initial_scene(recording, output / 'imports' / role)
            install_edge_scene(imported, obj, table)
            body = merge_object(root, imported, obj, role)
            info = dict(body=body.get('name'), asset=row['asset'], key=row['key'],
                asset_category=category(row),
                grasp_path=str(annotation.resolve()), setup=setup,
                recording=str(recording), evidence=evidence)
        if 'color' in item:
            info['color'] = item['color']
        source = support_aliases.get(item['support'], item['support'])
        infos.append(dict(info, role=role, source=source, destination='dining', category=item['category'],
            vessel_type=item['category'], task_object=item['task_object']))
    tree.write(scene)
    if 'burner_1' in specification.get('fixtures', []):
        from cross_episode_sim.fixtures.stove_knob import install_front_control_stove
        install_front_control_stove(scene, ('front_left', 'front_right'))
        tree = ET.parse(scene); root = tree.getroot()
        # Native stove assets have different root origins. Preserve floor
        # support when replacing the gallery stove with front controls.
        sm=mujoco.MjModel.from_xml_path(str(scene));sd=mujoco.MjData(sm);mujoco.mj_forward(sm,sd)
        bottom=min(sd.geom_xpos[g,2]-(np.abs(sd.geom_xmat[g].reshape(3,3)) @ sm.geom_aabb[g,3:])[2]
                   for g in range(sm.ngeom) if (sm.geom(g).name or '').startswith('stove_main_group_')
                   and (sm.geom_contype[g] or sm.geom_conaffinity[g]))
        stove=root.find(".//body[@name='stove_main_group_main']")
        position=np.fromstring(stove.get('pos'),sep=' ');position[2]+=.001-bottom
        stove.set('pos',' '.join(map(str,position)))
        tree.write(scene)
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    from cross_episode_sim.generation.household_bindings import fixture_bindings, physical_floor
    storage_widths={}
    if 'kitchen_cabinet' in specification.get('fixtures', []):
        from cross_episode_sim.tasks.breakfast.scene import bounds
        # Reserve a front-accessible row; filling the mouth of a narrow deep
        # shelf first can make all later placements physically inaccessible.
        widths=[]
        for info in infos:
            if info['category']=='bowl' and info['task_object']:
                lo,hi=bounds(m,d,info['body'])
                widths.append(max(hi[:2]-lo[:2])+.02)
        storage_widths['kitchen_cabinet']=sum(widths)+.02
    bindings = fixture_bindings(m, specification, storage_widths=storage_widths)
    if 'fridge' in bindings and params.get('fridge_asset'):
        bindings['fridge']['shelf_height'] = float(params.get('fridge_shelf_height', .83))
    supports = {name:body for name,body in SUPPORTS.items()
                if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,body)>=0}
    surfaces = {}
    for target, binding in bindings.items():
        role = binding.get('burner', target)
        supports[role] = binding['support']
        gid, lo, hi = physical_floor(m, d, binding)
        surfaces[role] = dict(body=binding['support'], floor_geom=m.geom(gid).name,
                             burner_site=binding.get('burner_site'))
    # Allocate source/destination footprints once, independently of execution order.
    requests = []
    basket_task=any(i['category']=='basket' for i in infos)
    # demo100 names the roles that go to the dining table (baskets or not); other tasks keep the old rule.
    reserve_roles = specification.get('reserve_roles')
    targets = [i for i in infos if i['task_object'] and
               (i['source']=='dining' or
                (i['role'] in reserve_roles if reserve_roles is not None else
                 (not basket_task and specification.get('reserve_dining_destinations', True))))]
    linearbot = params.get('demo100') is not None and str(params['demo100'].get('task_id', '')).startswith('linearbot_')
    for index, info in enumerate(targets):
        requests.append(dict(body=info['body'], room='dining', field='position' if info['source']=='dining' else 'destination_position',
            info=info, preferred=(index+.5)/len(targets)))
        if linearbot and info['source'] != 'dining':
            # demo100 2026-12-13: a meal box released 8 cm from the table edge slid off it (LinearBot Batch Cooking 1).
            # LinearBot table destinations prefer deeper sites; shallow ones remain the fallback.
            # 14:05: cups/bowls at 14-19 cm in missed IK by ~1 cm (Dinner Service 2, 3x): only long items go deep.
            requests[-1]['insets'] = ([.10, .15, .20, .30, .075, .025] if info['category'] in ('food_container', 'pot', 'snack_box')
                                      else [.075, .10, .125, .025, .20, .30])
    # demo100: counter release spots for objects that end on the counter but did not start there.
    counter = [i for i in infos if i['role'] in specification.get('counter_roles', ())]
    for index, info in enumerate(counter):
        requests.append(dict(body=info['body'], room='kitchen', field='counter_position', info=info,
                             preferred=(index+.5)/len(counter)))
    if linearbot and specification.get('turn_table_baskets', True):
        # v2 2026-12-14: a table basket whose handles point into the table put its centre ~25 cm deep on the
        # open-office desk; neither arm reached it from 70+ clear base poses (Office Deliveries 0/1/2, 4x each).
        # Turn such a basket 90 deg so its long side runs along the accessible edge. Placement reads the basket's
        # own rotation, so slots follow it.
        from cross_episode_sim.tasks.breakfast.scene import bounds as _bounds
        normal = int(np.argmax(np.abs(OUTWARD['dining'])))
        for info in targets:
            if info['category'] != 'basket' or info['source'] != 'dining':
                continue
            low, high = _bounds(m, d, info['body'])
            if high[normal]-low[normal] <= high[1-normal]-low[1-normal] + 1e-3:
                continue
            adr = m.jnt_qposadr[m.body(info['body']).jntadr[0]]
            q = d.qpos[adr+3:adr+7].copy(); turn = np.array([np.sqrt(.5), 0., 0., np.sqrt(.5)]); out = np.zeros(4)
            mujoco.mju_mulQuat(out, turn, q); d.qpos[adr+3:adr+7] = out; mujoco.mj_forward(m, d)
            info['quat'] = out.tolist()
    try:
        reserved = allocate_sites(m, d, requests)
    except ValueError as exc:
        # v3 2026-12-25: the realistic look removes the baskets' handle tabs after this step (appearance._real_basket),
        # but their 44 cm span was still reserved, so Game Reset never fit on a lounge table. Retry without the tabs;
        # only when the usual search fails, so scenes that already fit keep their arrangement.
        tabs = [g for g in range(m.ngeom) if '_basket_prop_handle' in (m.geom(g).name or '')]
        if not (params.get('appearance') or {}).get('realistic') or not tabs or 'No separated supported' not in str(exc):
            raise
        m.geom_contype[tabs] = 0; m.geom_conaffinity[tabs] = 0
        print(f'Site search repeated without basket handle tabs: {exc}', flush=True)
        reserved = allocate_sites(m, d, requests)
    if 'microwave' in bindings:
        from cross_episode_sim.generation.fixture_sweep import door_sweep_boxes
        # Counter props must remain clear while the door moves, not merely
        # while the appliance is closed. Otherwise opening can sweep them off.
        reserved['kitchen'].extend(door_sweep_boxes(m, d, bindings['microwave']))
        from cross_episode_sim.tasks.breakfast.scene import bounds
        lo,hi=bounds(m,d,bindings['microwave']['support'])
        # The door sweep alone omits the fixed control panel. Keep nearby
        # props out of the hand's button-press and appliance-entry workspace.
        reserved['kitchen'].append((lo-np.array([.15,.15,0.]),
                                    hi+np.array([.15,.15,0.])))
    allocation_order=sorted(infos,key=lambda i:i['category']!='basket') if basket_task else infos
    for index, info in enumerate(allocation_order):
        if info['source'] not in SUPPORTS:
            from cross_episode_sim.tasks.breakfast.scene import bounds
            gid, lo, hi = physical_floor(m, d, bindings[info['source']])
            low, high = bounds(m, d, info['body'])
            center = (lo+hi)/2
            if info['source'] == 'fridge':
                # Keep a top-down retrieval corridor in front of the shelf
                # above, while the whole object remains on the support.
                root_id = m.body(bindings['fridge']['support']).id
                outward = (d.xmat[root_id].reshape(3, 3) @ np.array([0., -1., 0.]))[:2]
                axis = int(np.argmax(np.abs(outward)))
                origin = d.body(info['body']).xpos
                center[axis] = (hi[axis]-.005-(high[axis]-origin[axis]) if outward[axis]>0
                                else lo[axis]+.005-(low[axis]-origin[axis]))
                if params.get('fridge_lateral_placement') == 'away_from_hinge':
                    # Keep the drink away from the hinged side so the base
                    # can approach without occupying the open door's sweep.
                    side = 1-axis
                    hinge = d.xanchor[m.joint(bindings['fridge']['joint']).id, side]
                    center[side] = (lo[side]+.03-(low[side]-origin[side])
                                    if hinge > (lo[side]+hi[side])/2 else
                                    hi[side]-.03-(high[side]-origin[side]))
            group = [i for i in allocation_order if i['source'] == info['source']]
            if len(group) > 1:
                # v4 start rules allow two objects in one drawer/fridge shelf:
                # give each its own slot across the opening, never overlapping.
                if info['source'] == 'fridge':
                    root_id = m.body(bindings['fridge']['support']).id
                    outward = (d.xmat[root_id].reshape(3, 3) @ np.array([0., -1., 0.]))[:2]
                    side = 1-int(np.argmax(np.abs(outward)))
                else:
                    side = int(np.argmax((hi-lo)[:2]))
                k, n = group.index(info), len(group)
                slot = (hi[side]-lo[side])/n
                width = high[side]-low[side]
                if width > slot-.01:
                    raise ValueError(f"{n} objects do not fit side by side in {info['source']}: "
                                     f"{width:.3f} m object, {slot:.3f} m slot")
                origin = d.body(info['body']).xpos
                center[side] = lo[side]+(k+.5)*slot-((low[side]+high[side])/2-origin[side])
            center[2] = hi[2] - (low[2]-d.body(info['body']).xpos[2]) + .002
            if info['source'] == 'cup_drawer' and high[2]-low[2] > DRAWER_START_MAX_HEIGHT:
                raise ValueError(f"{info['body']} is {high[2]-low[2]:.3f} m tall; drawer starts allow "
                                 f"{DRAWER_START_MAX_HEIGHT} m so the drawer can slide over it")
            info['position'] = center.tolist()
        elif 'position' not in info:
            fractions = sorted(np.linspace(.05,.95,61),key=lambda f:abs(f-(index+.5)/len(infos)))
            if info['source']=='kitchen' and appliance_placement and info['task_object']:
                # Start meal items on the opposite counter side, leaving room
                # for the open microwave door and a loaded withdrawal.
                lo,hi=support_bounds(m,d,SUPPORTS['kitchen'])
                microwave_x=appliance_placement['position'][0]
                # Prefer the wider end margin that worked in layout 3, but
                # retain 45 cm-margin alternatives for compact layouts. The
                # old hard 65 cm cut removed layout 1's only clear workspace.
                # Support rays, static/headroom checks and door-sweep exclusion
                # still validate every candidate; navigation checks the robot.
                fractions=meal_counter_fractions(fractions, lo[0], hi[0], microwave_x)
            if info['source']=='kitchen' and appliance_placement and appliance_placement['support']=='microwave_cart':
                # Keep a free robot approach corridor between each source item
                # and the added cart, not merely non-overlapping object meshes.
                lo,hi=support_bounds(m,d,SUPPORTS['kitchen'])
                cart_x=appliance_placement['position'][0]
                fractions=[f for f in fractions if abs(lo[0]+f*(hi[0]-lo[0])-cart_x)>.9]
            margin = specification.get('counter_end_margin', 0.) if info['task_object'] else 0.
            inner = fractions
            if info['source'] == 'kitchen' and margin:
                # demo100 LinearBot: an item 18 cm from the counter's end wall left no floor for either hand's dock
                # (Art Supplies 1, 2026-12-13). Prefer task items clear of both counter ends.
                lo, hi = support_bounds(m, d, SUPPORTS['kitchen'])
                inner = [f for f in fractions if lo[0]+margin <= lo[0]+f*(hi[0]-lo[0]) <= hi[0]-margin] or fractions
            if (info['source'] == 'kitchen' and info['task_object'] and margin
                    and 'sink_main_group_main' in [m.body(i).name for i in range(m.nbody)]):
                # demo100 LinearBot 2026-12-13: a meal box touching the sink (faucet to 1.26 m) had clear floor but no
                # arm IK from 125 base poses (Batch Cooking 1, 5/5 seeds; its site does not depend on the seed).
                from cross_episode_sim.tasks.breakfast.scene import bounds as body_bounds
                sl, sh = body_bounds(m, d, 'sink_main_group_main')
                lo, hi = support_bounds(m, d, SUPPORTS['kitchen'])
                # 12-14 v2: cups, bowls and bottles keep 10 cm from the sink (the 20 cm rule was for the meal box
                # under the faucet). In office/classroom kitchens the 20 cm cut left 3-4 items only the corner end
                # (Game Night 2, Meeting Room 0, Painting Station 1).
                sink_pad = .20 if info['category'] in ('food_container', 'pot', 'snack_box') else .10
                inner = [f for f in inner if not sl[0]-sink_pad <= lo[0]+f*(hi[0]-lo[0]) <= sh[0]+sink_pad] or inner
                # 13:30: a cup in front of the toaster oven, under the wall cabinet, had the gripper stop 25 cm above
                # it (Classroom Reset 1, Dinner Service 2, Dish Refill 2). Also keep 10 cm clear of countertop appliances.
                import re as _re
                spans = []
                for i in range(m.nbody):
                    n = m.body(i).name
                    if m.body_parentid[i] == 0 and _re.match(r'(coffee_machine|toaster|knife_block|paper_towel|blender|kettle|stand_mixer|microwave)', n):
                        al, ah = body_bounds(m, d, n)
                        if al[2] <= hi[2] + .05 and ah[2] > hi[2] and al[0] < hi[0] and ah[0] > lo[0] and al[1] < hi[1] and ah[1] > lo[1]:
                            spans.append((al[0], ah[0]))
                inner = [f for f in inner if not any(a0-.10 <= lo[0]+f*(hi[0]-lo[0]) <= a1+.10 for a0, a1 in spans)] or inner
            fronts = [(key, pad) for key, pad in (('cup_drawer', .15),) if key in bindings]
            if info['source'] == 'kitchen' and info['task_object'] and params.get('demo100') is not None and fronts:
                # demo100 2026-12-13: a cup above the open cup drawer had no dock (Franka Office Storage 0/2, 6/6).
                # Prefer counter sites clear of the drawer front.
                lo, hi = support_bounds(m, d, SUPPORTS['kitchen'])
                from cross_episode_sim.tasks.breakfast.scene import bounds as body_bounds
                spans = [(body_bounds(m, d, bindings[key]['body']), pad) for key, pad in fronts]
                clear = [f for f in inner if not any(dl[0]-pad <= lo[0]+f*(hi[0]-lo[0]) <= dh[0]+pad
                                                     for (dl, dh), pad in spans)]
                inner = clear or inner
            gap0 = specification.get('task_item_gap', .035) if info['task_object'] else .035
            # demo100: the wide gap and the end margin are preferences; a crowded counter falls back to the
            # standard 3.5 cm gap, then to the full counter (LinearBot Event Cleanup 2, Art Supplies 1).
            if info['source'] == 'kitchen' and info['task_object'] and margin:
                # 12-14 v2 (user: fix the 4 failed LinearBot demos): where the counter meets an L-corner counter,
                # no task item starts in its last 30 cm, not even in the crowded-counter fallback. Items at x 4.31-4.40
                # by the office/classroom corner had no dock (Game Night 2, Meeting Room 0).
                lo, hi = support_bounds(m, d, SUPPORTS['kitchen'])
                from cross_episode_sim.tasks.breakfast.scene import bounds as body_bounds
                ends = []
                for i in range(m.nbody):
                    if m.body_parentid[i] == 0 and m.body(i).name.startswith('counter_corner'):
                        cl, ch = body_bounds(m, d, m.body(i).name)
                        ends += [e for e in (lo[0], hi[0]) if cl[0]-.05 <= e <= ch[0]+.05 and cl[1] < hi[1] and ch[1] > lo[1]-.1]
                if ends:
                    keep = lambda fs: [f for f in fs if all(abs(lo[0]+f*(hi[0]-lo[0])-e) >= .30 for e in ends)]
                    inner, fractions = keep(inner) or inner, keep(fractions) or fractions
            options = list(dict.fromkeys([(gap0, tuple(inner)), (.035, tuple(inner)), (.035, tuple(fractions))]))
            for gap, fractions in options:
                kept = copy.deepcopy(reserved)
                try:
                    allocate_sites(m, d, [dict(body=info['body'], room=info['source'], field='position',
                    info=info, preferred=(index+.5)/len(infos), check_static=True,
                    pickup_clearance=.12 if info['task_object'] else 0.,
                    # Baskets are never lifted: no hand room needed beside them (two counter baskets stopped fitting).
                    side_clearance=specification.get('task_side_clearance', 0.) if info['task_object'] and 'basket' not in info['role'] and 'tray' not in info['role'] else 0.,
                    item_gap=gap,
                    candidates=[(f, inset) for inset in ((.025,) if info['task_object'] else (.25, .35, .45))
                                for f in fractions])], reserved)
                    break
                except ValueError:
                    if (gap, fractions) == options[-1]:
                        raise
                    reserved.clear(); reserved.update(kept)
        root.find(f".//body[@name='{info['body']}']").set('pos', ' '.join(map(str, info['position'])))
        if 'quat' in info:
            root.find(f".//body[@name='{info['body']}']").set('quat', ' '.join(map(str, info['quat'])))
        info.setdefault('destination_position', info['position'])
    tree.write(scene)
    from cross_episode_sim.generation.appearance import apply_appearance
    appearance = apply_appearance(scene, params.get('appearance', {}), infos)
    first=infos[0]
    if first['source'] in SUPPORTS:
        lo,hi=support_bounds(m,d,SUPPORTS[first['source']])
        outward=np.array(OUTWARD[first['source']])
        axis=int(np.argmax(np.abs(outward)))
        xy=np.array(first['position'][:2])
        xy[axis]=(hi if outward[axis]>0 else lo)[axis]+outward[axis]*.7
        spawn=[*xy,float(np.arctan2(-outward[1],-outward[0]))]
    else:
        spawn=[2.,-1.4,np.pi/2]
    if 'microwave' in bindings:
        spawn=[3.03,-1.55,np.pi/2]
    if params.get('matched_scene'):
        spawn=json.loads((Path(params['matched_scene'])/'task_manifest.json').read_text())['robot_spawn']
    room_graph = json.loads((output/'room_graph.json').read_text()) if (output/'room_graph.json').exists() else None
    if 'start_room_index' in params:
        from .fixed_houses import spawn_in_room
        spawn = spawn_in_room(scene, room_graph, params, output)
    manifest = dict(resolved_route=json.loads((output/'resolved_route.json').read_text()) if (output/'resolved_route.json').exists() else None, room_graph=room_graph, appearance=appearance, observation_modalities=['navigation_rgb','navigation_depth_m','wrist_rgb','wrist_depth_m'], video_panels=['navigation_rgb','navigation_depth','wrist_rgb','wrist_depth'], depth_display_range_m=[0,8], observation_cameras=['robot_0/navigation_cam','robot_0/wrist_cam'], task='composite', robot_spawn=spawn, seed=params['seed'], scene_xml=str(scene.resolve()),
        robot='franka_tidybot', bindings=infos, background=[], supports=supports, fixture_bindings=bindings, surfaces=surfaces,
        dynamic_fixtures=[leaf['body'] for b in bindings.values() for leaf in b.get('leaves', [b])],
        outward=OUTWARD, speculative_dock_trials=False, furniture=furniture,
        scene_parameters=params, task_specification=specification)
    (output/'task_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
