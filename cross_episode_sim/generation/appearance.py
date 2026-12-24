"""Optional appearance controls; never change geometry or physical properties."""
from copy import deepcopy
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

PRESETS = {
    'warm_home': dict(wall_rgb=[.86,.79,.66],floor_rgb=[.85,.70,.52],furniture_rgb=[.66,.43,.25],object_rgb=[.30,.55,.67],light_rgb=[1.,.90,.76]),
    'cool_daylight': dict(wall_rgb=[.75,.82,.85],floor_rgb=[.63,.70,.75],furniture_rgb=[.29,.51,.57],object_rgb=[.75,.40,.24],light_rgb=[.84,.92,1.]),
    'sage_neutral': dict(wall_rgb=[.71,.77,.64],floor_rgb=[.80,.76,.65],furniture_rgb=[.45,.40,.33],object_rgb=[.67,.57,.76],light_rgb=[1.,.98,.90]),
}


def apply_appearance(scene, settings, bindings):
    if not settings:return {}
    settings=deepcopy(settings)
    finish=settings.pop('surface_finish',None)
    finishes={'matte':(.05,.05),'satin':(.25,.3),'gloss':(.7,.7)}
    if finish is not None and finish not in finishes:
        raise ValueError('Unknown surface finish: '+str(finish))
    realistic=settings.pop('realistic',None)
    if realistic is not None:
        # demo100 v3: task objects keep the approved realistic looks (realistic_objects below), not one flat tint
        settings.pop('object_rgb',None)
    preset=settings.pop('preset',None)
    if preset is not None:
        if preset not in PRESETS:raise ValueError('Unknown appearance preset: '+str(preset))
        settings={**PRESETS[preset],**settings}
    allowed={'wall_rgb','floor_rgb','furniture_rgb','object_rgb','light_rgb'}
    if set(settings)-allowed:raise ValueError('Unknown appearance controls: '+str(set(settings)-allowed))
    # Validate before touching the file.
    for key,color in settings.items():
        rgb=np.asarray(color,dtype=float)
        if rgb.shape!=(3,) or not np.isfinite(rgb).all() or np.any(rgb<0) or np.any(rgb>1):raise ValueError(key+' must be three RGB values in [0, 1]')
    tree=ET.parse(scene);root=tree.getroot();assets=root.find('asset');changed={}
    if assets is None:assets=ET.SubElement(root,'asset')
    for key,color in settings.items():
        rgb=np.asarray(color,dtype=float);names=[]
        if key=='light_rgb':
            lights=root.findall('.//worldbody/light')
            if not lights:lights=[ET.SubElement(root.find('worldbody'),'light',name='appearance_fill',pos='0 0 8',dir='0 0 -1',directional='true')]
            for light in lights:
                light.set('diffuse',' '.join(map(str,.65*rgb)));light.set('ambient',' '.join(map(str,.22*rgb)))
                names.append(light.get('name','unnamed_light'))
        else:
            if key=='wall_rgb':
                nodes=[b for b in root.findall('.//body') if b.get('name','').startswith(('north_','south_','east_','west_')) or re.fullmatch(r'\d+_.+_room_main_\d+',b.get('name',''))]
            elif key=='floor_rgb':nodes=[b for b in root.findall('.//body') if b.get('name','').startswith('floor_')]
            elif key=='furniture_rgb':
                nodes=[b for b in root.findall('.//worldbody/body') if b.get('name','').startswith(('furn_','sofa_','armchair_','dining_table_','chair_'))]
            else:
                # Protect task-defining colors, including color sorting objects,
                # and the textured wrappers of the realistic chocolate bars.
                nodes=[root.find(".//body[@name='%s']" % b['body']) for b in bindings if b.get('task_object') and b.get('category')!='basket' and 'color' not in b
                       and not str(b.get('asset','')).startswith('robocasa/objaverse/bar/')]
            for node in nodes:
                if node is None:continue
                for geom in node.iter('geom'):
                    rgba=np.fromstring(geom.get('rgba','1 1 1 1'),sep=' ')
                    if len(rgba)==4 and rgba[3]==0:continue
                    if geom.get('group')=='0':continue
                    alpha=float(rgba[3]) if len(rgba)==4 else 1.
                    old=assets.find("material[@name='%s']" % geom.get('material',''))
                    if key in ('floor_rgb','furniture_rgb') and old is not None:
                        # Clone so a shared material cannot recolor other categories.
                        mat=deepcopy(old);name='appearance_'+key+'_'+str(len(assets));mat.set('name',name);mat.set('rgba',' '.join(map(str,[*rgb,1.])))
                        assets.append(mat);geom.set('material',name);geom.set('rgba',' '.join(map(str,[*rgb,alpha])))
                    else:
                        geom.attrib.pop('material',None);geom.set('rgba',' '.join(map(str,[*rgb,alpha])))
                    names.append(geom.get('name',''))
        if not names:
            if key=='object_rgb':
                changed[key]=dict(rgb=rgb.tolist(),geoms=[],skipped='No eligible objects; semantic colors protected');continue
            raise ValueError('No eligible geometry for appearance control '+key)
        changed[key]=dict(rgb=rgb.tolist(),geoms=names)
    if preset:changed['preset']=preset
    if realistic is not None:
        import json as _json, pathlib as _pl
        graph=_pl.Path(scene).parent/'room_graph.json'
        programs={r['name']:r.get('program') for r in _json.loads(graph.read_text())['rooms']} if graph.exists() else {}
        changed['realistic']=realistic_finish(root,int(realistic),programs)
        if graph.exists():
            changed['lighting']=house_lighting(root,_json.loads(graph.read_text())['rooms'],int(realistic))
    if finish:
        shininess,specular=finishes[finish]
        names=[];shared={}
        # Material-only changes preserve physical meshes, mass and contact settings. One finished copy per source
        # material (geom rgba still overrides a bare copy), so furnished scenes stay under MuJoCo's 999-material
        # render limit (a per-geom copy reached 1197 in an office scene, 2026-12-16).
        for geom in root.findall('.//worldbody//geom'):
            rgba=np.fromstring(geom.get('rgba','1 1 1 1'),sep=' ')
            if geom.get('group')=='0' or len(rgba)==4 and rgba[3]==0:
                continue
            original=assets.find("material[@name='%s']" % geom.get('material',''))
            key=original.get('name') if original is not None else None
            if key not in shared:
                mat=deepcopy(original) if original is not None else ET.Element('material')
                shared[key]='finish_'+str(len(assets))
                mat.set('name',shared[key]);mat.set('shininess',str(shininess));mat.set('specular',str(specular))
                assets.append(mat)
            geom.set('material',shared[key]);names.append(geom.get('name',''))
        changed['surface_finish']=dict(name=finish,geoms=names)
    if realistic is not None:
        changed['objects']=realistic_objects(root,bindings)
    tree.write(scene)
    if realistic is not None and graph.exists():
        # demo100 v3: visual house details (skirting, windows, art, rugs, light fixtures) and realistic models drawn
        # over the house sofas/armchairs/beds/lamps. Nothing here collides; collision-bearing furniture is added
        # earlier (household_scene.native_house, 'house_furnish').
        changed['dressing']=house_dressing(scene,int(realistic))
        changed['reskin']=house_reskin(scene,int(realistic))
        changed['table_legs']=task_table_legs(scene,int(realistic))
        changed['decor']=decor_reskin(scene,int(realistic))
        changed['materials']=compact_materials(scene)
    return changed


# ================================================================ demo100 v3 realistic finish (user/PI, 2026-12-16)
# Random tints made the scenes look artificial. Walls: one neutral paint per scene (white, light grey, off-white).
# Floors: a small set of real materials per room type, untinted. The box-built house dining set keeps its collision
# boxes but is drawn as a THOR dining table and chairs scaled to the same boxes (visual only, contype 0).
from cross_episode_sim.paths import OBJECT_LOOKS_DIR, PREFAB_INDEX, localize, mlspaces_cache_dir, robocasa_dir_or_default
TEXTURES = str(robocasa_dir_or_default()/'models/assets/textures') + '/'
THOR_TEXTURES = str(mlspaces_cache_dir()/'objects/thor/20251117/Textures') + '/'
NEUTRAL_WALLS = ([.95, .95, .94], [.87, .88, .89], [.94, .92, .88])
FLOORS = {
    'home': ['wood/light_wood_planks.png', 'wood/light_wood_planks_long.png', 'wood/light_wood_parquet.png',
             'wood/gray_wood_planks.png', 'wood/warm_wood_parquet.png'],
    'kitchen': ['tiles/white_tiles.png', 'tiles/marble_tiles.png', 'wood/light_wood_planks.png'],
    'office': [THOR_TEXTURES + 'Carpet2.png', 'others/concrete.png', 'wood/light_wood_planks_long.png'],
    'school': ['tiles/white_square_tiles.png', 'tiles/marble_tiles.png', 'wood/light_wood_planks.png'],
}
PROGRAM_FLOOR = {'lunch_room': 'home', 'meeting_room': 'office', 'open_office': 'office', 'private_office': 'office',
                 'art_room': 'school', 'classroom': 'school', 'library': 'home', 'supply_room': 'office', 'lounge': 'home'}
DINING_TABLES = ('Dining_Table_201_1', 'Dining_Table_203_1', 'Dining_Table_218_1', 'Dining_Table_230_1',
                 'RoboTHOR_dining_table_extendable', 'RoboTHOR_dining_table_norden_gateleg')
DINING_CHAIRS = ('Chair_007_1', 'Chair_007_2', 'Chair_203_2', 'Chair_223_1', 'Chair_230_1', 'Chair_303_1',
                 'Chair_304_1', 'Chair_305_1', 'Chair_307_1', 'Chair_307_2')
WALL_BODY = re.compile(r'^(north_|south_|east_|west_)|^\d+_.+_room_main_\d+$')


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _floats(node, key, default):
    return np.array([float(v) for v in node.get(key, default).split()])


def solid_vertices(m, d, g, min_size=.005):
    """World vertices of mesh geom g without junk pieces. THOR meshes carry a stray ~1 mm 4-vertex sliver up to 40 cm
    below the model (every garbage can, most wall decor); bounds that count it rest the sliver on the floor and leave
    the real model floating (bins 10 cm up). Connected pieces smaller than ``min_size`` in every axis are ignored."""
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    _, label = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v))), directed=False)
    lo = np.full((label.max() + 1, 3), np.inf); hi = np.full((label.max() + 1, 3), -np.inf)
    np.minimum.at(lo, label, v); np.maximum.at(hi, label, v)
    keep = ((hi - lo).max(1) >= min_size)[label]
    return v[keep]


def _prefab(name):
    import json, mujoco
    index = json.loads(localize(PREFAB_INDEX.read_text()))
    for cat in index:
        for row in index[cat]:
            if row['name'] == name:
                m = mujoco.MjModel.from_xml_path(row['file']); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
                lo, hi = [], []
                for g in range(m.ngeom):
                    if m.geom_contype[g] or m.geom_conaffinity[g]:
                        continue                      # visual geoms only
                    r = d.geom_xmat[g].reshape(3, 3)
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:      # exact: mesh vertices (aabb is loose)
                        w = solid_vertices(m, d, g)
                        if len(w):
                            lo.append(w.min(0)); hi.append(w.max(0))
                    else:
                        a = m.geom_aabb[g]; c = d.geom_xpos[g] + r @ a[:3]; h = np.abs(r) @ a[3:]
                        lo.append(c - h); hi.append(c + h)
                lo, hi = np.min(lo, 0), np.max(hi, 0)
                # upright (Y-up -> Z-up, +90 deg about X): world x = x, world y = -z, world z = y
                return row['file'], np.array([lo[0], -hi[2], lo[1]]), np.array([hi[0], -lo[2], hi[1]])
    raise KeyError(name)


def _skin(root, tag, prefab, center, size, yaw, floor_z=0.0, collide=False):
    """Add prefab `prefab` drawn only (no collision), scaled per axis so its visual box is `size` (world, in the
    yawed frame), centred at `center` xy, standing on floor_z."""
    from pathlib import Path
    file, lo, hi = _prefab_by_file(prefab)
    S = np.asarray(size) / (hi - lo)                      # upright-frame scale
    Sp = np.array([S[0], S[2], S[1]])                     # prefab (Y-up) frame scale
    src = ET.parse(file).getroot(); base = Path(file).parent; assets = root.find('asset')
    rename = {}
    # Identical textures/materials are shared between copies: a house with ~100 decor items otherwise went past
    # MuJoCo's 999-material limit (5-room house, 2026-12-22: 1083 materials, the renderer refused the scene).
    def sig(n):
        return (n.tag, tuple(sorted((k, v) for k, v in n.attrib.items() if k != 'name')),
                tuple(ET.tostring(c) for c in n))
    have = {sig(n): n.get('name') for n in assets if n.tag in ('texture', 'material') and n.get('name')}
    for kind in ('texture', 'material'):
        for node in src.find('asset').findall(kind):
            new = deepcopy(node); new.attrib.pop('class', None)
            if new.get('file'):
                new.set('file', str((base / new.get('file')).absolute()))
            if kind == 'material' and new.get('texture'):
                new.set('texture', rename[('texture', new.get('texture'))])
            key = sig(new)
            if key in have:
                rename[(kind, node.get('name'))] = have[key]; continue
            rename[(kind, node.get('name'))] = f'{tag}_{node.get("name")}'; new.set('name', rename[(kind, node.get('name'))])
            have[key] = new.get('name')
            assets.append(new)
    meshes = {n.get('name'): n for n in src.find('asset').findall('mesh')}
    body = deepcopy(src.find('worldbody').find('body'))
    count = 0
    for node in list(body.iter()):
        for child in list(node):
            if child.tag in ('joint', 'freejoint', 'site', 'inertial'):
                node.remove(child)
            elif child.tag == 'geom' and 'VISUAL' not in child.get('class', ''):
                if collide:
                    child.set('v3_collision', '1')
                else:
                    node.remove(child)                     # prefab collision: the scene's boxes stay the collision
        if node.get('name'):
            node.set('name', f'{tag}_{node.get("name")}')
        node.attrib.pop('class', None); node.attrib.pop('childclass', None)
        if node.tag == 'body' and node is not body:
            if abs(_floats(node, 'quat', '1 0 0 0') - [1, 0, 0, 0]).max() > 1e-6:
                raise ValueError(f'{prefab}: rotated sub-body')
            node.set('pos', ' '.join(map(str, _floats(node, 'pos', '0 0 0') * Sp)))
    for geom in body.iter('geom'):
        count += 1
        R = _quat_mat(_floats(geom, 'quat', '1 0 0 0'))
        if not np.allclose(np.abs(R).round(3) % 1, 0, atol=2e-3):
            raise ValueError(f'{prefab}: mesh geom not axis-aligned')
        geom.set('pos', ' '.join(map(str, _floats(geom, 'pos', '0 0 0') * Sp)))
        smesh = np.abs(R.T) @ Sp                          # per-axis scale in the mesh frame
        if geom.get('mesh'):
            src_mesh = meshes[geom.get('mesh')]; new = deepcopy(src_mesh); new.attrib.pop('class', None)
            name = f'{tag}_{src_mesh.get("name")}_{count}'; new.set('name', name)
            new.set('file', str((base / src_mesh.get('file')).absolute()))
            new.set('scale', ' '.join(map(str, _floats(src_mesh, 'scale', '1 1 1') * smesh)))
            assets.append(new); geom.set('mesh', name)
        elif geom.get('size'):
            sz = _floats(geom, 'size', '0'); geom.set('size', ' '.join(map(str, sz * (smesh[:len(sz)] if len(sz) == 3 else smesh.min()))))
        if geom.get('material'):
            geom.set('material', rename[('material', geom.get('material'))])
        if geom.attrib.pop('v3_collision', None):
            geom.set('contype', '1'); geom.set('conaffinity', '1'); geom.set('group', '0'); geom.set('mass', '0')
            geom.set('friction', '0.9 0.9 0.001'); geom.attrib.pop('material', None); geom.set('rgba', '0.5 0 0 1')
        else:
            geom.set('contype', '0'); geom.set('conaffinity', '0'); geom.set('group', '1'); geom.set('mass', '0')
        geom.attrib.pop('density', None)
    body.attrib.pop('pos', None); body.attrib.pop('quat', None)
    c_local = (lo + hi) / 2 * S
    Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = np.asarray(center[:2]) - Rz @ c_local[:2]
    up = ET.Element('body', name=tag + '_up', quat='0.7071068 0.7071068 0 0'); up.append(body)
    wrap = ET.Element('body', name=tag, pos=f'{xy[0]} {xy[1]} {floor_z - lo[2] * S[2]}',
                      quat=f'{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}')
    wrap.append(up); root.find('worldbody').append(wrap)
    return dict(prefab=prefab, scale=S.round(3).tolist())


def _world_boxes(root, prefix):
    """World AABBs of the collision boxes of top-level bodies whose name starts with prefix (identity/yaw quats)."""
    out = {}
    for b in root.find('worldbody').findall('body'):
        if not b.get('name', '').startswith(prefix):
            continue
        p = _floats(b, 'pos', '0 0 0'); R = _quat_mat(_floats(b, 'quat', '1 0 0 0'))
        for g in b.findall('geom'):
            if g.get('group') != '0' or g.get('type') != 'box':
                continue
            c = p + R @ _floats(g, 'pos', '0 0 0'); h = np.abs(R @ _quat_mat(_floats(g, 'quat', '1 0 0 0'))) @ _floats(g, 'size', '0 0 0')
            if h.max() < .02:
                continue                                    # tiny base markers
            out.setdefault(b.get('name'), []).append((c - h, c + h))
    return out


def _hide(root, prefixes):
    for b in root.find('worldbody').findall('body'):
        if b.get('name', '').startswith(prefixes):
            for g in b.iter('geom'):
                if g.get('group') != '0':
                    g.attrib.pop('material', None); g.set('rgba', '0 0 0 0')


# User 2026-12-16: one floor and one wall finish for the WHOLE building (the kitchen floor differed before), and
# every surface a real texture, sampled per scene. Pools picked from a texture contact sheet.
HOUSE_FLOORS = ['wood/light_wood_planks.png', 'wood/light_wood_planks_long.png', 'wood/light_wood_planks_2.png',
                'wood/light_wood_parquet.png', 'wood/warm_wood_parquet.png', 'wood/warm_wood_planks.png',
                'wood/gray_wood_planks.png', 'wood/wood_planks_2.png', 'wood/dark_wood_parquet.png',
                'tiles/marble_tiles.png', 'tiles/varied_marble_tiles.png', 'others/concrete.png']
WORK_FLOORS = [THOR_TEXTURES + 'Carpet2.png', 'others/concrete.png', 'wood/light_wood_planks_long.png',
               'tiles/marble_tiles.png', 'tiles/white_square_tiles.png', 'wood/gray_wood_planks.png']
WALL_TEXTURES = ['flat/plaster.png', 'flat/white.png']   # cream-plaster dropped 2026-12-16: tinted, it looked like dirty stucco
WALL_TINTS = ([.97, .97, .96], [.95, .94, .91], [.90, .91, .92], [.93, .91, .87], [.96, .95, .92], [.86, .87, .87])
# mid-tone paints (sage, dusty blue, warm beige, taupe, slate, clay) so light floors still stand out from the walls
WALL_TINTS = WALL_TINTS + ([.72, .78, .70], [.70, .76, .83], [.88, .80, .68], [.76, .71, .65], [.62, .66, .70], [.80, .72, .66])
# office carpet comes dyed (charcoal, slate blue, brown-grey); raw grey Carpet2 matched every wall paint
FLOOR_TINTS = {THOR_TEXTURES + 'Carpet2.png': ([.45, .45, .47], [.42, .47, .56], [.55, .50, .45])}
MIN_WALL_FLOOR_DELTA_E = 25     # CIELAB difference between the mean wall and mean floor colour (user 2026-12-16)


def _mean_lab(tex, rgb=None):
    import cv2
    key = (tex, tuple(rgb) if rgb is not None else None)
    if key not in _LAB_CACHE:
        img = cv2.imread(tex if tex.startswith('/') else TEXTURES + tex)
        c = img[..., ::-1].reshape(-1, 3).mean(0) / 255 * (np.array(rgb) if rgb is not None else 1)
        _LAB_CACHE[key] = cv2.cvtColor(np.float32(c).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]
    return _LAB_CACHE[key]


_LAB_CACHE = {}
CABINETS = [('flat/plaster.png', [.96, .96, .95]), ('flat/plaster.png', [.80, .82, .83]),
            ('flat/plaster.png', [.20, .26, .36]), ('flat/plaster.png', [.62, .68, .60]),
            ('flat/plaster.png', [.18, .18, .19]), ('wood/wood_grain_1.png', None), ('wood/walnut_wood_grain.png', None),
            ('wood/warm_wood_grain.png', None), ('wood/gray_wood_grain.png', None), ('wood/wood_grain_2.png', None)]
COUNTERTOPS = ['marble/marble.png', 'marble/marble_2.png', 'marble/marble_3.png', 'marble/marble_4.png',
               'marble/marble_6.png', 'marble/granite.png', 'marble/granite_2.png', 'marble/dark_marble.png',
               'marble/darker_marble.png', 'wood/wood_grain_2.png']
DOOR_FRAMES = [(None, [.96, .96, .95]), ('wood/warm_wood_grain.png', None), ('wood/walnut_wood_grain.png', None),
               ('wood/wood_grain_1.png', None)]


def _tex_material(assets, name, tex, rgba=None, repeat='1 1', uniform=True, **extra):
    path = tex if tex.startswith('/') else TEXTURES + tex
    ET.SubElement(assets, 'texture', name=name + '_tex', type='2d', file=path)
    attrs = {**dict(name=name, texture=name + '_tex', texrepeat=repeat, specular='0.1', shininess='0.1'), **extra}
    if uniform:
        attrs['texuniform'] = 'true'
    if rgba is not None:
        attrs['rgba'] = ' '.join(map(str, [*rgba, 1]))
    ET.SubElement(assets, 'material', **attrs)


def realistic_finish(root, seed, programs=None):
    rng = np.random.default_rng(seed); assets = root.find('asset'); report = {}
    choose = lambda pool: pool[int(rng.integers(len(pool)))]
    workplace = any(p in PROGRAM_FLOOR and PROGRAM_FLOOR[p] != 'home' for p in (programs or {}).values())
    # floor first, then one wall paint that clearly differs from it (user 2026-12-16: walls and floor looked alike)
    floor_tex = choose(WORK_FLOORS if workplace else HOUSE_FLOORS)
    floor_rgb = choose(FLOOR_TINTS[floor_tex]) if floor_tex in FLOOR_TINTS else None
    floor_lab = _mean_lab(floor_tex, floor_rgb)
    # walls render much darker than the floor under the ceiling lights, so dark floors (carpet, dark wood, concrete)
    # only get light paints; mid-tone paints (slate, sage, ...) go with light floors (marble, tile, light wood)
    paints = [(t, r) for t in WALL_TEXTURES for r in WALL_TINTS
              if floor_lab[0] >= 55 or _mean_lab(t, r)[0] >= 78]
    delta = [float(np.linalg.norm(_mean_lab(t, r) - floor_lab)) for t, r in paints]
    ok = [p for p, d in zip(paints, delta) if d >= MIN_WALL_FLOOR_DELTA_E] or [paints[int(np.argmax(delta))]]
    wall_tex, wall = choose(ok)
    # walls: one paint (subtle plaster texture) everywhere, kitchen included
    _tex_material(assets, 'v3_wall', wall_tex, wall, repeat='0.5 0.5', reflectance='0')
    for b in root.find('worldbody').findall('body'):
        if WALL_BODY.search(b.get('name', '')):
            for g in b.iter('geom'):
                if g.get('group') != '0' and g.get('rgba', '1 1 1 1').split()[-1] != '0':
                    g.set('material', 'v3_wall'); g.attrib.pop('rgba', None)
    report['wall'] = dict(texture=wall_tex, rgb=list(wall),
                          delta_e_to_floor=round(float(np.linalg.norm(_mean_lab(wall_tex, wall) - floor_lab)), 1))
    # floors: one material for every room's floor (the RoboCasa kitchen floor and its backing too)
    _tex_material(assets, 'v3_floor', floor_tex, floor_rgb, repeat='1.2 1.2', reflectance='0.03')
    floors = []
    for b in root.find('worldbody').findall('body'):
        if re.fullmatch(r'floor_(?:(.+)_)?room_main', b.get('name', '')):
            for g in b.iter('geom'):
                if g.get('group') != '0':
                    g.set('material', 'v3_floor'); g.attrib.pop('rgba', None)
            floors.append(b.get('name'))
    report['floor'] = dict(texture=floor_tex, rgb=floor_rgb, bodies=len(floors))
    # kitchen: cabinet fronts/boxes, counter bases and countertops (visual materials only)
    cab_tex, cab_rgb = choose(CABINETS); top_tex = choose(COUNTERTOPS)
    _tex_material(assets, 'v3_cabinet', cab_tex, cab_rgb, repeat='1 1', reflectance='0.02')
    _tex_material(assets, 'v3_countertop', top_tex, None, repeat='1 1', reflectance='0.08', )
    swapped = {'cabinet': 0, 'countertop': 0}
    for g in root.find('worldbody').iter('geom'):
        mat = g.get('material', '')
        if g.get('group') == '0' or not mat:
            continue
        if re.fullmatch(r'(cab|stack)_.*_mat', mat) or re.fullmatch(r'counter_.*_counter_base', mat):
            g.set('material', 'v3_cabinet'); swapped['cabinet'] += 1
        elif re.fullmatch(r'counter_.*_counter_top', mat):
            g.set('material', 'v3_countertop'); swapped['countertop'] += 1
    report['kitchen'] = dict(cabinet=cab_tex if cab_rgb is None else f'{cab_tex} {cab_rgb}', countertop=top_tex, swapped=swapped)
    # door frames
    frame_tex, frame_rgb = choose(DOOR_FRAMES)
    if frame_tex:
        _tex_material(assets, 'v3_doorframe', frame_tex, None, repeat='1 1')
    else:
        ET.SubElement(assets, 'material', name='v3_doorframe', rgba=' '.join(map(str, [*frame_rgb, 1])), specular='0.2', shininess='0.3')
    for b in root.find('worldbody').findall('body'):
        if b.get('name', '').startswith('doorframe_'):
            for g in b.iter('geom'):     # one visible, colliding box per post: the material is visual only
                g.set('material', 'v3_doorframe'); g.attrib.pop('rgba', None)
    report['door_frame'] = frame_tex or frame_rgb
    # House dining set: boxes -> THOR models (visual only).
    top = _world_boxes(root, 'dining_table_dining_room_main').get('dining_table_dining_room_main')
    legs = _world_boxes(root, 'table_leg_')
    if top and legs:
        lo = np.min([a for a, _ in top], 0); hi = np.max([b for _, b in top], 0)
        long_x = hi[0] - lo[0] >= hi[1] - lo[1]
        size = [(hi - lo)[0 if long_x else 1], (hi - lo)[1 if long_x else 0], hi[2]]
        table = DINING_TABLES[int(rng.integers(len(DINING_TABLES)))]
        report['dining_table'] = _skin(root, 'v3_dining_table', table, (lo + hi) / 2, size, 0.0 if long_x else np.pi / 2)
        chair = DINING_CHAIRS[int(rng.integers(len(DINING_CHAIRS)))]
        boxes = _world_boxes(root, 'chair_')
        for i in range(16):
            parts = {k: v for k, v in boxes.items() if k.startswith(f'chair_{i}_')}
            if not parts:
                continue
            seat = [v for k, v in parts.items() if '_seat_' in k][0][0]; back = [v for k, v in parts.items() if '_back_' in k][0][0]
            allb = [x for v in parts.values() for x in v]
            clo = np.min([a for a, _ in allb], 0); chi = np.max([b for _, b in allb], 0)
            f = ((seat[0] + seat[1]) / 2 - (back[0] + back[1]) / 2)[:2]; f /= max(np.linalg.norm(f), 1e-9)
            yaw = float(np.arctan2(f[1], f[0]) + np.pi / 2)    # prefab front is -y
            along_x = abs(f[0]) > abs(f[1])
            ext = chi - clo
            size = [ext[1] if along_x else ext[0], ext[0] if along_x else ext[1], chi[2]]
            report[f'chair_{i}'] = _skin(root, f'v3_chair_{i}', chair, (clo + chi) / 2, size, yaw)
        _hide(root, ('dining_table_dining_room', 'table_leg_', 'chair_'))
    return report


def house_lighting(root, rooms, seed=0):
    """demo100 v3: interior lighting instead of one flat overhead lamp. One ceiling light per room (warm white,
    falling off with distance), one dim shadow-casting key light so furniture visibly stands on the floor, and a
    weak camera headlight so views do not look flash-lit. Visual only."""
    rng = np.random.default_rng(seed + 1)
    world = root.find('worldbody')
    for light in world.findall('light'):
        world.remove(light)
    warm = [1.0, 0.96, 0.90] if rng.random() < 0.6 else [1.0, 0.98, 0.95]
    xs = [r['center'][0] for r in rooms]; ys = [r['center'][1] for r in rooms]
    centre = [float(np.mean(xs)), float(np.mean(ys))]
    # No shadow maps: back-to-back walls of neighbouring rooms flickered under a shadow-casting light (z-fighting
    # in the shadow test). Contact shading comes from the Blender AO bake instead.
    # 2026-12-16 (user: walls and floor looked alike): the lights all pointed down, so walls (vertical) rendered at
    # about half their paint brightness and an off-white wall came out the same greige as a grey floor. Strong
    # ambient stands in for light bounced around the room; the direct lights are weaker and more sideways.
    for name, direction, k, amb in (('v3_key', '0.6 0.5 -1', .20, .70), ('v3_fill', '-0.6 -0.5 -1', .12, .0)):
        ET.SubElement(world, 'light', name=name, directional='true', castshadow='false',
                      pos=f'{centre[0]} {centre[1]} 6', dir=direction, diffuse=' '.join(f'{k * c:.3f}' for c in warm),
                      specular='0.03 0.03 0.03', ambient=' '.join(f'{amb * c:.3f}' for c in warm))
    for r in rooms:
        cx, cy = r['center']; size = max(r['size'])
        ET.SubElement(world, 'light', name=f"v3_ceiling_{r['name']}", pos=f'{cx} {cy} 2.3', dir='0 0 -1',
                      directional='false', castshadow='false', cutoff='85', exponent='1',
                      attenuation=f'1 {0.12 / max(size / 4, 0.5):.3f} 0.03',
                      diffuse=' '.join(f'{.08 * c:.3f}' for c in warm), specular='0.02 0.02 0.02')
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    head = visual.find('headlight')
    if head is None:
        head = ET.SubElement(visual, 'headlight')
    head.set('ambient', '0.05 0.05 0.05'); head.set('diffuse', '0.05 0.05 0.05'); head.set('specular', '0 0 0')
    return dict(lights=2 + len(rooms), tone=warm)


# ---------------------------------------------------------------- demo100 v3 house details (visual only)
# Reference-render checklist (2026-12-16): skirting where walls meet floors, windows with curtains, a rug that
# anchors each furniture group, art on a free wall, a ceiling light fixture. Nothing here collides.
RUGS = [THOR_TEXTURES + n for n in ('RUG2.png', 'Rug3.png', 'RUG4.png', 'Rug215.png', 'RugPattern224.png')]
ART = ('Wall_Decor_Painting_1', 'Wall_Decor_Painting_2', 'Wall_Decor_Painting_3', 'Wall_Decor_Painting_4',
       'Wall_Decor_Painting_5', 'Wall_Decor_Painting_6', 'Wall_Decor_Painting_8', 'Wall_Decor_Photo_2',
       'Wall_Decor_Photo_3', 'Wall_Decor_Photo_6', 'Wall_Decor_Photo_7')
CURTAINS = ([.90, .88, .83], [.78, .80, .82], [.62, .66, .60], [.80, .74, .66])


def _vbox(parent, name, pos, half, yaw=0.0, material=None, rgba=None):
    g = ET.SubElement(parent, 'geom', name=name, type='box', pos=' '.join(f'{v:.4f}' for v in pos),
                      size=' '.join(f'{v:.4f}' for v in half), quat=f'{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}',
                      contype='0', conaffinity='0', group='1', mass='0')
    if material:
        g.set('material', material)
    if rgba:
        g.set('rgba', ' '.join(map(str, rgba)))
    return g


def _furniture_boxes(scene):
    """World AABBs of top-level furniture/fixture bodies (collision geoms) for keeping wall items clear."""
    import os, mujoco
    cwd = os.getcwd(); os.chdir(Path(scene).parent)
    try:
        m = mujoco.MjModel.from_xml_path(Path(scene).name)
    finally:
        os.chdir(cwd)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d); out = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        b = m.body_rootid[m.geom_bodyid[g]]; name = m.body(b).name
        if not name or re.match(r'^(\d+_|floor_|north_|south_|east_|west_)', name):
            continue
        a = m.geom_aabb[g]; r = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g] + r @ a[:3]; h = np.abs(r) @ a[3:]
        lo, hi = out.get(name, (c - h, c + h))
        out[name] = (np.minimum(lo, c - h), np.maximum(hi, c + h))
    return out


def house_dressing(scene, seed):
    """Add skirting, windows + curtains, wall art, rugs and ceiling fixtures to a house scene (in place)."""
    import json
    from shapely.geometry import LineString, Point, Polygon, box as sbox
    from pathlib import Path as _P
    scene = _P(scene); graph = json.loads((scene.parent / 'room_graph.json').read_text())
    rooms, doors = graph['rooms'], graph.get('connections', [])
    furn = _furniture_boxes(scene)
    rng = np.random.default_rng(seed + 7)
    tree = ET.parse(scene); root = tree.getroot(); world = root.find('worldbody'); assets = root.find('asset')
    body = ET.SubElement(world, 'body', name='v3_dressing')
    trim = [.96, .96, .95]
    ET.SubElement(assets, 'material', name='v3_trim', rgba=' '.join(map(str, [*trim, 1])), specular='0.2', shininess='0.3')
    ET.SubElement(assets, 'material', name='v3_glass', rgba='0.80 0.88 0.95 1', emission='0.9', specular='0.5', shininess='0.8')
    _tex_material(assets, 'v3_ceiling', 'flat/plaster.png', [.97, .97, .96], repeat='0.5 0.5', reflectance='0')
    ET.SubElement(assets, 'material', name='v3_fixture', rgba='0.97 0.96 0.92 1', emission='0.7')
    curtain = CURTAINS[int(rng.integers(len(CURTAINS)))]
    ET.SubElement(assets, 'material', name='v3_curtain', rgba=' '.join(map(str, [*curtain, 1])), specular='0.02', shininess='0.02')
    polys = {r['name']: Polygon(r['floor_polygon']) for r in rooms}
    report = dict(skirting=0, windows=[], art=[], rugs=[], fixtures=0)
    wall_h = 3.0
    hung = []
    # ceiling over the whole building (2026-12-16): the background sky showed above the walls. Downward-facing planes
    # are drawn from inside only, so overview/top-down renders still see into the rooms. Visual only. The rooms grown
    # 10 cm (closing the wall tops) are cut into non-overlapping rectangles: overlapping planes doubled the see-through
    # tint into grey seams in top-down renders (2026-12-17).
    from shapely.ops import unary_union
    roof = unary_union([p.buffer(.1, join_style=2) for p in polys.values()])
    rings = [ring for g in getattr(roof, 'geoms', [roof]) for ring in (g.exterior, *g.interiors)]
    xs = sorted({round(x, 4) for ring in rings for x, _ in ring.coords})
    strips = []
    for xa, xb in zip(xs, xs[1:]):      # rectilinear outline: the slab's midline cut gives its exact y spans
        cut = roof.intersection(LineString([((xa + xb) / 2, -1e4), ((xa + xb) / 2, 1e4)]))
        spans = sorted((round(g.bounds[1], 4), round(g.bounds[3], 4)) for g in getattr(cut, 'geoms', [cut]) if g.length > 1e-4)
        if strips and strips[-1][1] == xa and strips[-1][2] == spans:
            strips[-1][1] = xb
        else:
            strips.append([xa, xb, spans])
    k = 0
    for x0, x1, spans in strips:
        for y0, y1 in spans:
            ET.SubElement(body, 'geom', name=f'v3_ceiling_{k}', type='plane', quat='0 1 0 0',
                          pos=f'{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {wall_h:.4f}',
                          size=f'{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} 0.1', material='v3_ceiling',
                          contype='0', conaffinity='0', group='1', mass='0')
            k += 1
    for r in rooms:
        poly, name = polys[r['name']], r['name']
        pts = [np.array(p, float) for p in r['floor_polygon']]
        room_doors = [(np.array(c['center'], float), c.get('clear_width_m', 1.0)) for c in doors if name in c['rooms']]
        tall = [sbox(lo[0], lo[1], hi[0], hi[1]) for lo, hi in furn.values()
                if hi[2] > 0.95 and poly.buffer(0.05).intersects(sbox(lo[0], lo[1], hi[0], hi[1]))]
        low = [sbox(lo[0], lo[1], hi[0], hi[1]) for lo, hi in furn.values()
               if poly.buffer(0.05).intersects(sbox(lo[0], lo[1], hi[0], hi[1]))]
        edges = []
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]; L = float(np.linalg.norm(b - a))
            if L < 0.2:
                continue
            u = (b - a) / L; n = np.array([-u[1], u[0]])
            if not poly.covers(Point(*((a + b) / 2 + n * .1))):
                n = -n
            outside = (a + b) / 2 - n * 0.3
            exterior = not any(p.covers(Point(*outside)) for k, p in polys.items() if k != name)
            # wall spans minus door openings
            cuts = sorted((float((c - a) @ u) - w / 2 - .05, float((c - a) @ u) + w / 2 + .05)
                          for c, w in room_doors if abs(float((c - a) @ n)) < .2 and -w < (c - a) @ u < L + w)
            spans, t0 = [], 0.0
            for lo_, hi_ in cuts:
                if lo_ > t0:
                    spans.append((t0, min(lo_, L)))
                t0 = max(t0, hi_)
            if t0 < L:
                spans.append((t0, L))
            edges.append((a, u, n, L, exterior, [s for s in spans if s[1] - s[0] > .05]))
            # skirting: 9 cm high, 1.2 cm proud of the wall face
            for t1, t2 in spans:
                if t2 - t1 < .05:
                    continue
                c = a + u * (t1 + t2) / 2 + n * (0.025 + 0.006)
                _vbox(body, f"v3_skirt_{name}_{i}_{report['skirting']}", [c[0], c[1], .045], [(t2 - t1) / 2, .006, .045],
                      float(np.arctan2(u[1], u[0])), material='v3_trim')
                report['skirting'] += 1
        if name == 'kitchen':
            continue

        def free_spot(width, z0, z1, want_exterior=None):
            cands = []
            for a, u, n, L, ext, spans in edges:
                if want_exterior is not None and ext != want_exterior:
                    continue
                for t1, t2 in spans:
                    for t in np.arange(t1 + width / 2 + .3, t2 - width / 2 - .3 + 1e-6, .1):
                        c = a + u * t
                        span = LineString([c - u * width / 2, c + u * width / 2])
                        strip = span.buffer(0.35, cap_style=2)
                        blockers = tall if z0 > 0.5 else low
                        if any(strip.intersects(f) for f in blockers) or any(span.buffer(.15).intersects(h) for h in hung):
                            continue
                        cands.append((abs(t - (t1 + t2) / 2), c, u, n, span))
            if not cands:
                return None
            cands.sort(key=lambda x: x[0])
            return cands[int(rng.integers(min(3, len(cands))))]

        # window (exterior walls only): sill 0.9 m, head 2.1 m, with curtains and a rod
        spot = free_spot(1.9, 0.9, 2.3, want_exterior=True)
        if spot is not None:
            _, c, u, n, span = spot; hung.append(span); yaw = float(np.arctan2(u[1], u[0])); w = 1.2
            face = c + n * 0.028
            _vbox(body, f'v3_win_glass_{name}', [*(face - n * .004), 1.5], [w / 2, .002, .6], yaw, material='v3_glass')
            for k, (dx, dz, hx, hz) in enumerate(((0, 2.12, w / 2 + .06, .04), (0, .88, w / 2 + .08, .035),
                                                  (-w / 2 - .02, 1.5, .04, .64), (w / 2 + .02, 1.5, .04, .64), (0, 1.5, .02, .6))):
                p = face + u * dx + n * .02
                _vbox(body, f'v3_win_frame_{name}_{k}', [p[0], p[1], dz], [hx, .025, hz], yaw, material='v3_trim')
            for side in (-1, 1):
                p = face + u * side * (w / 2 + .22) + n * .09
                _vbox(body, f'v3_curtain_{name}_{side}', [p[0], p[1], 1.18], [.2, .03, 1.15], yaw, material='v3_curtain')
            p = face + n * .1
            _vbox(body, f'v3_rod_{name}', [p[0], p[1], 2.36], [w / 2 + .5, .012, .012], yaw, rgba=[.25, .25, .25, 1])
            report['windows'].append(name)
        # art: on a free wall at eye level
        art = ART[int(rng.integers(len(ART)))]
        _f, lo, hi = _prefab(art); width = float(hi[0] - lo[0]); height = float(hi[2] - lo[2])
        spot = free_spot(width + .2, 1.0, 2.2)
        if spot is not None and height < 1.3:
            _, c, u, n, span = spot; hung.append(span)
            yaw = float(np.arctan2(n[1], n[0]) - np.pi / 2) + np.pi        # prefab front (-y) faces the room
            size = (hi - lo)
            centre = c + n * (0.026 + size[1] / 2)
            _skin(root, f'v3_art_{name}', art, centre, size, yaw, floor_z=1.55 - height / 2)
            report['art'].append((name, art))
        # rug: under the room's main furniture group (sofa/armchairs, bed, dining table)
        group = [v for k, v in furn.items() if k.startswith(('furn_', 'dining_table', 'chair_', 'sofa', 'armchair'))
                 and poly.contains(Point(*((v[0][:2] + v[1][:2]) / 2))) and 'lamp' not in k and 'plant' not in k]
        if group:
            lo = np.min([g[0] for g in group], 0)[:2]; hi = np.max([g[1] for g in group], 0)[:2]
            ctr = (lo + hi) / 2; half = np.clip((hi - lo) / 2 * 0.8, [.7, .5], [1.6, 1.2])
            rx = poly.buffer(-0.35)
            if not rx.is_empty and rx.contains(sbox(*(ctr - half), *(ctr + half))):
                tex = RUGS[int(rng.integers(len(RUGS)))]
                tname = f'v3_rug_{name}'
                whole = 'Rug215' not in tex and 'Pattern' not in tex
                ET.SubElement(assets, 'texture', name=tname + '_tex', type='2d', file=tex)
                ET.SubElement(assets, 'material', name=tname, texture=tname + '_tex', specular='0.02', shininess='0.02',
                              **({'texrepeat': '1 1'} if whole else {'texrepeat': '1.5 1.5', 'texuniform': 'true'}))
                _vbox(body, tname, [ctr[0], ctr[1], .004], [half[0], half[1], .004], 0.0, material=tname)
                report['rugs'].append(name)
        # ceiling fixture
        cx, cy = r['center']
        ET.SubElement(body, 'geom', name=f'v3_fixture_{name}', type='cylinder', pos=f'{cx} {cy} {wall_h - .03}',
                      size='0.22 0.025', material='v3_fixture', contype='0', conaffinity='0', group='1', mass='0')
        report['fixtures'] += 1
    tree.write(scene)
    return report


# ---------------------------------------------------------------- demo100 v3 house furniture (collides)
LIVING = dict(tvstand=('TV_Stand_201_1', 'TV_Stand_204_1', 'TV_Stand_206_1', 'TV_Stand_211_1'),
              television=('Television_1', 'Television_10', 'Television_12', 'Television_15'),
              coffeetable=('Coffee_Table_201_1', 'Coffee_Table_203_1', 'Coffee_Table_204_1', 'Coffee_Table_206_1'),
              sidetable=('Side_Table_202_1', 'Side_Table_203_1', 'Side_Table_201_1_1'),
              shelf=('Shelving_Unit_206_1', 'Shelving_Unit_215_1', 'Shelving_Unit_303_1'),
              plant=('Houseplant_1', 'Houseplant_10', 'Houseplant_12'))
BEDROOM = dict(dresser=('Dresser_205_1', 'Dresser_213_1', 'Dresser_218_1', 'RoboTHOR_dresser_hemnes'),
               nightstand=('Side_Table_202_1', 'Side_Table_203_1', 'Side_Table_201_1_1'))
DINING = dict(sideboard=('Dresser_209_1', 'Dresser_217_1', 'RoboTHOR_dresser_aspelund'))
ROBOT_RADIUS = 0.42


_PREFAB_BY_FILE = {}


def _prefab_by_file(name):
    """Prefab file + exact visual bounds for any THOR prefab folder name (index or direct lookup); memoised."""
    if name not in _PREFAB_BY_FILE:
        _PREFAB_BY_FILE[name] = _prefab_by_file_uncached(name)
    f, lo, hi = _PREFAB_BY_FILE[name]
    return f, lo.copy(), hi.copy()


def _prefab_by_file_uncached(name):
    try:
        return _prefab(name)
    except KeyError:
        import glob, mujoco
        base = Path(THOR_TEXTURES).parent   # prefabs live at <category>/<type>/Prefabs; recursive glob only as fallback
        hits = (glob.glob(str(base / '*' / '*' / 'Prefabs' / name / f'{name}.xml'))
                or glob.glob(str(base / '**' / 'Prefabs' / name / f'{name}.xml'), recursive=True))
        if not hits:
            raise
        m = mujoco.MjModel.from_xml_path(hits[0]); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        lo, hi = [], []
        for g in range(m.ngeom):
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                continue
            r = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                w = solid_vertices(m, d, g)
                if len(w):
                    lo.append(w.min(0)); hi.append(w.max(0))
        lo, hi = np.min(lo, 0), np.max(hi, 0)
        return hits[0], np.array([lo[0], -hi[2], lo[1]]), np.array([hi[0], -lo[2], hi[1]])


_SKINNABLE = {}


def _skinnable(name, collide=True):
    """True if _skin can scale this prefab (no rotated sub-bodies or off-axis meshes); checked on an empty model."""
    key = (name, collide)
    if key not in _SKINNABLE:
        try:
            dummy = ET.fromstring('<mujoco><asset/><worldbody/></mujoco>')
            _f, lo, hi = _prefab_by_file(name)
            _skin(dummy, 'probe', name, (0, 0), hi - lo, 0.0, collide=collide)
            _SKINNABLE[key] = True
        except (ValueError, KeyError):
            _SKINNABLE[key] = False
    return _SKINNABLE[key]


def house_furnish(scene, seed):
    """Furnish living rooms, bedrooms and the dining room with real THOR furniture against the walls, clear of
    doorways, the kitchen-dining route and the dining table's surroundings; keeps every doorway reachable for the
    robot footprint (an item that would cut the free floor is skipped). Writes the scene in place."""
    import json
    from shapely.geometry import LineString, Point, Polygon, box as sbox
    from shapely.affinity import rotate as srot
    from shapely.ops import unary_union
    scene = Path(scene); graph = json.loads((scene.parent / 'room_graph.json').read_text())
    rooms, doors = graph['rooms'], graph.get('connections', [])
    polys = {r['name']: Polygon(r['floor_polygon']) for r in rooms}
    floor = unary_union(list(polys.values()))
    rng = np.random.default_rng(seed + 11)
    furn = _furniture_boxes(scene)
    occupied = [sbox(lo[0], lo[1], hi[0], hi[1]) for k, (lo, hi) in furn.items() if hi[2] > 0.05]
    keep = [Point(*c['center']).buffer(c.get('clear_width_m', 1.0) / 2 + 0.8) for c in doors]
    # robot corridors: every door to every other door / centre of the same room
    for r in rooms:
        ds = [np.array(c['center']) for c in doors if r['name'] in c['rooms']]
        pts = ds if len(ds) > 1 else ds + [np.array(r['center'])]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                keep.append(LineString([pts[i], pts[j]]).buffer(0.55))
    tables = [b for k, b in furn.items() if k.startswith('dining_table')]
    for lo, hi in tables:
        keep.append(sbox(lo[0], lo[1], hi[0], hi[1]).buffer(1.4))
    keep = unary_union(keep)
    tree = ET.parse(scene); root = tree.getroot()
    report = {}
    doors_pts = [Point(*c['center']) for c in doors]
    rejected = {}

    def connected(extra):
        free = floor.buffer(-ROBOT_RADIUS).difference(unary_union([o.buffer(ROBOT_RADIUS) for o in occupied + extra]))
        parts = list(getattr(free, 'geoms', [free]))
        comp = lambda p: next((k for k, g in enumerate(parts) if g.distance(p) < 0.25), None)
        ids = {comp(p) for p in doors_pts}
        return None not in ids and len(ids) == 1

    def place(room, label, names, centre, yaw, on=None):
        names = [n for n in names if _skinnable(n, collide=False)]
        if not names:
            return None
        name = names[int(rng.integers(len(names)))]
        _f, lo, hi = _prefab_by_file(name)
        size = hi - lo
        foot = srot(sbox(-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2), yaw, use_radians=True)
        foot = foot.__class__(np.asarray(foot.exterior.coords) + centre)
        if on is None:
            why = ('outside' if not polys[room].buffer(-0.01).contains(foot) else 'keep' if foot.intersects(keep)
                   else 'occupied' if any(foot.intersects(o) for o in occupied) else None)
            if why is None and not connected([foot]):
                why = 'blocks_route'
            if why:
                rejected[(room, label, why)] = rejected.get((room, label, why), 0) + 1
                return None
        tag = f'v3_{room}_{label}'
        _skin(root, tag, name, centre, size, yaw, floor_z=on or 0.0)
        if on is None:   # collision: one box over the model's bounds (conservative for routing and contact)
            ET.SubElement(root.find('worldbody'), 'body', name=tag + '_col', pos=f'{centre[0]} {centre[1]} {size[2] / 2}',
                          quat=f'{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}').append(ET.Element(
                'geom', name=tag + '_col', type='box', size=f'{size[0] / 2} {size[1] / 2} {size[2] / 2}', group='0',
                contype='1', conaffinity='1', rgba='0.5 0 0 1', mass='0', friction='0.9 0.9 0.001'))
        if on is None:
            occupied.append(foot)
        report.setdefault(room, []).append((label, name))
        return size

    def wall_slots(room, depth, width):
        r = next(x for x in rooms if x['name'] == room); poly = polys[room]
        pts = [np.array(p, float) for p in r['floor_polygon']]; out = []
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]; L = float(np.linalg.norm(b - a))
            if L < width + .2:
                continue
            u = (b - a) / L; n = np.array([-u[1], u[0]])
            if not poly.covers(Point(*((a + b) / 2 + n * .1))):
                n = -n
            for t in np.arange(width / 2 + .1, L - width / 2 - .1 + 1e-6, .15):
                c = a + u * t + n * (0.025 + depth / 2 + 0.03)
                out.append((c, float(np.arctan2(n[1], n[0]) - np.pi / 2) + np.pi, n))   # prefab front (-y) faces n
        rng.shuffle(out)
        return out

    def against_wall(room, label, names, max_tries=60):
        names = [n for n in names if _skinnable(n, collide=False)]
        if not names:
            return None
        name = names[int(rng.integers(len(names)))]
        _f, lo, hi = _prefab_by_file(name); size = hi - lo
        for c, yaw, n in wall_slots(room, size[1], size[0])[:max_tries]:
            if place(room, label, (name,), c, yaw) is not None:
                return c, yaw, n, size
        return None

    for r in rooms:
        room = r['name']
        if room.startswith('living'):
            sofa = next(((k, b) for k, b in furn.items() if k.startswith('furn_' + room) and 'sofa' in k), None)
            tv = against_wall(room, 'tvstand', LIVING['tvstand'])
            if tv:
                c, yaw, n, size = tv
                place(room, 'television', LIVING['television'], c - n * 0.05, yaw, on=size[2])
            if sofa:
                lo, hi = sofa[1]; sc = (lo[:2] + hi[:2]) / 2
                to_room = np.array(r['center']) - sc
                ax = np.array([1., 0.]) if (hi - lo)[0] < (hi - lo)[1] else np.array([0., 1.])
                front = ax * np.sign(to_room @ ax or 1.0)
                depth = float(abs(((hi - lo)[:2]) @ front))
                for gap in (0.45, 0.55, 0.65):
                    ct = sc + front * (depth / 2 + gap + 0.3)
                    if place(room, 'coffeetable', LIVING['coffeetable'], ct, float(np.arctan2(front[1], front[0]) + np.pi / 2)) is not None:
                        break
                side = np.array([-front[1], front[0]]); width = float(abs(((hi - lo)[:2]) @ side))
                for sgn in (1, -1):
                    if place(room, 'sidetable', LIVING['sidetable'], sc + side * sgn * (width / 2 + 0.3), float(np.arctan2(front[1], front[0]) + np.pi / 2)) is not None:
                        break
            against_wall(room, 'shelf', LIVING['shelf'])
            against_wall(room, 'plant', LIVING['plant'])
        elif room.startswith('bedroom'):
            bed = next(((k, b) for k, b in furn.items() if k.startswith('furn_' + room) and 'bed' in k), None)
            if bed:
                lo, hi = bed[1]; bc = (lo[:2] + hi[:2]) / 2; ext = (hi - lo)[:2]
                poly = polys[room]
                # headboard = the bed end nearest a wall
                cands = []
                for ax in (np.array([1., 0.]), np.array([0., 1.])):
                    for sgn in (1, -1):
                        end = bc + ax * sgn * (ext @ ax) / 2
                        cands.append((poly.exterior.distance(Point(*end)), ax * sgn))
                head = min(cands, key=lambda c: c[0])[1]
                side = np.array([-head[1], head[0]]); width = float(abs(ext @ side)); length = float(abs(ext @ head))
                for sgn in (1, -1):
                    for gap in (0.32, 0.4, 0.5):
                        c = bc + head * (length / 2 - 0.25) + side * sgn * (width / 2 + gap)
                        if place(room, f'nightstand_{sgn}', BEDROOM['nightstand'], c, float(np.arctan2(-head[1], -head[0]) + np.pi / 2)) is not None:
                            break
            against_wall(room, 'dresser', BEDROOM['dresser'])
            against_wall(room, 'plant', LIVING['plant'])
        elif room == 'dining':
            against_wall(room, 'sideboard', DINING['sideboard'])
            against_wall(room, 'plant', LIVING['plant'])
    report['rejected'] = {'/'.join(k): v for k, v in rejected.items()}
    tree.write(scene)
    return report



# ---------------------------------------------------------------- demo100 v3 furnishing for every layout type
# User 2026-12-16: populate all 12 layouts (houses, offices, classrooms) a little densely with real furniture, as in
# real rooms: everything stands on the floor against a wall, sits on another added item, or hangs on a wall. Keep
# navigation and manipulation space: doorways, the task table, every kitchen fixture front and the routes between
# them stay clear (the robot footprint plus margin must still reach every doorway and every approach point).
KITCHEN_PROGRAMS = {'kitchen', 'break_room', 'pantry'}
NAV_RADIUS = 0.50          # robot footprint radius 0.42 + 8 cm margin for the connectivity check
APPROACH = 0.62            # approach points this far out from each task surface side must stay reachable

FURNISH_POOLS = dict(   # curated from front-view contact sheets 2026-12-16 (plain, real-looking models only)
    bookcase=('Shelving_Unit_307_1', 'Shelving_Unit_324_1', 'Shelving_Unit_325_1', 'Shelving_Unit_325_2',
              'Shelving_Unit_303_1', 'Shelving_Unit_001_1', 'TV_Stand_212_1'),
    storage=('Shelving_Unit_307_1', 'Shelving_Unit_324_1', 'Shelving_Unit_303_1', 'Shelving_Unit_325_2', 'Shelving_Unit_215_1',
             'TV_Stand_212_1'),
    credenza=('Dresser_205_1', 'Dresser_209_1', 'Dresser_213_1', 'Dresser_217_1', 'Dresser_219_1', 'Dresser_229_1',
              'Dresser_315_2', 'Dresser_319_1', 'Dresser_325_1', 'Dresser_224_1'),
    dresser=('Dresser_205_1', 'Dresser_218_1', 'Dresser_315_2', 'Dresser_315_3', 'Dresser_319_2', 'Dresser_323_1',
             'Dresser_413_1', 'Dresser_318_1', 'Dresser_210_1_1'),
    filing=('Side_Table_302_1_1', 'Side_Table_302_1_2', 'Side_Table_302_1_4', 'Side_Table_302_2_1', 'Side_Table_310_1',
            'Side_Table_329_1', 'Dresser_301_1', 'Dresser_413_1', 'Dresser_318_2'),
    nightstand=('Side_Table_302_1_3', 'Side_Table_302_1_5', 'Side_Table_302_1_6', 'Side_Table_303_2_1', 'Side_Table_306_1',
                'Side_Table_306_2', 'Side_Table_317_1', 'Side_Table_216_3_1', 'Side_Table_220_2', 'Side_Table_225_1',
                'Side_Table_229_1_1', 'Side_Table_224_1'),
    sidetable=('Side_Table_209_2_1', 'Side_Table_213_2_1', 'Side_Table_216_3_1', 'Side_Table_217_1', 'Side_Table_210_2_1',
               'Side_Table_229_2_1', 'Side_Table_230_1', 'Side_Table_309_1', 'Side_Table_222_1_1', 'Side_Table_21_1'),
    coffeetable=('Coffee_Table_202_1', 'Coffee_Table_202_2', 'Coffee_Table_206_1', 'Coffee_Table_206_2', 'Coffee_Table_207_1',
                 'Coffee_Table_209_1', 'Coffee_Table_211_1', 'Coffee_Table_213_1', 'Coffee_Table_214_1', 'Coffee_Table_215_1',
                 'Coffee_Table_215_2', 'Coffee_Table_217_1', 'Coffee_Table_221_1', 'Coffee_Table_228_1', 'Coffee_Table_229_1',
                 'Coffee_Table_230_1'),
    tvstand=('TV_Stand_201_1', 'TV_Stand_202_1', 'TV_Stand_204_1', 'TV_Stand_206_1', 'TV_Stand_206_2', 'TV_Stand_206_3',
             'TV_Stand_211_1', 'TV_Stand_220_1', 'TV_Stand_222_1', 'TV_Stand_223_1'),
    television=('Television_1', 'Television_10', 'Television_12', 'Television_15'),
    plant=('Houseplant_1', 'Houseplant_2', 'Houseplant_6', 'Houseplant_7', 'Houseplant_8', 'Houseplant_9', 'Houseplant_11',
           'Houseplant_16', 'Houseplant_17', 'Houseplant_18', 'Houseplant_20', 'Houseplant_22', 'Houseplant_23',
           'Houseplant_26', 'Houseplant_27', 'Houseplant_29', 'Houseplant_30'),
    plantsmall=('Houseplant_10', 'Houseplant_13', 'Houseplant_15', 'Houseplant_19', 'Houseplant_24', 'Houseplant_25'),
    bin=('bin_1', 'bin_10', 'bin_12', 'bin_14', 'bin_15', 'bin_16', 'bin_18', 'bin_19', 'bin_4', 'bin_6', 'bin_8',
         'bin_9', 'bin_20', 'bin_26'),
    hamper=('Laundry_Hamper_1_1', 'Laundry_Hamper_1_2', 'Laundry_Hamper_1_3', 'Laundry_Hamper_1_4'),
    ottoman=('Ottoman_210_1', 'Ottoman_205_1', 'Footstool_1_1_1', 'Footstool_1_2_1'),
    cart=('Cart_1',),
    stool=('Stool_1_1', 'Stool_1_2', 'Stool_1_3', 'Stool_2_1', 'Stool_2_3', 'Stool_2_4', 'Stool_3_1', 'Stool_4_1'),
    desklamp=('Desk_Lamp_3', 'Desk_Lamp_4', 'Desk_Lamp_5', 'Desk_Lamp_6', 'Desk_Lamp_7', 'Desk_Lamp_8', 'Desk_Lamp_9',
              'Desk_Lamp_10', 'Desk_Lamp_11'),
    vase=('Vase_Tall_1', 'Vase_Tall_2', 'Vase_Tall_3', 'Vase_Medium_1', 'Vase_Medium_2', 'Vase_Medium_3', 'Vase_Open_1',
          'Vase_Open_2', 'Vase_Decorative_1'),
    floorlamp=('Floor_Lamp_2', 'Floor_Lamp_3', 'Floor_Lamp_4', 'Floor_Lamp_15', 'Floor_Lamp_19', 'Floor_Lamp_21',
               'Floor_Lamp_25', 'Floor_Lamp_30'),
    armchair=('Armchair_201_1', 'Armchair_201_2', 'Armchair_201_3', 'Armchair_202_1', 'Armchair_205_2_1', 'Armchair_217_1',
              'Armchair_219_1', 'Armchair_220_1', 'Armchair_225_1', 'Armchair_230_1'),
)


# placement order (big wall items first, so small things do not take their wall space) and per-room caps
STEP_ORDER = dict(whiteboard=0, bookcase=1, storage=1, credenza=1, dresser=1, tvstand=1, coffeetable=1, nightstand=1,
                  filing=2, cart=3, armchair=3, floorlamp=3, ottoman=3, hamper=4, plant=4, stool=4, bin=5, clock=6)
STEP_CAP = dict(armchair=3, bin=3, plant=4, stool=4, cart=1, filing=4, clock=1, whiteboard=1, tvstand=1, coffeetable=1,
                television=1, credenza=2, dresser=2, nightstand=2, ottoman=2, hamper=1, floorlamp=2, sidetable=2)
DENSITY = 1.5      # user 2026-12-17 'a little denser': recipe counts x1.5 (one-off kinds stay capped above); every item
                   # still has to pass the door / task-approach / kitchen-front keep-clear and nav-connectivity checks


# houses: caps per room type (seats never scale with DENSITY): a living room holds the shelving, a dining room one
# sideboard + one shelf, a bedroom one dresser + one shelf; one bin per room
HOUSE_CAP = dict(bookcase=3, credenza=1, dresser=1, plant=3, bin=1, floorlamp=2, hamper=1, armchair=1, storage=2, cart=1)
HOUSE_KIND_CAP = dict(dining=dict(bookcase=1, plant=2, floorlamp=1), bedroom=dict(bookcase=1, plant=2),
                      kitchen=dict(plant=1))
SEAT_ZONE = 1.5      # houses: in front of a sofa / armchair stays free of wall storage (coffee table goes here)
BED_ZONE = 0.7       # houses: along the bed's open sides and foot
ISLAND_PATH_CLEAR = 0.80   # island footprints stay this far from a main-path centreline (robot radius 0.42 + 0.38)
ARMCHAIR_MAX_W = 1.05      # house armchairs: the 1.4 m 'armchair' models read as sofas (user 2026-12-22)


def _main_paths(free, points, step=0.1):
    """Union of the shortest 8-connected grid paths through `free` between every pair of `points` (shapely)."""
    from shapely import contains_xy
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    if free.is_empty or len(points) < 2:
        return LineString()
    x0, y0, x1, y1 = free.bounds
    X, Y = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    ok = contains_xy(free, X, Y)
    idx = -np.ones(ok.shape, int); idx[ok] = np.arange(int(ok.sum()))
    rows, cols, w = [], [], []
    ys, xs = np.nonzero(ok)
    for dy, dx, c in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** .5), (1, -1, 2 ** .5)):
        ny, nx = ys + dy, xs + dx
        v = (ny < ok.shape[0]) & (nx >= 0) & (nx < ok.shape[1])
        v[v] = ok[ny[v], nx[v]]
        rows.append(idx[ys[v], xs[v]]); cols.append(idx[ny[v], nx[v]]); w.append(np.full(int(v.sum()), c * step))
    n = int(ok.sum()); G = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    coords = np.c_[X[ok], Y[ok]]
    src = sorted({int(np.argmin(((coords - [p.x, p.y]) ** 2).sum(1))) for p in points})
    dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
    lines = []
    for i, s in enumerate(src):
        for t in src[i + 1:]:
            if not np.isfinite(dist[i, t]):
                continue
            path = [t]
            while path[-1] != s:
                path.append(int(pred[i, path[-1]]))
            lines.append(LineString(coords[path]))
    return unary_union(lines) if lines else LineString()


def _room_kind(room):
    p = room.get('program')
    if p:
        return p
    n = room['name']
    return 'living' if n.startswith('living') else 'bedroom' if n.startswith('bedroom') else n


# Recipes: (label, pool, count, how, decor-on-top pool). how: wall | corner | sofa_group | bed_sides.
# count is for a ~30 m2 room and scales with floor area (0.7x - 1.8x).
RECIPES = {
    # houses (user 2026-12-23 'fix the logic of the whole house', SceneSmith ICML 2026 rules): every piece has a role
    # relative to the room's anchor. TV on the wall the seats face; lamps beside a seat; seats only in groups
    # (sofa / TV conversation group, bedroom reading nook); no ottomans against walls; storage along free walls
    # outside the seats' / bed's use zones.
    'living': [('tvstand', 'tvstand', 1, 'tv', 'television'), ('coffeetable', 'coffeetable', 1, 'sofa_group', None),
               ('shelf', 'bookcase', 2, 'wall', None), ('plant', 'plant', 2, 'corner', None),
               ('sideboard', 'credenza', 1, 'wall', 'vase'), ('lamp', 'floorlamp', 1, 'seat_side', None),
               ('bin', 'bin', 1, 'wall', None), ('clock', 'clock', 1, 'high', None)],
    'bedroom': [('nightstand', 'nightstand', 2, 'bed_sides', 'desklamp'), ('dresser', 'dresser', 1, 'wall', 'vase'),
                ('shelf', 'bookcase', 1, 'wall', None), ('armchair', 'armchair', 1, 'reading', None),
                ('plant', 'plant', 1, 'corner', None), ('hamper', 'hamper', 1, 'corner', None),
                ('bin', 'bin', 1, 'wall', None), ('clock', 'clock', 1, 'high', None)],
    'dining': [('sideboard', 'credenza', 1, 'wall', 'vase'), ('shelf', 'bookcase', 1, 'wall', None),
               ('plant', 'plant', 2, 'corner', None),
               ('lamp', 'floorlamp', 1, 'corner', None), ('clock', 'clock', 1, 'high', None)],
    'kitchen': [('shelf', 'storage', 1, 'wall', None), ('cart', 'cart', 1, 'wall', None), ('bin', 'bin', 2, 'wall', None),
                ('plant', 'plant', 1, 'corner', None), ('clock', 'clock', 1, 'high', None)],
    'break_room': [('bin', 'bin', 2, 'wall', None), ('plant', 'plant', 1, 'corner', None), ('clock', 'clock', 1, 'high', None)],
    'pantry': [('shelf', 'storage', 3, 'wall', None), ('cart', 'cart', 1, 'wall', None), ('bin', 'bin', 1, 'wall', None)],
    'lunch_room': [('bin', 'bin', 2, 'wall', None), ('plant', 'plant', 2, 'corner', None), ('shelf', 'storage', 2, 'wall', None),
                   ('armchair', 'armchair', 1, 'corner', None), ('lamp', 'floorlamp', 1, 'corner', None),
                   ('sideboard', 'credenza', 1, 'wall', 'vase'), ('tvstand', 'tvstand', 1, 'wall', 'television'),
                   ('clock', 'clock', 1, 'high', None)],
    'lounge': [('tvstand', 'tvstand', 1, 'wall', 'television'), ('plant', 'plant', 2, 'corner', None),
               ('armchair', 'armchair', 2, 'corner', None), ('sidetable', 'sidetable', 1, 'wall', 'desklamp'),
               ('shelf', 'bookcase', 1, 'wall', None), ('lamp', 'floorlamp', 1, 'corner', None), ('bin', 'bin', 1, 'wall', None)],
    'open_office': [('whiteboard', 'whiteboard', 1, 'board', None), ('shelf', 'bookcase', 3, 'wall', None),
                    ('cabinet', 'filing', 3, 'wall', 'plantsmall'), ('plant', 'plant', 2, 'corner', None),
                    ('bin', 'bin', 2, 'wall', None), ('clock', 'clock', 1, 'high', None)],
    'private_office': [('shelf', 'bookcase', 2, 'wall', None), ('cabinet', 'filing', 1, 'wall', 'desklamp'),
                       ('plant', 'plant', 1, 'corner', None), ('lamp', 'floorlamp', 1, 'corner', None), ('bin', 'bin', 1, 'wall', None)],
    'meeting_room': [('whiteboard', 'whiteboard', 1, 'board', None), ('credenza', 'credenza', 1, 'wall', 'television'),
                     ('plant', 'plant', 2, 'corner', None), ('shelf', 'bookcase', 1, 'wall', None),
                     ('cabinet', 'filing', 1, 'wall', 'plantsmall'), ('bin', 'bin', 1, 'wall', None), ('clock', 'clock', 1, 'high', None)],
    'classroom': [('whiteboard', 'whiteboard', 1, 'board', None), ('shelf', 'bookcase', 3, 'wall', None),
                  ('cabinet', 'filing', 1, 'wall', 'plantsmall'), ('plant', 'plant', 2, 'corner', None), ('bin', 'bin', 1, 'wall', None),
                  ('cart', 'cart', 1, 'wall', None), ('clock', 'clock', 1, 'high', None)],
    'art_room': [('whiteboard', 'whiteboard', 1, 'board', None), ('shelf', 'storage', 2, 'wall', None),
                 ('cart', 'cart', 1, 'wall', None), ('stool', 'stool', 2, 'wall', None), ('bin', 'bin', 2, 'wall', None),
                 ('plant', 'plant', 1, 'corner', None)],
    'library': [('shelf', 'bookcase', 5, 'wall', None), ('armchair', 'armchair', 1, 'corner', None),
                ('sidetable', 'sidetable', 1, 'wall', 'desklamp'), ('lamp', 'floorlamp', 1, 'corner', None),
                ('plant', 'plant', 2, 'corner', None)],
    'supply_room': [('shelf', 'storage', 4, 'wall', None), ('cabinet', 'filing', 2, 'wall', None), ('cart', 'cart', 1, 'wall', None),
                    ('bin', 'bin', 1, 'wall', None)],
}


def _wall_board(root, tag, centre, yaw, width, height, bottom, kind='whiteboard'):
    """A whiteboard (white gloss board, brushed-aluminium frame, marker tray) or a wall clock, flush on a wall.
    One thin collision box so later wall items (art, windows) keep clear of it."""
    assets = root.find('asset'); world = root.find('worldbody')
    if assets.find("material[@name='v3_board_white']") is None:
        ET.SubElement(assets, 'material', name='v3_board_white', rgba='0.97 0.97 0.97 1', specular='0.5', shininess='0.8')
        _tex_material(assets, 'v3_board_frame', 'metals/bright_metal.png', [.85, .86, .88], repeat='1 1', specular='0.6', shininess='0.6')
        ET.SubElement(assets, 'material', name='v3_clock_black', rgba='0.08 0.08 0.08 1', specular='0.3', shininess='0.4')
    q = f'{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}'
    if kind == 'clock':
        z = bottom + height / 2
        b = ET.SubElement(world, 'body', name=tag, pos=f'{centre[0]:.4f} {centre[1]:.4f} {z:.4f}', quat=q)
        g = dict(contype='0', conaffinity='0', group='1', mass='0')
        r = width / 2   # clock face: rim, white face, 12 tick marks, two hands; axis along local y (front is -y)
        ET.SubElement(b, 'geom', name=tag + '_rim', type='cylinder', size=f'{r:.3f} 0.022', quat='0.7071 0.7071 0 0', material='v3_clock_black', **g)
        ET.SubElement(b, 'geom', name=tag + '_face', type='cylinder', size=f'{r - .015:.3f} 0.0225', pos='0 -0.001 0', quat='0.7071 0.7071 0 0', material='v3_board_white', **g)
        for k in range(12):
            a = k * np.pi / 6; rr = r - .04
            ET.SubElement(b, 'geom', name=f'{tag}_tick{k}', type='box', size=f'0.004 0.002 {0.012 if k % 3 else 0.02}',
                          pos=f'{rr * np.sin(a):.4f} -0.025 {rr * np.cos(a):.4f}', quat=f'{np.cos(-a / 2):.5f} 0 {np.sin(-a / 2):.5f} 0', material='v3_clock_black', **g)
        for k, (L, w, a) in enumerate(((r * .5, .006, 1.9), (r * .75, .004, -0.6))):
            ET.SubElement(b, 'geom', name=f'{tag}_hand{k}', type='box', size=f'{w} 0.002 {L / 2:.4f}',
                          pos=f'{L / 2 * np.sin(a):.4f} -0.027 {L / 2 * np.cos(a):.4f}', quat=f'{np.cos(-a / 2):.5f} 0 {np.sin(-a / 2):.5f} 0', material='v3_clock_black', **g)
        ET.SubElement(b, 'geom', name=tag + '_col', type='box', size=f'{r:.3f} 0.022 {r:.3f}', group='0', contype='1', conaffinity='1', rgba='0.5 0 0 1', mass='0')
        return
    z = bottom + height / 2
    b = ET.SubElement(world, 'body', name=tag, pos=f'{centre[0]:.4f} {centre[1]:.4f} {z:.4f}', quat=q)
    g = dict(contype='0', conaffinity='0', group='1', mass='0')
    ET.SubElement(b, 'geom', name=tag + '_board', type='box', size=f'{width / 2 - .02:.4f} 0.008 {height / 2 - .02:.4f}', material='v3_board_white', **g)
    for k, (px, pz, sx, sz) in enumerate(((0, height / 2 - .012, width / 2, .012), (0, -height / 2 + .012, width / 2, .012),
                                          (width / 2 - .012, 0, .012, height / 2), (-width / 2 + .012, 0, .012, height / 2))):
        ET.SubElement(b, 'geom', name=f'{tag}_frame{k}', type='box', size=f'{sx:.4f} 0.012 {sz:.4f}', pos=f'{px:.4f} -0.004 {pz:.4f}', material='v3_board_frame', **g)
    ET.SubElement(b, 'geom', name=tag + '_tray', type='box', size=f'{width * .35:.4f} 0.035 0.008', pos=f'0 -0.035 {-height / 2 - .005:.4f}', material='v3_board_frame', **g)
    for k, c in enumerate(('0.1 0.1 0.1 1', '0.75 0.1 0.1 1', '0.1 0.25 0.7 1')):   # three markers on the tray
        ET.SubElement(b, 'geom', name=f'{tag}_marker{k}', type='capsule', size='0.008 0.055', pos=f'{-0.2 + .09 * k:.3f} -0.04 {-height / 2 + .012:.4f}',
                      quat='0.7071 0 0.7071 0', rgba=c, **g)
    ET.SubElement(b, 'geom', name=tag + '_col', type='box', size=f'{width / 2:.4f} 0.012 {height / 2:.4f}', group='0', contype='1', conaffinity='1', rgba='0.5 0 0 1', mass='0')


def furnish_rooms(scene, seed):
    """Furnish every room of a house, office or classroom by its program (RECIPES). Writes the scene in place."""
    import json
    from shapely.geometry import LineString, Point, Polygon, box as sbox
    from shapely.affinity import rotate as srot
    from shapely.ops import unary_union
    scene = Path(scene); graph = json.loads((scene.parent / 'room_graph.json').read_text())
    rooms, doors = graph['rooms'], graph.get('connections', [])
    polys = {r['name']: Polygon(r['floor_polygon']) for r in rooms}
    kinds = {r['name']: _room_kind(r) for r in rooms}
    floor = unary_union(list(polys.values()))
    rng = np.random.default_rng(seed + 11)
    furn = _furniture_boxes(scene)
    foot_of = lambda lo, hi: sbox(lo[0], lo[1], hi[0], hi[1])
    occupied = [foot_of(lo, hi) for k, (lo, hi) in furn.items() if hi[2] > 0.05]
    tall_walls = [foot_of(lo, hi) for k, (lo, hi) in furn.items() if hi[2] > 0.95]
    # task surfaces: the task (dining) table and every kitchen fixture
    room_of = lambda p: next((n for n, g in polys.items() if g.covers(Point(*p))), None)
    surfaces = {k: b for k, b in furn.items() if k.startswith('dining_table') or
                (kinds.get(room_of((b[0][:2] + b[1][:2]) / 2)) in KITCHEN_PROGRAMS and b[1][2] > 0.3
                 and not k.startswith('doorframe'))}
    keep = [Point(*c['center']).buffer(c.get('clear_width_m', 1.0) / 2 + 0.6) for c in doors]
    for k, (lo, hi) in surfaces.items():
        keep.append(foot_of(lo, hi).buffer(1.4 if k.startswith('dining_table') else 1.0))
    for k, (lo, hi) in furn.items():   # existing desks/tables/counters keep chair and reach room
        if k not in surfaces and k.startswith('wp_') and not re.search(r'chair|stool|plant|lamp', k) and hi[2] > 0.3:
            keep.append(foot_of(lo, hi).buffer(0.6))
    keep = unary_union(keep)
    tree = ET.parse(scene); root = tree.getroot()
    report, rejected, boards, placed = {}, {}, [], []
    targets = [Point(*c['center']) for c in doors]
    house_rooms = {r['name'] for r in rooms if not r.get('program')}

    def footprint(size, centre, yaw):
        f = srot(sbox(-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2), yaw, use_radians=True)
        return f.__class__(np.asarray(f.exterior.coords) + centre)

    def frame(lo, hi, poly, axis=None):
        """Axis-aligned piece against a wall: (centre, front, side, depth, width); back = side nearest the wall.
        axis='short': the back is a long side (sofa); 'long': the back is a short side (bed headboard)."""
        c = (lo[:2] + hi[:2]) / 2; ext = (hi - lo)[:2]
        axes = [np.array([1., 0.]), np.array([0., 1.])]
        if axis:
            axes = [axes[int(ext[0] > ext[1]) if axis == 'short' else int(ext[0] <= ext[1])]]
        backs = [(poly.exterior.distance(Point(*(c + ax * sg * (ext @ ax) / 2))), ax * sg)
                 for ax in axes for sg in (1, -1)]
        front = -min(backs, key=lambda b: b[0])[1]; side = np.array([-front[1], front[0]])
        return c, front, side, float(abs(ext @ front)), float(abs(ext @ side))

    # house anchors: seats (sofa first, then house armchairs) and the bed, with the zones they need to be used
    seats, beds, zones = {}, {}, {}
    for r in rooms:
        room = r['name']
        if room not in house_rooms:
            continue
        for k, (lo, hi) in sorted(furn.items(), key=lambda kv: ('sofa' not in kv[0], kv[0])):
            if not k.startswith(f'furn_{room}_'):
                continue
            if re.search(r'sofa|armchair', k) and hi[2] > 0.3:
                seats.setdefault(room, []).append((k,) + frame(lo, hi, polys[room], 'short' if 'sofa' in k else None))
            elif k.startswith(f'furn_{room}_bed'):
                beds[room] = frame(lo, hi, polys[room], 'long')
        for k, c, f, sd, d, w in seats.get(room, []):
            zd = SEAT_ZONE if 'sofa' in k else 0.9
            zones.setdefault(room, []).append(footprint([zd, w], c + f * (d / 2 + zd / 2), np.arctan2(f[1], f[0])))
            # nothing squeezed between a seat's back and the wall
            zones[room].append(footprint([0.6, w], c - f * (d / 2 + 0.3), np.arctan2(f[1], f[0])))
        if room in beds:   # front = away from the headboard wall: foot zone, and both long sides
            c, f, sd, L, W = beds[room]
            zones.setdefault(room, []).append(footprint([BED_ZONE, W], c + f * (L / 2 + BED_ZONE / 2), np.arctan2(f[1], f[0])))
            # behind the headboard and the nightstands (bed stands off the wall in some houses): keep empty
            zones[room].append(footprint([0.6, W + 1.4], c - f * (L / 2 + 0.3), np.arctan2(f[1], f[0])))
            for sg in (1, -1):   # sides, leaving the head 0.6 m free for the nightstands
                zones.setdefault(room, []).append(footprint([L - 0.6, BED_ZONE], c + f * 0.3 + sd * sg * (W / 2 + BED_ZONE / 2),
                                                            np.arctan2(f[1], f[0])))

    def free_space(extra=()):
        return floor.buffer(-NAV_RADIUS).difference(unary_union([o.buffer(NAV_RADIUS) for o in occupied + list(extra)]))

    # approach points of the task surfaces that are reachable now must stay reachable
    free0 = free_space()
    for k, (lo, hi) in surfaces.items():
        c = (lo[:2] + hi[:2]) / 2; h = (hi[:2] - lo[:2]) / 2
        for ax in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p = c + np.array(ax) * (np.abs(ax) @ h + APPROACH)
            if free0.covers(Point(*p)):
                targets.append(Point(*p))

    def connected(extra):
        free = free_space(extra)
        parts = list(getattr(free, 'geoms', [free]))
        comp = lambda p: next((k for k, g in enumerate(parts) if g.distance(p) < 0.25), None)
        ids0 = {comp(p) for p in targets}
        return None not in ids0 and len(ids0) == 1

    def note(room, label, why):
        rejected[(room, label, why)] = rejected.get((room, label, why), 0) + 1

    def pick(pool, fits=None):
        if fits is None and pool == 'armchair':
            fits = lambda s: s[0] <= ARMCHAIR_MAX_W and s[1] <= ARMCHAIR_MAX_W
        names = [n for n in FURNISH_POOLS.get(pool, ()) if _skinnable(n, collide=False)
                 and (fits is None or fits(_prefab_by_file(n)[2] - _prefab_by_file(n)[1]))]
        return names[int(rng.integers(len(names)))] if names else None

    def place(room, label, name, centre, yaw, on=None, check=True, avoid=()):
        _f, lo, hi = _prefab_by_file(name); size = hi - lo
        foot = footprint(size, centre, yaw)
        if on is None and check:
            why = ('outside' if not polys[room].buffer(-0.01).contains(foot) else 'keep' if foot.intersects(keep)
                   else 'use_zone' if any(foot.intersects(z) for z in avoid)
                   else 'occupied' if any(foot.buffer(0.03).intersects(o) for o in occupied)
                   else 'board' if size[2] > 0.95 and any(foot.intersects(b) for b in boards) else None)
            if why is None and not connected([foot]):
                why = 'blocks_route'
            if why:
                note(room, label, why)
                return None
        tag = f'v3_{room}_{label}'
        _skin(root, tag, name, centre, size, yaw, floor_z=on or 0.0)
        if on is None:   # collision: one box over the model's bounds (conservative for routing and contact)
            ET.SubElement(root.find('worldbody'), 'body', name=tag + '_col', pos=f'{centre[0]} {centre[1]} {size[2] / 2}',
                          quat=f'{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}').append(ET.Element(
                'geom', name=tag + '_col', type='box', size=f'{size[0] / 2} {size[1] / 2} {size[2] / 2}', group='0',
                contype='1', conaffinity='1', rgba='0.5 0 0 1', mass='0', friction='0.9 0.9 0.001'))
            occupied.append(foot)
            if size[2] > 0.95:
                tall_walls.append(foot)
            placed.append(dict(room=room, tag=tag, label=label, centre=np.asarray(centre, float), yaw=float(yaw), size=size))
        elif label.endswith('television'):   # a TV is solid and tall: own box, so windows/art keep clear of it
            ET.SubElement(root.find('worldbody'), 'body', name=tag + '_col', pos=f'{centre[0]} {centre[1]} {on + size[2] / 2}',
                          quat=f'{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}').append(ET.Element(
                'geom', name=tag + '_col', type='box', size=f'{size[0] / 2} {size[1] / 2} {size[2] / 2}', group='0',
                contype='1', conaffinity='1', rgba='0.5 0 0 1', mass='0', friction='0.9 0.9 0.001'))
        report.setdefault(room, []).append((label, name))
        return size

    def wall_slots(room, depth, width, corner=False):
        r = next(x for x in rooms if x['name'] == room); poly = polys[room]
        pts = [np.array(p, float) for p in r['floor_polygon']]; out = []
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]; L = float(np.linalg.norm(b - a))
            if L < width + .2:
                continue
            u = (b - a) / L; n = np.array([-u[1], u[0]])
            if not poly.covers(Point(*((a + b) / 2 + n * .1))):
                n = -n
            for t in np.arange(width / 2 + .06, L - width / 2 - .06 + 1e-6, .12):
                c = a + u * t + n * (0.025 + depth / 2 + 0.02)
                out.append((min(t, L - t), c, float(np.arctan2(n[1], n[0]) - np.pi / 2) + np.pi, n, a + u * t))
        rng.shuffle(out)
        if corner:
            out.sort(key=lambda s: s[0])
        return [s[1:] for s in out]

    def against_wall(room, label, pool, corner=False, tries=400):
        name = pick(pool)
        if name is None:
            return None
        _f, lo, hi = _prefab_by_file(name); size = hi - lo
        for c, yaw, n, w in wall_slots(room, size[1], size[0], corner)[:tries]:
            if place(room, label, name, c, yaw, avoid=zones.get(room, ())) is not None:
                return c, yaw, n, size
        return None

    def on_top(room, label, pool, base):
        c, yaw, n, size = base
        name = pick(pool)
        if name is None or size[2] > 1.3:
            return
        _f, lo, hi = _prefab_by_file(name); s = hi - lo
        if s[0] > size[0] * (1.35 if pool == 'television' else 0.95) or s[1] > size[1] * 1.05:
            return
        u = np.array([np.cos(yaw), np.sin(yaw)]); off = 0.0 if label.endswith('television') else rng.uniform(-.25, .25) * (size[0] - s[0])
        place(room, label, name, c + u * off - n * 0.0, yaw, on=size[2])

    def board(room, label, kind):
        if kind == 'whiteboard' and any((b.get('name') or '').startswith(f'wb_{room}_') for b in root.iter('body')):
            note(room, label, 'layout_has_whiteboard')   # the approved layout already mounts one in this room
            return None
        width, height, bottom = ((rng.choice([1.8, 2.4]) if kinds[room] == 'classroom' else 1.5), 1.1, 0.9) if kind == 'whiteboard' else (0.32, 0.32, 2.15)
        for c, yaw, n, w in wall_slots(room, 0.03, width + 0.1)[:200]:
            band = footprint([width + 0.1, 0.5], w + n * 0.25, yaw)
            if not polys[room].buffer(0.05).contains(band.intersection(polys[room].buffer(0.05))):
                continue
            if any(band.intersects(t) for t in tall_walls) or any(band.intersects(b) for b in boards):
                continue
            if any(LineString([w - np.array([-n[1], n[0]]) * width / 2, w + np.array([-n[1], n[0]]) * width / 2]).distance(Point(*d['center'])) < (d.get('clear_width_m', 1.0) / 2 + 0.15) for d in doors):
                continue
            _wall_board(root, f'v3_{room}_{label}', w + n * 0.028, yaw, width, height, bottom, kind)
            boards.append(band); report.setdefault(room, []).append((label, kind))
            return True
        note(room, label, 'no_wall')

    for r in rooms:
        room = r['name']; kind = kinds[room]
        scale = float(np.clip(polys[room].area / 30.0, 0.7, 1.8))
        steps = sorted(RECIPES.get(kind, ()), key=lambda st: STEP_ORDER.get(st[1], 5))   # big items first
        for label, pool, count, how, top in steps:
            if room in house_rooms:   # seats and one-off pieces never scale; storage/plants by area, capped
                n_items = count if how in ('tv', 'reading', 'seat_side', 'sofa_group', 'bed_sides') else \
                    max(1, int(round(count * scale * DENSITY)))
                n_items = min(n_items, STEP_CAP.get(pool, 9), HOUSE_CAP.get(pool, 9),
                              HOUSE_KIND_CAP.get(kind, {}).get(pool, 9))
            else:
                n_items = max(1, int(round(count * scale * DENSITY)))
                n_items = min(n_items, STEP_CAP.get(pool, 9))
            for i in range(n_items):
                tag = f'{label}_{i}'
                if how == 'board':
                    board(room, tag, 'whiteboard')
                elif how == 'high':
                    board(room, tag, 'clock')
                elif how in ('wall', 'corner'):
                    got = against_wall(room, tag, pool, corner=how == 'corner')
                    if got and top:
                        on_top(room, f'{tag}_{top}', top, got)
                elif how == 'tv' and seats.get(room):
                    # on the wall the main seat faces, as square-on and centred as the walls allow
                    k, ac, f, sd, d, w = seats[room][0]
                    name = pick(pool)
                    if name is None:
                        continue
                    _f, lo, hi = _prefab_by_file(name); size = hi - lo
                    # square-on walls first, then walls within ~45 degrees of the seat's view; nearest the seat axis
                    slots = [sl for sl in wall_slots(room, size[1], size[0]) if sl[2] @ f < -0.7
                             and (sl[0] - ac) @ f > d / 2 + 1.6]
                    slots.sort(key=lambda sl: (sl[2] @ f > -0.9, abs((sl[0] - ac) @ sd)))
                    got = None
                    for c, yaw, n, _w in slots[:200]:
                        if place(room, tag, name, c, yaw, avoid=zones.get(room, ())) is not None:
                            got = (c, yaw, n, size); break
                    if got is None:
                        note(room, tag, 'no_wall_facing_seat'); continue
                    if top:
                        on_top(room, f'{tag}_{top}', top, got)
                    # viewing line between the seat and the TV stays free of wall storage
                    vd = float((got[0] - ac) @ f) - d / 2
                    zones.setdefault(room, []).append(footprint([vd, min(w, 1.6)], ac + f * (d / 2 + vd / 2), np.arctan2(f[1], f[0])))
                elif how == 'tv':   # no seats: any free wall; the middle group below then faces it
                    got = against_wall(room, tag, pool)
                    if got and top:
                        on_top(room, f'{tag}_{top}', top, got)
                elif how == 'seat_side':   # floor lamp at a free end of a seat, behind its arm; else a corner
                    name = pick(pool); done = False
                    if name is None:
                        continue
                    ls = _prefab_by_file(name); ls = ls[2] - ls[1]
                    for k, ac, f, sd, d, w in seats.get(room, []):
                        for sg in (-1, 1):
                            c = ac + sd * sg * (w / 2 + 0.08 + ls[0] / 2) - f * (d / 2 - ls[1] / 2 - 0.05)
                            if place(room, tag, name, c, float(np.arctan2(f[1], f[0]) + np.pi / 2)) is not None:
                                done = True; break
                        if done:
                            break
                    if not done:
                        against_wall(room, tag, pool, corner=True)
                elif how == 'reading':   # bedroom reading nook: armchair in a corner facing the room + floor lamp beside
                    a_ = pick('armchair'); l_ = pick('floorlamp')
                    if None in (a_, l_):
                        continue
                    asz = _prefab_by_file(a_); asz = asz[2] - asz[1]
                    lsz = _prefab_by_file(l_); lsz = lsz[2] - lsz[1]
                    if polys[room].area < 12:
                        note(room, tag, 'room_small'); continue
                    for c, yaw, n, w in wall_slots(room, asz[1], asz[0], corner=True)[:120]:
                        u = np.array([np.cos(yaw), np.sin(yaw)]); ok = False
                        for sg in (1, -1):
                            lc = c + u * sg * (asz[0] / 2 + 0.06 + lsz[0] / 2) - n * (asz[1] / 2 - lsz[1] / 2)
                            fa, fl = footprint(asz, c, yaw), footprint(lsz, lc, yaw)
                            if all(polys[room].buffer(-0.01).contains(g) and not g.intersects(keep)
                                   and not any(g.intersects(z) for z in zones.get(room, ()))
                                   and not any(g.buffer(0.03).intersects(o) for o in occupied) for g in (fa, fl)) \
                                    and connected([fa, fl]):
                                place(room, tag, a_, c, yaw, check=False); place(room, f'{tag}_lamp', l_, lc, yaw, check=False)
                                ok = True; break
                        if ok:
                            break
                    else:
                        note(room, tag, 'no_corner')
                elif how == 'sofa_group':
                    sofa = next(((k, b) for k, b in furn.items() if k.startswith('furn_' + room) and 'sofa' in k), None)
                    if sofa:
                        lo, hi = sofa[1]; sc, front, _sd, depth, _w = frame(lo, hi, polys[room], 'short'); yaw = float(np.arctan2(front[1], front[0]) + np.pi / 2)
                        swidth = float(abs((hi - lo)[:2] @ np.array([-front[1], front[0]])))
                        name = pick('coffeetable', lambda s: s[0] <= swidth * 2 / 3)   # scale to the sofa (SceneSmith)
                        for gap in (0.40, 0.5, 0.6):
                            if name and place(room, 'coffeetable', name, sc + front * (depth / 2 + gap + 0.3), yaw) is not None:
                                break
                        side = np.array([-front[1], front[0]]); width = float(abs(((hi - lo)[:2]) @ side))
                        name = pick('sidetable')
                        for sgn in (1, -1):
                            c = sc + side * sgn * (width / 2 + 0.3) - front * 0.1
                            if name and place(room, 'sidetable', name, c, yaw) is not None:
                                _f, slo, shi = _prefab_by_file(name)
                                on_top(room, 'sidetable_lamp', 'desklamp', (c, yaw, -front, shi - slo))
                                break
                elif how == 'bed_sides':
                    bed = next(((k, b) for k, b in furn.items() if k.startswith('furn_' + room) and 'bed' in k), None)
                    if not bed or i:
                        continue
                    lo, hi = bed[1]; bc = (lo[:2] + hi[:2]) / 2; ext = (hi - lo)[:2]; poly = polys[room]
                    cands = []
                    for ax in (np.array([1., 0.]), np.array([0., 1.])):
                        for sgn in (1, -1):
                            cands.append((poly.exterior.distance(Point(*(bc + ax * sgn * (ext @ ax) / 2))), ax * sgn))
                    head = min(cands, key=lambda c: c[0])[1]
                    side = np.array([-head[1], head[0]]); width = float(abs(ext @ side)); length = float(abs(ext @ head))
                    yaw = float(np.arctan2(-head[1], -head[0]) + np.pi / 2)
                    for sgn in (1, -1):
                        name = pick('nightstand')
                        for gap in (0.3, 0.38, 0.48):
                            c = bc + head * (length / 2 - 0.25) + side * sgn * (width / 2 + gap)
                            if name and place(room, f'nightstand_{sgn}', name, c, yaw) is not None:
                                _f, slo, shi = _prefab_by_file(name)
                                on_top(room, f'nightstand_{sgn}_lamp', top, (c, yaw, -head, shi - slo))
                                break
    # houses only (rooms without a workplace program): small decor on the shelves and tops just placed
    # ---- middle-of-room groups (houses only; user 2026-12-22 'populate the middle of the rooms so it won't interfere
    # with the main path'). Main paths = shortest drivable paths between every pair of doorways and task-surface
    # approach points; a corridor around them stays empty. Own random stream: the wall furniture above is unchanged.
    irng = np.random.default_rng(seed + 37)
    free_path = floor.buffer(-0.35).difference(unary_union([o.buffer(0.35) for o in occupied]))
    corridor = _main_paths(free_path, targets).buffer(ISLAND_PATH_CLEAR)
    report['islands'] = {}
    # User 2026-12-23 (after the SceneSmith prompts, ICML 2026): nothing free-floating in the middle of a room. A
    # middle group is built around the living room's anchor -- the sofa, else the TV stand -- as a conversation
    # group: a coffee table in front of it and armchairs facing that table. Bedrooms may get a bench at the foot
    # of the bed. Dining rooms keep only their table; kitchens stay free. Same main-path corridor and checks.

    def isize(name):
        _f, lo, hi = _prefab_by_file(name)
        return hi - lo

    def ipick(pool, fits=lambda s: True):
        names = [n for n in FURNISH_POOLS.get(pool, ()) if _skinnable(n, collide=False) and fits(isize(n))]
        return names[int(irng.integers(len(names)))] if names else None

    def put(room, items, clear=0.15):
        """Place a middle group [(label, prefab, centre, yaw)] all-or-nothing: every piece clear of the main paths,
        keep zones and other furniture, and the group together must not cut a route."""
        feet = [footprint(isize(name)[:2], c, y) for _l, name, c, y in items]
        for (label, _n, _c, _y), foot in zip(items, feet):
            why = ('outside' if not polys[room].buffer(-0.05).contains(foot) else 'path' if foot.intersects(corridor)
                   else 'keep' if foot.intersects(keep)
                   else 'occupied' if any(foot.intersects(o.buffer(clear)) for o in occupied) else None)
            if why:
                note(room, label, why); return False
        if not connected(feet):
            note(room, items[0][0], 'blocks_route'); return False
        for label, name, c, y in items:
            place(room, label, name, c, y, check=False)
            report['islands'].setdefault(room, []).append([label, name])
        return True

    facing = lambda d: float(np.arctan2(d[1], d[0]) + np.pi / 2)       # yaw whose prefab front points along d
    for r in rooms:
        room = r['name']; kind = kinds[room]
        if room not in house_rooms:
            continue
        mine = [p for p in placed if p['room'] == room]
        if kind == 'living':
            sofa = next(((k, b) for k, b in furn.items() if k.startswith('furn_' + room) and 'sofa' in k), None)
            table = next((p for p in mine if p['label'] == 'coffeetable'), None)
            if sofa:
                lo, hi = sofa[1]; ac, front, side, adepth, _w = frame(lo, hi, polys[room], 'short')
            else:
                tv = next((p for p in mine if p['label'].startswith('tvstand')), None)
                if tv is None:
                    continue
                ac = tv['centre']; front = np.array([np.cos(tv['yaw'] - np.pi / 2), np.sin(tv['yaw'] - np.pi / 2)])
                side = np.array([-front[1], front[0]]); adepth = float(tv["size"][1])
            chair_fits = lambda s: s[0] <= ARMCHAIR_MAX_W and s[1] <= ARMCHAIR_MAX_W
            if sofa and table is not None:   # armchairs at the ends of the sofa's coffee table, facing it
                tc, tsize = table['centre'], table['size']; tlen = float(max(tsize[0], tsize[1]))
                for k, sgn in enumerate((1, -1)):
                    a_ = ipick('armchair', chair_fits)
                    if a_ is None:
                        break
                    d = isize(a_)[1]
                    for g in (0.35, 0.5):
                        if put(room, [(f'armchair_m{k}', a_, tc + side * sgn * (tlen / 2 + g + d / 2), facing(-side * sgn))]):
                            break
            elif not sofa and not seats.get(room):   # TV anchor, room with no seats at all: coffee table at viewing distance, armchair(s) behind it facing the TV
                t = ipick('coffeetable', lambda s: s[0] <= 1.3)
                a_ = ipick('armchair', chair_fits)
                if None in (t, a_):
                    continue
                (tl, td), (w, d) = isize(t)[:2], isize(a_)[:2]
                for g in (1.4, 1.6, 1.8):
                    tc = ac + front * (adepth / 2 + g + td / 2); behind = tc + front * (td / 2 + 0.4 + d / 2)
                    pair = [(f'armchair_m{k}', a_, behind + side * sgn * (w / 2 + 0.1), facing(-front))
                            for k, sgn in enumerate((1, -1))]
                    single = [('armchair_m0', a_, behind, facing(-front))]
                    if any(put(room, [('coffeetable_m', t, tc, facing(front))] + chairs) for chairs in (pair, single)):
                        break
        elif kind == 'bedroom':   # a bench across the foot of the bed
            bed = next(((k, b) for k, b in furn.items() if k.startswith(f'furn_{room}_bed')), None)
            if bed is None:
                continue
            lo, hi = bed[1]; bc = (lo[:2] + hi[:2]) / 2; ext = (hi - lo)[:2]; poly = polys[room]
            heads = [(poly.exterior.distance(Point(*(bc + ax * sgn * (ext @ ax) / 2))), ax * sgn)
                     for ax in (np.array([1., 0.]), np.array([0., 1.])) for sgn in (1, -1)]
            head = min(heads, key=lambda h: h[0])[1]; length = float(abs(ext @ head)); width = float(abs(ext @ head[::-1]))
            b_ = ipick('ottoman', lambda s: 0.6 <= s[0] <= width - 0.2 and s[1] <= 0.6 and s[2] <= 0.5)
            if b_ is not None:
                put(room, [('bench_m', b_, bc - head * (length / 2 + 0.1 + isize(b_)[1] / 2), facing(-head))], clear=0.05)
    report['decor'] = _dress_surfaces(root, [p for p in placed if p['room'] in house_rooms], seed)
    report['rejected'] = {'/'.join(k): v for k, v in rejected.items()}
    report['kinds'] = kinds
    tree.write(scene)
    return report


# ---------------------------------------------------------------- house shelf/top decor (visual only)
# User 2026-12-22 ('add more to house', after comparing with SceneSmith's dense rooms): shelves, sideboards, dressers,
# nightstands and coffee tables were bare. Fill the surfaces found by casting rays into the furniture's own mesh with
# small THOR decor. No cups, bowls, boxes or baskets (task categories), visual only: the furniture's collision box
# already covers them, so routes, docking and physics are unchanged.
DRESS_POOLS = dict(
    book=tuple(f'Book_{i}' for i in range(1, 31)),
    # no flat vases (bright plastic look) and no figure statues (user-facing dataset)
    vase=('Vase_Decorative_1', 'Vase_Medium_1', 'Vase_Medium_2', 'Vase_Medium_3', 'Vase_Medium_4', 'Vase_Medium_5',
          'Vase_Open_1', 'Vase_Open_2', 'Vase_Tall_1', 'Vase_Tall_2', 'Vase_Tall_3'),
    statue=('Dog_Statue_1', 'Dog_Statue_2', 'Dog_Statue_3', 'Dog_Statue_4'),
    clock=tuple(f'Alarm_Clock_{i}' for i in range(10, 31)),
    plantsmall=('Houseplant_10', 'Houseplant_13', 'Houseplant_15', 'Houseplant_19', 'Houseplant_24', 'Houseplant_25'),
    tray=('Tabletop_Decor_1_1',),
    tissue=('Tissue_Box_1',),
)
DRESS_MIX = dict(   # what goes on which furniture (relative weights)
    # statues and the decor tray looked cartoonish in the baked renders (2026-12-22): not used
    shelf=dict(book=6, vase=2, plantsmall=1),
    top=dict(book=2, vase=2, plantsmall=1),
    nightstand=dict(book=3, clock=3, tissue=1),
    coffeetable=dict(book=3, vase=1),
)
DRESS_CAP = dict(shelf=(4, 10), top=(3, 3), nightstand=(2, 2), coffeetable=(3, 3))   # (items per surface, per furniture)
DRESS_KIND = dict(shelf='shelf', tvstand='shelf', sideboard='top', cabinet='top', credenza='top', dresser='top',
                  sidetable='top', nightstand='nightstand', coffeetable='coffeetable')


def _dress_surfaces(root, placed, seed):
    import mujoco
    from shapely.geometry import Polygon
    rng = np.random.default_rng(seed + 29)          # own stream: furniture placement is unchanged
    world = root.find('worldbody'); meshes = {m.get('name'): m for m in root.find('asset').findall('mesh')}
    tops = {b.get('name'): b for b in world.findall('body')}
    pools = {k: [n for n in v if _skinnable(n, collide=False)] for k, v in DRESS_POOLS.items()}
    report = {}
    for it in placed:
        dkind = DRESS_KIND.get(it['label'].split('_')[0]); mix = DRESS_MIX.get(dkind)
        if mix is None:
            continue
        per_level, per_item = DRESS_CAP[dkind]
        # the furniture (and anything already on it, e.g. a lamp) alone in a ray-cast model
        mini = ET.Element('mujoco'); assets = ET.SubElement(mini, 'asset'); w = ET.SubElement(mini, 'worldbody'); used = set()
        for n, b in tops.items():
            if n == it['tag'] or (n.startswith(it['tag'] + '_') and not n.endswith('_col')):
                bb = deepcopy(b)
                for g in bb.iter('geom'):
                    g.attrib.pop('material', None)
                    if g.get('mesh'):
                        used.add(g.get('mesh'))
                w.append(bb)
        for n in used:
            assets.append(deepcopy(meshes[n]))
        m = mujoco.MjModel.from_xml_string(ET.tostring(mini, encoding='unicode')); d = mujoco.MjData(m)
        mujoco.mj_forward(m, d); gid = np.zeros(1, np.int32)

        def ray(p, up=False, vec=None):
            vec = np.array([0, 0, 1.0 if up else -1.0]) if vec is None else np.asarray(vec, float)
            dist = mujoco.mj_ray(m, d, np.asarray(p, float), vec, None, 1, -1, gid)
            return dist if dist >= 0 else None

        def open_front(zl):
            # a surface counts only if a camera in front of the furniture can see it: a horizontal ray just above
            # it, from either long side, must get past the front (closed drawers and cabinet doors stop it)
            best = 0.0
            for sgn in (1, -1):
                deep = []
                for su in np.linspace(-.3, .3, 5) * size[0]:
                    p0 = c + U * su + V * sgn * (size[1] / 2 + 0.3)
                    dd = ray([*p0, zl + 0.03], vec=[*(-sgn * V), 0])
                    deep.append(9.0 if dd is None else dd - 0.3)
                best = max(best, float(np.median(deep)))
            return best > 0.35 * size[1]

        c, yaw, size = it['centre'], it['yaw'], it['size']
        U = np.array([np.cos(yaw), np.sin(yaw)]); V = np.array([-np.sin(yaw), np.cos(yaw)])
        levels = {}
        for su in np.linspace(-.4, .4, 9) * size[0]:
            for sv in np.linspace(-.3, .3, 4) * size[1]:
                xy = c + U * su + V * sv; z = size[2] + 0.4
                while z > 0.04:
                    dd = ray([*xy, z])
                    if dd is None:
                        break
                    zh = z - dd; up = ray([*xy, zh + 0.003], up=True)
                    clear = 9.0 if up is None else up + 0.003
                    if clear > 0.09:
                        key = next((k for k in levels if abs(k - zh) < 0.015), round(zh, 3))
                        levels.setdefault(key, []).append(clear)
                    z = zh - 0.004
        placed_here = []
        count = 0
        for zl, clears in sorted(levels.items(), key=lambda kv: -kv[0]):
            if len(clears) < 6 or not open_front(zl):
                continue                                    # a lamp top or a rail, or hidden inside a closed drawer
            if count >= per_item or rng.random() < 0.2:
                continue                                    # leave some shelves empty
            hmax = min(float(np.median(clears)) - 0.03, 0.40 if zl < 1.5 else 0.30)
            want = rng.uniform(0.3, 0.6) * size[0]; filled = 0.0; boxes = []; n_here = 0
            for _ in range(30):
                if filled >= want or n_here >= per_level or count >= per_item:
                    break
                kinds = list(mix); wts = np.array([mix[k] for k in kinds], float)
                pool = kinds[int(rng.choice(len(kinds), p=wts / wts.sum()))]
                if not pools[pool]:
                    continue
                stack = int(rng.integers(1, 4)) if pool == 'book' else 1
                names = [pools[pool][int(rng.integers(len(pools[pool])))] for _ in range(stack)]
                sizes = []
                for n in names:
                    _f, lo, hi = _prefab_by_file(n); sizes.append((hi - lo) * rng.uniform(0.9, 1.05))
                order = np.argsort([-s[0] * s[1] for s in sizes]); names = [names[k] for k in order]; sizes = [sizes[k] for k in order]
                s0 = sizes[0]; h = float(sum(s[2] for s in sizes)); turn = 0.0
                if pool == 'book' and s0[1] > size[1] * 0.92 and s0[0] <= size[1] * 0.92:
                    turn = np.pi / 2                        # a deep book lies sideways on a shallow shelf
                ext = s0[::-1][1:] if turn else s0[:2]      # its (along, depth) extent on the furniture
                if h > hmax or ext[1] > size[1] * 0.92 or ext[0] > size[0] * 0.9:
                    continue
                iyaw = yaw + turn + rng.uniform(-0.25, 0.25)
                ok = None
                for _t in range(15):
                    pc = c + U * rng.uniform(-.5, .5) * max(0., size[0] - ext[0] - .05) \
                           + V * rng.uniform(-.5, .5) * max(0., size[1] - ext[1] - .06)
                    cu, sn = np.cos(iyaw), np.sin(iyaw)
                    grid = [pc + np.array([cu * a - sn * b, sn * a + cu * b]) for a in (-s0[0] / 2, 0, s0[0] / 2) for b in (-s0[1] / 2, 0, s0[1] / 2)]
                    poly = Polygon([grid[0], grid[2], grid[8], grid[6]])
                    if any(poly.buffer(0.015).intersects(b) for b in boxes):
                        continue
                    good = True
                    for p in grid:
                        dn = ray([*p, zl + h + 0.02]); upd = ray([*p, zl + 0.003], up=True)
                        if dn is None or abs((zl + h + 0.02 - dn) - zl) > 0.012 or (upd is not None and upd < h + 0.01):
                            good = False; break
                    if good:
                        ok = (pc, poly); break
                if ok is None:
                    continue
                pc, poly = ok; z = zl
                for k, (n, s) in enumerate(zip(names, sizes)):
                    _skin(root, f"{it['tag']}_d{len(placed_here)}_{k}", n, pc, s, iyaw + (rng.uniform(-.2, .2) if k else 0), floor_z=z + .001)
                    z += s[2]
                boxes.append(poly); filled += float(s0[0]) + 0.03; placed_here.append(names); n_here += 1; count += 1
        if placed_here:
            report[it['tag']] = placed_here
    return report

# ---------------------------------------------------------------- demo100 v3 house seating/beds (visual only)
# User 2026-12-16: the house sofa/armchair/bed looked single-coloured or unreal. Keep each item's collision and
# pose (routes and docking are unchanged) and draw a realistic THOR model over it, scaled to the same bounds.
# Picked from contact sheets: plain upholstery or leather/wood, no bright pink/purple/plaid, no bunk beds.
RESKIN = dict(
    sofa=('Sofa_201_2', 'Sofa_201_4', 'Sofa_204_1', 'Sofa_207_2', 'Sofa_214_2', 'Sofa_216_1', 'Sofa_216_2',
          'Sofa_218_1', 'Sofa_221_1', 'Sofa_223_3'),
    armchair=('Armchair_201_1', 'Armchair_201_2', 'Armchair_201_3', 'Armchair_202_1', 'Armchair_205_2_1',
              'Armchair_217_1', 'Armchair_219_1', 'Armchair_220_1', 'Armchair_225_1', 'Armchair_230_1'),
    bed=('Bed_1', 'Bed_2', 'Bed_3', 'Bed_5', 'Bed_7', 'Bed_8', 'Bed_14', 'Bed_17', 'Bed_19', 'Bed_23', 'Bed_25',
         'Bed_26_1'),
    floorlamp=('Floor_Lamp_2', 'Floor_Lamp_3', 'Floor_Lamp_4', 'Floor_Lamp_15', 'Floor_Lamp_19', 'Floor_Lamp_21',
               'Floor_Lamp_25', 'Floor_Lamp_30'))


def _head_at_minus_y(name):
    """Beds: True if the taller end (headboard) of the upright prefab is at -y."""
    import mujoco
    f, lo, hi = _prefab_by_file(name)
    m = mujoco.MjModel.from_xml_path(f); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    pts = []
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g] or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    p = np.concatenate(pts); y, z = -p[:, 2], p[:, 1]            # upright: y = -Z, z = Y
    q = (hi[1] - lo[1]) / 4
    return z[y < lo[1] + q].max() > z[y > hi[1] - q].max()


TABLE_STEELS = (('metals/brighter_metal.png', [.80, .81, .83]), ('metals/bright_metal.png', [.62, .63, .65]),
                ('metals/metal.png', [.22, .22, .23]))   # brushed steel, satin steel, black powder-coated steel


def compact_materials(scene):
    """Merge identical materials and drop unreferenced ones, in place. The Blender bake needs one material per baked
    mesh under MuJoCo's 999 limit; per-item clones of identical prefab materials and the originals left behind by the
    surface-finish copies made it skip 63-325 bakes per furnished scene (flat, toy-like furniture), 2026-12-17."""
    scene = Path(scene); tree = ET.parse(scene); root = tree.getroot(); assets = root.find('asset')
    mats = [m for m in assets.findall('material') if len(m) == 0]   # leave materials with layer children alone
    users = [e for e in root.iter() if e.tag != 'material' and e.get('material')]
    canon, rename = {}, {}
    for m in mats:
        key = tuple(sorted((k, v) for k, v in m.attrib.items() if k != 'name'))
        if key in canon:
            rename[m.get('name')] = canon[key]
        else:
            canon[key] = m.get('name')
    for e in users:
        if e.get('material') in rename:
            e.set('material', rename[e.get('material')])
    used = {e.get('material') for e in users}
    before = len(assets.findall('material')); dropped = 0
    for m in mats:
        if m.get('name') in rename or m.get('name') not in used:
            assets.remove(m); dropped += 1
    tree.write(scene)
    return {'before': before, 'after': before - dropped, 'merged': len(rename)}


def task_table_legs(scene, seed):
    """User 2026-12-17: the office/classroom task table looked one colour (most are single-material THOR meshes).
    Draw steel legs over its leg colliders (tall, thin collision boxes), visual only (contype 0), a few mm wider so
    they cover the mesh legs; the top keeps its own finish. House tables are redrawn by house_dressing instead."""
    import os, mujoco
    scene = Path(scene); cwd = os.getcwd(); os.chdir(scene.parent)
    try:
        m = mujoco.MjModel.from_xml_path(scene.name)
    finally:
        os.chdir(cwd)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'dining_table_dining_room_main')
    if tid < 0:
        return None
    sub = {b for b in range(m.nbody) if any(a == tid for a in _ancestors(m, b))}
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or '' for b in sub]
    if not any(n.startswith('wp_') for n in names):
        return None   # house box table: drawn as a THOR dining set elsewhere
    mats = {int(m.geom_matid[g]) for g in range(m.ngeom) if m.geom_bodyid[g] in sub and m.geom_group[g] != 0
            and not (m.geom_contype[g] or m.geom_conaffinity[g])}
    if len(mats) > 1:
        return {'legs': 0, 'skipped': 'table model already has several finishes'}
    legs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in sub or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        r = d.geom_xmat[g].reshape(3, 3); half = np.abs(r) @ m.geom_size[g]
        if half[2] > 0.2 and max(half[0], half[1]) < 0.07:
            legs.append((d.geom_xpos[g].copy(), r, m.geom_size[g].copy()))
    if not legs:
        return {'legs': 0}
    rng = np.random.default_rng(seed + 17); tex, tint = TABLE_STEELS[int(rng.integers(len(TABLE_STEELS)))]
    tree = ET.parse(scene); root = tree.getroot(); world = root.find('worldbody')
    if root.find("asset/material[@name='v3_table_steel']") is None:
        _tex_material(root.find('asset'), 'v3_table_steel', tex, tint, repeat='1 1', specular='0.5', shininess='0.5')
    for k, (pos, r, size) in enumerate(legs):
        up = int(np.argmax(np.abs(r[2])))   # local axis closest to vertical
        size = size + np.where(np.arange(3) == up, -0.0125, 0.004)   # a little wider; ends 2.5 cm under the collider top
        pos = pos - np.array([0, 0, 0.0125])                          # so it never shows through the table top
        q = np.zeros(4); mujoco.mju_mat2Quat(q, r.flatten())
        ET.SubElement(world, 'geom', name=f'v3_table_leg_{k}', type='box', size=' '.join(f'{v:.4f}' for v in size),
                      pos=' '.join(f'{v:.4f}' for v in pos), quat=' '.join(f'{v:.6f}' for v in q),
                      material='v3_table_steel', contype='0', conaffinity='0', group='1', mass='0')
    tree.write(scene)
    return {'legs': len(legs), 'steel': tex}


def _ancestors(m, b):
    while True:
        yield b
        if b == 0:
            return
        b = m.body_parentid[b]


def house_reskin(scene, seed):
    """Redraw house sofas/armchairs/beds/floor lamps (furn_<room>_<kind>_*) as realistic models; in place."""
    import json, os, mujoco
    scene = Path(scene); rooms = json.loads((scene.parent / 'room_graph.json').read_text())['rooms']
    centres = {r['name']: np.array(r['center'], float) for r in rooms}
    cwd = os.getcwd(); os.chdir(scene.parent)
    try:
        m = mujoco.MjModel.from_xml_path(scene.name)
    finally:
        os.chdir(cwd)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    rng = np.random.default_rng(seed + 13)
    tree = ET.parse(scene); root = tree.getroot(); report = {}
    usable = {k: [n for n in v if _skinnable(n, collide=False)] for k, v in RESKIN.items()}
    pick = {k: v[int(rng.integers(len(v)))] for k, v in usable.items() if v}   # one style per house
    for b in range(1, m.nbody):
        name = m.body(b).name
        if m.body_parentid[b] != 0 or not name.startswith('furn_'):
            continue
        kind = next((k for k in RESKIN if f'_{k}_' in name), None)
        room = next((r for r in sorted(centres, key=len, reverse=True) if name.startswith(f'furn_{r}_')), None)
        if kind is None or room is None:
            continue
        R = d.xmat[b].reshape(3, 3); yaw0 = float(np.arctan2(R[1, 0], R[0, 0]))
        u = np.array([np.cos(yaw0), np.sin(yaw0)]); v = np.array([-u[1], u[0]])
        pts = []
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != b or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            r = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]; pts.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ r.T + d.geom_xpos[g])
            else:
                a = m.geom_aabb[g]; c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * a[3:] + a[:3]
                pts.append(c @ r.T + d.geom_xpos[g])
        if not pts:
            continue
        p = np.concatenate(pts); pu, pv = p[:, :2] @ u, p[:, :2] @ v
        cu, cv = (pu.min() + pu.max()) / 2, (pv.min() + pv.max()) / 2
        centre = u * cu + v * cv; eu, ev = pu.max() - pu.min(), pv.max() - pv.min()
        to_room = centres[room] - centre
        # front: the body axis that points most toward the room centre (backs and headboards stand at walls)
        axes = [(u, eu, ev), (-u, eu, ev), (v, ev, eu), (-v, ev, eu)]
        # a sofa faces across its short side; a bed's foot points along its long side
        if kind == 'sofa':
            axes = [x for x in axes if x[1] <= x[2]]
        elif kind == 'bed':
            axes = [x for x in axes if x[1] >= x[2]]
        f, depth, width = max(axes, key=lambda a: float(a[0] @ to_room))
        if kind == 'floorlamp':
            f, depth, width = u, eu, ev
        if kind not in pick:
            continue
        prefab = pick[kind]
        yaw = float(np.arctan2(f[1], f[0]) + np.pi / 2)                     # prefab front (-y) -> f
        if kind == 'bed' and not _head_at_minus_y(prefab):
            pass                                                            # head at +y = back: front (-y) is the foot
        elif kind == 'bed':
            yaw += np.pi                                                    # head at -y: turn so the head is at the wall
        top = float(p[:, 2].max()); bottom = float(p[:, 2].min())
        report[name] = _skin(root, f'v3_reskin_{b}', prefab, centre, [width, depth, top - bottom], yaw, floor_z=bottom)
        node = root.find(f".//worldbody/body[@name='{name}']")
        for g in node.iter('geom'):
            if g.get('contype') == '0' and g.get('conaffinity') == '0':
                g.attrib.pop('material', None); g.set('rgba', '0 0 0 0')
    tree.write(scene)
    return report


# ================================================================ demo100 v3 plants and vases (user 2026-12-21)
# THOR house plants draw their leaves as alpha-cut cards (MuJoCo ignores the cut: floating leaf fragments) and THOR
# vases are one flat colour. Draw every one as a RoboCasa lightwheel plant / flower vase (solid geometry, textured),
# scaled to the old visual height and kept inside its old footprint, on the same spot. Old collision geoms stay.
import re as _re
DECOR_MESH = _re.compile(r'(Houseplant_\d+|Vase_(?:Tall|Medium|Open|Decorative)_\d+)')


def _robocasa_visuals(path):
    """Visual (mesh file, scale, material attrs, texture file) of one RoboCasa model.xml, and its vertex bbox."""
    t = ET.parse(path); A = t.getroot().find('asset'); d = Path(path).parent
    meshes = {m.get('name'): m for m in A.findall('mesh')}
    mats = {m.get('name'): m for m in A.findall('material')}
    texs = {x.get('name'): x for x in A.findall('texture')}
    parts, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    for g in t.getroot().iter('geom'):
        if g.get('class') != 'visual' or g.get('mesh') not in meshes:
            continue
        m = meshes[g.get('mesh')]; sc = _floats(m, 'scale', '1 1 1')
        v = np.array([l.split()[1:4] for l in open(d / m.get('file')) if l.startswith('v ')], float) * sc
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        mat = mats.get(g.get('material')); tex = texs.get(mat.get('texture')) if mat is not None else None
        parts.append(dict(file=str(d / m.get('file')), scale=sc,
                          mat={k: v for k, v in (mat.attrib if mat is not None else {}).items() if k not in ('name', 'texture')},
                          tex=str(d / tex.get('file')) if tex is not None else None))
    return parts, lo, hi


_ASPECT = {}


def _decor_aspect(model):
    if model not in _ASPECT:
        _, lo, hi = _robocasa_visuals(model); e = hi - lo
        _ASPECT[model] = e[2] / max(e[0], e[1])
    return _ASPECT[model]


def decor_reskin(scene, seed):
    """Redraw THOR house plants and vases as RoboCasa models; in place. Returns {object: model}."""
    import json, os, mujoco, zlib
    scene = Path(scene)
    cwd = os.getcwd(); os.chdir(scene.parent)
    try:
        m = mujoco.MjModel.from_xml_path(scene.name)
    finally:
        os.chdir(cwd)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    groups = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]:
            continue
        hit = DECOR_MESH.search(m.mesh(m.geom_dataid[g]).name)
        if hit:
            root = int(m.body_rootid[m.geom_bodyid[g]])
            groups.setdefault((root, m.mesh(m.geom_dataid[g]).name[:hit.end()]), []).append(g)
    if not groups:
        return {}
    pools = {k: sorted(Path(ROBOCASA_OBJECTS, 'lightwheel', k).glob('*/model.xml')) for k in ('plant', 'flower_vase')}
    tree = ET.parse(scene); root_xml = tree.getroot(); A = root_xml.find('asset'); report = {}
    bodies = {b.get('name'): b for b in root_xml.find('worldbody').iter('body')}
    boxes = {}
    for (rb, key), gids in sorted(groups.items()):
        pts = []
        for g in gids:
            k = m.geom_dataid[g]
            pts.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        p = np.concatenate(pts); lo, hi = p.min(0), p.max(0)
        kind = 'plant' if 'Houseplant' in key else 'flower_vase'
        rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
        # closest height/width shapes (a squat succulent scaled up to a floor plant's height looked wrong), 1 of 4
        aspect = (hi[2] - lo[2]) / max(min(hi[0] - lo[0], hi[1] - lo[1]), 1e-3)
        fit = sorted(pools[kind], key=lambda f: abs(np.log(_decor_aspect(f) / aspect)))[:4]
        model = fit[int(rng.integers(len(fit)))]
        parts, vlo, vhi = _robocasa_visuals(model)
        vext = vhi - vlo
        # flower vases may stand taller than the bare THOR vase they replace (the flowers rise above it)
        tall = 1.5 if kind == 'flower_vase' else 1.0
        # height first; the check below shrinks it to the footprint the old object already passed the room checks with
        s = tall * (hi[2] - lo[2]) / vext[2]
        yaw = float(rng.uniform(0, 2 * np.pi)); c, sn = np.cos(yaw), np.sin(yaw)
        mid = (vlo + vhi) / 2 * s; mid = np.array([c * mid[0] - sn * mid[1], sn * mid[0] + c * mid[1], 0.0])
        world = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) - mid - [0, 0, vlo[2] * s]
        # express in the root body frame (decor is static; the root may be a cabinet carrying it)
        Rb = d.xmat[rb].reshape(3, 3); local = Rb.T @ (world - d.xpos[rb])
        qw = np.zeros(4); mujoco.mju_mat2Quat(qw, (Rb.T @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])).ravel())
        bname = m.body(rb).name; node = bodies[bname]; tag = f'v3_decor_{rb}_{len(report)}'
        for i, part in enumerate(parts):
            mname = f'{tag}_m{i}'
            ET.SubElement(A, 'mesh', name=mname, file=part['file'], scale=' '.join(f'{x * s:.6f}' for x in part['scale']))
            mat = f'rc_{model.parent.name}_{i}'
            if A.find(f"material[@name='{mat}']") is None:
                if part['tex']:
                    ET.SubElement(A, 'texture', name=mat, type='2d', file=part['tex'])
                ET.SubElement(A, 'material', name=mat, **({'texture': mat} if part['tex'] else {}), **part['mat'])
            ET.SubElement(node, 'geom', name=f'{tag}_{i}', type='mesh', mesh=mname, material=mat, contype='0',
                          conaffinity='0', group='1', mass='0', pos=' '.join(f'{x:.6f}' for x in local),
                          quat=' '.join(f'{x:.6f}' for x in qw))
        meshes = {m.mesh(m.geom_dataid[g]).name for g in gids}
        for g in node.iter('geom'):
            if g.get('mesh') in meshes and g.get('contype') == '0':
                g.attrib.pop('material', None); g.set('rgba', '0 0 0 0')
        report[f'{bname}:{key}'] = f'{model.parent.name} x{s:.2f}'
        boxes[tag] = (lo, hi, node, s, f'{bname}:{key}')
    tree.write(scene)
    # The room checks (circulation.validate_furnished_model: walls, door sweeps, walking clearance) box every geom by
    # MuJoCo's geom AABB, which for a turned or tipped mesh frame is looser than the mesh ("Furniture crosses room
    # wall: dining", tray5 2026-12-21). RoboCasa plants are squatter than THOR's, so a same-height plant needs more
    # floor. Safe scale: new loose boxes inside the loose boxes the old object already passed with. Start at full
    # height and run the real check; a room that fails moves its decor halfway to the safe scale, then to it.
    from .circulation import validate_furnished_model
    graph = scene.parent / 'room_graph.json'
    layout = json.loads(graph.read_text()) if graph.exists() else None

    def compiled():
        os.chdir(scene.parent)
        try:
            m2 = mujoco.MjModel.from_xml_path(scene.name)
        finally:
            os.chdir(cwd)
        d2 = mujoco.MjData(m2); mujoco.mj_forward(m2, d2)
        return m2, d2

    def loose(m2, d2, sel):
        gl, gh = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(m2.ngeom):
            if sel(g):
                a = m2.geom_aabb[g]; r = d2.geom_xmat[g].reshape(3, 3); c = d2.geom_xpos[g] + r @ a[:3]; h = np.abs(r) @ a[3:]
                gl, gh = np.minimum(gl, c - h), np.maximum(gh, c + h)
        return gl, gh

    def rescale(m2, d2, tag, f):
        lo, hi, node, sc, rkey = boxes[tag]; mid = (lo + hi) / 2
        bid = m2.body(node.get('name')).id; Rb = d2.xmat[bid].reshape(3, 3); xb = d2.xpos[bid]
        for e in node.findall('geom'):
            if e.get('name', '').startswith(tag + '_'):
                mesh = A.find(f"mesh[@name='{e.get('mesh')}']")
                mesh.set('scale', ' '.join(f'{x * f:.6f}' for x in _floats(mesh, 'scale', '1 1 1')))
                w = Rb @ _floats(e, 'pos', '0 0 0') + xb    # scale about the old centre, base on the old support
                w = np.array([mid[0] + (w[0] - mid[0]) * f, mid[1] + (w[1] - mid[1]) * f, lo[2] + (w[2] - lo[2]) * f])
                e.set('pos', ' '.join(f'{x:.6f}' for x in Rb.T @ (w - xb)))
        boxes[tag] = (lo, hi, node, sc * f, rkey)
        report[rkey] = report[rkey].rsplit(' x', 1)[0] + f' x{sc * f:.2f}'

    # safe scale per item (fixed point: the factor is exact for a uniform scale about the old centre)
    m2, d2 = compiled(); safe = {}
    for tag, (lo, hi, node, sc, rkey) in boxes.items():
        gl, gh = loose(m2, d2, lambda g: m2.geom(g).name.startswith(tag + '_'))
        rt = int(m2.body_rootid[m2.body(node.get('name')).id])
        ol, oh = loose(m2, d2, lambda g: int(m2.body_rootid[m2.geom_bodyid[g]]) == rt and not m2.geom(g).name.startswith('v3_decor_'))
        mid = (lo + hi) / 2
        over = max(max((gh[k] - mid[k]) / max(oh[k] - mid[k], 1e-3), (mid[k] - gl[k]) / max(mid[k] - ol[k], 1e-3)) for k in (0, 1))
        safe[tag] = sc * min(1.0, 0.98 / over)
    if layout is None:
        for tag in boxes:
            rescale(m2, d2, tag, safe[tag] / boxes[tag][3])
        tree.write(scene)
        return report
    room_of = {}
    for room in layout['rooms']:
        for name in room.get('furniture', []):
            room_of[name] = room['name']
    for step in range(4):
        try:
            validate_furnished_model(m2, d2, layout)
            break
        except ValueError as exc:
            bad = str(exc).split(': ', 1)[-1].split(' / ')[0]
            tags = [t for t, (lo, hi, node, sc, rkey) in boxes.items()
                    if room_of.get(m2.body(int(m2.body_rootid[m2.body(node.get('name')).id])).name) == bad
                    and sc > safe[t] * 1.001]
            if not tags:
                raise
            for t in tags:
                sc = boxes[t][3]; target = safe[t] if step >= 2 else (sc + safe[t]) / 2
                rescale(m2, d2, t, target / sc)
            tree.write(scene); m2, d2 = compiled()
    else:
        validate_furnished_model(m2, d2, layout)
    return report


# ================================================================ demo100 v3 realistic task objects (user 2026-12-12)
# Approved on 2026-12-12 (page b83ac0d8-61a5-4716-af06-ef96259a80ba): every object keeps its geometry, collision and
# physics; only the VISUAL geoms change material. THOR cups/bowls/mugs/pots get the colour of an approved realistic
# model baked onto their own mesh (new UVs, transfer/<asset>/), tumblers and wine glasses become tinted glass,
# RoboCasa objects get back their own materials (they were painted over), snack boxes get printed box faces and the
# baskets are drawn as a real woven basket (see _real_basket). Data: CES_OBJECT_LOOKS (default <data>/datagen/object_looks).
# Integrated into datagen 2026-12-19 after the user saw flat single-colour objects in the light-bake check videos.
import os as _os, json as _json
OBJECT_LOOKS = OBJECT_LOOKS_DIR
ROBOCASA_OBJECTS = str(robocasa_dir_or_default()/'models/assets/objects')
THOR_OBJECTS = mlspaces_cache_dir()/'objects/thor/20251117/Kitchen Objects'
SNACK_FACES = ['boxed_food_0', 'boxed_food_11', 'boxed_food_4', 'boxed_food_7', 'boxed_food_2']
CERAMIC = dict(specular='0.5', shininess='0.6', reflectance='0.04')
REFIXED = {'Bowl_5', 'Bowl_6', 'Bowl_9', 'Bowl_17', 'Bowl_18', 'Bowl_20', 'Bowl_26', 'Cup_3', 'Cup_4', 'Cup_13', 'Cup_14',
           'Cup_18', 'Mug_3', 'Pot_22'}   # user 12-11: no reflectance (MuJoCo mirrored the counter: read as see-through)
GLASS_RGBA = '0.7 0.74 0.76 0.4'           # user 12-11: clear glass a little darker so it stays visible


def _source_materials(asset):
    f = Path(ROBOCASA_OBJECTS)/asset/'model.xml' if '/' in asset else \
        THOR_OBJECTS/asset.split('_')[0]/'Prefabs'/asset/f'{asset}_mesh.xml'
    if not f.exists():
        return {}
    r = ET.parse(f).getroot()
    return {g.get('mesh'): g.get('material') for g in r.iter('geom') if g.get('mesh') and g.get('material')}


# Baskets (user 2026-12-19 "can we use real basket?" / "don't put the handle out"): the authored box basket keeps its
# floor and wall collision boxes but is drawn as RoboCasa lightwheel Basket039 (woven wicker) scaled to those boxes and
# tinted to the prompt colour. Its two exterior handle tabs are removed (visual AND collision): in demo100 v3 baskets
# are only receptacles, never lifted (two-arm carries use the tray), so nothing grips them.
REAL_BASKET = 'lightwheel/basket/Basket039'
REAL_BASKET_TINT = {'purple': '0.50 0.30 0.70 1', 'orange': '1.0 0.58 0.22 1', 'blue': '0.40 0.55 1.0 1',
                    'yellow': '1.0 0.88 0.40 1'}


def _real_basket(root, A, body, color):
    for g in list(body.findall('geom')):
        if '_handle' in g.get('name', ''):
            body.remove(g)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in body.findall('geom'):
        if g.get('type') == 'box' and g.get('group') == '0':
            c, h = _floats(g, 'pos', '0 0 0'), _floats(g, 'size', '0 0 0')
            lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
        elif g.get('contype') == '0' and g.get('group') == '1':
            g.set('rgba', '1 1 1 0')
    d = Path(ROBOCASA_OBJECTS)/REAL_BASKET
    obj = next((d/'visual').glob('*.obj')); tex = next((d/'visual').glob('*.png'))
    v = np.array([l.split()[1:4] for l in open(obj) if l.startswith('v ')], float); vlo, vhi = v.min(0), v.max(0)
    ext, vext = hi - lo, vhi - vlo; n = body.get('name')
    turn = (ext[1] > ext[0]) != (vext[1] > vext[0])          # turn the model 90 deg so long side matches long side
    s = np.array([ext[1], ext[0], ext[2]] if turn else ext)/vext
    ET.SubElement(A, 'mesh', name=n+'_real', file=str(obj), scale=' '.join(f'{x:.6f}' for x in s))
    if A.find("texture[@name='real_basket']") is None:
        ET.SubElement(A, 'texture', name='real_basket', type='2d', file=str(tex))
    ET.SubElement(A, 'material', name=n+'_real', texture='real_basket', rgba=REAL_BASKET_TINT.get(color, '1 1 1 1'),
                  specular='0.2', shininess='0.3')
    mid = (vlo + vhi)/2*s
    if turn:
        mid = np.array([-mid[1], mid[0], mid[2]])
    off = (lo + hi)/2 - mid; off[2] = lo[2] - vlo[2]*s[2]
    ET.SubElement(body, 'geom', name=n+'_real_visual', type='mesh', mesh=n+'_real', material=n+'_real', contype='0',
                  conaffinity='0', group='1', mass='0', pos=' '.join(f'{x:.6f}' for x in off),
                  quat='0.707107 0 0 0.707107' if turn else '1 0 0 0')
    return f'{REAL_BASKET} fitted to the basket walls, tinted {color}; handle tabs removed'


def realistic_objects(root, bindings):
    """Approved realistic looks for the task objects (visual geoms only). Returns {role: look}."""
    A = root.find('asset'); log = {}; nsnack = 0
    pairs_file = OBJECT_LOOKS/'transfer'/'pairs.json'
    pairs = _json.loads(pairs_file.read_text()) if pairs_file.exists() else {}

    def material(name, tex=None, cube=None, **kw):
        if A.find(f"material[@name='{name}']") is not None:
            return name
        if tex is not None:
            ET.SubElement(A, 'texture', name=name, type='2d', file=str(tex))
        if cube is not None:
            ET.SubElement(A, 'texture', name=name, type='cube', **cube)
        ET.SubElement(A, 'material', name=name, **({'texture': name} if (tex is not None or cube is not None) else {}), **kw)
        return name
    for o in bindings:
        if not o.get('task_object'):
            continue
        body = root.find(f".//body[@name='{o['body']}']")
        if body is None:
            continue
        role, asset, cat = o['role'], str(o.get('asset') or ''), o.get('category')
        prefix = o['body'].removesuffix('main')
        vis = [g for g in body.iter('geom') if g.get('contype', '1') == '0' and g.get('group') != '0'
               and g.get('rgba', '1 1 1 1').split()[-1] not in ('0', '0.0')]
        if asset.startswith('lightwheel/'):
            src = _source_materials(asset)
            for g in vis:
                mat = src.get(g.get('mesh', '').removeprefix(prefix))
                if mat and A.find(f"material[@name='{prefix}{mat}']") is not None:
                    g.set('material', prefix+mat); g.attrib.pop('rgba', None)
            if 'glass_cup' in asset:
                for g in vis:
                    mt = A.find(f"material[@name='{g.get('material')}']")
                    if mt is not None:
                        mt.set('rgba', GLASS_RGBA); mt.set('specular', '0.8'); mt.set('shininess', '0.9')
                log[role] = 'own RoboCasa glass, darker tint'
            else:
                log[role] = 'own RoboCasa material'
        elif pairs.get(asset) == 'glass':
            m = material(prefix+'glass', rgba=GLASS_RGBA, specular='0.8', shininess='0.9')
            src = _source_materials(asset)
            for g in vis:
                if 'Decal' in (src.get(g.get('mesh', '').removeprefix(prefix)) or ''):
                    g.set('rgba', '1 1 1 0')
                else:
                    g.set('material', m); g.attrib.pop('rgba', None)
            log[role] = 'tinted glass'
        elif (OBJECT_LOOKS/'transfer'/asset/'result.json').exists():
            res = _json.loads((OBJECT_LOOKS/'transfer'/asset/'result.json').read_text())['parts']
            src = _source_materials(asset)
            for g in vis:
                part = g.get('name', '').removeprefix(prefix); orig = src.get(g.get('mesh', '').removeprefix(prefix), '') or ''
                if part in res and res[part]:
                    mesh = A.find(f"mesh[@name='{g.get('mesh')}']"); mesh.set('file', res[part]['obj'])
                    kw = dict(CERAMIC, reflectance='0' if asset in REFIXED else '0.04')
                    if asset == 'Pot_22':     # pale bake read as white enamel; steel like Pot_19
                        kw.update(rgba='0.6 0.62 0.64 1', specular='0.9', shininess='0.8')
                    g.set('material', material(prefix+part+'_real', res[part]['png'], **kw)); g.attrib.pop('rgba', None)
                elif 'Decal' in orig:
                    g.set('rgba', '1 1 1 0')
                elif orig and A.find(f"material[@name='{prefix}{orig}']") is not None:   # e.g. a glass lid
                    g.set('material', prefix+orig); g.attrib.pop('rgba', None)
                    if 'Glass' in orig:
                        A.find(f"material[@name='{prefix}{orig}']").set('rgba', GLASS_RGBA)
            log[role] = 'material of '+pairs.get(asset, '?')
        elif cat == 'snack_box':
            name = SNACK_FACES[nsnack % len(SNACK_FACES)]; nsnack += 1; d = OBJECT_LOOKS/'box_faces'/name
            cube = {'file'+k: str(d/f'{k}.png') for k in ('right', 'left', 'up', 'down', 'front', 'back')}
            m = material(prefix+'print', cube=cube, specular='0.2', shininess='0.3')
            for g in vis:
                g.set('material', m); g.attrib.pop('rgba', None)
            log[role] = 'printed faces of objaverse/boxed_food/'+name
        elif asset == 'authored/tray':
            # serving tray (user 2026-12-20: no handles, higher walls): warm wood grain as a cube texture, so the
            # walls get grain too (a 2D texture on a box projects from above and streaks the side faces)
            f = TEXTURES + 'wood/warm_wood_grain.png'
            m = material('serving_tray_wood', cube={k: f for k in ('fileright', 'fileleft', 'fileup', 'filedown', 'filefront', 'fileback')},
                         specular='0.2', shininess='0.3', reflectance='0')
            for g in vis:
                g.set('material', m); g.attrib.pop('rgba', None)
            log[role] = 'serving tray: warm wood grain, no handles'
        elif cat == 'basket':
            log[role] = _real_basket(root, A, body, o.get('color'))
        else:
            log[role] = 'no approved look (unchanged)'
    return log
