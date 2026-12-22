"""Simple rigid packaged snacks and open baskets authored by datagen.

These new props have analytic grasp hypotheses, not fabricated qualification
records. Physical success is established only by the episode's atomic checks.
"""
import xml.etree.ElementTree as ET
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


# Wrapped chocolate bars from RoboCasa's Objaverse set, chosen by the user on
# 2026-11-15. Thin unwrapped slabs are excluded: lying flat they leave no
# height for the fingers. Long axis is y, thickness is z in these models.
# bar_7 (2.0 cm thick) was dropped: it fell back to edge pushing. The kept bars
# are scaled to the old snack cube's 7 cm side so a direct top grasp has depth.
SNACK_BAR_MODELS = ('objaverse/bar/bar_10', 'objaverse/bar/bar_6')
SNACK_BAR_WIDTH = .07
SNACK_BAR_MASS = .08


def add_bar_mesh(root, body, name, model):
    """Import a RoboCasa bar (textured visual mesh + convex collision pieces).

    Returns top-down grasp hypotheses across the bar's width, at three points
    along its length. They are hypotheses only; the atomic pick checks decide.
    """
    from pathlib import Path
    from cross_episode_sim.paths import robocasa_dir
    folder = Path(robocasa_dir())/'models/assets/objects'/model
    source = ET.parse(folder/'model.xml').getroot()
    region = source.find(".//body[@name='object']/geom[@name='reg_bbox']")
    factor = SNACK_BAR_WIDTH/(2*float(region.get('size').split()[0]))
    assets = root.find('asset')
    rename = {}
    for node in source.find('asset'):
        node = deepcopy(node)
        old = node.get('name')
        rename[old] = name+'_'+old
        node.set('name', rename[old])
        if node.get('file'):
            node.set('file', str((folder/node.get('file')).resolve()))
        if node.tag == 'mesh' and node.get('scale'):
            node.set('scale', ' '.join(str(float(v)*factor) for v in node.get('scale').split()))
        if node.get('texture') in rename:
            node.set('texture', rename[node.get('texture')])
        assets.append(node)
    obj = source.find(".//body[@name='object']")
    collision = [g for g in obj.findall('geom') if g.get('class') == 'collision']
    visual = [g for g in obj.findall('geom') if g.get('group') == '1' and g.get('type') == 'mesh']
    half = np.fromstring(region.get('size'), sep=' ')*factor
    centre = np.fromstring(region.get('pos'), sep=' ')*factor
    # Body origin at the bar's bottom centre, like the authored box prop.
    offset = ' '.join(map(str, -centre + np.array([0, 0, half[2]])))
    frame = ET.SubElement(body, 'body', name=name+'_mesh_frame', pos=offset)
    volume = 8*np.prod(half)
    for k, g in enumerate(collision):
        ET.SubElement(frame, 'geom', name=f'{name}_package_{k}', type='mesh', mesh=rename[g.get('mesh')],
                      group='0', density=str(SNACK_BAR_MASS/volume), friction='1.0 0.01 0.001',
                      rgba='.5 .3 .1 1')
    for k, g in enumerate(visual):
        ET.SubElement(frame, 'geom', name=f'{name}_package_visual_{k}', type='mesh',
                      mesh=rename[g.get('mesh')], material=rename[g.get('material')],
                      contype='0', conaffinity='0', group='1', mass='0')
    poses = []
    height = 2*half[2]
    for along in (0., -.035, .035):
        for depth in (.010, .016, .023):
            for yaw in (0, 90, 180, 270):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
                pose[:3, 3] = [0, along, max(height-depth, .45*height)]
                poses.append(pose)
    return poses


def add_prop(root, output, role, item, variant):
    scale = 1.08 if variant == 'same_category_alternatives' else 1.
    name = role+'_prop'
    body = ET.SubElement(root.find('worldbody'), 'body', name=name, pos='0 0 1')
    ET.SubElement(body, 'freejoint', name=name+'_joint')
    candidates = []
    def box(key, pos, size, color, mass):
        geom = ET.SubElement(body, 'geom', name=name+'_'+key, type='box',
            pos=' '.join(map(str,np.asarray(pos)*scale)), size=' '.join(map(str,np.asarray(size)*scale)),
            rgba=color, mass=str(mass), friction='1.0 0.01 0.001', group='0')
        visual = dict(geom.attrib, name=name+'_'+key+'_visual', contype='0', conaffinity='0', group='1', mass='0')
        ET.SubElement(body, 'geom', **visual)
    if item['category'] == 'snack_box' and item.get('snack_model'):
        candidates.extend(add_bar_mesh(root, body, name, item['snack_model']))
    elif item['category'] == 'snack_box':
        box('package', [0,0,.04], [.025,.035,.04], '.85 .48 .10 1', .08)
        for yaw in (0,90,180,270):
            pose = np.eye(4)
            pose[:3,:3] = Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
            pose[:3,3] = np.array([0,0,.057])*scale
            candidates.append(pose)
    elif item.get('shape') == 'tray':
        # demo100 v3 (user 2026-12-16): flat serving tray carried with both arms. Floor 40 x 28 cm.
        # User 2026-12-20: no handle tabs (looked like the old basket), higher walls instead: 7 cm walls, and the
        # two-arm carry pinches the two short end walls (side_x) from above, jaws across the wall thickness.
        color = {'wood': '.55 .38 .22 1', 'black': '.12 .12 .13 1'}[item.get('color', 'wood')]
        box('floor', [0,0,.006], [.20,.14,.006], color, .25)
        for sign in (-1,1):
            box('side_x'+str(sign), [sign*.196,0,.035], [.005,.14,.035], color, .04)
            box('side_y'+str(sign), [0,sign*.136,.035], [.191,.005,.035], color, .05)
            for depth in (.02,.03):
                pose=np.eye(4)
                pose[:3,:3]=np.diag([1.,-1.,-1.])
                pose[:3,3]=np.array([sign*.196,0,.07-depth])*scale
                candidates.append(pose)
    else:
        color = {'purple': '.30 .18 .42 1', 'orange': '.85 .48 .10 1',
                 'blue': '.12 .3 .8 1', 'yellow': '.85 .72 .12 1'}[item['color']]
        box('floor', [0,0,.008], [.12,.14,.008], color, .10)
        for sign in (-1,1):
            box('side_x'+str(sign), [sign*.115,0,.05], [.005,.14,.05], color, .025)
            box('side_y'+str(sign), [0,sign*.135,.05], [.11,.005,.05], color, .025)
            # Exterior tabs give top-down finger access without reaching across
            # the basket opening or trapping a finger among its contents.
            box('handle'+str(sign), [sign*.16,0,.08], [.045,.025,.012], color, .015)
            for depth in (.075,.085):
                pose=np.eye(4)
                pose[:3,:3]=np.diag([1.,-1.,-1.])
                pose[:3,3]=np.array([sign*.18,0,depth])*scale
                candidates.append(pose)
                # Keep the fingers on the exterior tab while allowing the
                # wrist to lean away from a high counter or overhead cabinet.
                # These are hypotheses; normal swept collision/grasp checks
                # must qualify them before carrying a loaded basket.
                for angle in (-20., 20.):
                    leaned=pose.copy()
                    leaned[:3,:3]=Rotation.from_euler('x',angle,degrees=True).as_matrix() @ pose[:3,:3]
                    candidates.append(leaned)
    path=output/(role+'_grasps.npz')
    np.savez_compressed(path,transforms=np.array(candidates))
    model_path=output/(role+'_asset.xml')
    asset_root=ET.Element('mujoco')
    asset_body=deepcopy(body);asset_body.set('pos','0 0 0')
    ET.SubElement(asset_root,'worldbody').append(asset_body)
    ET.ElementTree(asset_root).write(model_path)
    asset=('authored/tray' if item.get('shape')=='tray' else 'authored/'+item['category']) if not item.get('snack_model') else 'robocasa/'+item['snack_model']
    return dict(body=name,asset=asset,key=name,
        grasp_path=str(path.resolve()),setup={'object_scale':[scale]*3,'source':'authored',
            'asset':asset,'model_xml':str(model_path.resolve())},recording=str(output),
        evidence=[],annotation_policy='analytic hypotheses; requires physical validation')
