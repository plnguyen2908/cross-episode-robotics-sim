"""Blender (bpy): bake ambient-occlusion overlays for boxes, written by scripts/bake_visuals.py.

Each group file (JSON) holds occluders (boxes, meshes, cylinders in one frame) and the boxes to bake. A box's
overlay is one quad per face, pushed OVERLAY_OFFSET out along the face normal (no sideways growth, so
neighbouring coplanar boxes do not double-darken). Floor-level boxes drop their bottom face. Output:
<cache>/<key>.obj in the box frame and <key>.png = black RGB with alpha = 1 - lifted AO.

Light groups (``mode: light``, demo100 v3 scenes, user 2026-12-18 "adopt the fuller bake"): every static box of
one scene is baked together with Cycles diffuse light (direct + bounced, no albedo) from the room ceiling lights
(soft disk area lights) under the scene's closed ceiling; furniture, walls and fixtures are grey occluders. The
light is smoothed (Monte Carlo noise), divided by the scene's 90th percentile and written as the same black
overlay with alpha = (1 - lift) * (1 - light**gamma).

usage: python bake_overlays.py <groups dir> <cache dir> <worker i>/<n>
"""
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh  # noqa: E402 - needs bpy first
import numpy as np
from mathutils import Matrix

groups_dir, cache = Path(sys.argv[1]), Path(sys.argv[2])
i, n = map(int, sys.argv[3].split('/'))
cache.mkdir(parents=True, exist_ok=True)


def use_gpu():
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 64; sc.render.bake.margin = 4
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'CUDA'; prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == 'CUDA'
        sc.cycles.device = 'GPU'
    except Exception as exc:  # noqa: BLE001
        print('CPU bake:', exc, flush=True)


def transform(pos, mat):
    M = np.eye(4); M[:3, :3] = np.array(mat).reshape(3, 3); M[:3, 3] = pos
    return Matrix(M.tolist())


def link(name, me, pos, mat):
    ob = bpy.data.objects.new(name, me); ob.matrix_world = transform(pos, mat)
    bpy.context.collection.objects.link(ob); return ob


def cube(half):
    me = bpy.data.meshes.new('c'); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.); bm.to_mesh(me); bm.free()
    for v in me.vertices:
        v.co = (v.co[0]*half[0], v.co[1]*half[1], v.co[2]*half[2])
    return me


def overlay(half, offset, drop_bottom, drop_face=None):
    verts, faces = [], []
    for ax in range(3):
        a, b = [k for k in range(3) if k != ax]
        for sgn in (1, -1):
            if (drop_bottom and ax == 2 and sgn < 0) or (drop_face and [ax, sgn] == list(drop_face)):
                continue
            base = len(verts)
            for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0., 0., 0.]; p[ax] = sgn*(half[ax]+offset); p[a] = s*half[a]; p[b] = t*half[b]; verts.append(p)
            f = [base, base+1, base+2, base+3]
            # outward winding: (a x b) points along +ax for this order; flip for the negative side
            cross = np.cross(np.eye(3)[a], np.eye(3)[b])[ax]
            faces.append(f if cross*sgn > 0 else f[::-1])
    me = bpy.data.meshes.new('ov'); me.from_pydata(verts, [], faces); me.update(); return me


def occluders(G, material):
    for o in G['occluders']:
        t, half = o['type'], o['size']
        if t == 7:
            me = bpy.data.meshes.new('o'); me.from_pydata(o['verts'], [], o['faces'])
        elif t == 6:
            me = cube(half)
        elif t in (3, 5):
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=half[0], radius2=half[0], depth=2*half[1])
            me = bpy.data.meshes.new('o'); bm.to_mesh(me); bm.free()
        else:
            continue
        me.materials.append(material); link('occ', me, o['pos'], o['mat'])


def blur(a, sigma):
    """Gaussian blur over the texels the bake covered (numpy only; Blender's Python has no scipy)."""
    r = max(1, int(3*sigma)); k = np.exp(-.5*(np.arange(-r, r+1)/sigma)**2); k /= k.sum()
    def conv(x):
        x = np.pad(x, r, mode='edge')
        x = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, x)
        return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, x)
    w = (a > 0).astype(np.float32)
    return np.where(w > 0, conv(a)/np.maximum(conv(w), 1e-6), 0)


def bake_light_group(path):
    G = json.loads(path.read_text())
    todo = [b for b in G['boxes'] if not (cache/f'{b["key"]}.obj').exists()]
    if not todo:
        return
    bpy.ops.wm.read_factory_settings(use_empty=True); use_gpu()
    sc = bpy.context.scene; sc.cycles.samples = G['samples']; sc.render.bake.margin = 6
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 3
    world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = G['sky']   # faint light through gaps
    grey = bpy.data.materials.new('grey'); grey.use_nodes = True
    P = grey.node_tree.nodes['Principled BSDF']
    P.inputs['Base Color'].default_value = (.55, .55, .55, 1); P.inputs['Roughness'].default_value = 1.
    occluders(G, grey)
    for c in G['ceiling']:          # the building's ceiling rectangles (visual planes in MuJoCo, facing down)
        x0, y0, x1, y1, z = c
        me = bpy.data.meshes.new('ceil'); me.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(3, 2, 1, 0)])
        me.materials.append(grey); link('ceil', me, (0, 0, 0), np.eye(3).ravel())
    for L in G['lights']:           # point/spot lights become soft downward disk lights
        ld = bpy.data.lights.new(L['name'], 'AREA'); ld.shape = 'DISK'; ld.size = G['light_size']; ld.energy = G['light_energy']
        ob = bpy.data.objects.new(L['name'], ld); ob.location = L['pos']; bpy.context.collection.objects.link(ob)
    items = []
    for b in todo:
        me = overlay(b['size'], G['offset'], b['drop_bottom'], b.get('drop_face'))
        ob = link(b['key'], me, b['pos'], b['mat'])
        ob.visible_shadow = False; ob.visible_diffuse = False; ob.visible_glossy = False; ob.visible_transmission = False
        me.uv_layers.new(name='bake')
        for x in bpy.context.selected_objects:
            x.select_set(False)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.02); bpy.ops.object.mode_set(mode='OBJECT')
        area = sum(p.area for p in me.polygons)
        res = int(min(1024, max(32, 2**round(math.log2(max(math.sqrt(area)*G['px_per_m'], 1))))))
        img = bpy.data.images.new(b['key'], res, res, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
        mat = bpy.data.materials.new(b['key']); mat.use_nodes = True; N = mat.node_tree.nodes
        N['Principled BSDF'].inputs['Base Color'].default_value = (.55, .55, .55, 1)
        N['Principled BSDF'].inputs['Roughness'].default_value = 1.
        node = N.new('ShaderNodeTexImage'); node.image = img; N.active = node
        me.materials.append(mat); items.append((ob, img, b['key'], res))
    sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = False
    lum = {}
    for k in range(0, len(items), 60):
        chunk = items[k:k+60]
        for x in bpy.context.selected_objects:
            x.select_set(False)
        for ob, _, _, _ in chunk:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = chunk[0][0]
        bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'})
        for ob, img, key, res in chunk:
            px = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., :3] @ np.array([.2126, .7152, .0722], np.float32)
            lum[key] = blur(px, G['sigma'])
        print('baked light', k+len(chunk), '/', len(items), flush=True)
    ref = np.percentile(np.concatenate([v[v > 0] for v in lum.values()]), G['percentile'])
    for ob, img, key, res in items:
        f = np.clip(lum[key]/ref, 0, 1)**G.get('gamma', 1.)   # gamma < 1 softens the falloff
        rgba = np.zeros((res, res, 4), np.float32); rgba[..., 3] = (1-G['lift'])*(1-f)
        out = bpy.data.images.new(key+'_out', res, res, alpha=True); out.colorspace_settings.name = 'Non-Color'
        out.pixels[:] = rgba.ravel()
        png, obj = cache/f'{key}.tmp.png', cache/f'{key}.tmp.obj'
        out.filepath_raw = str(png); out.file_format = 'PNG'; out.alpha_mode = 'STRAIGHT'
        sc.render.image_settings.color_mode = 'RGBA'; out.save()
        for x in bpy.context.selected_objects:
            x.select_set(False)
        ob.select_set(True); bpy.context.view_layer.objects.active = ob; ob.matrix_world = Matrix.Identity(4)
        bpy.ops.wm.obj_export(filepath=str(obj), export_selected_objects=True, export_uv=True, export_normals=True,
                              export_materials=False, forward_axis='Y', up_axis='Z')
        png.rename(cache/f'{key}.png'); obj.rename(cache/f'{key}.obj')
    print('baked light group', path.name, len(items), 'ref', float(ref), flush=True)


def bake_group(path):
    G = json.loads(path.read_text())
    if G.get('mode') == 'light':
        return bake_light_group(path)
    todo = [b for b in G['boxes'] if not (cache/f'{b["key"]}.obj').exists()]
    if not todo:
        return
    bpy.ops.wm.read_factory_settings(use_empty=True); use_gpu()
    occluders(G, bpy.data.materials.new('occ'))
    for b in todo:
        key = b['key']; me = overlay(b['size'], G['offset'], b['drop_bottom'])
        ob = link(key, me, b['pos'], b['mat'])
        uv = me.uv_layers.new(name='bake'); me.uv_layers.active = uv
        for x in bpy.context.selected_objects:
            x.select_set(False)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.02); bpy.ops.object.mode_set(mode='OBJECT')
        area = sum(p.area for p in me.polygons)
        res = int(min(1024, max(32, 2**round(math.log2(max(math.sqrt(area)*G['px_per_m'], 1))))))
        img = bpy.data.images.new(key, res, res, alpha=True); img.colorspace_settings.name = 'Non-Color'
        mat = bpy.data.materials.new('m'); mat.use_nodes = True; N = mat.node_tree.nodes; L = mat.node_tree.links
        for x in list(N):
            if x.type != 'OUTPUT_MATERIAL':
                N.remove(x)
        out = [x for x in N if x.type == 'OUTPUT_MATERIAL'][0]
        target = N.new('ShaderNodeTexImage'); target.image = img; N.active = target
        ao = N.new('ShaderNodeAmbientOcclusion'); ao.samples = 64; ao.inputs['Distance'].default_value = G['ao_distance']
        em = N.new('ShaderNodeEmission'); L.new(ao.outputs['AO'], em.inputs['Color']); L.new(em.outputs['Emission'], out.inputs['Surface'])
        me.materials.append(mat)
        bpy.ops.object.bake(type='EMIT')
        px = np.array(img.pixels[:], dtype=np.float32).reshape(res, res, 4)
        alpha = (1-G['lift'])*(1-np.clip(px[..., 0], 0, 1))
        rgba = np.zeros_like(px); rgba[..., 3] = alpha
        img.pixels[:] = rgba.ravel()
        png, obj = cache/f'{key}.tmp.png', cache/f'{key}.tmp.obj'
        img.filepath_raw = str(png); img.file_format = 'PNG'; img.alpha_mode = 'STRAIGHT'
        sc = bpy.context.scene; sc.render.image_settings.color_mode = 'RGBA'; img.save()
        ob.matrix_world = Matrix.Identity(4)
        bpy.ops.wm.obj_export(filepath=str(obj), export_selected_objects=True, export_uv=True, export_normals=True,
                              export_materials=False, forward_axis='Y', up_axis='Z')
        bpy.data.objects.remove(ob)
        png.rename(cache/f'{key}.png'); obj.rename(cache/f'{key}.obj')
        print('baked overlay', key, res, flush=True)


for path in sorted(groups_dir.glob('*.json'))[i::n]:
    try:
        bake_group(path)
    except Exception as exc:  # noqa: BLE001
        print('FAILED', path.name, repr(exc), flush=True)
