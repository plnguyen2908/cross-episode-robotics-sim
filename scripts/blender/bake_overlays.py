"""Blender (bpy): bake ambient-occlusion overlays for boxes, written by scripts/bake_visuals.py.

Each group file (JSON) holds occluders (boxes, meshes, cylinders in one frame) and the boxes to bake. A box's
overlay is one quad per face, pushed OVERLAY_OFFSET out along the face normal (no sideways growth, so
neighbouring coplanar boxes do not double-darken). Floor-level boxes drop their bottom face. Output:
<cache>/<key>.obj in the box frame and <key>.png = black RGB with alpha = 1 - lifted AO.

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


def overlay(half, offset, drop_bottom):
    verts, faces = [], []
    for ax in range(3):
        a, b = [k for k in range(3) if k != ax]
        for sgn in (1, -1):
            if drop_bottom and ax == 2 and sgn < 0:
                continue
            base = len(verts)
            for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0., 0., 0.]; p[ax] = sgn*(half[ax]+offset); p[a] = s*half[a]; p[b] = t*half[b]; verts.append(p)
            f = [base, base+1, base+2, base+3]
            # outward winding: (a x b) points along +ax for this order; flip for the negative side
            cross = np.cross(np.eye(3)[a], np.eye(3)[b])[ax]
            faces.append(f if cross*sgn > 0 else f[::-1])
    me = bpy.data.meshes.new('ov'); me.from_pydata(verts, [], faces); me.update(); return me


def bake_group(path):
    G = json.loads(path.read_text())
    todo = [b for b in G['boxes'] if not (cache/f'{b["key"]}.obj').exists()]
    if not todo:
        return
    bpy.ops.wm.read_factory_settings(use_empty=True); use_gpu()
    plain = bpy.data.materials.new('occ')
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
        me.materials.append(plain); link('occ', me, o['pos'], o['mat'])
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
