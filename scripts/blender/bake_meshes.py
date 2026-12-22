"""Blender (bpy): bake mesh jobs written by scripts/bake_visuals.py into the baked-visuals cache.

Each job folder holds mesh.obj (authored frame, scale applied, the file's UVs), optional texture.png and
job.json. Output: <cache>/<key>.obj with fresh UVs and smoothed normals, and <key>.png = original texture
(tiled by texrepeat) x lifted ambient occlusion. Small loose objects also get one Catmull-Clark level.

usage: python bake_meshes.py <jobs dir> <cache dir> <worker i>/<n>
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

jobs_dir, cache = Path(sys.argv[1]), Path(sys.argv[2])
i, n = map(int, sys.argv[3].split('/'))
cache.mkdir(parents=True, exist_ok=True)


def use_gpu():
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 32; sc.render.bake.margin = 6
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'CUDA'; prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == 'CUDA'
        sc.cycles.device = 'GPU'
    except Exception as exc:  # noqa: BLE001 - CPU bake is slower but identical
        print('CPU bake:', exc, flush=True)


def bake(job_dir):
    job = json.loads((job_dir/'job.json').read_text()); key = job['key']
    if (cache/f'{key}.obj').exists() and (cache/f'{key}.png').exists():
        return
    bpy.ops.wm.read_factory_settings(use_empty=True); use_gpu()
    bpy.ops.wm.obj_import(filepath=str(job_dir/'mesh.obj'), forward_axis='Y', up_axis='Z')
    ob = [o for o in bpy.context.selected_objects if o.type == 'MESH'][0]
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    me = ob.data; has_uv = len(me.uv_layers) > 0
    if has_uv:
        me.uv_layers[0].name = 'orig'
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=1e-7); bpy.ops.object.mode_set(mode='OBJECT')
    if job['subdiv']:
        md = ob.modifiers.new('s', 'SUBSURF'); md.levels = 1; md.boundary_smooth = 'PRESERVE_CORNERS'
        bpy.ops.object.modifier_apply(modifier='s'); bpy.ops.object.shade_smooth()
    else:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    uv = me.uv_layers.new(name='bake'); me.uv_layers.active = uv
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.01, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    area = sum(p.area for p in me.polygons)
    res = int(min(1024, max(128, 2**round(math.log2(max(math.sqrt(area)*600, 1))))))
    if job["subdiv"]:   # small loose objects (task objects): keep printed detail
        res = 1024
    img = bpy.data.images.new(key, res, res); img.colorspace_settings.name = 'Non-Color'
    mat = bpy.data.materials.new('m'); mat.use_nodes = True; N = mat.node_tree.nodes; L = mat.node_tree.links
    for x in list(N):
        if x.type != 'OUTPUT_MATERIAL':
            N.remove(x)
    out = [x for x in N if x.type == 'OUTPUT_MATERIAL'][0]
    target = N.new('ShaderNodeTexImage'); target.image = img; N.active = target
    diag = float(np.linalg.norm(np.array(ob.dimensions)))
    ao = N.new('ShaderNodeAmbientOcclusion'); ao.samples = 48; ao.inputs['Distance'].default_value = min(.3, max(.02, .2*diag))
    lift = N.new('ShaderNodeMapRange'); lift.inputs['To Min'].default_value = .35; lift.inputs['To Max'].default_value = 1.
    L.new(ao.outputs['AO'], lift.inputs['Value'])
    mul = N.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs['Factor'].default_value = 1.
    texture = job_dir/'texture.png'
    if texture.exists() and has_uv:
        t = N.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(str(texture)); t.image.colorspace_settings.name = 'Non-Color'
        uvn = N.new('ShaderNodeUVMap'); uvn.uv_map = 'orig'; mp = N.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = (job['texrepeat'][0], job['texrepeat'][1], 1)
        L.new(uvn.outputs['UV'], mp.inputs['Vector']); L.new(mp.outputs['Vector'], t.inputs['Vector'])
        L.new(t.outputs['Color'], mul.inputs[6])
    else:
        mul.inputs[6].default_value = (1, 1, 1, 1)
    L.new(lift.outputs['Result'], mul.inputs[7])
    em = N.new('ShaderNodeEmission'); L.new(mul.outputs[2], em.inputs['Color']); L.new(em.outputs['Emission'], out.inputs['Surface'])
    me.materials.clear(); me.materials.append(mat)
    bpy.ops.object.bake(type='EMIT')
    if has_uv:
        me.uv_layers.remove(me.uv_layers['orig'])
    png, obj = cache/f'{key}.tmp.png', cache/f'{key}.tmp.obj'
    img.filepath_raw = str(png); img.file_format = 'PNG'; img.save()
    bpy.ops.wm.obj_export(filepath=str(obj), export_selected_objects=True, export_uv=True, export_normals=True,
                          export_materials=False, forward_axis='Y', up_axis='Z')
    png.rename(cache/f'{key}.png'); obj.rename(cache/f'{key}.obj')   # .obj last: it marks the bake complete
    print('baked mesh', key, res, flush=True)


for job_dir in sorted(p for p in jobs_dir.iterdir() if (p/'job.json').exists())[i::n]:
    try:
        bake(job_dir)
    except Exception as exc:  # noqa: BLE001 - report and continue with the other jobs
        print('FAILED', job_dir.name, repr(exc), flush=True)
