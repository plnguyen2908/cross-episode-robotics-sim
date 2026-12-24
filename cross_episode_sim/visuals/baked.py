"""Blender-baked visuals for MuJoCo scenes (user request, December 8, 2026).

Blender bakes ambient occlusion (soft contact shading in corners, under
cabinets, inside bowls) once per asset; MuJoCo then draws the baked result with
its normal rasteriser, so live rendering costs the same as before.

* Meshes (robot links, objects, fixtures): smoothed normals (one subdivision
  level for small loose objects) and one texture holding the original texture
  times the baked occlusion.
* Boxes (walls, floors, counters, cabinet bodies, drawer boxes, doors): the
  original box and its tiled texture stay exactly as they are. A black overlay
  1.5 mm outside the box carries the occlusion in its alpha channel, so the
  original texture stays sharp and the overlay needs only a small texture.

Physics never changes. The original geom is never edited except to move it to
group 3, which no camera draws (meshes only; boxes stay visible under their
overlay), and every added geom is massless and non-colliding. Element ordinals
of the original geoms are unchanged (copies are appended after them).

Bakes live in a content-addressed cache (``CES_BAKED_DIR``, default
``<data>/baked_visuals``): keys hash the compiled geometry, texture pixels and
nearby occluders, never file paths, so the same cache works on any machine.
``scripts/bake_visuals.py`` fills it with Blender. Geoms without a bake keep
the plain look; the build report counts both. ``CES_VISUALS=plain`` turns the
whole feature off.

Light bake (demo100 v3 scenes, user 2026-12-18 "adopt the fuller bake"): scenes with per-room ceiling lights
(``v3_ceiling_<room>``) get their static house boxes (walls, floors, counters, cabinets) baked with Cycles diffuse
light from those lights under the closed ceiling instead of AO alone, so floors darken under and around furniture
and light falls off towards walls and corners. Keys of these overlays cover the whole scene's static geometry and
lights (one bake per furnished scene, ~10 min on one GPU, serialised per scene only). Meshes, moving parts and
loose objects keep their AO bakes. With the light bake applied the live lights change to match it (ambient 0.50
instead of 0.70, ceiling lights 0.25 instead of 0.08, no faint reflections) and every floor-standing furniture
piece gets a soft contact-shadow decal. Always on for these scenes (user
2026-12-19: made default, the old AO-only switch was removed).
"""
import hashlib
import json
import os
import warnings
from contextlib import contextmanager
from pathlib import Path

import mujoco
import numpy as np

from cross_episode_sim.paths import DATA_DIR

BAKE_VERSION = 1
SUFFIX = '__baked'
OVERLAY_SUFFIX = '__ao'
OVERLAY_OFFSET = .0015
OVERLAY_ALPHA = .99   # MuJoCo blends a material only below ~0.995 alpha; the texture alpha does the rest
HOUSE_AO_DISTANCE = .45
PART_AO_DISTANCE = .25   # doors, drawer boxes: occluded only by their own body
OVERLAY_LIFT = .55   # darkest overlay keeps 55% of the light
SUBDIVIDE_MAX_FACES = 6000
LIGHT_BAKE_VERSION = 2
LIGHT = dict(samples=256, sky=.03, light_size=.5, light_energy=400., sigma=3., percentile=90, lift=.55, gamma=.5, px_per_m=48)
LIGHT_AMBIENT, LIGHT_CEILING = .5, .25           # live lights once the light bake is applied (trial 2026-12-17: .35)
CONTACT_SHADOW = 'contact_shadow'
_MESH, _BOX = int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_BOX)
_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)


def enabled():
    return os.environ.get('CES_VISUALS', 'baked').lower() != 'plain'


def bake_missing_enabled():
    """CES_BAKE_MISSING=0 disables baking new geometry while a scene loads (default on; needs Blender)."""
    return os.environ.get('CES_BAKE_MISSING', '1') != '0'


def cache_dir():
    return Path(os.environ.get('CES_BAKED_DIR', DATA_DIR/'baked_visuals'))


def _digest(*parts):
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.dtype).encode()); h.update(str(p.shape).encode()); h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(repr(p).encode())
        h.update(b'|')
    return h.hexdigest()[:20]


def _quat_mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(q, float)); return m.reshape(3, 3)


def _mat_quat(m):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9)); return q


def is_copy(name):
    return bool(name) and (name.endswith(SUFFIX) or name.endswith(OVERLAY_SUFFIX))


def geom_pairs(spec, model):
    """(compiled geom id, spec geom) for every geom; spec body order equals compiled order."""
    pairs = []
    for body in spec.bodies:
        bid = 0 if body is spec.worldbody else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.name)
        geoms = body.geoms
        if bid < 0 or len(geoms) != model.body_geomnum[bid]:
            raise RuntimeError(f'baked visuals: spec and model disagree on the geoms of body {body.name!r}')
        pairs += [(int(model.body_geomadr[bid]) + k, g) for k, g in enumerate(geoms)]
    return pairs


class _Scene:
    """Bake keys and job payloads for one compiled scene (geometry at qpos0)."""

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model); mujoco.mj_kinematics(model, self.d)
        self._tex = {}; self._mesh = {}
        self.free_root = set()
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.free_root.add(int(model.jnt_bodyid[j]))
        self.ceiling_lights = [i for i in range(model.nlight) if (model.light(i).name or '').startswith('v3_ceiling_')]
        self.light = bool(self.ceiling_lights)

    def texture(self, g):
        """(texture id, content digest, texrepeat, texuniform) of the geom's 2D RGB texture, or None."""
        m = self.m; mat = int(m.geom_matid[g])
        if mat < 0:
            return None
        t = int(m.mat_texid[mat, _RGB])
        if t < 0:
            return None
        if m.tex_type[t] != mujoco.mjtTexture.mjTEXTURE_2D:
            return 'unsupported'
        if t not in self._tex:
            a, n = m.tex_adr[t], m.tex_width[t]*m.tex_height[t]*m.tex_nchannel[t]
            self._tex[t] = _digest(m.tex_data[a:a+n], int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_nchannel[t]))
        return t, self._tex[t], tuple(np.round(m.mat_texrepeat[mat], 6)), bool(m.mat_texuniform[mat])

    def texture_png(self, t, path):
        from PIL import Image
        m = self.m; w, h, c = int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_nchannel[t])
        a = m.tex_adr[t]; px = m.tex_data[a:a+w*h*c].reshape(h, w, c)
        Image.fromarray(px[..., :3] if c >= 3 else np.repeat(px, 3, 2)).save(path)

    def mesh_arrays(self, i):
        """Authored-frame vertices (scale applied), faces, file-convention UVs and their face indices."""
        m = self.m
        va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]; fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        R = _quat_mat(m.mesh_quat[i])
        verts = m.mesh_vert[va:va+vn].astype(float) @ R.T + m.mesh_pos[i]
        faces = m.mesh_face[fa:fa+fn].copy()
        ta, tn = m.mesh_texcoordadr[i], m.mesh_texcoordnum[i]
        if ta >= 0 and tn > 0:
            uv = m.mesh_texcoord[ta:ta+tn].astype(float).copy(); uv[:, 1] = 1-uv[:, 1]   # MuJoCo flips v on load
            fuv = m.mesh_facetexcoord[fa:fa+fn].copy()
        else:
            uv = fuv = None
        return verts, faces, uv, fuv

    def mesh_digest(self, i):
        if i not in self._mesh:
            v, f, uv, fuv = self.mesh_arrays(i)
            self._mesh[i] = _digest(np.round(v, 7), f, None if uv is None else np.round(uv, 6), fuv)
        return self._mesh[i]

    def visible(self, g):
        m = self.m
        if m.geom_group[g] not in (1, 2):
            return False
        mat = int(m.geom_matid[g])
        alpha = m.mat_rgba[mat, 3] if mat >= 0 else m.geom_rgba[g, 3]
        return alpha > 0 and m.geom_rgba[g, 3] > 0

    def is_robot(self, g):
        return (self.m.body(int(self.m.geom_bodyid[g])).name or '').startswith('robot_')

    def loose(self, g):
        """Geom on a free-floating object (cup, bowl, pot...)."""
        b = int(self.m.geom_bodyid[g])
        while b > 0:
            if b in self.free_root:
                return True
            b = int(self.m.body_parentid[b])
        return False

    def static(self, g):
        return self.m.body_weldid[self.m.geom_bodyid[g]] == 0

    def occluder(self, g):
        """Descriptor of a geom that shades a house box: geometry only, never colour."""
        m = self.m; t = int(m.geom_type[g])
        mesh = self.mesh_digest(int(m.geom_dataid[g])) if t == _MESH else None
        return (t, tuple(np.round(m.geom_size[g], 5)), tuple(np.round(self.d.geom_xpos[g], 4)),
                tuple(np.round(self.d.geom_xmat[g], 4)), mesh)

    # --- jobs -----------------------------------------------------------------------------------------------
    def mesh_job(self, g):
        m = self.m; i = int(m.geom_dataid[g])
        if m.mesh_facenum[i] == 0:
            return None
        tex = self.texture(g)
        if tex == 'unsupported' or (tex and m.mesh_texcoordnum[i] == 0):
            return None
        subdiv = self.loose(g) and m.mesh_facenum[i] < SUBDIVIDE_MAX_FACES
        key = _digest(BAKE_VERSION, 'mesh', self.mesh_digest(i), tex[1:] if tex else None, subdiv)
        return dict(kind='mesh', key=key, geom=g, mesh=i, texture=tex[0] if tex else None,
                    texrepeat=list(tex[2]) if tex else [1, 1], subdiv=subdiv)

    def box_job(self, g, occluders):
        """AO overlay for a box. Static boxes see every nearby static occluder; moving ones (doors, drawer
        boxes) only the geoms of their own body, in the body frame."""
        m = self.m; half = m.geom_size[g].astype(float)
        if self.static(g):
            lo = self.d.geom_xpos[g] - np.abs(self.d.geom_xmat[g].reshape(3, 3)) @ half - HOUSE_AO_DISTANCE
            hi = self.d.geom_xpos[g] + np.abs(self.d.geom_xmat[g].reshape(3, 3)) @ half + HOUSE_AO_DISTANCE
            near = sorted(o for o, (olo, ohi) in occluders.items()
                          if o != g and np.all(ohi >= lo) and np.all(olo <= hi))
            pos, mat = self.d.geom_xpos[g], self.d.geom_xmat[g]
            frame = 'world'
        else:
            b = int(m.geom_bodyid[g]); a = int(m.body_geomadr[b])
            near = [o for o in range(a, a+m.body_geomnum[b]) if o != g and self.visible(o)
                    and m.geom_type[o] in (_MESH, _BOX)]
            pos, mat = m.geom_pos[g], _quat_mat(m.geom_quat[g]).reshape(9)
            frame = 'body'
        if frame == 'world':
            occ = [self.occluder(o) for o in near]
        else:
            occ = [(int(m.geom_type[o]), tuple(np.round(m.geom_size[o], 5)), tuple(np.round(m.geom_pos[o], 5)),
                    tuple(np.round(m.geom_quat[o], 5)),
                    self.mesh_digest(int(m.geom_dataid[o])) if m.geom_type[o] == _MESH else None) for o in near]
        floor_level = frame == 'world' and (self.d.geom_xpos[g][2] - abs(mat.reshape(3, 3)[2]) @ half) < .02
        key = _digest(BAKE_VERSION, 'box-ao', HOUSE_AO_DISTANCE if frame == 'world' else PART_AO_DISTANCE, OVERLAY_LIFT, tuple(np.round(half, 5)), tuple(np.round(pos, 4)),
                      tuple(np.round(mat, 4)), frame, sorted(occ, key=repr), floor_level)
        return dict(kind='box', key=key, geom=g, near=near, frame=frame, drop_bottom=bool(floor_level))

    def aabbs(self, gids):
        out = {}
        for g in gids:
            R = self.d.geom_xmat[g].reshape(3, 3); c = self.d.geom_xpos[g]
            if self.m.geom_type[g] == _MESH:
                i = int(self.m.geom_dataid[g]); va, vn = self.m.mesh_vertadr[i], self.m.mesh_vertnum[i]
                pts = self.m.mesh_vert[va:va+vn] @ R.T + c
                out[g] = (pts.min(0), pts.max(0))
            else:
                ext = np.abs(R) @ np.maximum(self.m.geom_size[g], 0) if self.m.geom_type[g] == _BOX \
                    else np.full(3, float(np.max(self.m.geom_rbound[g])))
                out[g] = (c - ext, c + ext)
        return out

    def light_setup(self):
        """Ceiling lights and ceiling rectangles of a v3 scene, in the world frame."""
        m, d = self.m, self.d
        mujoco.mj_camlight(m, d)          # mj_kinematics leaves light_xpos at zero
        lights = [dict(name=m.light(i).name, pos=list(map(float, d.light_xpos[i]))) for i in self.ceiling_lights]
        ceiling = []
        for g in range(m.ngeom):
            if (m.geom(g).name or '').startswith('v3_ceiling_') and m.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_PLANE):
                (x, y, z), (hx, hy) = d.geom_xpos[g], m.geom_size[g][:2]
                ceiling.append([float(x-hx), float(y-hy), float(x+hx), float(y+hy), float(z)])
        return lights, ceiling

    def jobs(self):
        m = self.m
        cand = [g for g in range(m.ngeom) if self.visible(g) and not is_copy(m.geom(g).name)
                and not (m.geom(g).name or '').startswith(CONTACT_SHADOW)]
        occl = [g for g in cand if not self.is_robot(g) and not self.loose(g)
                and m.geom_type[g] in (_MESH, _BOX, int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE))]
        boxes = self.aabbs(occl)
        out = []
        for g in cand:
            t = int(m.geom_type[g])
            job = self.mesh_job(g) if t == _MESH else self.box_job(g, boxes) if t == _BOX else None
            if job:
                out.append(job)
        if self.light:
            # one light bake per scene: every static house box, keyed by the whole scene's static geometry + lights
            self.light_occluders = [g for g in occl if self.static(g)]
            lights, ceiling = self.light_setup()
            scene_key = _digest(LIGHT_BAKE_VERSION, sorted(LIGHT.items()), lights, ceiling,
                                sorted((self.occluder(g) for g in self.light_occluders), key=repr))
            self.light_key = scene_key
            for j in out:
                g = j['geom']
                if j['kind'] == 'box' and j['frame'] == 'world' and not any(
                        k in (m.geom(g).name or '') + '|' + (m.body(int(m.geom_bodyid[g])).name or '')
                        for k in ('win_glass', 'curtain')):   # glass/curtains stay AO (trial: lit looked grey)
                    # drop the face that points down in the WORLD (the AO path drops local -z, which on a rotated
                    # wall is one of its two big faces: that side then had no overlay and stayed white)
                    R = self.d.geom_xmat[g].reshape(3, 3); drop = None
                    if j['drop_bottom']:
                        ax = int(np.argmax(np.abs(R[2]))); drop = [ax, -1 if R[2, ax] > 0 else 1]
                    j['drop_face'] = drop
                    j['key'] = _digest(LIGHT_BAKE_VERSION, 'box-light', scene_key, tuple(np.round(m.geom_size[g], 5)),
                                       tuple(np.round(self.d.geom_xpos[g], 4)), tuple(np.round(R.ravel(), 4)), drop)
                    j['light'] = True
        return out


def _has(cache, key):
    return (cache/f'{key}.obj').exists() and (cache/f'{key}.png').exists()


_COLLECTOR = None


@contextmanager
def collecting(callback):
    """While active, scene builds call ``callback(spec, model, scene)`` instead of applying bakes."""
    global _COLLECTOR
    previous, _COLLECTOR = _COLLECTOR, callback
    try:
        yield
    finally:
        _COLLECTOR = previous


MATERIAL_LIMIT = 990   # MuJoCo's renderer allows at most 999 materials when the scene has a skybox
ATLAS_SIZE = 4096
ATLAS_PAD = 4


def _read_obj(path):
    """Vertices, UVs, and triangulated faces with their UV indices from a Blender-exported OBJ."""
    V, T, F, FT = [], [], [], []
    for line in open(path):
        if line.startswith('v '):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('vt '):
            T.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('f '):
            idx = [w.split('/') for w in line.split()[1:]]
            vs = [int(i[0])-1 for i in idx]; ts = [int(i[1])-1 for i in idx]
            for k in range(1, len(vs)-1):
                F.append([vs[0], vs[k], vs[k+1]]); FT.append([ts[0], ts[k], ts[k+1]])
    return np.array(V, float), np.array(T, float), np.array(F, int), np.array(FT, int)


def _pack(images):
    """Shelf-pack RGBA tiles (edge-padded) into ATLAS_SIZE-wide atlases. Returns [(atlas, {key: (x, y, w, h)})]."""
    atlases, cur, place, x, y, shelf = [], [], {}, 0, 0, 0
    for key, img in sorted(images.items(), key=lambda kv: (-kv[1].shape[0], kv[0])):
        h, w = img.shape[:2]; H, W = h+2*ATLAS_PAD, w+2*ATLAS_PAD
        if x + W > ATLAS_SIZE:
            x, y, shelf = 0, y+shelf, 0
        if y + H > ATLAS_SIZE:
            atlases.append((cur, place)); cur, place, x, y, shelf = [], {}, 0, 0, 0
        cur.append((key, img, x, y)); place[key] = (x+ATLAS_PAD, y+ATLAS_PAD, w, h)
        x += W; shelf = max(shelf, H)
    if cur:
        atlases.append((cur, place))
    out = []
    for tiles, place in atlases:
        height = max(ty+img.shape[0]+2*ATLAS_PAD for _, img, _, ty in tiles)
        atlas = np.zeros((height, ATLAS_SIZE, 4), np.uint8)
        for _, img, tx, ty in tiles:
            atlas[ty:ty+img.shape[0]+2*ATLAS_PAD, tx:tx+img.shape[1]+2*ATLAS_PAD] = \
                np.pad(img, ((ATLAS_PAD, ATLAS_PAD), (ATLAS_PAD, ATLAS_PAD), (0, 0)), mode='edge')
        out.append((atlas, place))
    return out


def apply_baked_visuals(spec, model, cache=None):
    """Swap in cached bakes for one scene spec (robot already attached). Returns a report dict.

    ``model`` must be ``spec.compile()`` of the current spec. The caller recompiles when anything changed.
    Mesh copies share one material per (bake, original material); all box overlays of the scene share one
    texture atlas and material, so the scene stays under the renderer's material limit.
    """
    if _COLLECTOR is not None:
        _COLLECTOR(spec, model, _Scene(model))
        return dict(mode='collect', applied=0)
    if not enabled():
        return dict(mode='plain', applied=0)
    cache = Path(cache or cache_dir())
    if not cache.is_dir():
        warnings.warn(f'Baked visuals: no cache at {cache}; plain look (set CES_VISUALS=plain to silence)',
                      RuntimeWarning, stacklevel=2)
        return dict(mode='baked', cache=str(cache), applied=0, missing='no cache')
    from PIL import Image
    scene = _Scene(model); jobs = scene.jobs()
    pairs = dict(geom_pairs(spec, model))
    on_demand = None
    if bake_missing_enabled() and any(not _has(cache, j['key']) for j in jobs):
        # a house the cache has not seen (new datagen scene): bake it now with Blender, once
        from cross_episode_sim.visuals.bake_jobs import bake_missing
        on_demand = bake_missing(scene, model, cache, jobs)
    found = [j for j in jobs if _has(cache, j['key'])]
    missing = {'mesh': 0, 'box': 0}
    for j in jobs:
        if not _has(cache, j['key']):
            missing[j['kind']] += 1
    applied = {'mesh': 0, 'box': 0}; skipped = 0

    def base_name(g):
        return model.geom(g).name or f'{model.body(int(model.geom_bodyid[g])).name}#{g - model.body_geomadr[model.geom_bodyid[g]]}'

    # box overlays: one atlas (rarely two) for the whole scene
    boxes = [j for j in found if j['kind'] == 'box']
    images = {j['key']: np.asarray(Image.open(cache/f'{j["key"]}.png').convert('RGBA')) for j in boxes}
    # contact-shadow decals (one material each) are added after the bakes: keep room for them (2026-12-23: a
    # furnished 5-room house went to 1079 materials and the renderer refused it)
    shadows = len(_shadow_parts(model, scene)) if scene.light else 0
    budget = MATERIAL_LIMIT - len(spec.materials) - shadows
    atlases = _pack(images) if images else []
    if len(atlases) > budget:
        atlases = []; skipped += len(boxes)
    where = {}
    for a, (atlas, place) in enumerate(atlases):
        name = f'bk_ao_atlas{a}'
        tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=atlas.shape[1],
                               height=atlas.shape[0], nchannel=4)
        tex.data = atlas.tobytes()
        mt = spec.add_material(name=name, rgba=[1, 1, 1, OVERLAY_ALPHA], specular=0, shininess=0, reflectance=0)
        mt.textures[_RGB] = name
        for key, rect in place.items():
            where[key] = (name, rect, atlas.shape)
    budget -= len(atlases)
    meshes = set()
    for j in boxes:
        if j['key'] not in where:
            continue
        g = j['geom']; mat_name, (x, y, w, h), (H, W, _) = where[j['key']]
        mname = f'box__bk_{j["key"]}'
        if mname not in meshes:
            V, T, F, FT = _read_obj(cache/f'{j["key"]}.obj')
            uv = np.c_[(x + T[:, 0]*w)/W, (y + (1-T[:, 1])*h)/H]   # OBJ v points up; MuJoCo rows go down
            spec.add_mesh(name=mname, uservert=V.ravel().tolist(), userface=F.ravel().tolist(),
                          usertexcoord=uv.ravel().tolist(), userfacetexcoord=FT.ravel().tolist(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            meshes.add(mname)
        pairs[g].parent.add_geom(name=base_name(g)+OVERLAY_SUFFIX, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                                 material=mat_name, pos=model.geom_pos[g], quat=model.geom_quat[g],
                                 group=int(model.geom_group[g]), contype=0, conaffinity=0, mass=0, density=0)
        applied['box'] += 1
    # mesh copies: shared material per (bake, original material)
    materials = {}
    # largest parts first: if the material limit is reached, what stays unbaked is small decor, not furniture
    for j in sorted((j for j in found if j['kind'] == 'mesh'), key=lambda j: -float(model.geom_rbound[j['geom']])):
        g = j['geom']; sg = pairs[g]; mat = int(model.geom_matid[g]); key = j['key']
        mkey = (key, mat)
        if mkey not in materials:
            if budget <= 0:
                skipped += 1
                continue
            mname = f'{model.mesh(j["mesh"]).name}__bk_{key}'
            if mname not in meshes:
                # shell inertia: the geoms are massless either way, and shell never rejects thin parts
                spec.add_mesh(name=mname, file=str((cache/f'{key}.obj').resolve()),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                spec.add_texture(name=mname, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str((cache/f'{key}.png').resolve()))
                meshes.add(mname)
            mt = spec.add_material(name=f'bkm_{key}_{mat}')
            if mat >= 0:
                mt.rgba = model.mat_rgba[mat]; mt.specular = model.mat_specular[mat]; mt.shininess = model.mat_shininess[mat]
                mt.reflectance = model.mat_reflectance[mat]; mt.emission = model.mat_emission[mat]
            mt.textures[_RGB] = mname
            materials[mkey] = (mname, mt.name); budget -= 1
        mname, mtname = materials[mkey]
        # authored pose in the body frame: compiled pose composed with the inverse mesh offset
        Rc = _quat_mat(model.geom_quat[g]); Rm = _quat_mat(model.mesh_quat[j['mesh']])
        R = Rc @ Rm.T; p = model.geom_pos[g] - R @ model.mesh_pos[j['mesh']]
        sg.parent.add_geom(name=base_name(g)+SUFFIX, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, material=mtname,
                           pos=p, quat=_mat_quat(R), group=int(model.geom_group[g]), contype=0, conaffinity=0,
                           mass=0, density=0, rgba=model.geom_rgba[g])
        sg.group = 3
        applied['mesh'] += 1
    light = None
    if scene.light and any(j.get('light') and j['key'] in where for j in boxes):
        light = _apply_light_look(spec, model, scene)
    if skipped:
        warnings.warn(f'Baked visuals: {skipped} bakes skipped to stay under {MATERIAL_LIMIT} materials',
                      RuntimeWarning, stacklevel=2)
    return dict(mode='baked', cache=str(cache), applied=sum(applied.values()), applied_by_kind=applied,
                missing=sum(missing.values()), missing_by_kind=missing, skipped_material_limit=skipped, baked_now=on_demand,
                materials_added=len(materials)+len(atlases), light_bake=light)


def _contact_shadow(tris, cell=.01, pad=.18, h0=.18, a0=.9):
    """Soft contact shadow modelled from an object's own geometry (user 2026-12-21: rectangles look fake).

    tris: (n, 3, 3) world triangles of the object's visible meshes. Every floor cell gets the height of the lowest
    surface above it (top-down raster); occlusion falls off with that height (legs on the floor: dark spots; a
    shelf 10 cm up: a soft shadow; parts higher than ~0.6 m: none), then two blurs give the penumbra.
    Returns (RGBA image, centre xy, half size xy) of a decal in world axes, or None.
    """
    import cv2
    tris = tris[tris[..., 2].min(1) < .6]
    if not len(tris):
        return None
    lo = tris[..., :2].reshape(-1, 2).min(0) - pad; hi = tris[..., :2].reshape(-1, 2).max(0) + pad
    cell = max(cell, float(np.max(hi - lo)) / 512)
    w, h = (np.ceil((hi - lo) / cell)).astype(int)
    height = np.full((h, w), np.inf, np.float32)
    zmin = tris[..., 2].min(1)
    for t in np.argsort(-zmin):                      # high first; lower surfaces overwrite
        px = np.round((tris[t, :, :2] - lo) / cell).astype(np.int32)
        cv2.fillConvexPoly(height, px, float(max(zmin[t], 0.0)))
    occ = np.where(np.isfinite(height), a0 * np.exp(-np.minimum(height, 10) / h0), 0).astype(np.float32)
    # penumbra: contact shadows spill a few cm past the base (first check: a lamp base hid its whole shadow)
    s1, s2 = .03 / cell, .10 / cell
    occ = .5 * cv2.GaussianBlur(occ, (0, 0), s1) + .5 * cv2.GaussianBlur(occ, (0, 0), s2)
    img = np.zeros((h, w, 4), np.uint8); img[..., 3] = np.clip(occ * 255, 0, 255).astype(np.uint8)
    return img[::-1], (lo + hi) / 2, (hi - lo) / 2   # image row 0 = +y edge


def _shadow_parts(model, scene):
    """Triangles of each floor-standing piece that gets a contact-shadow decal, keyed by its top body name."""
    m, d = model, scene.d

    def top(b):
        while m.body_parentid[b] != 0:
            b = int(m.body_parentid[b])
        return b
    tris = {}
    for g in range(m.ngeom):
        # visible geoms only (hidden originals under a reskin used to stretch and shift the shadow)
        if not scene.visible(g) or m.geom_type[g] != _MESH or not scene.static(g) or is_copy(m.geom(g).name):
            continue
        n = m.body(top(int(m.geom_bodyid[g]))).name or ''
        if not n.startswith(('v3_', 'wp_')) or n.startswith(('v3_art', 'v3_skirt', 'v3_win', 'v3_curtain', 'v3_dressing',
                                                             'v3_ceiling', 'v3_fixture', 'v3_rug')):
            continue
        i = int(m.geom_dataid[g]); va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
        v = m.mesh_vert[va:va+vn] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i]+m.mesh_facenum[i]]
        tris.setdefault(n, []).append(v[f])
    return {n: p for n, p in tris.items() if np.concatenate(p)[..., 2].min() <= .02}


def _apply_light_look(spec, model, scene):
    """Live lights matched to the light bake, and soft contact shadows under floor-standing furniture."""
    for light in spec.lights:
        if light.name == 'v3_key':
            light.ambient = np.asarray(light.ambient)/max(np.max(light.ambient), 1e-6)*LIGHT_AMBIENT
        elif light.name.startswith('v3_ceiling_'):
            light.diffuse = np.asarray(light.diffuse)/max(np.max(light.diffuse), 1e-6)*LIGHT_CEILING
    for mt in spec.materials:
        if mt.reflectance < .2:
            mt.reflectance = 0
    if any(mt.name.startswith(CONTACT_SHADOW) for mt in spec.materials):
        return dict(decals=0)
    tris = _shadow_parts(model, scene)
    k = 0
    for n, parts in tris.items():
        if len(spec.materials) >= MATERIAL_LIMIT:   # never past the renderer's limit, whatever else was added
            warnings.warn('Baked visuals: contact shadows stopped at the material limit', RuntimeWarning, stacklevel=2)
            break
        shadow = _contact_shadow(np.concatenate(parts))   # floor-standing pieces only (see _shadow_parts)
        if shadow is None:
            continue
        img, c, half = shadow
        name = f'{CONTACT_SHADOW}_{k}'
        tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0],
                               nchannel=4)
        tex.data = img.tobytes()
        mt = spec.add_material(name=name, rgba=[1, 1, 1, OVERLAY_ALPHA], specular=0, shininess=0, reflectance=0)
        mt.textures[_RGB] = name
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[half[0], half[1], .0003],
                                pos=[c[0], c[1], .0012], material=name, contype=0, conaffinity=0, group=1,
                                mass=0, density=0)
        k += 1
    return dict(decals=k, ambient=LIGHT_AMBIENT, ceiling=LIGHT_CEILING)


def sync_baked_colors(model):
    """Give every baked mesh copy its original's current colour (call after editing originals' rgba).

    Copies of geoms that share an original material also share a baked material, so a material colour
    follows the original material. Overlays of a hidden box (alpha 0) are hidden too.
    """
    for g in range(model.ngeom):
        name = model.geom(g).name
        if not is_copy(name):
            continue
        overlay = name.endswith(OVERLAY_SUFFIX)
        base = name[:-len(OVERLAY_SUFFIX if overlay else SUFFIX)]
        if '#' in base and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, base) < 0:
            body, k = base.rsplit('#', 1)
            o = int(model.body_geomadr[model.body(body).id]) + int(k)
        else:
            o = model.geom(base).id
        mo, mc = int(model.geom_matid[o]), int(model.geom_matid[g])
        if overlay:
            hidden = model.geom_rgba[o, 3] == 0 or (mo >= 0 and model.mat_rgba[mo, 3] == 0)
            model.geom_rgba[g] = [1, 1, 1, 0] if hidden else [.5, .5, .5, 1]
            continue
        model.geom_rgba[g] = model.geom_rgba[o]
        if mo >= 0 and mc >= 0:
            model.mat_rgba[mc] = model.mat_rgba[mo]
