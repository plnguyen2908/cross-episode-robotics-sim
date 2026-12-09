"""Baked visuals (cross_episode_sim/visuals/baked.py): visual-only, physics unchanged, cache keyed by content."""
import mujoco
import numpy as np
import pytest
from PIL import Image

from cross_episode_sim.visuals import baked


def _spec():
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_BOX, size=[2, 2, .05], pos=[0, 0, -.05], group=1)
    spec.worldbody.add_geom(name='wall', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.05, 2, 1], pos=[2, 0, 1], group=1)
    verts = [[0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, 0, .1]]
    spec.add_mesh(name='tet', uservert=np.ravel(verts).tolist(), userface=[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    cup = spec.worldbody.add_body(name='cup', pos=[0, 0, .3]); cup.add_freejoint()
    cup.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='tet', group=2, rgba=[1, 0, 0, 1])   # unnamed visual
    cup.add_geom(name='cup_col', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.04, .04, .04], group=3)
    door = spec.worldbody.add_body(name='door', pos=[1, 1, .5])
    door.add_joint(name='hinge', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    door.add_geom(name='panel', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.3, .02, .4], group=1)
    return spec


def _fill_cache(model, cache):
    """Stand-in for Blender: each job's original mesh (or a cube overlay) and a 2x2 texture."""
    scene = baked._Scene(model); jobs = scene.jobs()
    for job in jobs:
        if job['kind'] == 'mesh':
            v, f, _, _ = scene.mesh_arrays(job['mesh'])
        else:
            h = model.geom_size[job['geom']] + baked.OVERLAY_OFFSET
            v = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
            f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        lines = [f'v {a} {b} {c}' for a, b, c in v] + ['vt 0 0', 'vt 1 0', 'vt 0 1']
        lines += [f'f {a+1}/1 {b+1}/2 {c+1}/3' for a, b, c in f]
        (cache/f'{job["key"]}.obj').write_text('\n'.join(lines)+'\n')
        mode = 'RGBA' if job['kind'] == 'box' else 'RGB'
        Image.new(mode, (2, 2)).save(cache/f'{job["key"]}.png')
    return jobs


def _build(cache, monkeypatch, mode='baked'):
    monkeypatch.setenv('CES_VISUALS', mode)
    spec = _spec(); model = spec.compile()
    report = baked.apply_baked_visuals(spec, model, cache)
    return model, spec.compile() if report['applied'] else model, report


def test_jobs_cover_meshes_and_boxes_but_not_hidden_geoms():
    model = _spec().compile()
    kinds = sorted((model.geom(j['geom']).name or 'cup-mesh', j['kind']) for j in baked._Scene(model).jobs())
    assert kinds == [('cup-mesh', 'mesh'), ('floor', 'box'), ('panel', 'box'), ('wall', 'box')]


def test_keys_do_not_depend_on_colour_or_names():
    a = _spec(); b = _spec()
    b.geom('wall').rgba = [0, 1, 0, 1]; b.geom('floor').name = 'renamed'
    ka = sorted(j['key'] for j in baked._Scene(a.compile()).jobs())
    kb = sorted(j['key'] for j in baked._Scene(b.compile()).jobs())
    assert ka == kb


def test_physics_is_bit_identical(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    plain, model, report = _build(tmp_path, monkeypatch)
    assert report['applied'] == 4 and report['missing'] == 0
    assert np.array_equal(plain.body_mass, model.body_mass) and np.array_equal(plain.body_inertia, model.body_inertia)
    for g in range(plain.ngeom):      # originals keep their body ordinal and every physical setting
        b = int(plain.geom_bodyid[g]); k = g - plain.body_geomadr[b]
        n = model.body_geomadr[b] + k
        assert model.geom_type[n] == plain.geom_type[g] and np.array_equal(model.geom_size[n], plain.geom_size[g])
        assert model.geom_contype[n] == plain.geom_contype[g] and model.geom_conaffinity[n] == plain.geom_conaffinity[g]
    added = [g for g in range(model.ngeom) if baked.is_copy(model.geom(g).name)]
    assert len(added) == 4 and not any(model.geom_contype[g] or model.geom_conaffinity[g] for g in added)
    d0, d1 = mujoco.MjData(plain), mujoco.MjData(model)
    for _ in range(300):
        mujoco.mj_step(plain, d0); mujoco.mj_step(model, d1)
    assert np.array_equal(d0.qpos, d1.qpos)


def test_mesh_original_hidden_box_original_kept(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    _, model, _ = _build(tmp_path, monkeypatch)
    cup_mesh = model.body_geomadr[model.body('cup').id]
    assert model.geom_group[cup_mesh] == 3
    assert model.geom_group[model.geom('cup#0'+baked.SUFFIX).id] == 2
    assert model.geom_group[model.geom('wall').id] == 1
    ov = model.geom('wall'+baked.OVERLAY_SUFFIX).id
    assert model.tex_nchannel[model.mat_texid[model.geom_matid[ov], int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]] == 4
    assert model.mat_rgba[model.geom_matid[ov], 3] < .995    # MuJoCo blends only below ~0.995


def test_sync_colours_and_hidden_overlay(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    _, model, _ = _build(tmp_path, monkeypatch)
    cup_mesh = model.body_geomadr[model.body('cup').id]
    model.geom_rgba[cup_mesh] = [0, 0, 1, 1]; model.geom_rgba[model.geom('panel').id, 3] = 0
    baked.sync_baked_colors(model)
    assert np.array_equal(model.geom_rgba[model.geom('cup#0'+baked.SUFFIX).id], [0, 0, 1, 1])
    assert model.geom_rgba[model.geom('panel'+baked.OVERLAY_SUFFIX).id, 3] == 0
    assert model.geom_rgba[model.geom('wall'+baked.OVERLAY_SUFFIX).id, 3] == 1


def test_plain_mode_and_missing_cache(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    plain, model, report = _build(tmp_path, monkeypatch, mode='plain')
    assert report == dict(mode='plain', applied=0) and model.ngeom == plain.ngeom
    monkeypatch.setenv('CES_VISUALS', 'baked')
    spec = _spec(); m = spec.compile()
    with pytest.warns(RuntimeWarning, match='no cache'):
        assert baked.apply_baked_visuals(spec, m, tmp_path/'absent')['applied'] == 0


def test_saved_scene_maps_skip_baked_copies(tmp_path, monkeypatch):
    from cross_episode_sim.evaluation.articulated_scene import _element_maps
    _fill_cache(_spec().compile(), tmp_path)
    plain, model, _ = _build(tmp_path, monkeypatch)
    maps = _element_maps(model, plain)      # a saved model with copies -> a plain rebuild
    assert len(maps['geom']) == plain.ngeom
    assert sorted(maps['geom'].values()) == list(range(plain.ngeom))


def test_overlays_share_one_atlas_material(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    plain, model, report = _build(tmp_path, monkeypatch)
    overlays = [g for g in range(model.ngeom) if model.geom(g).name.endswith(baked.OVERLAY_SUFFIX)]
    assert len(overlays) == 3 and len({int(model.geom_matid[g]) for g in overlays}) == 1
    assert model.nmat - plain.nmat == report['materials_added'] == 2     # one atlas + one mesh-copy material


def test_material_limit_is_respected(tmp_path, monkeypatch):
    _fill_cache(_spec().compile(), tmp_path)
    monkeypatch.setattr(baked, 'MATERIAL_LIMIT', 1)      # room for the atlas only
    with pytest.warns(RuntimeWarning, match='skipped'):
        _, model, report = _build(tmp_path, monkeypatch)
    assert report['applied_by_kind'] == {'mesh': 0, 'box': 3} and report['skipped_material_limit'] == 1


def test_missing_bakes_are_baked_on_demand(tmp_path, monkeypatch):
    calls = []
    from cross_episode_sim.visuals import bake_jobs

    def fake_bake(scene, model, cache, jobs):
        calls.append(len(jobs)); _fill_cache(model, cache); return dict(baked_now=len(jobs))
    monkeypatch.setattr(bake_jobs, 'bake_missing', fake_bake)
    _, model, report = _build(tmp_path, monkeypatch)
    assert calls == [4] and report['applied'] == 4 and report['missing'] == 0
    monkeypatch.setenv('CES_BAKE_MISSING', '0')
    spec = _spec(); m = spec.compile()
    (tmp_path/'other').mkdir()
    assert baked.apply_baked_visuals(spec, m, tmp_path/'other')['missing'] == 4 and calls == [4]
