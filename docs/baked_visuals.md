# Blender-baked visuals

User decision, December 8–9, 2026: make the Blender-baked look official in the
shared scene builder, so datagen, evaluation and every evaluated method see the
same scene, and re-render the v4 videos in place with it (approved December 9;
physics, actions, labels and `model.mjb` unchanged).

## What changes on screen

* **Meshes** (robot links and gripper, cups, bowls, pots, cabinets, appliances):
  smooth shading (normals smoothed by angle; one subdivision level for small loose
  objects) and baked ambient occlusion: darker creases, bowl interiors and panel
  grooves. The original texture is multiplied into the bake.
* **Boxes** (walls, floors, counters, cabinet carcasses, drawer boxes, room doors,
  dining table and chairs): the original box and its tiled texture stay untouched
  and sharp. A black overlay 1.5 mm outside each face carries the occlusion in its
  alpha channel (corners, wall under upper cabinets, floor along walls). Static
  boxes are shaded by every static geom within 0.45 m; moving boxes only by their
  own body.

Rendering cost rises slightly: on one episode per v4 house and split (18), a
640×480 frame went from 1.1–1.8 ms to 1.6–3.3 ms (typically +0.8 ms).

## What never changes

Physics. `apply_baked_visuals` hides an original **mesh** geom by moving it to
group 3 (not drawn by onboard cameras) and appends a massless (`mass=0`,
`density=0`), non-colliding copy; boxes keep their geom and get an appended
overlay. Original geoms keep their per-body ordinals, so saved-model mapping
(`evaluation/articulated_scene._element_maps`) is unaffected and skips copies.
`dof_length` and `stat.meansize`, which the compiler derives from all geoms, are
restored from the pre-bake compile. `scripts/check_baked_visuals.py` verifies
identical physical parameters and bit-identical `qpos` over 500 steps.

Copies follow their originals' colours through `sync_baked_colors(model)`
(called by `load_saved_scene` after colours are copied and knobs painted). Call it
after changing `geom_rgba`/`mat_rgba` of originals at run time. Code that hides a
geom by mesh name still works: a copy's mesh name is `<original mesh>__bk_<key>`.

## Cache

Content-addressed, machine-independent: keys hash compiled vertices, faces, UVs,
texture pixels, bake parameters and (for static boxes) the geometry of nearby
occluders, never file paths or colours. Per-episode colour variation needs no
extra bakes.

* Location: `CES_BAKED_DIR`, default `<data>/baked_visuals` (`CES_DATA_DIR`).
* `CES_VISUALS=plain` turns the feature off. With no cache directory the scene
  builds plain with one warning. Geoms without a cached bake stay plain; the
  build report (`make_house(...)[2]['baked_visuals']`) counts applied/missing.
* Fill it with Blender 4.2 (`bpy`):

```bash
MUJOCO_GL=egl .venv-sift/bin/python scripts/bake_visuals.py \
    --dataset runs/all_open_fixed_v4 --gpus 5,6,7 [--cache DIR]
# or specific episodes: --episodes runs/.../set_table_000071
```

Phase 1 rebuilds each episode's scene the way evaluation does and writes jobs
for missing keys; phase 2 runs `scripts/blender/bake_meshes.py` and
`scripts/blender/bake_overlays.py` (`CES_BLENDER_PYTHON` selects the Python
with `bpy`). Re-running only bakes what is missing.

New scenes bake themselves: when a scene loads with bakes missing from the cache,
`apply_baked_visuals` runs Blender on them once (`visuals/bake_jobs.bake_missing`,
one worker, a file lock keeps parallel datagen workers from baking the same house
twice). A whole house from an empty cache took 2.5 minutes; with the robot,
objects and fixtures cached, a new house needs only its own surfaces. It needs a
Python with `bpy` (`CES_BLENDER_PYTHON`); without one, or with
`CES_BAKE_MISSING=0`, missing parts stay plain with a warning.

## Offline renders of saved episodes

`visuals/saved.saved_layout_model(episode)` rebuilds a saved episode with bakes
and exactly the saved model's joints, actuators and addresses (fixture joints the
saved model froze stay frozen; all stove knobs stay), so recorded qpos, ctrl and
`initial_state.npz` index it as they index `model.mjb`. With `CES_VISUALS=plain`
it renders pixel-identical to `model.mjb` and steps bit-identically. Used by
`scripts/rerender_onboard_videos.py` and `scripts/record_wrist_memory.py`
(both `--visuals baked` by default; `--visuals plain` reproduces the old look).
The re-render refuses an episode whose bakes are not all cached.

## Distribution

`eval/baked_visuals.tar.zst` on the Hugging Face dataset holds the cache for every
v4 scene (both layouts). `scripts/prepare_eval_data.py` unpacks it into
`<root>/baked_visuals` and links `<repo>/data/baked_visuals` to it, so the
evaluation finds it without settings.

## Checking

```bash
CES_BAKED_DIR=... MUJOCO_GL=egl .venv-sift/bin/python scripts/check_baked_visuals.py \
    runs/all_open_fixed_v4/fine_tuning/batches/round_continuous/set_table_000071 \
    --out check.mp4 --segments 2-24,40-73
```

Prints `PHYSICS IDENTICAL` and the render speed, and writes a plain-vs-baked
video of both onboard cameras.

## Known limits

* Cylinders, capsules and spheres (handles, knobs' caps) are not baked.
* Meshes are shaded only by themselves, not by the house.
* Transparent materials are skipped only when fully transparent; glass keeps its
  alpha through the copied material.
* All box overlays of a scene share one 4096-wide texture atlas and one
  material; mesh copies share one material per (bake, original material).
  MuJoCo's renderer allows at most 999 materials with a skybox, and v4 scenes
  already use about 630, so `apply_baked_visuals` stops adding mesh bakes at 990
  materials and reports `skipped_material_limit` (4 meshes in the largest
  dev_new_map house).
* Saved models from scenes built with bakes contain the baked meshes and
  textures (about 1–2 MB of overlay atlas plus the mesh textures).

## v4 status (December 9, 2026)

`scripts/bake_visuals.py --dataset runs/all_open_fixed_v4` baked all 850
episodes (10 houses), for the evaluation layout and the saved layout: 3,437
bakes, 0 failures. The first pass (evaluation layout) took 145 meshes and
2,361 box overlays, 133 MB,
about 25 minutes on 4 GPUs. Scanning the episodes took 13.5 minutes and
the bakes 11.6 minutes. On one episode per house and split (18), checks reported
identical physics, bit-identical qpos over 500 steps and no missing bakes.
