"""Orthographic-like photos of each side of an approved boxed-food model, for a cube texture on our snack box."""
import sys, os, numpy as np, cv2, mujoco as mj
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_episode_sim.paths import OBJECT_LOOKS_DIR, robocasa_dir_or_default  # noqa: E402
RC = str(robocasa_dir_or_default()/'models/assets/objects/objaverse/boxed_food')
OUT = str(OBJECT_LOOKS_DIR/'box_faces')
WORLD = '<mujoco><visual><headlight ambient="0.75 0.75 0.75" diffuse="0.3 0.3 0.3" specular="0 0 0"/><global offwidth="800" offheight="800"/></visual><worldbody/></mujoco>'
TARGET = np.array([.027, .0378, .0432])   # snack box half sizes (x thin, z tall)
for name in sys.argv[1:]:
    w = mj.MjSpec.from_string(WORLD); o = mj.MjSpec.from_file(f'{RC}/{name}/model.xml')
    w.attach(o, prefix='o_', frame=w.worldbody.add_frame(pos=[0, 0, 0]))
    m = w.compile(); d = mj.MjData(m); mj.mj_forward(m, d)
    vis = [g for g in range(m.ngeom) if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]
    for g in range(m.ngeom):
        if g not in vis: m.geom_rgba[g][3] = 0; m.geom_matid[g] = -1
    P = np.concatenate([m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g in vis])
    lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; half = (hi - lo) / 2
    perm = np.argsort(half)[np.argsort(np.argsort(TARGET))]   # target axis i <- source axis perm[i] (match by size order)
    os.makedirs(f'{OUT}/{name}', exist_ok=True)
    # MuJoCo cube faces: right +X, left -X, up +Y, down -Y, front +Z, back -Z (geom frame)
    for face, (ax, sgn) in dict(right=(0, 1), left=(0, -1), up=(1, 1), down=(1, -1), front=(2, 1), back=(2, -1)).items():
        sa = perm[ax]; v = np.zeros(3); v[sa] = sgn            # look at the source face from outside
        cam = mj.MjvCamera(); cam.lookat[:] = c; cam.distance = 6.0
        cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0]))) if abs(v[2]) < .5 else 0.0
        cam.elevation = -90.0 if v[2] > .5 else (90.0 if v[2] < -.5 else 0.0)
        others = [i for i in range(3) if i != sa]; ext = max(half[others]) * 1.02
        m.vis.global_.fovy = float(np.degrees(2 * np.arctan(ext / 6.0)))
        with mj.Renderer(m, 512, 512) as r:
            r.update_scene(d, cam); img = r.render()[..., ::-1]
        # crop to the face (square render covers the larger side)
        ys, xs = np.nonzero(img.max(2) > 8)      # crop to the box (background is black)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        cv2.imwrite(f'{OUT}/{name}/{face}.png', cv2.resize(img, (512, 512)))
    print(name, 'faces from source extents', np.round(half * 200, 1).tolist(), 'cm', flush=True)
