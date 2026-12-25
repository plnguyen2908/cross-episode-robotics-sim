"""PRIVATE test scoring (simulator truth; never a skill input): set-table items' support and uprightness at a stage end."""
import sys
from pathlib import Path
from cross_episode_sim.runtime.episode import load_checkpoint
m, d = load_checkpoint(Path(sys.argv[1]))
need = sys.argv[2] if len(sys.argv) > 2 else None
bad = False
out = []
import os
for n in os.environ.get('TRUTH_OBJS', 'bowl_01 bowl_02 cup_01').split():
    b = m.body(n + '_test_object_main').id; up = float(d.xmat[b].reshape(3, 3)[2, 2])
    sup = sorted({m.body(m.body_rootid[m.geom_bodyid[g2]]).name.replace('_main', '') for c in d.contact[:d.ncon]
                  for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)) if m.body_rootid[m.geom_bodyid[g1]] == b})
    on_table = any('dining_table' in s for s in sup)
    out.append(f"{n}:{'TABLE' if on_table else ','.join(sup) or 'none'}{'' if up > .9 else '(TIPPED)'}")
    if need == n and not (on_table and up > .9):
        bad = True
print('TRUTH', ' '.join(out), 'FAIL' if bad else '')
sys.exit(1 if bad else 0)
