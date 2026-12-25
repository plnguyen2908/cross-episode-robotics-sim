"""PRIVATE scoring only (simulator truth, never a skill input): the project's composite scorer on a stage's end state.

usage: score_stage.py STAGE_DIR EPISODE_DIR
"""
import json
import sys
from pathlib import Path

from cross_episode_sim.evaluation.composite_goals import CompositeEvaluator
from cross_episode_sim.finetuning.replay_scoring import CompositeReplayScorer
from cross_episode_sim.runtime.episode import load_checkpoint

episode = Path(sys.argv[2])
m, d = load_checkpoint(Path(sys.argv[1]))
scorer = CompositeReplayScorer(m, d, episode)


def below(body, top):
    while body > 0:
        if body == top:
            return True
        body = m.body_parentid[body]
    return False


wrists = [m.joint(f'robot_0/joint6_{s}').bodyid[0] for s in 'LR']
scorer.gripper = {b for b in range(m.nbody) if any(below(b, w) for w in wrists)}   # both hands
state = scorer.snapshot(d)
checks = CompositeEvaluator(json.loads((episode / 'config.json').read_text()),
                            json.loads((episode / 'initial_snapshot.json').read_text())).evaluate(state)
print('SCORE', json.dumps(checks), 'PASS' if all(checks.values()) else 'FAIL',
      json.dumps({k: v.get('support') for k, v in state['objects'].items() if v.get('category') in ('bowl', 'cup')}))
sys.exit(0 if all(checks.values()) else 1)
