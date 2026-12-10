"""Validate the requested endpoint before consuming a preflight route."""
import numpy as np


def matches_goal(route, goal, face=None):
    path = np.asarray(route, dtype=float)
    if path.ndim != 2 or len(path) == 0 or path.shape[1] != 3 or not np.isfinite(path).all():
        return False
    if not np.allclose(path[-1, :2], np.asarray(goal)[:2], atol=.001, rtol=0.):
        return False
    if face is not None:
        error = np.arctan2(np.sin(path[-1, 2]-face), np.cos(path[-1, 2]-face))
        if abs(error) > .001:
            return False
    return True
