"""LinearBot oracle datagen for every v4 household task.

The runner executes the saved episode's semantic plan (oracle_plan.json) with
LinearBot skills: multi-room routing, hand-specific picks and places, hinged
doors, drawers, stove knobs, microwave buttons and waits. Datagen may use
simulator state. Fixture and object motion is physical, and the unchanged
replay scorer measures the result.
"""

import argparse
import copy
import json
import os
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

from cross_episode_sim.evaluation.composite_goals import CompositeEvaluator
from cross_episode_sim.finetuning.replay_scoring import CompositeReplayScorer

from .demo import NS, OPEN, SIDES, arms, timed_skill
from .house import HouseSkills, house_model, read, save_skill_boundaries, validate_layout

UP = np.array([0.0, 0.0, 1.0])
# Interiors bounded above: approach horizontally and keep the wrist low.
ENCLOSED = ("fridge", "microwave", "kitchen_cabinet")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def horizontal(v, snap=True, axis=False):
    """Horizontal unit vector; snap near (or with axis=True, always) to the nearest world axis."""
    v = np.array(v, float)
    v[2] = 0
    v = unit(v)
    i = int(np.argmax(abs(v[:2])))
    if axis or (snap and abs(v[i]) > np.cos(np.radians(30))):
        out = np.zeros(3)
        out[i] = np.sign(v[i])
        return out
    return v


def frame(approach, jaw):
    """Site rotation: z along the approach, y across the jaws."""
    z = unit(approach)
    y = unit(jaw - (jaw @ z) * z)
    return np.column_stack((np.cross(y, z), y, z))


def rotz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class HouseholdSkills(HouseSkills):
    def __init__(self, episode, model, out, *, bowl_hand="auto"):
        self.scorer = None
        super().__init__(episode, model, out, bowl_hand=bowl_hand)
        self.episode = Path(episode)
        self.bindings = self.manifest.get("fixture_bindings", {})
        self.plan = read(self.episode / "oracle_plan.json")
        # demo100 setup-only scenes have no Franka run: fall back to free-spot placement.
        final = self.episode / "final_snapshot.json"
        self.franka_final = read(final)["objects"] if final.exists() else {}
        self.roles = {i["role"]: i for i in self.items}
        self.by_body = {i["body"]: i for i in self.items}
        self.spare_targets = {}
        self.grasp_frames = {}
        self.place_supports = {}
        self.fixture_trials = []
        scorer = CompositeReplayScorer(model, self.d, self.episode)
        # The scorer counts gripper contact as holding and as button presses.
        wrists = [model.joint(NS + f"joint6_{s}").bodyid[0] for s in "LR"]
        scorer.gripper = {b for b in range(model.nbody) if any(self.descendant(b, w) for w in wrists)}
        self.scorer = scorer
        self.robot_bodies = {b for b in range(model.nbody) if (model.body(b).name or "").startswith(NS)}
        self.finger_bodies = scorer.gripper
        # Base box plus margin, relative to the base joint at zero heading.
        self.base_outline = np.array([[x, y] for x in (-0.32, 0.32) for y in (-0.32, 0.32)])
        self.init_state = scorer.snapshot(self.d)

    # ------------------------------------------------------------------ state
    def step(self):
        super().step()
        if self.scorer is not None:
            self.scorer.observe(self.d)
        if self.held and os.environ.get("CES_DEBUG_GRIP"):
            # Debug only: report the first step a held item loses either fingertip, with what it touches then.
            lost = getattr(self, "_grip_lost", set())
            for side, item in self.held.items():
                if (side, item) not in lost and not self.fingers_touch(item, side):
                    lost.add((side, item))
                    root = self.m.body_rootid[self.m.body(item).id]
                    touches = sorted({self.m.body(int(self.m.body_rootid[self.m.geom_bodyid[g]])).name + ":" + (self.m.geom(g).name or str(g))
                                      for c in self.d.contact for g in (c.geom1, c.geom2)
                                      if root in self.m.body_rootid[self.m.geom_bodyid[[c.geom1, c.geom2]]]
                                      and self.m.body_rootid[self.m.geom_bodyid[g]] != root})
                    print("grip first lost", side, item, "t", round(float(self.d.time), 2), "item", self.xyz(item).round(3).tolist(),
                          "tcp", {s: self.tcp(s).round(3).tolist() for s in self.held}, "touches", touches,
                          "last event", self.events[-1] if self.events else None, flush=True)
            self._grip_lost = {k for k in lost if k in self.held.items()}
            placing = bool(self.events) and self.events[-1].get("skill") == "place" and float(self.d.time) - self.events[-1]["start_s"] < 2.0
            if placing and round(float(self.d.time) / 0.02) % 3 == 0:
                for side in self.held:
                    qa = self.m.jnt_dofadr[[self.m.actuator_trnid[a, 0] for a in self.aids[side]]]
                    lift = self.m.joint(NS + "lift_joint").dofadr[0]
                    print("place trace", side, "t", round(float(self.d.time), 2), "arm qvel", np.round(self.d.qvel[qa], 2).tolist(),
                          "lift v", round(float(self.d.qvel[lift]), 3), "base v",
                          [round(float(self.d.joint(NS + "base_" + k).qvel[0]), 3) for k in ("x", "y", "theta")],
                          "fingers", [round(float(self.d.joint(NS + f"joint{j}_{SIDES[side]}").qpos[0]), 4) for j in (7, 8)], flush=True)
            if round(float(self.d.time) / 0.02) % 25 == 0:
                for side, item in self.held.items():
                    fq = [round(float(self.d.joint(NS + f"joint{j}_{SIDES[side]}").qpos[0]), 4) for j in (7, 8)]
                    print("grip trace", side, "t", round(float(self.d.time), 2), "dz", round(float(self.tcp(side)[2] - self.xyz(item)[2]), 3),
                          "dxy", np.round(self.tcp(side)[:2] - self.xyz(item)[:2], 3).tolist(), "fingers", fq,
                          "ctrl", np.round(self.d.ctrl[np.atleast_1d(self.fingers[side])], 4).tolist(),
                          "force", np.round(self.d.actuator_force[np.atleast_1d(self.fingers[side])], 2).tolist(),
                          "touch", self.fingers_touch(item, side), flush=True)

    def state(self):
        return self.scorer.snapshot(self.d)

    def checkpoint(self):
        fields = ("targets", "held", "offsets", "waits", "heat", "release_evidence", "goals", "grasp_frames")
        return dict(
            data=copy.copy(self.d),
            fields={k: copy.deepcopy(getattr(self, k)) for k in fields},
            scorer=copy.deepcopy((self.scorer.on, self.scorer.duration, self.scorer.opened)),
            outward=getattr(self, "last_outward", None),
            steps=len(self.frames),
            events=len(self.events),
        )

    def restore(self, saved):
        self.d = copy.copy(saved["data"])
        for key, value in saved["fields"].items():
            setattr(self, key, copy.deepcopy(value))
        self.scorer.on, self.scorer.duration, self.scorer.opened = copy.deepcopy(saved["scorer"])
        if saved["outward"] is None:
            self.__dict__.pop("last_outward", None)
        else:
            self.last_outward = saved["outward"]
        del self.frames[saved["steps"] :], self.actions[saved["steps"] :], self.events[saved["events"] :]

    def attempt(self, label, candidates, run):
        """Run candidates in order from one physical state; keep the first success.

        The recording stays one continuous successful branch. Rejected attempts and
        their reasons are reported in fixture_trials.
        """
        saved = self.checkpoint()
        for n, candidate in enumerate(candidates):
            trial = dict(call=label, candidate=candidate)
            self.fixture_trials.append(trial)
            try:
                run(**candidate)
                trial["success"] = True
                return
            except RuntimeError as exc:
                trial["error"] = str(exc)
                print(f"Rejected {label} {candidate}: {exc}", flush=True)
                if os.environ.get("CES_DEBUG_DIR"):
                    import traceback

                    print("".join(traceback.format_tb(exc.__traceback__)[-4:]), flush=True)
                self.debug_snapshots(f"{len(self.fixture_trials):03d}_{label}", saved["steps"])
                if n + 1 == len(candidates):
                    raise
                self.restore(saved)

    def debug_snapshots(self, label, first, count=6):
        """Third-person views of a rejected branch (CES_DEBUG_DIR only): a still grid
        and, with CES_DEBUG_VIDEO, a short video following the working hand."""
        folder = os.environ.get("CES_DEBUG_DIR")
        if not folder or len(self.frames) <= first:
            return
        from PIL import Image

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        data = mj.MjData(self.m)
        cam = mj.MjvCamera()
        frames = self.frames[first:]
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:80]

        def view(i, r):
            data.qpos[:] = frames[i]
            mj.mj_forward(self.m, data)
            base = np.array([data.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
            yaw = data.joint(NS + "base_theta").qpos[0]
            fwd = np.array([np.sin(yaw), -np.cos(yaw)])
            hand = max((data.site_xpos[self.sites[h]] for h in ("left", "right")), key=lambda p: np.linalg.norm(p[:2] - base))
            cam.lookat[:] = 0.5 * hand + 0.5 * np.r_[base + 0.4 * fwd, hand[2]]
            # Behind the robot, to the working hand's side: open floor the robot came over.
            cam.distance, cam.elevation = 1.9, -22
            cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])) + 35
            r.update_scene(data, cam)
            return r.render()

        with mj.Renderer(self.m, 360, 480) as r:
            picks = np.linspace(max(0, len(frames) - 600), len(frames) - 1, count).astype(int)
            tiles = [view(i, r) for i in picks]
            grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
            Image.fromarray(grid).save(out / f"{name}.png")
            if os.environ.get("CES_DEBUG_VIDEO"):
                import imageio

                with imageio.get_writer(str(out / f"{name}.mp4"), fps=25, quality=7) as w:
                    for i in range(0, len(frames), 2):
                        w.append_data(view(i, r))

    def touching(self):
        """Robot-to-scene contacts, for blocked-motion reports."""
        out = set()
        for c in self.d.contact:
            a, b = (self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if a.startswith(NS) != b.startswith(NS):
                out.add(f"{a if a.startswith(NS) else b}~{b if a.startswith(NS) else a}")
        return sorted(out)[:8]

    # -------------------------------------------------------------- arm poses
    def collides(self, data, allow=frozenset(), depth=0.004):
        """Robot or held load penetrating the scene, except fingers on allowed bodies."""
        held = {self.m.body_rootid[self.m.body(i).id] for i in self.held.values()}
        mine = lambda b: b in self.robot_bodies or self.m.body_rootid[b] in held
        for c in data.contact:
            if not c.dist < -depth:  # also skips non-finite distances from degenerate pairs
                continue
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if mine(b1) and mine(b2):
                # v8 2026-12-21: one arm into the other. A stretched left reach put its finger on the right arm's
                # D405 and link4; the planner passed it and the jammed arm stopped 30 cm high (office_deliveries,
                # kit_sorting basket, v8skills r98). Held loads and same-arm pairs are not checked here.
                side = getattr(self, "_arm_side", None)
                if side is None:
                    side = self._arm_side = {
                        b: ("L" if n.endswith("_L") or n.startswith("left_camera") else "R")
                        for b in self.robot_bodies
                        for n in [self.m.body(b).name.replace(NS, "")]
                        if (n.endswith(("_L", "_R")) and not n.startswith(("arm_mount", "arm_base"))) or "_camera_d405" in n}
                s1, s2 = side.get(b1), side.get(b2)
                if s1 and s2 and s1 != s2:
                    self._last_collide = (self.m.body(b1).name.replace(NS, ""), self.m.body(b2).name.replace(NS, ""))
                    return True
                continue
            if mine(b1) == mine(b2):
                continue
            robot, other = (b1, b2) if mine(b1) else (b2, b1)
            if self.m.body_rootid[other] in allow or other in allow:
                if robot in self.finger_bodies or self.m.body_rootid[robot] in held:
                    continue
            if os.environ.get("CES_DEBUG_COLLIDE"):
                print("collide", round(c.dist, 4), self.m.body(robot).name, self.m.body(other).name, flush=True)
            self._last_collide = (self.m.body(robot).name.replace(NS, ""), self.m.body(other).name)
            return True
        return False

    def carry_in_scratch(self, hand, scratch):
        """Move a held object with the hand in the scratch state, from its grasp frame."""
        g = self.grasp_frames.get(hand)
        if hand not in self.held or g is None:
            return
        mj.mj_kinematics(self.m, scratch)
        site = self.sites[hand]
        Rs = scratch.site_xmat[site].reshape(3, 3)
        Ro = Rs @ g["wrist_in_object"].T
        pos = scratch.site_xpos[site] - Ro @ g["tcp_in_object"]
        root = self.m.body_rootid[self.m.body(self.held[hand]).id]
        j = self.m.body_jntadr[root]
        if j < 0 or self.m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            return
        # The grasp frame is about the named body; shift to the root if they differ.
        body = self.m.body(self.held[hand]).id
        Rb = self.d.xmat[body].reshape(3, 3)
        Rr = self.d.xmat[root].reshape(3, 3)
        rel_R = Rb.T @ Rr
        rel_p = Rb.T @ (self.d.xpos[root] - self.d.xpos[body])
        q = np.empty(4)
        mj.mju_mat2Quat(q, (Ro @ rel_R).ravel())
        a = self.m.jnt_qposadr[j]
        scratch.qpos[a:a + 3] = pos + Ro @ rel_p
        scratch.qpos[a + 3:a + 7] = q

    def solve(self, hand, p, R, weight=0.15, lift=None, seeds=20, base=None, max_change=None, allow=None, seed=None):
        site, idx = self.sites[hand], self.joints[hand]
        lo, hi = self.m.jnt_range[self.m.actuator_trnid[self.aids[hand], 0]].T
        scratch = self.scratch
        scratch.qpos[:] = self.d.qpos
        if lift is not None:
            scratch.qpos[self.m.joint(NS + "lift_joint").qposadr[0]] = lift
        if base is not None:
            for k, value in zip(("x", "y", "theta"), base):
                scratch.qpos[self.m.joint(NS + "base_" + k).qposadr[0]] = value

        def residual(q):
            scratch.qpos[idx] = q
            mj.mj_kinematics(self.m, scratch)
            M = scratch.site_xmat[site].reshape(3, 3)
            return np.r_[scratch.site_xpos[site] - p, weight * (M - R).ravel()]

        start = np.clip(self.d.qpos[idx] if seed is None else np.asarray(seed, float), lo + 1e-4, hi - 1e-4)
        starts = [start, [0, 1.2, 1.8, 0, 0.2, 0], [0, 1.5, -1.2, 0, 1, 0], [0, 2.0, 2.0, 0, -0.5, 0]]
        starts += list(np.random.default_rng(7).uniform(lo, hi, (16, 6)))
        best = None
        for seed in starts[:seeds]:
            sol = least_squares(residual, np.clip(seed, lo + 1e-4, hi - 1e-4), bounds=(lo, hi), max_nfev=200)
            r = residual(sol.x)
            err = (np.linalg.norm(r[:3]), np.linalg.norm(r[3:]) / weight)
            if err[0] < 0.006 and err[1] < 0.12 and (max_change is None or np.max(abs(sol.x - start)) < max_change):
                if allow is not None:
                    scratch.qpos[idx] = sol.x
                    self.carry_in_scratch(hand, scratch)
                    mj.mj_fwdPosition(self.m, scratch)
                    if self.collides(scratch, allow):
                        continue
                # Prefer the solution closest to the current arm configuration.
                if best is None or np.max(abs(sol.x - start)) < np.max(abs(best - start)):
                    best = sol.x
                    if np.max(abs(sol.x - start)) < 1.0:
                        break
        return best

    def pose(self, targets, speed=1.2, settle=0.004):
        """Move each listed hand to (position, rotation) together."""
        ids, qs = [], []
        for hand, (p, R) in targets.items():
            q = self.solve(hand, np.asarray(p, float), R)
            if q is None:
                raise RuntimeError(f"{hand} pose IK unreachable at {np.round(p, 3)}")
            ids.append(self.aids[hand])
            qs.append(q)
        ids, qs = np.concatenate(ids), np.concatenate(qs)
        self.interpolate(ids, qs, max(0.3, np.max(abs(self.targets[ids] - qs)) / speed))
        for _ in range(120):
            if max(np.linalg.norm(self.tcp(h) - np.asarray(p)) for h, (p, _) in targets.items()) < settle:
                break
            self.step()
            self.waits["arm_tracking"] = self.waits.get("arm_tracking", 0) + 0.02

    def pose_exact(self, hand, p, R, speed=0.4, tolerance=0.006, tries=4, stop=None):
        """pose(), then re-aim by the measured TCP error: a loaded, stretched arm
        stops short of its joint targets. Stops early when `stop()` is true."""
        p = np.asarray(p, float)
        aim = p.copy()
        for _ in range(tries):
            self.pose({hand: (aim, R)}, speed=speed)
            if stop is not None and stop():
                return
            error = p - self.tcp(hand)
            if os.environ.get("CES_DEBUG_DIR"):
                print("pose_exact", np.round(p, 3), "aim", np.round(aim, 3), "tcp", self.tcp(hand).round(3), flush=True)
            if np.linalg.norm(error) < tolerance:
                return
            aim = aim + error

    def reach(self, hand, poses, height, pitches=(0, 35, 60, 90)):
        """Choose an approach pitch and lift height with IK for every listed pose.

        `poses(pitch)` returns [(position, rotation), ...] or None when that pitch
        cannot apply. The horizontal wrist reaches 0.15-0.3 m above the shoulder;
        a downward wrist reaches below it. Returns (pitch, poses) and sets the lift.
        """
        shoulder = 0.60  # shoulder height above the lift setting
        for pitch in pitches:
            candidate = poses(pitch)
            if candidate is None:
                continue
            rise = np.interp(pitch, (0, 35, 60, 90), (0.22, 0.10, 0.0, -0.25))
            for dz in (0.0, 0.08, -0.08, 0.16, -0.16, 0.26):
                lift = float(np.clip(height - shoulder - rise + dz, *self.lift_bounds()))
                if all(self.solve(hand, p, R, lift=lift, seeds=8) is not None for p, R in candidate):
                    self.set_lift(lift)
                    return pitch, candidate
        raise RuntimeError(f"{hand} cannot reach {np.round(height, 3)} m from this dock at any approach pitch")

    def set_lift(self, value):
        lift = self.m.actuator(NS + "lift_joint_act").id
        value = float(np.clip(value, *self.lift_bounds()))
        if abs(self.targets[lift] - value) > 0.003:
            self.interpolate([lift], np.array([value]), max(0.4, abs(self.targets[lift] - value) / 0.18))

    def base_pose(self):
        return np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y", "theta")])

    def tuck(self, hands=("left", "right")):
        """Return empty arms to the travel posture."""
        ids = np.concatenate([self.aids[h] for h in hands if h not in self.held])
        if len(ids):
            self.interpolate(ids, np.zeros(len(ids)), max(0.5, np.max(abs(self.targets[ids])) / 1.3))

    def back_off(self, distance=0.25):
        """Move the base straight back from the current fixture."""
        if not hasattr(self, "last_outward"):
            return
        x, y, a = self.targets[self.base_ids]
        self.drive(*(np.array([x, y]) + self.last_outward[:2] * distance), a)

    # --------------------------------------------------------------- fixtures
    def fixture_geometry(self, b):
        """Current handle centre, bar axis, outward normal and closed-state normal."""
        g = self.m.geom(b["handle_geom"]).id
        c = self.d.geom_xpos[g].copy()
        R = self.d.geom_xmat[g].reshape(3, 3)
        bar = R[:, int(np.argmax(self.m.geom_aabb[g, 3:]))]
        j = self.m.joint(b["joint"]).id
        q = float(self.d.qpos[self.m.jnt_qposadr[j]])
        hinge = self.m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
        anchor, axis = self.d.xanchor[j].copy(), self.d.xaxis[j].copy()
        turn = q * axis[2] if hinge else 0.0
        closed = anchor + rotz(-turn) @ (c - anchor) if hinge else c - self.d.xaxis[j] * q
        support = self.d.body(b["support"]).xpos
        # Kitchen fixtures stand square to the walls; the handle is off centre.
        # A drawer opens outward along its slide.
        n0 = horizontal(closed - support, axis=True) if hinge else horizontal(axis * np.sign(b["open_position"]), axis=True)
        return dict(center=c, bar=bar, normal=rotz(turn) @ n0, closed_normal=n0, q=q, hinge=hinge,
                    anchor=anchor, axis=axis, body=b["handle_body"])

    def approach_frame(self, normal, pitch, bar=None):
        """Wrist frame approaching into the face at `pitch` degrees below horizontal."""
        t = np.radians(pitch)
        a = unit(-np.cos(t) * normal + np.sin(t) * -UP)
        jaw = np.cross(bar, a) if bar is not None else np.cross(UP, a)
        if np.linalg.norm(jaw) < 0.3:
            if bar is not None:
                return None
            jaw = np.cross(normal, a)
        return frame(a, jaw)

    def plan_dock(self, hand, point, normal, poses, pitches=(0, 35, 60, 90), distances=(0.62, 0.55, 0.70, 0.78),
                  allow=frozenset(), dzs=(0.0, 0.1, -0.1, 0.2), facing_first=False):
        """Search base poses facing `point` for clear floor and arm IK on every pose.

        poses(pitch, approach) gives [(position, rotation), ...] for a horizontal
        approach direction, or None. Returns the dock plan; raises when none exists.
        """
        grid = self.floor_grid()
        n = horizontal(normal, snap=False)
        height = float(point[2])
        tried = found = 0
        debug_fail = {} if os.environ.get("CES_DEBUG_DIR") else None
        debug_example = {}
        order = [(dist, ang, yaw_off) for dist in distances
                 for ang in (0, 20, -20, 40, -40, 60, -60, 75, -75, 90, -90) for yaw_off in (0, 15, -15, 30, -30)]
        if facing_first:
            # demo100 v2 2026-12-14 (user): place with the base facing the spot. Every square-on pose (any distance or
            # approach angle) comes before a base turned 15-30 deg off the approach line, kept only as a last resort.
            order.sort(key=lambda t: t[2] != 0)
        for dist, ang, yaw_off in order:
            out = rotz(np.radians(ang)) @ n
            f = rotz(np.radians(yaw_off)) @ -out
            yaw = float(np.arctan2(f[0], -f[1]))
            lateral = np.array([np.cos(yaw), np.sin(yaw)])
            shift = {"right": 0.25, "left": -0.25, "both": 0.0}[hand]
            xy = point[:2] + dist * out[:2] + shift * lateral
            # demo100: near a counter corner or wall, slide the base along the surface (arm reaches sideways).
            xy = next((xy + slide * lateral for slide in (0.0, 0.15, -0.15, 0.3, -0.3)
                       if self.base_clear(grid, xy + slide * lateral, yaw)), None)
            if xy is None:
                continue
            tried += 1
            for pitch in pitches:
                candidate = poses(pitch, -out)
                if candidate is None:
                    continue
                rise = np.interp(pitch, (0, 35, 60, 90), (0.22, 0.10, 0.0, -0.25))
                for dz in dzs:
                    lift = float(np.clip(height - 0.60 - rise + dz, *self.lift_bounds()))
                    ok = True
                    for k, (p, R) in enumerate(candidate):
                        if self.solve(hand, p, R, lift=lift, base=(*xy, yaw), seeds=4, allow=allow) is None:
                            ok = False
                            if debug_fail is not None:
                                hit = getattr(self, "_last_collide", None)
                                free = self.solve(hand, p, R, lift=lift, base=(*xy, yaw), seeds=4) is not None
                                key = (pitch, k, "collides" if free else "no IK")
                                if free and abs(ang) <= 20 and yaw_off == 0:
                                    pairs = debug_fail.setdefault("facing_hits", {})
                                    pairs[(k, hit)] = pairs.get((k, hit), 0) + 1
                                debug_fail[key] = debug_fail.get(key, 0) + 1
                                if key not in debug_example:
                                    rel = np.array([[np.cos(yaw), np.sin(yaw)], [np.sin(yaw), -np.cos(yaw)]]) @ (p[:2] - xy)
                                    debug_example[key] = dict(pose=np.round(p, 3).tolist(), base=np.round(xy, 3).tolist(),
                                                              lift=round(lift, 3), hand_in_base_xy=np.round(rel, 3).tolist(),
                                                              free_ik=free)
                            break
                    if ok:
                        if debug_fail is not None and found == 0 and (abs(ang) > 20 or yaw_off != 0):
                            print("dock not facing", hand, "angle", ang, "yaw_off", yaw_off, "facing failures",
                                  {k: v for k, v in debug_fail.items() if k != "facing_hits"},
                                  "facing collisions (pose index, (robot part, hit))", debug_fail.get("facing_hits"), flush=True)
                        found += 1
                        yield dict(xy=xy, yaw=yaw, lift=lift, pitch=pitch, poses=candidate, out=out[:2],
                                   distance=dist, angle=ang, yaw_offset=yaw_off)
                        break
                else:
                    continue
                break
        if not found:
            if debug_fail is not None:
                print("dock search failed", hand, "first failing pose (pitch, index): count", debug_fail, flush=True)
                for key, ex in debug_example.items():
                    print("  example", key, ex, flush=True)
            raise RuntimeError(f"No dock with clear floor and {hand} IK near {np.round(point, 3)} ({tried} clear base poses)")

    @timed_skill
    def go_dock(self, plans, label, limit=12):
        """Route to the first planned dock with a floor route, approaching straight in."""
        ev = self.event("navigate", target=label) or self.events[-1]
        x, y, a = self.targets[self.base_ids]
        if hasattr(self, "last_outward"):
            self.undock(np.asarray(self.last_outward, float)[:2], a)
            del self.last_outward
        if not self.held:
            self.tuck()
        errors = []
        for n, plan in enumerate(plans):
            if n >= limit:
                break
            approach = plan["xy"] + plan["out"] * 0.45
            try:
                self.route_to(approach, plan["yaw"])
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            ev["dock"] = dict(distance=plan["distance"], angle_deg=plan["angle"], yaw_offset_deg=plan["yaw_offset"],
                              pitch_deg=plan["pitch"], rejected_routes=len(errors))
            lift = self.m.actuator(NS + "lift_joint_act").id
            if self.held:
                # Raise a carried load to counter-clearing height (hand ~1.10 m)
                # before driving in, but no higher: wall cabinets hang above.
                hand = next(iter(self.held))
                above = self.tcp(hand)[2] - self.d.joint(NS + "lift_joint").qpos[0]
                clear = min(plan["lift"], 1.10 - above)
                if clear > self.targets[lift]:
                    self.set_lift(clear)
            self.drive(*plan["xy"], plan["yaw"])
            self.set_lift(plan["lift"])
            self.last_outward = plan["out"]
            return plan
        raise RuntimeError(f"No routable dock for {label}: {errors[-1] if errors else 'no candidates'}")

    def dock_fixture(self, point, normal, hand, distance, lift, shift=None):
        self.dock_house(np.asarray(point), None, hand, distance=distance, lift=lift, lateral_shift=shift,
                        outward=horizontal(normal, snap=False)[:2])

    def handle_poses(self, geo):
        c = geo["center"]

        def poses(pitch, approach):
            t = np.radians(pitch)
            a = unit(np.cos(t) * approach + np.sin(t) * -UP)
            jaw = np.cross(geo["bar"], a)
            if np.linalg.norm(jaw) < 0.3:
                return None
            R = frame(a, jaw)
            return [(c - 0.12 * a, R), (c, R)]

        return poses

    def grasp_handle(self, target, hand, depth=0.0, distances=(0.62, 0.55, 0.70, 0.78)):
        b = self.bindings[target]
        geo = self.fixture_geometry(b)
        c = geo["center"]
        # Fingers may touch the fixture carrying the handle; nothing else may.
        door = frozenset({self.m.body_rootid[self.m.body(b["handle_body"]).id]})
        plan = self.go_dock(self.plan_dock(hand, c, geo["normal"], self.handle_poses(geo), distances=distances,
                                           allow=door), target)
        (pre, R), _ = plan["poses"]
        a = R[:, 2]
        self.targets[self.fingers[hand]] = OPEN
        self.pose({hand: (pre, R)})
        self.pose({hand: (c - 0.04 * a, R)}, speed=0.8)
        for extra in (depth, depth + 0.012, depth - 0.01):
            self.pose({hand: (c + extra * a, R)}, speed=0.6)
            self.targets[self.fingers[hand]] = 0
            for _ in range(40):
                self.step()
                self.waits["confirm_grasp"] = self.waits.get("confirm_grasp", 0) + 0.02
                if self.fingers_touch(geo["body"], hand):
                    break
            if self.fingers_touch(geo["body"], hand):
                return geo
            self.targets[self.fingers[hand]] = OPEN
            self.advance(0.3)
        raise RuntimeError(f"{hand} handle grasp missed {target} at {c.round(3)}; TCP {self.tcp(hand).round(3)}")

    def release_handle(self, hand, normal):
        self.targets[self.fingers[hand]] = OPEN
        self.advance(0.4)
        R = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
        p = self.tcp(hand) - 0.10 * R[:, 2]
        try:
            self.pose({hand: (p, R)}, speed=0.8)
        except RuntimeError:
            self.back_off(0.12)

    def holding_fixture(self, body, hand):
        if not self.fingers_touch(body, hand):
            raise RuntimeError(f"{hand} lost the {body} handle")

    def slide_base(self, delta, speed=0.12, body=None, hand=None):
        x, y, a = self.targets[self.base_ids]
        end = np.array([x + delta[0], y + delta[1], a])
        self.interpolate(self.base_ids, end, max(0.5, np.linalg.norm(delta) / speed))
        self.advance(0.3)
        if body is not None:
            self.holding_fixture(body, hand)

    def orbit(self, anchor, angle, body, hand, speed=0.30):
        """Carry the whole robot around a hinge with the arm rigid on the handle."""
        x, y, a = self.targets[self.base_ids]
        rel = np.array([x, y]) - anchor[:2]
        seconds = abs(angle) / speed
        L, arc = self.BASE_LIMITS, abs(angle) * float(np.linalg.norm(rel))   # v3: teleop base limits, as in interpolate()
        if self.REAL_LIMITS:
            seconds = max(seconds, 1.5 * arc / L["linear_speed"], 1.5 * abs(angle) / L["yaw_speed"],
                          np.sqrt(6 * arc / L["linear_acceleration"]), np.sqrt(6 * abs(angle) / L["yaw_acceleration"]))
        n = max(2, int(seconds * 50))
        for k in range(1, n + 1):
            u = k / n
            t = angle * u * u * (3 - 2 * u)
            p = anchor[:2] + rotz(t)[:2, :2] @ rel
            self.targets[self.base_ids] = [p[0], p[1], a + t]
            self.step()
        self.advance(0.3)
        self.holding_fixture(body, hand)

    def base_clear(self, grid, xy, yaw):
        """Base box (with a small margin) free of furniture at a candidate pose."""
        cells = grid.footprint_cells(self.base_outline, yaw) + np.array(grid.cell(xy))
        if (cells < 0).any() or (cells >= grid.blocked.shape).any():
            return False
        return not grid.blocked[cells[:, 0], cells[:, 1]].any()

    def follow_handle(self, b, hand, goal, step_deg=3.0, step_m=0.03, seconds=0.22, grip=True):
        """Move a grasped door or drawer to `goal`, re-solving base and arm each step.

        The base keeps its turn as close to the door's as the floor allows; the arm
        takes up the rest. Stops when no base pose has both clear floor and arm IK.
        """
        geo = self.fixture_geometry(b)
        roots = {self.m.body_rootid[self.m.body(b["body"]).id]}
        door = {i for i in range(self.m.nbody) if self.descendant(i, self.m.body(b["body"]).id)}
        from .navigation import FloorGrid

        grid = FloorGrid(self.m, self.d, door | {self.m.body(i["body"]).id for i in self.items})
        pb = self.d.body(b["body"]).xpos.copy()
        Rb = self.d.body(b["body"]).xmat.reshape(3, 3).copy()
        site = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
        rel_p, rel_R = Rb.T @ (self.tcp(hand) - pb), Rb.T @ site
        q0 = geo["q"]
        span = goal - q0
        n = max(1, int(np.ceil(abs(span) / (np.radians(step_deg) if geo["hinge"] else step_m))))
        done = q0
        ids = np.r_[self.base_ids, self.aids[hand]]

        def overlap(xy, yaw):
            cells = grid.footprint_cells(self.base_outline, yaw) + np.array(grid.cell(xy))
            if (cells < 0).any() or (cells >= grid.blocked.shape).any():
                return np.inf
            return int(grid.blocked[cells[:, 0], cells[:, 1]].sum())

        # A dock tight to a counter can already touch the margin; then accept poses no deeper in than now,
        # else the door never moves (demo100 Cookware Storage 0 close, 2026-12-12). Collisions stay physical.
        bx, by, ba = self.targets[self.base_ids]
        here = overlap(np.array([bx, by]), ba)
        for k in range(1, n + 1):
            phi = q0 + span * k / n
            if geo["hinge"]:
                W = rotz((phi - q0) * geo["axis"][2])
                p_t = geo["anchor"] + W @ (pb + Rb @ rel_p - geo["anchor"])
                R_t = W @ Rb @ rel_R
            else:
                p_t, R_t = pb + Rb @ rel_p + geo["axis"] * (phi - q0), Rb @ rel_R
            x, y, a = self.targets[self.base_ids]
            choice = None
            for frac in (1.0, 0.75, 0.5, 0.25, 0.0, 1.25):
                if geo["hinge"]:
                    dt = (phi - done) * geo["axis"][2] * frac
                    xy = geo["anchor"][:2] + rotz(dt)[:2, :2] @ (np.array([x, y]) - geo["anchor"][:2])
                    yaw = a + dt
                else:
                    xy, yaw = np.array([x, y]) + geo["axis"][:2] * (phi - done) * frac, a
                if not self.base_clear(grid, xy, yaw) and not (0 < here < np.inf and overlap(xy, yaw) <= here):
                    continue
                q = self.solve(hand, p_t, R_t, base=(*xy, yaw), seeds=4, max_change=0.6)
                if q is not None:
                    choice = (xy, yaw, q)
                    break
            if choice is None:
                break
            self.interpolate(ids, np.r_[choice[0], choice[1], choice[2]], seconds)
            done = phi
            if grip and k % 4 == 0 and not self.fingers_touch(geo["body"], hand):
                break
        self.advance(0.3)
        return self.door_angle(b)

    def door_angle(self, b):
        return float(self.d.joint(b["joint"]).qpos[0])

    @timed_skill
    def open_drawer(self, target, hand="right", distance=0.62, lift=None):
        b = self.bindings[target]
        self.event("open_drawer", target=target, hand=hand)
        ev = self.events[-1]
        geo = self.grasp_handle(target, hand, distances=(distance, 0.62, 0.55, 0.70, 0.78))
        self.follow_handle(b, hand, b["open_position"] * 0.98)
        q = self.door_angle(b)
        self.release_handle(hand, geo["normal"])
        ev["position"] = q
        if abs(q - b["open_position"]) > 0.06:
            raise RuntimeError(f"Drawer {target} opened to {q:.3f} of {b['open_position']:.3f}")

    @timed_skill
    def close_drawer(self, target, hand="right", distance=0.62, lift=None):
        b = self.bindings[target]
        self.event("close_drawer", target=target, hand=hand)
        ev = self.events[-1]
        geo = self.grasp_handle(target, hand, distances=(distance, 0.62, 0.55, 0.70, 0.78))
        self.follow_handle(b, hand, 0.0)
        q = self.door_angle(b)
        self.release_handle(hand, geo["normal"])
        q = self.door_angle(b)
        if abs(q) > 0.025:
            # The pull ran out of reach a few cm short and the drawer eased back open: push its front home
            # with closed fingertips (demo100 Return Batches, 2026-12-12).
            g2 = self.fixture_geometry(b)
            R = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
            self.targets[self.fingers[hand]] = 0
            self.advance(0.2)
            try:
                self.pose({hand: (g2["center"] + 0.03 * g2["normal"], R)}, speed=0.5)
                self.pose({hand: (g2["center"] - (abs(q) + 0.015) * g2["normal"], R)}, speed=0.3)
                self.pose({hand: (g2["center"] - (abs(q) - 0.05) * g2["normal"], R)}, speed=0.5)
                ev["push_close"] = round(q, 3)
            except RuntimeError as exc:
                ev["push_close_failed"] = str(exc)[:120]
            q = self.door_angle(b)
        ev["position"] = q
        if abs(q) > 0.025:
            raise RuntimeError(f"Drawer {target} closed only to {q:.3f}")

    def door_turn(self, b, goal):
        """World rotation about the hinge that moves the joint from now to goal."""
        geo = self.fixture_geometry(b)
        return (goal - geo["q"]) * geo["axis"][2], geo

    @timed_skill
    def open_door(self, target, hand="right", distance=0.62, lift=None, fraction=0.95):
        b = self.bindings[target]
        self.event("open_door", target=target, hand=hand)
        ev = self.events[-1]
        geo = self.grasp_handle(target, hand, distances=(distance, 0.62, 0.55, 0.70, 0.78))
        self.follow_handle(b, hand, b["open_position"] * fraction)
        self.release_handle(hand, self.fixture_geometry(b)["normal"])
        q = self.door_angle(b)
        ev["angle_rad"] = q
        self.last_outward = self.fixture_geometry(b)["normal"][:2]
        if abs(q) < 0.75 * abs(b["open_position"]):
            raise RuntimeError(f"Door {target} opened to {q:.3f} rad of {b['open_position']:.3f}")

    @timed_skill
    def close_door(self, target, hand="right", distance=0.62, lift=None):
        b = self.bindings[target]
        self.event("close_door", target=target, hand=hand)
        ev = self.events[-1]
        try:
            geo = self.grasp_handle(target, hand, distances=(distance, 0.62, 0.55, 0.70, 0.78))
            before = self.door_angle(b)
            self.follow_handle(b, hand, 0.0)
            if abs(self.door_angle(b) - before) < 0.05:
                # Held but unmoved (door pushed to its stop: no base pose for the first pull step);
                # let go and push it shut instead (demo100 Cookware Storage, 2026-12-12).
                self.targets[self.fingers[hand]] = OPEN
                self.advance(0.3)
                raise RuntimeError("grasp missed: door did not move with the handle")
        except RuntimeError as exc:
            if "grasp missed" not in str(exc):
                raise
            # Push the bar from its outer side with closed fingertips instead.
            geo = self.fixture_geometry(b)
            R = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
            ev["push_close"] = str(exc)
            self.pose({hand: (self.tcp(hand) - 0.08 * R[:, 2], R)}, speed=0.8)
            self.targets[self.fingers[hand]] = 0
            self.advance(0.3)
            self.pose({hand: (geo["center"] + 0.035 * geo["normal"], R)}, speed=0.5)
            self.follow_handle(b, hand, -0.02 * np.sign(b["open_position"]), grip=False)
        n = self.fixture_geometry(b)["normal"]
        self.release_handle(hand, n)
        self.last_outward = n[:2]
        q = self.door_angle(b)
        ev["angle_rad"] = q
        if abs(q) > 0.03:
            raise RuntimeError(f"Door {target} closed only to {q:.3f} rad")

    @timed_skill
    def push_button(self, target, hand="right", distance=0.60, lift=None):
        name = target.removeprefix("microwave_")
        self.event("push_button", target=target, hand=hand)
        ev = self.events[-1]
        g = self.m.geom(f"microwave_main_group_{name}_button").id
        c = self.d.geom_xpos[g].copy()
        n = self.fixture_geometry(self.bindings["microwave"])["closed_normal"]

        def poses(pitch, approach):
            t = np.radians(pitch)
            a = unit(np.cos(t) * approach + np.sin(t) * -UP)
            R = frame(a, np.cross(UP, a) if pitch < 80 else np.cross(n, a))
            return [(c - 0.08 * a, R), (c + 0.006 * a, R)]

        unit_ = self.m.body(self.bindings["microwave"]["support"]).id
        plan = self.go_dock(self.plan_dock(hand, c, n, poses, pitches=(0, 35, 60), distances=(distance, 0.62, 0.55, 0.70),
                                           allow=frozenset({self.m.body_rootid[unit_]})), target)
        (pre, R), _ = plan["poses"]
        a = R[:, 2]
        self.targets[self.fingers[hand]] = 0
        self.pose({hand: (pre, R)})
        want = name == "start"
        for depth in (0.004, 0.0, -0.004, -0.008):
            self.pose({hand: (c - (0.01 + depth) * a, R)}, speed=0.5)
            self.advance(0.3)
            if self.scorer.on == want:
                break
        self.pose({hand: (pre, R)})
        ev["microwave_on"] = self.scorer.on
        if self.scorer.on != want:
            raise RuntimeError(f"Microwave {name} press did not change its state (on={self.scorer.on})")

    @timed_skill
    def wait(self, seconds):
        self.event("wait", seconds=seconds)
        self.advance(seconds)

    def rotate_knob(self, target, state):
        self.turn_knob(self.bindings[target], state == "on")

    # ------------------------------------------------------- objects: context
    def support_of(self, role):
        return self.scorer.snapshot(self.d)["objects"][role]["support"]

    def receptacle_normal(self, name, point):
        if name in self.bindings and self.bindings[name]["kind"] != "stove-knob":
            return self.fixture_geometry(self.bindings[name])["closed_normal"]
        if name == "kitchen_counter" or name.startswith("burner"):
            return np.r_[self.manifest["outward"]["kitchen"], 0]
        if name == "dining_table":
            return np.r_[self.manifest["outward"]["dining"], 0]
        side = self.floor_grid().open_side(point[:2], 0.30)
        if side is None:
            raise RuntimeError(f"No open side next to {name}")
        return np.r_[side, 0]

    def footprint(self, body):
        """Horizontal centre offset from the body origin and radius of the object's bounding box."""
        half, offset = self.object_box(body)
        M = self.d.body(body).xmat.reshape(3, 3)
        corners = np.array([[sx, sy, 0] for sx in (-1, 1) for sy in (-1, 1)]) * half
        if self.by_body.get(body, {}).get("category") in ("cup", "mug", "bowl"):
            return (M @ offset)[:2], float(max(half[:2]))   # round: the box half-width is the radius
        return (M @ offset)[:2], float(np.max(np.linalg.norm((corners @ M.T)[:, :2], axis=1)))

    def clear_slot(self, body, target, seat, tray=None, margin=0.01):
        """Release target nearest the planned one whose footprint clears every task item already resting on the
        same support, inside the tray walls and clear of the gripped end walls (in-place: the planner still checks
        reach and collisions). Returns the planned target when nothing fits."""
        target = np.asarray(target, float).copy()
        on = {self.m.body_rootid[b] for b in seat}
        held = {self.m.body_rootid[self.m.body(b).id] for b in self.held.values()}
        resting = set()
        for c in self.d.contact[:self.d.ncon]:
            r1, r2 = (self.m.body_rootid[self.m.geom_bodyid[c.geom1]], self.m.body_rootid[self.m.geom_bodyid[c.geom2]])
            for a, b in ((r1, r2), (r2, r1)):
                if a in on and b not in on and b not in held:
                    resting.add(b)
        off_me, r_me = self.footprint(body)
        others = []
        for other in self.by_body:
            if other != body and self.m.body_rootid[self.m.body(other).id] in resting:
                off_o, r_o = self.footprint(other)
                others.append((self.xyz(other)[:2] + off_o, r_me + r_o + margin))
        fits = lambda xy: all(np.linalg.norm(xy + off_me - c) >= need for c, need in others)
        best = target[:2].copy() if fits(target[:2]) else None
        walls = tray is not None and mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, f"{tray}_side_x1") >= 0
        if best is None and walls:
            # Tray frame: the hands pinch the middle of the x end walls (basket_tab_poses), so keep the load
            # 3.5 cm clear of those walls for the inner finger; 1 cm clear of the long walls.
            R = self.d.body(tray).xmat.reshape(3, 3)
            o = self.xyz(tray)
            ex = self.d.geom_xpos[self.m.geom(f"{tray}_side_x1").id] - o
            ey = self.d.geom_xpos[self.m.geom(f"{tray}_side_y1").id] - o
            ux = float(abs(ex @ R[:, 0]) - self.m.geom(f"{tray}_side_x1").size[0] - r_me - 0.035)
            uy = float(abs(ey @ R[:, 1]) - self.m.geom(f"{tray}_side_y1").size[1] - r_me - 0.01)
            if ux > 0 and uy > 0:
                cands = [o[:2] + u * R[:2, 0] + v * R[:2, 1] - off_me
                         for u in np.arange(-ux, ux + 1e-9, 0.005) for v in np.arange(-uy, uy + 1e-9, 0.005)]
                cands = [c for c in cands if fits(c)]
                if cands:
                    best = min(cands, key=lambda c: np.linalg.norm(c - target[:2]))
        if best is None:
            # No walls known (or nothing fits inside them): push straight away from each item it overlaps.
            best = target[:2].copy()
            for c, need in others:
                d = best + off_me - c
                if np.linalg.norm(d) < need:
                    best = best + (need - np.linalg.norm(d)) * d / max(np.linalg.norm(d), 1e-6)
        target[:2] = best
        if os.environ.get("CES_DEBUG_DIR"):
            print("clear slot", body, "radius", round(r_me, 3), "items", len(others), "walls", walls,
                  "target", np.round(target, 3), flush=True)
        return target

    def object_box(self, body):
        """Half extents and centre offset of the object's bounding box (object frame)."""
        g = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, body.removesuffix("_main") + "_reg_bbox")
        if g >= 0:
            return self.m.geom_size[g].copy(), self.m.geom_pos[g].copy()
        from .navigation import _corners

        pts = [
            _corners(self.m, self.d, g)
            for g in range(self.m.ngeom)
            if self.m.body_rootid[self.m.geom_bodyid[g]] == self.m.body_rootid[self.m.body(body).id]
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        ]
        pts = np.concatenate(pts) - self.xyz(body)
        pts = pts @ self.d.body(body).xmat.reshape(3, 3)
        return (pts.max(0) - pts.min(0)) / 2, (pts.max(0) + pts.min(0)) / 2

    def place_target(self, role, receptacle):
        """Object position for the release: Franka's verified final placement when
        it ended there, the destination setting for dining, else the receptacle floor."""
        final = self.franka_final.get(role, {})
        item = self.roles[role]
        surface = self.manifest["surfaces"].get(receptacle)
        b = self.bindings.get(receptacle, {})
        if "door_body" in b:
            g = self.m.geom(b["floor_geom"]).id
            n = self.receptacle_normal(receptacle, self.d.geom_xpos[g])
            half, offset = self.object_box(item["body"])
            radius = np.hypot(half[0], half[1])
            floor_half = abs(self.d.geom_xmat[g].reshape(3, 3).T @ n) @ self.m.geom_aabb[g, 3:]
            centre = self.d.geom_xpos[g] + self.d.geom_xmat[g].reshape(3, 3) @ self.m.geom_aabb[g, :3]
            front = centre + n * floor_half
            lateral = np.cross(UP, n)
            # Door half of the opening (doors are centred on their halves when shut).
            along = (b["door_closed_xy"] - centre[:2]) @ lateral[:2]
            # Free spot in the opened door's half: front row first, packed from the
            # hinge side so a second item still fits, clear of stored items.
            if item["category"] in self.ROUND:
                radius = float(max(half[:2]))
            width = abs(lateral @ self.d.geom_xmat[g].reshape(3, 3)) @ self.m.geom_aabb[g, 3:]
            span = abs(along) if abs(along) > 0.05 else width
            lo, hi = along - span + radius + 0.02, along + span - radius - 0.02
            stored = [self.xyz(i["body"])[:2] for r, i in self.roles.items()
                      if i["body"] != item["body"] and self.support_of(r) == receptacle]
            hinge_first = -np.sign(along) if abs(along) > 0.05 else 1.0
            spots = []
            for depth in np.arange(radius + 0.03, 2 * floor_half - radius - 0.02, 0.05):
                for k, shift in enumerate(np.linspace(lo, hi, 7)[::int(hinge_first) if hinge_first else 1]):
                    xy = front[:2] - n[:2] * depth + lateral[:2] * shift
                    gap = min((np.linalg.norm(xy - q) for q in stored), default=np.inf)
                    if gap > 2 * radius + 0.015:
                        spots.append((depth + 0.01 * k, xy))
            if not spots:
                raise RuntimeError(f"No free spot left in {receptacle}")
            z = self.shelf_top(b["floor_geom"]) + half[2] - offset[2] + 0.004
            ordered = [np.r_[xy, z] for _, xy in sorted(spots, key=lambda t: t[0])]
            # Spots the dock search may fall back to when the first has no clear floor.
            self.spare_targets[item["body"]] = ordered[1:8]
            return ordered[0]
        if final.get("support") == receptacle:
            p = np.array(final["position"])
            if receptacle in self.bindings and self.bindings[receptacle]["kind"] != "stove-knob":
                j = self.m.joint(self.bindings[receptacle]["joint"]).id
                if self.m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE:
                    # Franka's final snapshot has the drawer shut again: carry the
                    # spot out with the drawer's current extension.
                    p = p + self.d.xaxis[j] * float(self.d.qpos[self.m.jnt_qposadr[j]])
            if surface and receptacle in self.bindings and self.bindings[receptacle]["kind"] == "cabinet-door":
                # Keep the object over the floor but as near the opening as it fits.
                g = self.m.geom(surface["floor_geom"]).id
                n = self.receptacle_normal(receptacle, p)
                half, offset = self.object_box(item["body"])
                floor_half = abs(self.d.geom_xmat[g].reshape(3, 3).T @ n) @ self.m.geom_aabb[g, 3:]
                front = (self.d.geom_xpos[g] + self.d.geom_xmat[g].reshape(3, 3) @ self.m.geom_aabb[g, :3]) @ n + floor_half
                radius = max(half[:2]) if item["category"] in self.ROUND else np.hypot(half[0], half[1])
                limit = front - radius - 0.015
                p[:2] += n[:2] * max(0.0, limit - p @ n)
            return p
        if receptacle == "dining_table" and "destination_position" in item and item["destination"] == "dining":
            return np.array(item["destination_position"])
        if receptacle == "serving_tray":
            # v3 2026-12-16: tray floor top 0.012 m, inner 0.39 x 0.27 m (household_props); 3 x 2 grid of slots,
            # farthest from what is already on it first, far side from the robot first.
            tray = self.roles[receptacle]["body"]
            R = self.d.body(tray).xmat.reshape(3, 3)
            half, offset = self.object_box(item["body"])
            c = self.xyz(tray)
            on = [self.xyz(i["body"]) for r, i in self.roles.items()
                  if i["body"] != item["body"] and self.support_of(r) == receptacle]
            base = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
            toward = (base - c[:2]) / max(np.linalg.norm(base - c[:2]), 1e-6)
            # 2026-12-20 handle-less tray: the carry pinches the middle of the two end walls, so the tray can swing
            # about the line between the grips (tray x axis). Items go ON that line (dy 0), clear of the inner
            # fingers (|dx| <= 9 cm); off-line slots only as a last resort (tray3 classroom: a bowl 5.5 cm off the
            # line tipped the tray and fell off at lift-off).
            # 2026-12-20 (v8 test 11): a bowl at dx 0.09 had its rim ~1 cm from the end wall's inner face (|x| 0.191
            # m) and held the right hand's inner finger open. grip_basket_tabs opens wall grips only 1.3 cm a side
            # (inner pad reaches |x| ~0.178 m); keep every footprint inside |x| <= 0.165 m. (A 0.15 m limit put the
            # bowl at dx 0.06, where no placement worked: v8 test 12.)
            radius = max(half[:2]) if item["category"] in self.ROUND else np.hypot(half[0], half[1])
            d = min(0.09, max(0.0, 0.165 - radius))
            grid = [c + R @ [dx, 0.0, 0.012] for dx in (-d, d, 0.0)]
            grid += [c + R @ [dx, dy, 0.012] for dx in (-d, 0.0, d) for dy in (-0.055, 0.055)]
            clear = lambda q: min((np.linalg.norm(q[:2] - o[:2]) for o in on), default=1.0)
            ok = [q for q in grid[:3] if clear(q) >= 0.15] or [q for q in grid if clear(q) >= 0.09] or sorted(grid, key=lambda q: -clear(q))[:2]
            slots = ok   # on-line slots first (order above), not far-side-first
            slots = [q + [0, 0, half[2] - offset[2] + 0.004] for q in slots]
            self.spare_targets[item["body"]] = slots[1:]
            return slots[0]
        if receptacle.endswith("_basket"):
            # demo100: basket interior (household_props: floor top 0.016 m, inner 0.22 x 0.26 m); free slots along
            # its long axis, clear of what is already inside.
            basket = self.roles[receptacle]["body"]
            R = self.d.body(basket).xmat.reshape(3, 3)
            half, offset = self.object_box(item["body"])
            inside = [self.xyz(i["body"]) for r, i in self.roles.items()
                      if i["body"] != item["body"] and self.support_of(r) == receptacle]
            slots = [self.xyz(basket) + R @ [0, dy, 0.016] for dy in (0.0, -0.065, 0.065, -0.03, 0.03)]
            slots = sorted(slots, key=lambda q: -min((np.linalg.norm(q[:2] - o[:2]) for o in inside), default=1.0))
            # 02:35 2026-12-14: a third item had no clear slot left on the single row (6.5 cm apart, snack box 7.6 cm
            # long; Office Deliveries 0). From the third item on, use the two-row grid as well.
            if inside and (half[2] > 0.07 or len(inside) >= 2):
                # v2 2026-12-13: a second tall bottle went into the slot by the robot-side rim (basket long axis
                # facing the robot, first bottle at the far end) and tipped out towards the robot on release
                # (Cooler Refill 0/1/2, Grocery Storage 1). Tall items: also use slots across the basket and keep
                # clear of both the contents and the robot-side rim.
                base = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
                c = self.xyz(basket); toward = (base - c[:2]) / max(np.linalg.norm(base - c[:2]), 1e-6)
                grid = [c + R @ [dx, dy, 0.016] for dx in (0.0, -0.055, 0.055) for dy in (0.0, -0.065, 0.065, -0.03, 0.03)]
                clear = lambda q: min(np.linalg.norm(q[:2] - o[:2]) for o in inside)
                ok = [q for q in grid if clear(q) >= 0.075] or sorted(grid, key=lambda q: -clear(q))[:3]
                slots = sorted(ok, key=lambda q: float(np.dot(q[:2] - c[:2], toward)))
            if not inside and getattr(self, "packing", False):
                # 13:50: a centred first item left no dock with IK for the second (Cafeteria Sort 0/2, Lab Pickup,
                # Dish Return: "No dock ... (and 4 other spots)"). Another item follows: start at an end of the row.
                slots = [slots[i] for i in (1, 2, 3, 4, 0)]
                # v2 2026-12-14: start at the end away from the robot. An item released at the robot-side end
                # slid ~2.5 cm towards the robot onto the near rim (Equipment Storage 0/1, 8x); from the far end
                # the same slide moves it towards the middle.
                base = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
                c = self.xyz(basket); toward = (base - c[:2]) / max(np.linalg.norm(base - c[:2]), 1e-6)
                ends = sorted(slots[:2], key=lambda q: float(np.dot(q[:2] - c[:2], toward)))
                slots = ends + slots[2:]
            slots = [q + [0, 0, half[2] - offset[2] + 0.004] for q in slots]
            self.spare_targets[item["body"]] = slots[1:]
            return slots[0]
        if receptacle == "kitchen_counter" and "counter_position" in item:
            return np.array(item["counter_position"])   # demo100: spot reserved at scene setup
        if receptacle in self.ROOM_OF:
            # demo100: no Franka placement to copy; first free spot nearest the robot-side edge.
            half, offset = self.object_box(item["body"])
            spots = self.free_surface_spots(receptacle, item["body"], float(np.hypot(half[0], half[1])) + 0.01)
            spots = [p + [0, 0, half[2] - offset[2] + 0.002] for p in spots]
            self.spare_targets[item["body"]] = spots[1:8]
            return spots[0]
        surface = self.manifest["surfaces"].get(receptacle) or {}
        g = self.m.geom(surface["floor_geom"]).id
        top = self.d.geom_xpos[g] + self.d.geom_xmat[g].reshape(3, 3) @ [0, 0, self.m.geom_aabb[g, 5] + self.m.geom_aabb[g, 2]]
        half, offset = self.object_box(item["body"])
        z = top[2] + half[2] - offset[2] + 0.004
        # Floor spots nearest the centre first, clear of items already stored: every item used to get the centre,
        # so a second cup aimed at the first one in the drawer (demo100 Kit Sorting, 2026-12-12).
        radius = float(max(half[:2])) if item["category"] in self.ROUND else float(np.hypot(half[0], half[1]))
        M = self.d.geom_xmat[g].reshape(3, 3)
        centre = self.d.geom_xpos[g] + M @ self.m.geom_aabb[g, :3]
        ext = self.m.geom_aabb[g, 3:5] - radius - 0.01
        stored = [self.xyz(i["body"])[:2] for r, i in self.roles.items()
                  if i["body"] != item["body"] and self.support_of(r) == receptacle]
        n = self.receptacle_normal(receptacle, centre)
        spots = []
        for u in np.linspace(-max(ext[0], 0), max(ext[0], 0), 7):
            for v in np.linspace(-max(ext[1], 0), max(ext[1], 0), 7):
                xy = (centre + M @ [u, v, 0])[:2]
                if min((np.linalg.norm(xy - q) for q in stored), default=np.inf) > 2 * radius + 0.015:
                    # Front row first (the part pulled out of the cabinet), then near the middle: a back spot put
                    # the hand under the counter lip and the mug was dropped onto the first (Kit Sorting 2).
                    out = float((xy - centre[:2]) @ n[:2])
                    lateral = float(abs((xy - centre[:2]) @ np.array([-n[1], n[0]])))
                    spots.append(((-round(out / 0.03), lateral), np.r_[xy, z]))
        if not spots:
            return np.r_[self.d.geom_xpos[g][:2], z]
        spots = [p for _, p in sorted(spots, key=lambda t: t[0])]
        self.spare_targets[item["body"]] = spots[1:8]
        return spots[0]

    def support_body(self, receptacle):
        if receptacle in self.scorer.supports:
            ids = self.scorer.supports[receptacle]
            return self.m.body(min(ids)).name
        raise RuntimeError(f"Unknown receptacle {receptacle}")

    # ---------------------------------------------------- objects: transfer
    ROUND = ("bowl", "cup", "mug", "pot")

    def stem(self, body):
        """Stemmed glassware (user, 2026-12-12: grasp these horizontally): the horizontal-grasp point when the
        collision shape has a narrow stem below a wider bowl, else None. A top/rim pinch drops these."""
        cache = self.__dict__.setdefault("_stems", {})
        M = self.d.body(body).xmat.reshape(3, 3)
        if body in cache:   # cached in the object's frame
            return None if cache[body] is None else self.xyz(body) + M @ cache[body]
        from .navigation import _corners

        root = self.m.body_rootid[self.m.body(body).id]
        boxes = [(c.min(0), c.max(0)) for c in (
            _corners(self.m, self.d, g) for g in range(self.m.ngeom)
            if self.m.body_rootid[self.m.geom_bodyid[g]] == root and (self.m.geom_contype[g] or self.m.geom_conaffinity[g]))]
        lo, hi = min(b[0][2] for b in boxes), max(b[1][2] for b in boxes)

        def band(f):
            z = lo + f * (hi - lo)
            inside = [b for b in boxes if b[0][2] <= z <= b[1][2]]
            width = max((max(b[1][0] - b[0][0], b[1][1] - b[0][1]) for b in inside), default=0.0)
            return z, width, inside

        upper = max(band(f)[1] for f in np.linspace(0.55, 0.95, 5))
        narrow = [band(f) for f in np.linspace(0.12, 0.40, 8)]
        narrow = [n for n in narrow if 0 < n[1] < 0.45 * upper]
        result = None
        if len(narrow) >= 3:
            z, _, inside = narrow[len(narrow) // 2]
            xy = np.mean([(b[0][:2] + b[1][:2]) / 2 for b in inside], axis=0)
            # Grasp level around the bowl just above the stem: a pinch on the 1.2 cm stem itself slipped out in
            # transit (Cup_24, 2026-12-12); around the bowl the glass rode to the basket.
            z = lo + 0.62 * (hi - lo)
            result = np.r_[xy, z]
        cache[body] = None if result is None else M.T @ (result - self.xyz(body))
        return result

    def grasp_modes(self, item, context, destination=None):
        category = item["category"]
        if category in ("cup", "mug") and self.stem(item["body"]) is not None:
            return ("side",)   # horizontal grasp around the glass
        b = self.bindings.get(destination, {})
        if category in ("bowl", "cup", "mug") and "floor_geom" in b and self.shelf_top(b["floor_geom"]) > 1.2:
            # Wall shelves take only a level wrist: pinch the rim wall from the side.
            return ("tangent",)
        if category == "drink_bottle":
            return ("side", "center")
        if category in ("cup", "mug") and context not in ENCLOSED:
            # v8 2026-12-21: on the YAM the rim grip dropped 4 of 4 cups it lifted (v8skills game_reset/kit_sorting);
            # the top one-wall pinch held every cup. Top first, rim kept as the fallback. Bowls keep rim first.
            return ("top", "rim")
        if category in self.ROUND:
            return ("rim", "top") if context not in ENCLOSED else ("top", "angled")
        if category == "snack_box":
            return ("center",)
        return ("top", "angled")

    def mode_pitches(self, mode):
        return {"top": (90, 65), "angled": (45, 30), "side": (0, 15), "center": (90, 70), "rim": (90,), "tangent": (0,)}[mode]

    def mode_frame(self, mode, pitch, approach, body=None):
        """Wrist frame for a grasp mode, built from the horizontal approach direction."""
        t = np.radians(pitch)
        a = unit(np.cos(t) * approach + np.sin(t) * -UP)
        if mode in ("side", "tangent"):
            return frame(a, np.cross(UP, approach))
        if mode == "center" and body is not None:
            # Jaws across the object's narrow horizontal side.
            half, _ = self.object_box(body)
            M = self.d.body(body).xmat.reshape(3, 3)
            jaw = M[:, int(np.argmin(half[:2]))]
            # v8 2026-12-21: either jaw sign grips the box, but the box's own axis sign can need a half turn
            # of the wrist; past the YAM's +-2.09 rad roll limit no square-on dock had IK, and the turned dock
            # stretched the arm until it sagged 32 cm (office_deliveries, v8skills). Keep the jaw y axis on
            # the same side as the side grip's, so the wrist stays near neutral.
            if float(np.dot(jaw, np.cross(UP, approach))) < 0:
                jaw = -jaw
            return frame(a, jaw)
        # Rim and wall pinches straddle the near wall: jaws along the approach line.
        return frame(a, approach)

    def grasp_point(self, body, mode, approach, hand="right", pinch=None):
        """TCP position for a grasp: near rim/wall for top and angled, centre for side."""
        half, offset = self.object_box(body)
        M = self.d.body(body).xmat.reshape(3, 3)
        c = self.xyz(body) + M @ offset
        top = c[2] + half[2]
        if mode == "side":
            stem = self.stem(body) if self.by_body[body]["category"] in ("cup", "mug") else None
            if stem is not None:
                return stem.copy()
            # v2 2026-12-14: into a basket, grip a bottle higher so the wrist and forearm stay above the rim when
            # it touches the basket floor (mid-height grips hooked the forearm under the rim: Cooler Refill 2).
            high = 0.45 if getattr(self, "grip_high", False) and self.by_body[body]["category"] == "drink_bottle" else 0.2
            return np.r_[c[:2] + 0.012 * approach[:2], c[2] + high * half[2]]
        if mode == "center":
            return np.r_[c[:2], top - min(0.03, half[2])]
        if mode == "tangent":
            # Rim wall on the arm's outer side; the jaws close radially across it.
            jaw = unit(np.cross(UP, approach))
            side = -1.0 if hand == "right" else 1.0
            return np.r_[c[:2] + side * (half[0] - 0.005) * jaw[:2], top - (0.026 if pinch is None else pinch)]
        d = M.T @ -approach
        category = self.by_body[body]["category"]
        if category in self.ROUND:
            phi = np.arctan2(d[1], d[0])
            edge = np.array([half[0] * np.cos(phi), half[1] * np.sin(phi), 0])
        else:
            t = min(half[0] / max(abs(d[0]), 1e-6), half[1] / max(abs(d[1]), 1e-6))
            edge = np.array([d[0] * t, d[1] * t, 0])
        rim = c + M @ (edge - 0.012 * unit(edge + [1e-9, 0, 0]))
        # v8 2026-12-21 (user: a 1.6 cm rim pinch may slip on a real, slippery cup): both fingers still on the one
        # near wall, but clamp 3.5 cm of it (at most 40% of the object's height) for cups, mugs and bowls.
        depth = min(0.035, 0.8 * half[2]) if category in ("cup", "mug", "bowl") and not getattr(self, "_shallow_pinch", False) else 0.016
        return np.r_[rim[:2], top - depth]

    def debug_touch(self, body, start, label):
        """CES_DEBUG_DIR: object displacement and the robot geoms touching it."""
        root = self.m.body_rootid[self.m.body(body).id]
        names = sorted({self.m.geom(g).name or str(g) for c in self.d.contact for g in (c.geom1, c.geom2)
                        if root in self.m.body_rootid[self.m.geom_bodyid[[c.geom1, c.geom2]]]
                        and self.m.geom(g).name.startswith(NS)})
        print("touch", label, body, "moved", np.round(self.xyz(body) - start, 3).tolist(), "robot geoms", names, flush=True)

    def handle_dir(self, body):
        """Horizontal unit vector from a mug's centre to its handle (collision mesh sticks out well past the
        body radius in one direction at mid height), else None."""
        root = self.m.body_rootid[self.m.body(body).id]
        pts = []
        for g in range(self.m.ngeom):
            if (self.m.body_rootid[self.m.geom_bodyid[g]] == root and self.m.geom_contype[g]
                    and self.m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH):
                k = self.m.geom_dataid[g]
                v = self.m.mesh_vert[self.m.mesh_vertadr[k]:self.m.mesh_vertadr[k] + self.m.mesh_vertnum[k]]
                pts.append(v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g])
        if not pts:
            return None
        p = np.concatenate(pts)
        lo, hi = p[:, 2].min(), p[:, 2].max()
        foot = p[p[:, 2] < lo + 0.15 * (hi - lo)]
        c = (foot.min(0) + foot.max(0)) / 2   # the base ring has no handle
        r = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
        a = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
        bins = np.zeros(24)
        np.maximum.at(bins, ((a + np.pi) / (2 * np.pi) * 24).astype(int) % 24, r)
        body_r = float(np.median(bins[bins > 0])) if (bins > 0).any() else 0.0
        k = int(np.argmax(bins))
        # a bowl's uneven rim reaches ~1.2x its median radius; a mug handle ~1.5x
        if body_r <= 0 or bins[k] < max(1.3 * body_r, body_r + 0.012):
            return None
        ang = (k + 0.5) / 24 * 2 * np.pi - np.pi
        return np.array([np.cos(ang), np.sin(ang), 0.0])

    def debug_closeup(self, hand, label):
        """CES_DEBUG_DIR: two close views of one hand with collision geoms drawn."""
        folder = os.environ.get("CES_DEBUG_DIR")
        if not folder:
            return
        from PIL import Image

        P = self.tcp(hand)
        R = self.d.site_xmat[self.sites[hand]].reshape(3, 3)
        opt = mj.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        tiles = []
        with mj.Renderer(self.m, 360, 480) as r:
            for axis in (R[:, 0], R[:, 1]):
                cam = mj.MjvCamera()
                cam.lookat[:] = P
                cam.distance, cam.elevation = 0.35, -10
                cam.azimuth = np.degrees(np.arctan2(axis[1], axis[0]))
                r.update_scene(self.d, cam, opt)
                tiles.append(r.render())
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:80]
        Image.fromarray(np.concatenate(tiles, 1)).save(Path(folder) / f"closeup_{name}_{self.d.time:.1f}.png")

    def record_grasp(self, hand, body, mode, pitch):
        Rs = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
        Ro = self.d.body(body).xmat.reshape(3, 3).copy()
        self.grasp_frames[hand] = dict(mode=mode, pitch=pitch, tcp_in_object=Ro.T @ (self.tcp(hand) - self.xyz(body)),
                                       wrist_in_object=Ro.T @ Rs)

    def pick_object(self, body, hand, mode, normal, context, pitch=None, pinch=None):
        enclosed = context in ENCLOSED or context in self.bindings
        sides = arms(hand)
        if hand == "both":
            raise RuntimeError("Generic grasps are single-hand")
        if mode == "rim":
            # The qualified set-table rim pinch, from an open surface or open drawer.
            item = self.by_body[body]
            h = self.handles[body]
            h["any"] = h[hand] if item["category"] == "bowl" else (h["left" if hand == "right" else "right"][0], 0, h["any"][2])
            # v8 2026-12-21 (user: the arm picked from too low): lift from the object's height, wrist-down
            # formula of plan_dock (top - 0.60 + 0.25), never lower than the old fixed 0.49.
            half, offset = self.object_box(body)
            top_z = float((self.xyz(body) + self.d.body(body).xmat.reshape(3, 3) @ offset)[2] + half[2])
            pick_lift = float(np.clip(max(0.49, top_z - 0.35), *self.lift_bounds())) if item["category"] == "bowl" else 0.49
            self.dock_house(self.xyz(body), None, hand, distance=0.58, lift=pick_lift if not enclosed else 0.2,
                            lateral_shift=(0.12 if hand == "right" else -0.12) if item["category"] == "bowl" else None,
                            outward=normal[:2])
            self.last_outward = normal[:2]
            self.pick(body, hand=hand, lift_distance=0.15 if item["category"] == "bowl" and hand == "left" else 0.12)
            self.record_grasp(hand, body, "top", 90)
            if not enclosed:
                # v3 2026-12-16: bring the pinched load in to the carry pose like the other grasps; left at the
                # pick reach it makes the outline ~0.75 m long and no forward route exists (family_dinner_0).
                self.stow(hand, self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy())
            return

        handle = self.handle_dir(body) if mode == "top" and self.by_body[body]["category"] in ("cup", "mug") else None

        def poses(pitch, approach):
            # v8 2026-12-21: a top pinch beside a mug handle put a finger through the handle loop and the
            # retreat carried the mug off the tray (tray6 house cup_01). Pinch the rim away from the handle.
            # 40 deg either side of the handle: 60 deg left no reachable pinch on the house drawer mug (r90).
            if handle is not None and float(np.dot(-approach[:2], handle[:2])) > np.cos(np.radians(40)):
                return None
            R = self.mode_frame(mode, pitch, approach, body)
            p = self.grasp_point(body, mode, approach, hand, pinch)
            a = R[:, 2]
            lift = p + [0, 0, 0.03 if enclosed else 0.10]
            out = [(lift + 0.30 * -approach, R)] if enclosed else []
            pre = p + [0, 0, 0.08] if mode == "tangent" else p - 0.10 * a
            return [(pre, R), (p, R), (lift, R), *out]

        depth = self.interior_depth(context, self.xyz(body), normal)
        own = frozenset({self.m.body_rootid[self.m.body(body).id]})
        def dock():
            return self.go_dock(self.plan_dock(hand, self.xyz(body), normal, poses,
                                               pitches=self.mode_pitches(mode) if pitch is None else (pitch,),
                                               distances=tuple(depth + d for d in (0.50, 0.42, 0.58, 0.66)), allow=own), body)
        # v8 2026-12-21: deep rim pinch first; a cup low in a drawer is out of reach 2 cm deeper (house cup, r88),
        # so fall back to the old 1.6 cm pinch there.
        self._shallow_pinch = False
        try:
            plan = dock()
        except RuntimeError:
            if mode != "top" or self.by_body[body]["category"] not in ("cup", "mug", "bowl"):
                raise
            self._shallow_pinch = True
            plan = dock()
        (pre, R), (p, _), (lift, _), *out = plan["poses"]
        self.event("pick", item=body, hand=hand, grasp=mode, pitch_deg=plan["pitch"])
        ev = self.events[-1]
        start = self.xyz(body)
        # A rim pinch straddles a thin wall: retry a little inward and outward
        # (along the jaws) when the first close misses it.
        shifts = (0.0, 0.012, -0.012) if mode == "tangent" else (0.0,)
        for k, shift in enumerate(shifts):
            q = p + shift * R[:, 1]
            self.targets[self.fingers[hand]] = OPEN
            # v8 2026-12-21: the YAM joints are soft (kp 40/10), so a stretched arm sags ~5 cm short of its joint
            # targets; the hand came down on the lip of the office bowl and pushed it away. Re-aim by the measured
            # TCP error (pose_exact), stopping the descent if the object starts to move.
            moved = lambda: np.linalg.norm(self.xyz(body) - start) > 0.005
            if k:
                self.advance(0.3)
                self.pose_exact(hand, q + (pre - p), R, speed=0.6)
            else:
                self.pose_exact(hand, pre, R, speed=0.8)
            if os.environ.get("CES_DEBUG_DIR"):
                self.debug_touch(body, start, "at pre-grasp")
            # Straight descent in short steps (a single joint-space move swung the hand 6 cm out onto the
            # office bowl's lip). Each step re-aims by the measured TCP error and stops if the object moves.
            top_of = self.tcp(hand).copy()
            n = max(1, int(np.ceil(np.linalg.norm(q - top_of) / 0.02)))
            for i in range(1, n + 1):
                self.pose_exact(hand, top_of + (q - top_of) * i / n, R, speed=0.6, tries=2, stop=moved)
                if os.environ.get("CES_DEBUG_DIR"):
                    print("  descent", i, n, "aim", np.round(top_of + (q - top_of) * i / n, 3).tolist(),
                          "tcp", self.tcp(hand).round(3).tolist(), "moved", round(float(np.linalg.norm(self.xyz(body) - start)), 3), flush=True)
                if moved():
                    break
            if os.environ.get("CES_DEBUG_DIR"):
                self.debug_touch(body, start, "at grasp point")
                self.debug_closeup(hand, f"grasp_{body}_{hand}")
                print("  target", np.round(q, 3).tolist(), "tcp", self.tcp(hand).round(3).tolist(),
                      "fingers", [round(float(self.d.joint(NS + f"joint{j}_{SIDES[hand]}").qpos[0]), 4) for j in (7, 8)],
                      flush=True)
            self.targets[self.fingers[hand]] = 0
            stable = 0
            for _ in range(50):
                self.step()
                self.waits["confirm_grasp"] = self.waits.get("confirm_grasp", 0) + 0.02
                stable = stable + 1 if self.fingers_touch(body, hand) else 0
                if stable >= 5:
                    break
            if stable >= 5:
                ev["jaw_shift_m"] = shift
                break
            if np.linalg.norm(self.xyz(body) - start) > 0.03:
                break  # knocked it: do not keep poking
        if os.environ.get("CES_DEBUG_DIR"):
            print("grip closed", mode, body, "stable", stable, flush=True)
            self.debug_grip(body, hand)
        if stable < 5:
            raise RuntimeError(f"{mode} grasp failed on {body}: TCP {self.tcp(hand).round(3)}, "
                               f"object {self.xyz(body).round(3)} (start {start.round(3)})")
        self.held[hand] = body
        self.offsets[hand] = self.tcp(hand) - self.xyz(body)
        # Grasp in the wrist frame, re-expressed for the release approach.
        self.record_grasp(hand, body, mode, plan["pitch"])
        self.pose({hand: (lift, R)}, speed=0.5)
        self.verify_held()
        if self.xyz(body)[2] - start[2] < 0.015:
            raise RuntimeError(f"{body} did not lift")
        for q, Rq in out:
            self.pose({hand: (q, Rq)}, speed=0.5)
            self.verify_held()
        ev["lifted_m"] = round(float(self.xyz(body)[2] - start[2]), 3)
        self.stow(hand, R)

    @property
    def carry_limits(self):
        """Base speed and turn rate while holding; a level-wrist rim pinch holds one
        thin wall and swings about it, so it travels gently."""
        if any(g and g.get("mode") in ("tangent", "angled") for g in self.grasp_frames.values()):
            return 0.22, 0.25
        return 0.30, 0.45

    def stow(self, hand, R):
        """Bring a held load in toward the mast for travel, keeping the wrist frame."""
        x, y, a = self.base_pose()
        forward = np.array([np.sin(a), -np.cos(a), 0])
        lateral = np.array([np.cos(a), np.sin(a), 0]) * (-0.27 if hand == "right" else 0.27)
        lift = self.d.joint(NS + "lift_joint").qpos[0]
        # v3 2026-12-16: carry close to the mast first, at about the height the hand already holds the load. A load
        # 0.6 m ahead makes the outline reach ~0.8 m forward and no forward route exists through the house
        # (fridge_cleanup_0 kitchen -> dining needs <= 0.55 m). The old lift-relative poses stay as fallbacks.
        z0 = float(self.tcp(hand)[2])
        close = [(reach, None, dz) for reach in (0.25, 0.30, 0.35, 0.40) for dz in (0.05, 0.10, 0.0, 0.15)]
        old = [(reach, rise, None) for reach, rise in ((0.45, 0.25), (0.50, 0.20), (0.55, 0.15), (0.60, 0.10))]
        for reach, rise, dz in close + old:
            z = z0 + dz if dz is not None else lift + 0.60 + rise
            p = np.array([x, y, z]) + reach * forward + lateral
            if self.solve(hand, p, R, seeds=6) is not None:
                self.pose({hand: (p, R)}, speed=0.6)
                self.verify_held()
                if self.events:
                    self.events[-1]["stow_reach_m"] = reach
                o = self.robot_outline()
                print("stow", hand, "reach", reach, "dz", dz, "outline front", round(float(o.max(0)[1]), 2), flush=True)
                return
        print("stow", hand, "no carry pose reachable", flush=True)

    def interior_depth(self, receptacle, point, normal):
        """How far `point` lies behind the fixture front (0 for open surfaces)."""
        if receptacle in self.bindings and self.bindings[receptacle]["kind"] != "stove-knob":
            b = self.bindings[receptacle]
            j = self.m.joint(b["joint"]).id
            if self.m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                geo = self.fixture_geometry(b)
                closed = geo["anchor"] + rotz(-geo["q"] * geo["axis"][2]) @ (geo["center"] - geo["anchor"])
                return max(0.0, float((closed - point) @ normal) - 0.03)
        return 0.08

    def verify_held_at(self, stage):
        try:
            self.verify_held()
        except RuntimeError as exc:
            raise RuntimeError(f"{exc} (at {stage}; touching {self.touching()})") from None

    def release_frame(self, hand, approach):
        """Wrist pose that keeps the grasp, for an upright object yawed to suit the approach."""
        g = self.grasp_frames[hand]
        mode = "top" if g["mode"] == "center" else g["mode"]
        R = self.mode_frame(mode, g["pitch"], approach)
        # Object rotation that carries the recorded wrist frame onto R, restricted to yaw.
        Ro = R @ g["wrist_in_object"].T
        yaw = np.arctan2(Ro[1, 0], Ro[0, 0])
        Ro = rotz(yaw)
        if mode == "top" and abs(g["pitch"] - 90) < 1:
            # v8 2026-12-21: a wrist-down pinch is symmetric about the vertical, so the wrist turned half a turn
            # holds the object the same way. Keep the hand on the robot's side of the object: on the far side the
            # office tray release needed 0.62 m of reach (the v8 arm has ~0.40 m wrist-down).
            flip = rotz(yaw + np.pi)
            if float(np.dot((flip @ g["tcp_in_object"])[:2], approach[:2])) < float(np.dot((Ro @ g["tcp_in_object"])[:2], approach[:2])):
                return flip @ g["wrist_in_object"], flip @ g["tcp_in_object"]
        return Ro @ g["wrist_in_object"], Ro @ g["tcp_in_object"]

    def place_object(self, body, hand, receptacle, target, normal):
        sides = arms(hand)
        slot = f"{receptacle}:{body}"
        self.goals[slot] = target
        self.place_supports[slot] = self.support_body(receptacle)
        enclosed = receptacle in ENCLOSED or receptacle in self.bindings
        support = self.place_supports[slot]
        if hand == "both" or self.grasp_frames.get(hand) is None:
            self.dock_house(target, None, hand, distance=0.58, lift=self.lift_for(target[2], enclosed), outward=normal[:2])
            self.last_outward = normal[:2]
            for side in self.held:
                self.offsets[side] = self.tcp(side) - self.xyz(body)
            self.place(body, slot, hand=hand)
            return

        drawer = receptacle in self.bindings and self.m.jnt_type[self.m.joint(self.bindings[receptacle]["joint"]).id] == mj.mjtJoint.mjJNT_SLIDE
        basket = ("basket" in receptacle or "tray" in receptacle) and not enclosed
        if drawer or basket:
            from .navigation import _corners

            def top(root, include):
                zs = [_corners(self.m, self.d, g)[:, 2] for g in range(self.m.ngeom) if include(self.m.geom_bodyid[g], root)
                      and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
                return np.concatenate(zs)

            hang = float(self.tcp(hand)[2] - top(self.m.body(body).id, lambda b, r: self.m.body_rootid[b] == r).min())
        if drawer:
            # The drawer front stands above its box: clear it with the load's lowest point, not just the TCP.
            drawer_top = float(top(self.m.body(self.bindings[receptacle]["body"]).id, self.descendant).max())
        if basket:
            # Lowered on a diagonal from the carry pose, a snack box caught the rim and shoved the basket 11 cm
            # along the table (demo100 Office Deliveries 0, 2026-12-13): clear the rim, then go straight down.
            rim = max(float(top(int(b), lambda g, r: self.m.body_rootid[g] == self.m.body_rootid[r]).max())
                      for b in self.scorer.supports.get(receptacle, ()))

        def poses(pitch, approach, target):
            R, tcp_off = self.release_frame(hand, approach)
            at = target + tcp_off + [0, 0, 0.008]
            entry = at + [0, 0, 0.03] + (0.30 * -approach if enclosed else 0)
            exit_ = at + 0.26 * -approach + [0, 0, 0.012] if enclosed else at + [0, 0, 0.10]
            if enclosed and pitch >= 20:
                # Tilted wrist: travel in and out along the wrist axis.
                ax = R[:, 2]
                entry = at - 0.14 * ax + [0, 0, 0.01]
                exit_ = at - 0.14 * ax + [0, 0, 0.012]
                if drawer:
                    # An open drawer is open above: come straight down. Along a tilted wrist axis the hanging
                    # mug crossed the drawer front and dragged the drawer shut (Return Batches 2, 2026-12-12).
                    lift = max(0.15, drawer_top + hang + 0.03 - at[2])
                    entry = at + [0, 0, lift]
                    exit_ = at + [0, 0, lift]
            if basket:
                lift = max(0.03, rim + hang + 0.03 - at[2])
                entry = at + [0, 0, lift]
                exit_ = at + [0, 0, max(0.10, lift)]
            rise = at + [0, 0, 0.012]
            if self.grasp_frames[hand]["mode"] == "tangent":
                # One finger is inside the rim: rise clear before backing out,
                # with headroom checked under any shelf above.
                rise = at + [0, 0, 0.045]
                exit_ = rise + 0.26 * -approach
                if basket:
                    exit_ = at + [0, 0, max(0.10, lift)]
            return [(entry, R), (at + [0, 0, 0.02], R), (at, R), (rise, R), (exit_, R)]

        g = self.grasp_frames[hand]
        # Re-measure how the load actually hangs after the carry (a rim pinch lets
        # it pivot and slide); the release then rights it at its true height.
        self.record_grasp(hand, body, g["mode"], g["pitch"])
        g = self.grasp_frames[hand]
        # Only the shelf/floor itself may touch the load; walls, doors and frame may not.
        seat = frozenset(int(b) for b in self.scorer.supports.get(receptacle, ()))
        # .get, not .pop: a rolled-back attempt must still see every spare spot (demo100, 2026-12-12)
        targets = [np.asarray(target)] + list(self.spare_targets.get(body, []))
        if basket:
            # v8 2026-12-21 (user: the cup was placed with the base turned 75 deg): the cup's planned tray slot
            # overlapped the bowl already on the tray by ~1 cm, so every square-on release put the cup into the
            # bowl and only a turned base (cup hanging differently) passed. Slide the slot clear of the items
            # already on this tray first, keeping the planned slots as fallbacks.
            targets = [self.clear_slot(body, t, seat, self.m.body(int(self.m.body_rootid[next(iter(seat))])).name if seat else None) for t in targets[:1]] + targets

        if basket:
            # v8 2026-12-21 (user): carried at pick height, the arm and load met the tray wall on the approach.
            # Raise the lift first so the load's lowest point clears the rim by 5 cm.
            need = rim + 0.05 - (float(self.tcp(hand)[2]) - hang)
            if need > 0:
                self.set_lift(self.lift_value() + need)
                self.verify_held()

        def plans():
            # First feasible dock for every spot, easiest first: facing the
            # receptacle squarely needs the least turning with the load.
            errors, firsts = [], []
            for spot in targets:
                depth = self.interior_depth(receptacle, spot, normal)
                gen = self.plan_dock(hand, spot, normal, lambda p, a, spot=spot: poses(p, a, spot),
                                     pitches=(g["pitch"],), allow=seat, facing_first=getattr(self, "place_facing", True),
                                     # A low torso rested the elbow on a basket rim and lifted the basket on the way
                                     # out (demo100 Cooler Refill 0, 2026-12-13): try higher lifts first there.
                                     # Only for long hanging loads: with a short meal box the high torso released it on the
                                     # basket's front wall (Stove Cleanup 0, 15:20; the old order passed the same scene).
                                     # v8 2026-12-21 (user): over a tray the low lift put the arm and bowl into the
                                     # tray wall on the near docks; try the higher lifts the v8 lift allows.
                                     # v8 2026-12-21 (user): high first for every basket, short loads too; at the low
                                     # lift the elbow met the cabinet door under the counter and the small box stayed
                                     # 20 cm above the purple basket (kit_sorting, v8skills). The lift lowers it after.
                                     # Trays keep the old rule: the food container docked 0.2 m higher there and
                                     # dropped while coming down in place (classroom tray, r100).
                                     dzs=(0.2, 0.1, 0.3, 0.4, 0.5, 0.0) if basket and (hang > 0.08 or "tray" not in receptacle)
                                     else (0.0, 0.1, -0.1, 0.2),
                                     distances=tuple(depth + d for d in (0.50, 0.42, 0.58, 0.66)))
                try:
                    first = next(gen)
                except (RuntimeError, StopIteration) as exc:
                    errors.append(str(exc))
                    continue
                first["target"] = spot
                firsts.append((abs(first["angle"]) + abs(first["yaw_offset"]), len(firsts), first, gen, spot))
            if not firsts:
                raise RuntimeError(errors[0] + (f" (and {len(errors) - 1} other spots)" if len(errors) > 1 else ""))
            # demo100 v2 2026-12-14 (user): a spot reachable with the base facing it beats any spot that needs a turn.
            # Packing keeps its far-end-first slot order: preferring a facing slot there filled the basket out of order
            # and left a later item no dock at all (r25: Cafeteria Cleanup 1/2, Equipment Storage 0).
            if not getattr(self, "place_facing", True):
                # pre-r24 (r23) order: packing keeps slot order, otherwise least turning (approach angle + base yaw)
                firsts.sort(key=lambda t: (t[1],) if getattr(self, "packing", False) else t[:2])
            else:
                firsts.sort(key=lambda t: (t[1],) if getattr(self, "packing", False) else (t[2]["yaw_offset"] != 0,) + t[:2])
            for _, _, first, _, _ in firsts:
                yield first
            for _, _, _, gen, spot in firsts:
                try:
                    for plan in gen:
                        plan["target"] = spot
                        yield plan
                except RuntimeError:
                    pass

        gen = plans()
        plan = self.go_dock(gen, receptacle)
        for _ in range(3):
            # demo100 v2 2026-12-14: a square-on basket dock passed planning, but from the base pose actually reached
            # the release missed IK (Team Colors 1, orange basket, 2x). Check every release pose from where the base
            # stopped and redock at the next planned pose (e.g. turned 15 deg, as Team Colors 0 passed) if one fails.
            if all(self.solve(hand, np.asarray(p, float), R) is not None for p, R in plan["poses"]):
                break
            ev = self.events[-1]
            ev["redocked_after_release_ik"] = ev.get("redocked_after_release_ik", 0) + 1
            try:
                plan = self.go_dock(gen, receptacle)
            except RuntimeError:
                break
        target = plan["target"]
        self.goals[slot] = target
        if os.environ.get("CES_DEBUG_DIR"):
            print("place dock", np.round(target, 3), "base", np.round(plan["xy"], 2), round(np.degrees(plan["yaw"])),
                  "lift", round(plan["lift"], 2), "angle", plan["angle"], "yaw_off", plan["yaw_offset"], flush=True)
        (entry, R), (above, _), (at, _), (rise, _), (exit_, _) = plan["poses"]
        self.event("place", item=body, destination=receptacle, hand=hand)
        ev = self.events[-1]
        self.verify_held()
        cur = self.tcp(hand)
        landed = lambda: bool(self.contacts(body, support))
        # v8 2026-12-21 (user: move the lift down to place): over a tray or basket, raise the lift to clear the rim,
        # move across with the arm already in its release posture, then come straight down on the lift with the arm
        # held still. Reaching down with the arm from a high entry put the elbow into the wall cabinet (office cup)
        # and the out-of-reach entry slanted the bowl onto the tray's front wall (office bowl).
        rise_by = float(entry[2] - at[2]) + 0.02
        lift0 = self.lift_value()
        lo, hi = self.lift_bounds()
        by_lift = basket and self.solve(hand, at, R) is not None and lift0 + rise_by <= hi
        if os.environ.get("CES_DEBUG_DIR"):
            print("lift place", dict(lift0=round(lift0, 3), plan_lift=round(plan["lift"], 3), rise_by=round(rise_by, 3),
                  entry_z=round(float(entry[2]), 3), at_z=round(float(at[2]), 3), tcp=self.tcp(hand).round(3).tolist(),
                  by_lift=bool(by_lift), hi=hi), flush=True)
            Rc = self.d.site_xmat[self.sites[hand]].reshape(3, 3)
            q_now = self.d.qpos[self.joints[hand]]
            q_rel = self.solve(hand, at, R)
            print("release turn", hand, "deg", round(float(np.degrees(np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1)))), 1),
                  "joint change", None if q_rel is None else np.round(q_rel - q_now, 2).tolist(),
                  "grasp", self.grasp_frames.get(hand, {}).get("mode"), flush=True)
        if by_lift:
            # Arm and lift together from the carry pose to the release posture raised by rise_by: raising the lift
            # first pushed a high-carried bowl into the wall cabinet (office, r84).
            q_at = self.solve(hand, at, R)
            # First bring the hand down in place, in front of the counter, to the height it crosses at: carried at
            # ~1.35 m, crossing at that height jammed the arm under the wall cabinet (classroom bowl, r88).
            here = self.tcp(hand)
            if here[2] > at[2] + rise_by + 0.01:
                try:
                    self.pose_exact(hand, np.r_[here[:2], at[2] + rise_by], self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy(),
                                    speed=0.5, tries=2)
                except RuntimeError:
                    pass
                self.verify_held()
            lid = self.m.actuator(NS + "lift_joint_act").id
            ids = np.r_[self.aids[hand], lid]
            goal = np.r_[q_at, lift0 + rise_by]
            # v8 2026-12-21: a single joint-space move from the carry pose dipped the forearm onto the counter top
            # beside the purple basket; it lay there and the hand ended 30 cm off (kit_sorting, v8skills r99).
            # Follow the straight line to the release posture instead, with the lift rising along it, and keep the
            # single move only when a waypoint has no IK. Same end posture as before.
            start, end_ = self.tcp(hand).copy(), at + [0, 0, rise_by]
            n = max(2, int(np.ceil(np.linalg.norm(end_ - start) / 0.03)))
            q_here = self.d.qpos[self.joints[hand]].copy()

            def line(turn):
                """Waypoints seeded from the previous one. turn=True also spreads the wrist turn into the release
                frame over the path, every step limited to 0.5 rad; turn=False turns it on the first step."""
                out, q_prev = [], q_here
                Rc = Rotation.from_matrix(self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy())
                Rr = Rotation.from_matrix(R)
                slerp = Slerp([0.0, 1.0], Rotation.concatenate([Rc, Rr]))
                for i in range(1, n + 1):
                    u = i / n
                    Ru = slerp(u).as_matrix() if turn else R
                    q = self.solve(hand, start + (end_ - start) * u, Ru, lift=lift0 + rise_by * u, seed=q_prev,
                                   max_change=0.5 if turn or i > 1 else None)
                    if q is None:
                        return None
                    q_prev = q
                    out.append(np.r_[q, lift0 + rise_by * u])
                return out

            # v8 2026-12-21: turning the wrist on the first step re-posed the whole left arm at once (shoulder
            # 2.45 rad for a 92 deg wrist turn) and the small box pinched near its top slid out of the jaws
            # (archive storage, two-object carry r104-r110). Spread the turn first; keep the old path otherwise.
            path = line(True) or line(False)
            if path:
                prev_goal = self.targets[ids].copy()
                for wp in path:
                    seconds = max(float(np.max(np.abs(wp[:-1] - prev_goal[:-1]))) / 0.6, abs(wp[-1] - prev_goal[-1]) / 0.18, 0.06)
                    steps = max(1, round(seconds * 50))
                    for k in range(1, steps + 1):
                        self.targets[ids] = prev_goal + (wp - prev_goal) * k / steps
                        self.step()
                    prev_goal = wp
            else:
                span = max(float(np.max(np.abs(self.targets[self.aids[hand]] - q_at))) / 0.6, rise_by / 0.18, 0.6)
                self.interpolate(ids, goal, span)
            # Let the arm finish moving before measuring its error: corrected while it still lagged 11 cm, the
            # re-aim overshot the slot by 11 cm (office cup, r86).
            prev = self.tcp(hand).copy()
            for _ in range(100):
                for _ in range(5):
                    self.step()
                now = self.tcp(hand).copy()
                if np.linalg.norm(now - prev) < 0.001:   # < 1 cm/s over 0.1 s
                    break
                prev = now
            self.verify_held()
            self.pose_exact(hand, at + [0, 0, rise_by], R, speed=0.5, tries=2)
            if os.environ.get("CES_DEBUG_DIR"):
                print("over slot on the lift", self.xyz(body).round(3), "lift", round(self.lift_value(), 3), self.touching(), flush=True)
            for step in [0.01] * int(max(0, rise_by - 0.03) / 0.01) + [0.005] * 12:
                if landed():
                    break
                self.set_lift(max(lo, self.lift_value() - step)) if step > 0.003 else None
                for _ in range(10):
                    self.step()
            ev["lowered_on_lift"] = True
        else:
            if basket and cur[2] < entry[2]:
                # Rise in place first: the move from the carry pose swept a hanging bottle through a counter basket
                # (demo100 Cooler Refill 0, 2026-12-13).
                self.pose({hand: (np.r_[cur[:2], entry[2]], R)}, speed=0.5)
            if not enclosed and not basket:
                # Open surface: arrive 10 cm above the entry first. The joint-space move from the carry pose dipped
                # the hanging cup onto the table 15 cm short of the spot and the move on dragged it out of the
                # jaws and off the edge (painting station, two-object carry, r111/r113/r114).
                try:
                    self.pose_exact(hand, entry + [0, 0, 0.10], R, speed=0.6, tries=2)
                except RuntimeError:
                    pass
            # Re-aimed like `above` below, in case the loaded arm stops short.
            self.pose_exact(hand, entry, R, speed=0.6, tries=3)
            if os.environ.get("CES_DEBUG_DIR"):
                print("at entry", self.xyz(body).round(3), self.touching(), flush=True)
            # v8 2026-12-22: re-aim by the measured TCP error (as the lowering below does). The soft YAM elbow (kp 10)
            # sagged 0.4-0.5 rad at the 0.58 m table dock, so the cup touched down 13-16 cm short and one fell off the
            # table edge (painting station, r111). The elbow is far from its 10 N m limit, so re-aiming reaches it.
            self.pose_exact(hand, above, R, speed=0.5, tries=3)
            if os.environ.get("CES_DEBUG_DIR"):
                print("at above", self.xyz(body).round(3), self.touching(), flush=True)
            # Lower in 5 mm steps until the load rests on the support: a load that
            # hangs tilted touches early, and pressing on to the planned height
            # wedges it under the hand.
            for dz in np.arange(0.02, -0.0201, -0.005):
                self.pose_exact(hand, at + [0, 0, dz], R, stop=landed)
                if landed():
                    break
        if os.environ.get("CES_DEBUG_DIR"):
            print("pre-relieve q err", np.round(self.targets[self.aids[hand]] - self.d.qpos[self.joints[hand]], 3), "tcp", self.tcp(hand).round(3),
                  "robot-robot", sorted({f"{self.m.body(self.m.geom_bodyid[c.geom1]).name}~{self.m.body(self.m.geom_bodyid[c.geom2]).name}" for c in self.d.contact
                                         if self.m.geom_bodyid[c.geom1] in self.robot_bodies and self.m.geom_bodyid[c.geom2] in self.robot_bodies}),
                  "held-other", {s: sorted({self.m.body(self.m.geom_bodyid[c.geom1 if self.m.body_rootid[self.m.geom_bodyid[c.geom2]] == self.m.body_rootid[self.m.body(it).id] else c.geom2]).name
                                            for c in self.d.contact if self.m.body_rootid[self.m.body(it).id] in (self.m.body_rootid[self.m.geom_bodyid[c.geom1]], self.m.body_rootid[self.m.geom_bodyid[c.geom2]])})
                                 for s, it in self.held.items() if s != hand}, flush=True)
        # Hold the arm where it physically is, so nothing presses on the load.
        self.targets[self.aids[hand]] = self.d.qpos[self.joints[hand]]
        self.advance(0.1)
        ev["at_release"] = dict(object=self.xyz(body).round(3).tolist(), target=np.round(target, 3).tolist(),
                                tcp=self.tcp(hand).round(3).tolist(), tcp_goal=np.round(at, 3).tolist(),
                                touching_support=bool(self.contacts(body, support)))
        if os.environ.get("CES_DEBUG_DIR"):
            root = self.m.body_rootid[self.m.body(body).id]
            touch = sorted({self.m.body(self.m.geom_bodyid[c.geom1 if self.m.body_rootid[self.m.geom_bodyid[c.geom2]] == root else c.geom2]).name
                            for c in self.d.contact if root in (self.m.body_rootid[self.m.geom_bodyid[c.geom1]], self.m.body_rootid[self.m.geom_bodyid[c.geom2]])})
            print("at release", ev["at_release"], "bowl touches", touch, "lift", round(float(self.d.joint(NS + "lift_joint").qpos[0]), 3),
                  "robot touches", sorted({f"{self.m.body(self.m.geom_bodyid[c.geom1]).name}~{self.m.body(self.m.geom_bodyid[c.geom2]).name}" for c in self.d.contact
                                           if (self.m.geom_bodyid[c.geom1] in self.robot_bodies) != (self.m.geom_bodyid[c.geom2] in self.robot_bodies)}),
                  "q err", np.round(self.targets[self.aids[hand]] - self.d.qpos[self.joints[hand]], 3), flush=True)
        mode = self.grasp_frames.get(hand, {}).get("mode")
        self.targets[self.fingers[hand]] = OPEN
        del self.held[hand]
        self.grasp_frames.pop(hand, None)
        self.advance(0.5)
        if os.environ.get("CES_DEBUG_DIR"):
            print("after open", mode, flush=True)
            self.debug_grip(body, hand)
        open_R = self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy()
        if mode == "tangent":
            self.release_rim_pinch(hand, body, open_R)
        else:
            back = self.tcp(hand) - 0.06 * open_R[:, 2]
            if basket:
                # Backing out sideways, the forearm hooked the basket rim and lifted the basket (demo100 Cooler
                # Refill 0, 2026-12-13): rise straight out instead.
                back = self.tcp(hand) + [0, 0, 0.08]
            try:
                if by_lift:
                    # Leave the way it came in: up on the lift, arm still (v8 2026-12-21).
                    self.set_lift(self.lift_value() + 0.10)
                else:
                    self.pose({hand: (back, open_R)}, speed=0.6)
                    self.pose({hand: (exit_, open_R)}, speed=0.6)
            except RuntimeError as exc:
                if os.environ.get("CES_DEBUG_DIR"):
                    print("retreat pose failed:", exc, self.xyz(body).round(3), flush=True)
                self.back_off(0.2)
        for _ in range(50):
            if np.linalg.norm(self.d.cvel[self.m.body(body).id]) < 0.025:
                break
            self.step()
        ok = self.contacts(body, support) or self.support_of(self.by_body[body]["role"]) == receptacle
        ev["release"] = dict(item=body, physical_support=bool(ok), success=bool(ok))
        if not ok:
            raise RuntimeError(f"Release {body} into {receptacle}: object {self.xyz(body).round(3)}, target {np.round(target, 3)}")

    def hand_touches(self, hand, body):
        root = self.m.body_rootid[self.m.body(body).id]
        prefix = NS + ("gripper_R" if hand == "right" else "gripper_L")
        tips = {b for b in self.robot_bodies if self.m.body(b).name.endswith("_R" if hand == "right" else "_L")}
        for c in self.d.contact:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if (b1 in tips and self.m.body_rootid[b2] == root) or (b2 in tips and self.m.body_rootid[b1] == root):
                return True
        return False

    def release_rim_pinch(self, hand, body, R):
        """Leave a bowl released from a level rim pinch without dragging it.

        The load hangs pivoted, so the hand sits above its planned height with a
        shelf close overhead: free the fingers with short moves first, then back
        out in steps, stopping if the bowl follows. The base never moves while
        the hand still touches the bowl."""
        a, jaw = R[:, 2], R[:, 1]
        self.advance(0.3)
        start = self.tcp(hand)
        moves = [[0, 0, 0.02], 0.015 * jaw, -0.015 * jaw, [0, 0, 0.035], 0.015 * jaw + [0, 0, 0.02],
                 -0.015 * jaw + [0, 0, 0.02]]
        for move in moves:
            if not self.hand_touches(hand, body):
                break
            try:
                self.pose_exact(hand, start + np.asarray(move), R, speed=0.3, tries=2)
            except RuntimeError:
                continue
        if self.hand_touches(hand, body):
            raise RuntimeError(f"Open {hand} hand still touches {body} after release: {self.touching()} "
                               f"tcp {self.tcp(hand).round(3)} start {start.round(3)} object {self.xyz(body).round(3)}")
        for _ in range(60):
            if np.linalg.norm(self.d.cvel[self.m.body(body).id]) < 0.02:
                break
            self.step()
            self.waits["load_settle"] = self.waits.get("load_settle", 0) + 0.02
        here = self.tcp(hand)
        rest = self.xyz(body)
        for step in range(1, 7):
            try:
                self.pose({hand: (here - 0.05 * step * a, R)}, speed=0.5)
            except RuntimeError:
                break
            if np.linalg.norm(self.xyz(body) - rest) > 0.015 and self.hand_touches(hand, body):
                raise RuntimeError(f"{body} followed the {hand} hand out of the receptacle "
                                   f"({np.linalg.norm(self.xyz(body) - rest):.3f} m)")

    def support_for(self, destination):
        if destination in self.place_supports:
            return self.place_supports[destination]
        return super().support_for(destination)

    def lift_for(self, z, enclosed):
        return float(np.clip(z - (0.60 if enclosed else 0.45), 0, 1.0))

    def transfer_object(self, role, receptacle):
        item = self.roles[role]
        body = item["body"]
        source = self.support_of(role) or "kitchen_counter"
        hands, reason = self.hand_candidates(item)
        target = self.place_target(role, receptacle)

        # v8 2026-12-21 (user): cups go through the generic path below, top grip first; this older path only has
        # the rim pinch, which dropped the classroom_refill cups on the YAM. Bowls and pots keep it.
        if item["category"] == "pot" or (receptacle == "dining_table" and source == "kitchen_counter"
                                         and item["category"] == "bowl"):
            # Qualified set-table and pot transfers.
            destination = np.asarray(item["destination_position"]) if receptacle == "dining_table" else target
            room = "dining" if receptacle == "dining_table" else "kitchen"
            self.transfer(item, destination, room, source="kitchen", slot=receptacle)
            return
        modes = self.grasp_modes(item, source, receptacle)
        self.grip_high = "basket" in str(receptacle) or "tray" in str(receptacle)
        candidates = [dict(hand=h, mode=m) for m in modes for h in hands if h != "both"]
        if modes == ("tangent",):
            # The level rim pinch lets the load pivot; vary tilt and pinch depth
            # and keep the first variant that physically completes.
            candidates = [dict(hand=h, mode="tangent", pitch=p, pinch=d)
                          for p, d in ((0, 0.026), (15, 0.026), (0, 0.034), (15, 0.018), (0, 0.018), (15, 0.034))
                          for h in hands if h != "both"]

        if self.grip_high and item["category"] == "drink_bottle" and "side" in modes:
            # 03:10 2026-12-14: with the high side grip, Team Colors 1's first bottle slipped out before the carry in
            # every mode; the old mid-height grip carried it (r19). Keep the old grip as the last alternative.
            candidates += [dict(hand=h, mode="side", low=True) for h in hands if h != "both"]

        if "basket" in str(receptacle) or "tray" in str(receptacle):
            # v2 2026-12-14: with the base square to the orange basket the snack box caught the basket wall while
            # lowering, the arm was shoved 14 cm and the next step had no IK (Team Colors 1, 3x); Team Colors 0
            # passed the same room docked 15 deg off. Last resort: the same trials with turned docks allowed first.
            candidates += [dict(c, facing=False) for c in list(candidates)]

        def run(hand, mode, pitch=None, pinch=None, low=False, facing=True):
            self.grip_high = ("basket" in str(receptacle) or "tray" in str(receptacle)) and not low
            self.place_facing = facing
            self.pick_object(body, hand, mode, self.receptacle_normal(source, self.xyz(body)), source, pitch, pinch)
            self.place_object(body, hand, receptacle, target, self.receptacle_normal(receptacle, target))

        self.attempt(f"transfer {role} -> {receptacle}", candidates, run)

    def pair_eligible(self, role_a, role_b, receptacle):
        """Two one-hand objects from the same open support to the same open destination (two-object carry)."""
        if receptacle in ENCLOSED or receptacle in self.bindings:
            return False
        if self.support_of(role_a) != self.support_of(role_b) or self.support_of(role_a) in self.bindings:
            return False
        items = [self.roles[r] for r in (role_a, role_b)]
        if any(i["category"] == "pot" for i in items):
            return False
        # Bowls counter -> dining table go through the qualified set-table transfer when carried alone; through the
        # generic place the YAM arm sagged 0.5-0.7 rad at the 0.58 m dock and dropped the bowl off the table edge
        # (dinner service pair, r111, 2026-12-21). Never pair them.
        if receptacle == "dining_table" and self.support_of(role_a) == "kitchen_counter" and any(i["category"] == "bowl" for i in items):
            return False
        keep = getattr(self, "next_hand", None)   # hand_candidates alternates the preferred hand; do not consume it
        ok = all("both" not in self.hand_candidates(i)[0] for i in items)
        if keep is not None:
            self.next_hand = keep
        return ok

    def transfer_pair(self, role_a, role_b, receptacle):
        """Pick one object per hand, drive once, place both (LinearBot pilot 2026-12-21, CES_LB_PAIR=1).

        Sequential single-arm picks and releases through the qualified pick_object / place_object; the first
        object stays stowed in its hand while the other hand picks and releases. Falls back to one object
        at a time when no hand assignment works."""
        source = self.support_of(role_a) or "kitchen_counter"
        bodies = {r: self.roles[r]["body"] for r in (role_a, role_b)}
        modes = {r: self.grasp_modes(self.roles[r], source, receptacle) for r in (role_a, role_b)}
        self.grip_high = "basket" in str(receptacle) or "tray" in str(receptacle)

        def run(first, second, mode_first, mode_second):
            self.place_facing = True
            for role, hand, mode in ((role_a, first, mode_first), (role_b, second, mode_second)):
                body = bodies[role]
                self.pick_object(body, hand, mode, self.receptacle_normal(source, self.xyz(body)), source, None, None)
            for role, hand in ((role_a, first), (role_b, second)):
                self.packing = role == role_a
                target = self.place_target(role, receptacle)
                self.place_object(bodies[role], hand, receptacle, target, self.receptacle_normal(receptacle, target))
            self.packing = False

        candidates = [dict(first=h1, second=h2, mode_first=m1, mode_second=m2)
                      for h1, h2 in (("left", "right"), ("right", "left"))
                      for m1 in modes[role_a][:2] for m2 in modes[role_b][:2]]
        saved = self.checkpoint()
        try:
            self.attempt(f"transfer pair {role_a} + {role_b} -> {receptacle}", candidates, run)
            return True
        except RuntimeError as exc:
            print(f"Pair carry failed for {role_a} + {role_b} ({exc}); one object at a time", flush=True)
            self.restore(saved)
            return False

    # ------------------------------------------------------ demo100: basket carry
    ROOM_OF = {"kitchen_counter": "kitchen", "dining_table": "dining"}

    def free_surface_spots(self, receptacle, body, radius, solid_only=False):
        """Free spots for `body` on an open surface, nearest the robot-side edge first (demo100, 2026-12-12)."""
        from cross_episode_sim.tasks.breakfast.scene import SUPPORTS, support_bounds
        from .navigation import _corners
        room = self.ROOM_OF[receptacle]
        lo, hi = support_bounds(self.m, self.d, SUPPORTS[room])
        top = hi[2]
        own = self.m.body_rootid[self.m.body(body).id]
        table = {b for b in range(self.m.nbody) if self.descendant(b, self.m.body(SUPPORTS[room]).id)}
        boxes = []
        for g in range(self.m.ngeom):
            b = self.m.geom_bodyid[g]
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]) or self.m.body_rootid[b] == own or b in table:
                continue
            if (self.m.body(b).name or "").startswith(NS):
                continue
            c = _corners(self.m, self.d, g)
            if c[:, 2].max() < top + 0.003 or c[:, 2].min() > top + 0.45:
                continue
            boxes.append((c[:, :2].min(0), c[:, :2].max(0)))
        outward = np.asarray(self.manifest["outward"][room], float)

        def solid(xy):
            # 2026-12-15: the support's own top must lie under the footprint. Openings below the top (a sink
            # basin) passed the obstacle test and a carried basket was set down into the sink (Reading Return 2).
            geomid = np.zeros(1, np.int32)
            for dx, dy in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                p = np.array([xy[0] + 0.7 * radius * dx, xy[1] + 0.7 * radius * dy, top + 0.30])
                dist = mj.mj_ray(self.m, self.d, p, np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
                if dist < 0 or self.m.geom_bodyid[geomid[0]] not in table or abs(p[2] - dist - top) > 0.01:
                    return False
            return True

        spots = []
        for x in np.arange(lo[0] + radius, hi[0] - radius + 1e-9, 0.03):
            for y in np.arange(lo[1] + radius, hi[1] - radius + 1e-9, 0.03):
                xy = np.array([x, y])
                gap = min((np.linalg.norm(np.clip(xy, bl, bh) - xy) for bl, bh in boxes), default=np.inf)
                if gap > radius + 0.02 and (not solid_only or solid(xy)):
                    edge = max(np.array([lo[0], hi[0]]) * outward[0]) + max(np.array([lo[1], hi[1]]) * outward[1])
                    spots.append((edge - xy @ outward, np.r_[xy, top + 0.002]))
        if not spots:
            raise RuntimeError(f"No free spot on {receptacle} for {body}")
        return [p for _, p in sorted(spots, key=lambda t: t[0])]

    def carry_basket(self, role, receptacle):
        """Two-hand carry of a (loaded) basket: pinch its two side walls like a pot rim, dock, set down."""
        item = self.roles[role]
        body = item["body"]
        source = self.support_of(role)
        if source not in self.ROOM_OF or receptacle not in self.ROOM_OF:
            raise RuntimeError(f"basket carry needs open surfaces, got {source} -> {receptacle}")
        # v3 tray: 50 cm between the handle tabs, so its footprint circle is larger than the basket's.
        free = self.free_surface_spots(receptacle, body, 0.31 if "tray" in role else 0.22, solid_only=True)[:6]
        spots = []
        if receptacle == "dining_table" and "destination_position" in item:
            goal = np.asarray(item["destination_position"], float)
            if abs(goal[2] - free[0][2]) < 0.03:       # only a goal that lies on this receptacle
                spots = [goal]
        spots += free
        self.cookware.add(body)
        slot = f"{receptacle}:{body}"
        self.place_supports[slot] = self.support_body(receptacle)
        src_room, dst_room = self.ROOM_OF[source], self.ROOM_OF[receptacle]

        # 2026-12-14: grip the two exterior handle tabs from above, one hand each, jaws across the tab width.
        # The old two-hand side-wall pinch let the basket swing out of one hand on the drive (lb_test
        # equipment_storage_0, grocery_storage_0: "left lost bilateral contact").
        def run(spot, distance):
            self.event("carry_basket", item=body, destination=receptacle)
            # 2026-12-20: both hands are empty here; fold them to the travel posture before docking. The arm that
            # loaded the tray was left reaching low over the counter, and on the v8 LinearBot its wrist hit the
            # counter edge on every carry dock (v8 test 6, distances 0.42/0.48/0.54).
            self.tuck()
            self.dock_house(self.xyz(body), src_room, "both", distance=distance, lateral_shift=0.0, lift=0.49)
            self.grip_basket_tabs(body)
            self.carry_basket_to(body, slot, spot, dst_room)

        candidates = [dict(spot=p, distance=d) for p in spots[:4] for d in (0.48, 0.42, 0.54)]
        self.attempt(f"carry_basket {role} -> {receptacle}", candidates, run)

    def lift_bounds(self):
        """Usable lift values: 0..1 as before, cut to the model's joint range (the v8 LinearBot's lift zero is
        shifted by 0.143 m, so its lowest reachable value is 0.143; build_holobase.py)."""
        lo, hi = self.m.jnt_range[self.m.joint(NS + "lift_joint").id]
        # v8 2026-12-21 (user: the lift was too low, the arm and bowl hit the tray): the shifted v8 lift runs to 1.16;
        # the old 1.0 cap threw away its top 16 cm.
        return max(0.0, float(lo)), float(hi)

    def lift_value(self):
        return float(self.targets[self.m.actuator(NS + "lift_joint_act").id])

    def basket_tab_poses(self, body):
        """Top-down hand poses on the basket's two handle tabs, keyed by the hand on that side of the robot."""
        R = self.d.body(body).xmat.reshape(3, 3)
        tabs = []
        if mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, f"{body}_handle1") >= 0:
            for g in (f"{body}_handle-1", f"{body}_handle1"):
                gid = self.m.geom(g).id
                tabs.append(self.d.geom_xpos[gid].copy())
            jaw = R[:, 1]                   # tabs project along the basket x axis; jaws close across their width
        else:
            # v3 tray without handles (user 2026-12-20): pinch the middle of each short end wall 2.5 cm below its
            # top edge, jaws closing across the wall thickness (tray x axis).
            for g in (f"{body}_side_x-1", f"{body}_side_x1"):
                gid = self.m.geom(g).id
                tabs.append(self.d.geom_xpos[gid] + R[:, 2] * (self.m.geom_size[gid][2] - 0.025))
            jaw = R[:, 0]
        theta = self.d.qpos[self.m.joint(NS + "base_theta").qposadr[0]]
        left_dir = np.array([np.cos(theta), np.sin(theta), 0])   # dock_house: base heading = robot's left (lateral)
        left, right = sorted(tabs, key=lambda p: -(p - self.xyz(body)) @ left_dir)
        if abs(unit(left - right) @ left_dir) < 0.7:
            raise RuntimeError(f"{body} handles do not face the two hands (handle axis "
                               f"{np.degrees(np.arccos(abs(unit(left - right) @ left_dir))):.0f} deg off)")
        poses = {}
        for hand, p in (("left", left), ("right", right)):
            options = [frame(-UP, s * jaw) for s in (1, -1)]
            R_ok = next((Rg for Rg in options if self.solve(hand, p, Rg, seeds=8) is not None), options[0])
            poses[hand] = (p, R_ok)
        return poses

    def fit_lift(self, targets):
        """Set the lift so every (hand, position, rotation) in targets has IK; the lift moves first."""
        current = self.lift_value()
        for dz in (0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15, 0.20, -0.20, 0.30, -0.30):
            lift = float(np.clip(current + dz, *self.lift_bounds()))
            if all(self.solve(h, p, R, lift=lift, seeds=8) is not None for h, p, R in targets):
                if dz:
                    self.set_lift(lift)
                return lift
        raise RuntimeError("no lift height reaches both basket handles")

    def grip_basket_tabs(self, body):
        poses = self.basket_tab_poses(body)
        above = {h: (p + [0, 0, 0.10], R) for h, (p, R) in poses.items()}
        self.fit_lift([(h, p, R) for h, (p, R) in list(poses.items()) + list(above.items())])
        self.settle_lift(80)
        poses = self.basket_tab_poses(body)
        above = {h: (p + [0, 0, 0.10], R) for h, (p, R) in poses.items()}
        # Tray walls (no handle tabs) are 1 cm thick: open 1.3 cm a side, not the full 4.7 cm, so the inner pad
        # comes down just inside the wall and clear of the tray contents (v8 test 11: a bowl rim held it open).
        walls = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, f"{body}_handle1") < 0
        for h in poses:
            self.targets[self.fingers[h]] = -0.013 if walls else OPEN
        start = self.xyz(body)
        self.pose(above, speed=1.0)
        self.pose_pair_exact(above, speed=0.5)
        self.pose_pair_exact(poses, speed=0.3)
        if os.environ.get("CES_DEBUG_DIR"):
            print("basket tabs", {h: (np.round(p, 3).tolist(), self.tcp(h).round(3).tolist()) for h, (p, _) in poses.items()},
                  flush=True)
        for h in poses:
            self.targets[self.fingers[h]] = 0
        stable = 0
        for _ in range(60):
            self.step()
            self.waits["confirm_grasp"] = self.waits.get("confirm_grasp", 0) + 0.02
            stable = stable + 1 if all(self.fingers_touch(body, h) for h in poses) else 0
            if stable >= 5:
                break
        if stable < 5 and os.environ.get("CES_DEBUG_DIR"):
            for h in poses:
                tips = {self.m.body(NS + f"tip_{f}_{SIDES[h]}").id for f in ("left", "right")}
                hits = sorted({(self.m.body(self.m.geom_bodyid[g]).name, self.m.geom(o).name or str(o), round(float(c.dist), 4))
                               for c in self.d.contact for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1))
                               if self.m.geom_bodyid[g] in tips})
                try:
                    fq = np.round(self.d.qpos[[self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]] for a in np.atleast_1d(self.fingers[h])]], 4).tolist()
                except Exception as exc:
                    fq = repr(exc)
                print("tab grip", h, "fingers", fq,
                      "tcp", self.tcp(h).round(3).tolist(), "contacts", hits, flush=True)
        if stable < 5:
            raise RuntimeError(f"Two-hand grasp failed on {body} handles/walls: "
                               f"{ {h: self.fingers_touch(body, h) for h in poses} }")
        for h in poses:
            self.held[h] = body
        # Raise with the mast lift so both hands move as one rigid pair (separate arm moves drift apart
        # mid-motion and pull a handle out of one hand).
        self.set_lift(self.lift_value() + 0.12)
        self.settle_lift()
        for h in poses:
            self.offsets[h] = self.tcp(h) - self.xyz(body)
        self.verify_held()
        if self.xyz(body)[2] - start[2] < 0.08:
            raise RuntimeError(f"{body} did not lift with both hands")
        self.events[-1]["two_hand_handles"] = True

    def pose_pair_exact(self, targets, speed=0.4, tolerance=0.004, tries=4):
        """pose() for both hands together, re-aimed by each hand's measured TCP error."""
        aim = {h: np.asarray(p, float).copy() for h, (p, _) in targets.items()}
        for _ in range(tries):
            self.pose({h: (aim[h], targets[h][1]) for h in targets}, speed=speed)
            # Measure only once both hands have stopped: a still-lagging arm gave a wrong correction and the left
            # tray-tab grip came down 1.7 cm high, its inner finger closing on the bowl (office r88).
            prev = np.r_[[self.tcp(h) for h in targets]]
            for _ in range(20):
                for _ in range(5):
                    self.step()
                now = np.r_[[self.tcp(h) for h in targets]]
                if np.abs(now - prev).max() < 0.001:
                    break
                prev = now
            errors = {h: np.asarray(targets[h][0], float) - self.tcp(h) for h in targets}
            if max(np.linalg.norm(e) for e in errors.values()) < tolerance:
                return
            for h in targets:
                aim[h] = aim[h] + errors[h]

    def settle_lift(self, steps=40):
        lift = self.m.joint(NS + "lift_joint").qposadr[0]
        for _ in range(steps):
            if abs(self.d.qpos[lift] - self.lift_value()) < 0.002:
                break
            self.step()
            self.waits["lift_tracking"] = self.waits.get("lift_tracking", 0) + 0.02

    def carry_basket_to(self, body, slot, spot, room):
        """Dock so the held basket hangs over `spot`, lower it with the lift, open both hands, lift clear.
        The arms keep their grip pose from the pick to the release."""
        spot = np.asarray(spot, float)
        theta = self.d.qpos[self.m.joint(NS + "base_theta").qposadr[0]]
        left = np.array([np.cos(theta), np.sin(theta)])
        forward = np.array([np.sin(theta), -np.cos(theta)])
        base = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
        rel = self.xyz(body)[:2] - base
        reach, side = float(rel @ forward), float(rel @ left)
        clear = spot[2] + 0.06 - self.xyz(body)[2]          # basket bottom 6 cm above the destination surface
        lift = self.lift_value() + max(clear, 0.0)
        if lift > 1.0:
            raise RuntimeError(f"lift cannot raise {body} over the {slot.split(':')[0]}")
        self.set_lift(lift)
        self.settle_lift()
        self.dock_house(spot, room, "both", distance=reach, lateral_shift=-side, lift=lift)
        self.verify_held()
        self.event("place", item=body, destination=slot, hand="both")
        support = self.place_supports.get(slot)
        # Lower until the basket rests on the surface (the lift lags a few mm; step down until contact).
        self.set_lift(self.lift_value() - (self.xyz(body)[2] - (spot[2] - 0.002)))
        self.settle_lift(60)
        for _ in range(6):
            if support is None or self.contacts(body, support):
                break
            self.set_lift(self.lift_value() - 0.004)
            self.settle_lift(20)
        if support is not None and not self.contacts(body, support):
            raise RuntimeError(f"{body} did not reach {support} (basket z {self.xyz(body)[2]:.3f})")
        self.verify_held()
        hands = [h for h, b in self.held.items() if b == body]
        for h in hands:
            self.targets[self.fingers[h]] = OPEN
            del self.held[h]
        for _ in range(40):
            self.step()
            self.waits["finger_opening"] = self.waits.get("finger_opening", 0) + 0.02
        self.set_lift(self.lift_value() + 0.10)
        self.settle_lift()
        for _ in range(50):
            if np.linalg.norm(self.d.cvel[self.m.body(body).id]) < 0.025:
                break
            self.step()
            self.waits["release_settling"] = self.waits.get("release_settling", 0) + 0.02
        if support is not None and not self.contacts(body, support):
            if os.environ.get("CES_DEBUG_DIR"):
                root = self.m.body(body).id
                touching = sorted({self.m.body(int(self.m.body_rootid[self.m.geom_bodyid[g]])).name
                                   for c in self.d.contact for g in (c.geom1, c.geom2)
                                   if root in (self.m.body_rootid[self.m.geom_bodyid[c.geom1]],
                                               self.m.body_rootid[self.m.geom_bodyid[c.geom2]])})
                print("basket release debug", dict(xyz=self.xyz(body).round(3).tolist(), spot=np.round(spot, 3).tolist(),
                      up=self.d.body(body).xmat.reshape(3, 3)[:, 2].round(3).tolist(), touching=touching), flush=True)
            raise RuntimeError(f"{body} is not resting on {support} after release")
        up = self.d.body(body).xmat.reshape(3, 3)[:, 2]
        if up[2] < np.cos(np.radians(10)):
            raise RuntimeError(f"{body} tilted {np.degrees(np.arccos(up[2])):.0f} deg after release")
        self.goals[slot] = self.xyz(body).copy()

    # ------------------------------------------------------------------- plan
    # Lowest shelf LinearBot can load. Under-counter shelves (0.38 m and 0.62 m
    # in clear_and_store_000005) need a wrist pointing down that does not fit
    # under the shelf above, and tilted or level rim pinches do not hold a bowl
    # on the carry; wall cabinets (1.72 m) take a level-wrist rim pinch.
    LOWEST_SHELF = 1.0

    def shelf_top(self, floor_geom):
        g = self.m.geom(floor_geom).id
        return float(self.d.geom_xpos[g][2] + self.m.geom_aabb[g, 5])

    def reachable_cabinet(self, name):
        """The plan's cabinet, or the nearest kitchen cabinet shelf the robot can load.

        Any kitchen cabinet shelf satisfies the semantic goal, so a low cabinet
        is swapped for a wall cabinet the tall robot reaches with a level wrist.
        """
        b = self.bindings.get(name)
        lowest = float(os.environ.get("CES_LOWEST_SHELF", self.LOWEST_SHELF))
        if b is None or b["kind"] != "cabinet-door" or "floor_geom" not in b or self.shelf_top(b["floor_geom"]) >= lowest:
            return name
        here = self.d.body(b["support"]).xpos[:2]
        ranked = []
        for key, unit in self.scorer.storage.items():
            if unit["category"] != "cabinet" or not lowest <= self.shelf_top(unit["floor_geom"]) <= 1.80:
                continue
            prefix = key.split(":")[1]
            doors = [d for d in ("hingedoor", "hingeleftdoor", "hingerightdoor") if mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, f"{prefix}_{d}") >= 0]
            if not doors:
                continue
            gap = np.linalg.norm(self.d.body(unit["support"]).xpos[:2] - here)
            for door in doors:
                # An open door stands at its hinge: one hinged 4 cm from a bowl kept the robot from docking
                # to pick it (demo100 Cookware Storage, 2026-12-12). Prefer doors hinged clear of all items.
                anchor = self.d.xanchor[self.m.body_jntadr[self.m.body(f"{prefix}_{door}").id]][:2]
                clear = min((np.linalg.norm(anchor - self.xyz(i["body"])[:2]) for i in self.roles.values()),
                            default=np.inf)
                # Then the lowest qualifying shelf of each unit, then distance.
                score = (bool(clear < 0.35), gap, self.shelf_top(unit["floor_geom"]))
                ranked.append((score, key, prefix, door, unit))
        if not ranked:
            return name
        ranked.sort(key=lambda t: t[0])
        # Later entries are fallbacks when a door will not open (next_cabinet).
        self.cabinet_ranked = getattr(self, "cabinet_ranked", {})
        self.cabinet_ranked[name] = ranked[1:]
        return self.bind_cabinet(name, ranked[0])

    def next_cabinet(self, used):
        """The next ranked kitchen wall cabinet after `used` failed to open, bound; None if none is left."""
        for name, rest in getattr(self, "cabinet_ranked", {}).items():
            if rest and any(e.get("substitution", {}).get("used") == used and e["substitution"]["planned"] == name
                            for e in self.events if e.get("skill") == "note"):
                return self.bind_cabinet(name, rest.pop(0), reason=f"{used} did not open fully")
        return None

    def bind_cabinet(self, name, entry, reason=None):
        b = self.bindings[name]
        _, key, prefix, door, unit = entry
        side = door.removeprefix("hinge").removesuffix("door")
        part = f"{prefix}_{side}_door" if side else f"{prefix}_door"
        j = self.m.joint(int(self.m.body_jntadr[self.m.body(f"{prefix}_{door}").id]))
        lo, hi = self.m.jnt_range[j.id]
        self.bindings[key] = dict(kind="cabinet-door", body=f"{prefix}_{door}", joint=j.name,
                                  handle_body=f"{part}_handle_main", handle_geom=f"{part}_handle_g1",
                                  support=unit["support"], floor_geom=unit["floor_geom"],
                                  open_position=float(lo if abs(lo) > abs(hi) else hi), door_body=f"{part}_main",
                                  door_closed_xy=self.d.body(f"{part}_main").xpos[:2].copy())
        self.events.append(dict(skill="note", start_s=round(self.d.time, 3), substitution=dict(planned=name, used=key, reason=reason or (
            f"planned shelf top {self.shelf_top(b['floor_geom']):.2f} m is below the {self.LOWEST_SHELF} m LinearBot can load"))))
        return key

    def run(self):
        pending = None
        paired_skip = 0   # pick + place steps already done by transfer_pair
        remap = {}
        # Open each container just before its first use rather than all at the
        # start: the plan's order is semantic, and an early opening changes how
        # the robot reaches the objects handled in between.
        # Likewise close it right after its last object goes in (v4 protocol):
        # an open door left standing until the end of the plan blocks docks
        # for the other containers.
        deferred, closed_early = {}, set()
        steps = []
        for step in self.plan:
            skill, args = step["skill"], dict(step["arguments"])
            for k in ("target", "receptacle"):
                if args.get(k) in self.bindings and self.bindings[args[k]]["kind"] == "cabinet-door":
                    if args[k] not in remap:
                        remap[args[k]] = self.reachable_cabinet(args[k])
                    args[k] = remap[args[k]]
            steps.append((skill, args))
        for index, (skill, args) in enumerate(steps):
            later = steps[index + 1:]
            if skill in ("open_door", "open_drawer") and any(k in ("pick", "place") for k, _ in later):
                deferred[args["target"]] = skill
                continue
            if skill in ("close_door", "close_drawer") and args["target"] in closed_early:
                continue
            needed = None
            if skill == "place":
                needed = args["receptacle"]
            elif skill == "pick":
                needed = self.support_of(args["target"])
            elif skill in ("close_door", "close_drawer", "push_button"):
                needed = args["target"]
            if needed in deferred:
                opener = deferred.pop(needed)
                method = getattr(self, opener)
                options = [dict(hand=h, distance=d) for h in ("right", "left") for d in (0.62, 0.70, 0.55)]
                saved = self.checkpoint()
                while True:
                    try:
                        self.attempt(f"{opener} {needed}", options, lambda **o: method(needed, **o))
                        break
                    except RuntimeError:
                        # Any kitchen wall cabinet meets the goal: when this door will not open, use the next one.
                        if opener != "open_door":
                            raise
                        failed = self.checkpoint()
                        self.restore(saved)
                        alt = self.next_cabinet(needed)
                        if alt is None:
                            self.restore(failed)
                            raise
                        for _, a in steps:
                            for f in ("target", "receptacle"):
                                if a.get(f) == needed:
                                    a[f] = alt
                        needed = alt
                self.back_off(0.0)
            if skill == "navigate":
                continue
            if skill == "pick":
                if paired_skip:
                    paired_skip -= 1
                    continue
                pending = args["target"]
            elif skill == "place" and paired_skip:
                paired_skip -= 1
                continue
            elif skill == "place" and os.environ.get("CES_LB_PAIR") == "1" and (
                    nxt := [(k, a) for k, a in later if k != "navigate"][:2]) and len(nxt) == 2 \
                    and nxt[0][0] == "pick" and nxt[1][0] == "place" and nxt[1][1]["receptacle"] == args["receptacle"] \
                    and self.pair_eligible(pending, nxt[0][1]["target"], args["receptacle"]) \
                    and self.transfer_pair(pending, nxt[0][1]["target"], args["receptacle"]):
                # The next object also goes from the same support to here: both in one carry (pilot).
                pending, paired_skip = None, 2
            elif skill == "place":
                # Another item still goes in here: pack this one at the end of the row so the next fits
                # (least-turning choice put the first bowl mid-shelf, leaving only an unreachable back spot).
                self.packing = any(k == "place" and a.get("receptacle") == args["receptacle"] for k, a in later)
                self.transfer_object(pending, args["receptacle"])
                pending = None
                target = args["receptacle"]
                closer = next((k for k, a in later if k in ("close_door", "close_drawer") and a.get("target") == target), None)
                used = any(a.get("receptacle") == target or (k == "pick" and self.support_of(a["target"]) == target)
                           for k, a in later)
                if closer and not used:
                    self.back_off(0.0)
                    method = getattr(self, closer)
                    options = [dict(hand=h, distance=d) for h in ("right", "left") for d in (0.62, 0.70, 0.55)]
                    self.attempt(f"{closer} {target}", options, lambda **o: method(target, **o))
                    closed_early.add(target)
            elif skill in ("open_door", "close_door", "open_drawer", "close_drawer", "push_button"):
                method = getattr(self, skill)
                options = [dict(hand=h, distance=d) for h in ("right", "left") for d in (0.62, 0.70, 0.55)]
                self.attempt(f"{skill} {args['target']}", options, lambda **o: method(args["target"], **o))
            elif skill == "rotate_knob":
                self.rotate_knob(args["target"], args["state"])
            elif skill == "carry_basket":
                self.carry_basket(args["target"], args["destination"])
            elif skill == "wait":
                self.wait(args["duration_seconds"])
            else:
                raise ValueError(f"Unsupported plan skill {skill}")
            if skill != "pick":
                self.back_off(0.0)


def require_current_looks(episode):
    """User 2026-12-21: run LinearBot only on scenes built with the realistic datagen looks; an old setup folder must
    not be reused by mistake. CES_ALLOW_OLD_LOOKS=1 is the explicit opt-out (old-look debugging only)."""
    cfg = read(Path(episode) / "config.json")
    if (cfg.get("scene", {}).get("appearance") or {}).get("realistic") is None and os.environ.get("CES_ALLOW_OLD_LOOKS") != "1":
        raise SystemExit(f"{episode} was built without the realistic looks (no scene.appearance.realistic); rebuild it "
                         "from a current config (scripts/demo100_configs.py) or set CES_ALLOW_OLD_LOOKS=1")


def run_household(episode, model, out, video, robot_dir):
    require_current_looks(episode)
    for name in ("scene.xml", "room_doors.json", "room_graph.json", "adapter.json", "config.json",
                 "instruction.txt", "initial_snapshot.json", "oracle_plan.json"):
        shutil.copyfile(episode / name, out / name)
    manifest = read(episode / "task_manifest.json")
    manifest["robot"] = "linearbot"
    (out / "task_manifest.json").write_text(json.dumps(manifest, indent=2))
    s = HouseholdSkills(episode, model, out)
    error = None
    try:
        s.run()
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    state = s.state()
    checks = CompositeEvaluator(s.cfg, read(episode / "initial_snapshot.json")).evaluate(state)
    passed = error is None and all(checks.values())
    report = dict(success=passed, episode=str(Path(episode).resolve()), error=error, checks=checks, state=state,
                  simulated_seconds=s.d.time, skills=s.events, hand_trials=s.hand_trials, fixture_trials=s.fixture_trials)
    s.report = report
    s.rec.sample(s)
    s.rec.save(s)
    save_skill_boundaries(out, report, s.rec.times, s.rec.positions)
    if passed and video:
        from cross_episode_sim.recording.onboard_streams import render_episode_streams

        from .rendering import render_options

        baked, info = house_model(out, robot_dir, baked=True)
        validate_layout(baked, read(out / "action_recording/layout.json"))
        render_episode_streams(baked, out, **render_options(baked), visuals=info.get("mode"), baked_visuals=info,
                               scene="scene.xml + LinearBot asset")
        report["video"] = "nav_rgb.mp4"
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(dict(success=passed, error=error, checks=checks), default=str), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-dir", type=Path, default=os.getenv("CES_LINEARBOT_DIR"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if not args.robot_dir:
        # CES_LINEARBOT_DIR, else the pinned v8 model from Hugging Face (robot/linearbot_assets.py)
        from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
        args.robot_dir = linearbot_asset_dir()
    args.output.mkdir(parents=True, exist_ok=False)
    model, _ = house_model(args.episode, args.robot_dir)
    raise SystemExit(0 if run_household(args.episode, model, args.output, not args.no_video, args.robot_dir) else 1)


if __name__ == "__main__":
    main()
