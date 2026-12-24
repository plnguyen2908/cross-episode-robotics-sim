"""Run a scripted LinearBot skill demonstration in MuJoCo at 50 Hz."""

import argparse
import json
import os
from functools import wraps
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .recipes import RECIPES
from .scene import BIN_HEIGHT, BIN_RADIUS, build

NS = "robot_0/"
SIDES = {"left": "L", "right": "R"}
OPEN = -0.0475
LID = "skill_blender_lid_main"


def arms(hand):
    if hand == "both":
        return tuple(SIDES)
    if hand not in SIDES:
        raise ValueError(f"Unknown hand {hand!r}")
    return (hand,)


def timed_skill(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        start = self.d.time
        index = len(self.events)
        waits = dict(self.waits)
        try:
            return fn(self, *args, **kwargs)
        finally:
            if index < len(self.events):
                self.events[index]["simulated_seconds"] = round(self.d.time - start, 3)
                self.events[index]["readiness_seconds"] = {
                    k: round(v - waits.get(k, 0), 3) for k, v in self.waits.items() if v > waits.get(k, 0)
                }

    return run


class LinearBotSkillInterface:
    def __init__(self, task, robot_dir, *, episode=None, scene_path=None, prepared=None, base_pose=None):
        self.task = task
        self.m, self.stations, self.goals, self.handles = prepared if prepared is not None else build(task, robot_dir, episode, scene_path)
        self.d = mj.MjData(self.m)
        self.scratch = mj.MjData(self.m)
        self.joints, self.aids, self.dofs, self.sites, self.fingers = {}, {}, {}, {}, {}
        self.held, self.offsets = {}, {}
        self.targets = self.d.ctrl.copy()
        self.waits = {}
        self.events, self.frames, self.actions = [], [], []
        self.release_evidence = {}
        self.carry_evidence = []
        for side, s in SIDES.items():
            names = [NS + f"joint{i}_{s}" for i in range(1, 7)]
            self.joints[side] = np.array([self.m.joint(n).qposadr[0] for n in names])
            self.dofs[side] = np.array([self.m.joint(n).dofadr[0] for n in names])
            self.aids[side] = np.array([self.m.actuator(n + "_act").id for n in names])
            self.sites[side] = self.m.site(NS + "grasp_site_" + s).id
            self.fingers[side] = [self.m.actuator(NS + f"joint{i}_{s}_act").id for i in (7, 8)]
            for i in (7, 8):
                self.d.joint(NS + f"joint{i}_{s}").qpos[0] = OPEN
            self.targets[self.fingers[side]] = OPEN
        self.d.joint(NS + "lift_joint").qpos[0] = 0.49
        self.targets[self.m.actuator(NS + "lift_joint_act").id] = 0.49
        if base_pose is not None:
            for axis, value in zip(("x","y","theta"),base_pose,strict=True):
                self.d.joint(NS+"base_"+axis).qpos[0] = value
                self.targets[self.m.actuator(NS+"base_"+axis+"_act").id] = value
        mj.mj_forward(self.m, self.d)
        self.initial_qpos = self.d.qpos.copy()

        self.advance(0.20)

    def xyz(self, name):
        return self.d.body(name).xpos.copy()

    def tcp(self, side):
        return self.d.site_xpos[self.sites[side]].copy()

    def event(self, skill, **args):
        self.events.append(dict(skill=skill, start_s=round(self.d.time, 3), **args))
        print(self.events[-1], flush=True)

    def step(self):
        self.d.ctrl[:] = self.targets
        for side in SIDES:
            ids = self.aids[side]
            q = self.d.qpos[self.joints[side]]
            dq = self.d.qvel[self.dofs[side]]
            # Feed gravity compensation and tracking feedback through the authored
            # actuator setpoints. MuJoCo still enforces control and force limits.
            kp = self.m.actuator_gainprm[ids, 0]
            self.d.ctrl[ids] += (
                (self.d.qfrc_bias[self.dofs[side]] - self.d.qfrc_gravcomp[self.dofs[side]]) / kp
                + 5.0 * (self.targets[ids] - q)
                - 0.16 * dq
            )
        self.actions.append(self.d.ctrl.copy())
        self.advance_control_interval()

        self.frames.append(self.d.qpos.copy())
        if not np.isfinite(self.d.qpos).all():
            raise RuntimeError("Non-finite physics state")

    def advance_control_interval(self):
        mj.mj_step(self.m, self.d, nstep=round(0.02 / self.m.opt.timestep))

    def advance(self, seconds):
        for _ in range(max(1, round(seconds * 50))):
            self.step()

    # v3 2026-12-16 (user): LinearBot uses the real-robot teleop settings of 02/07/26 (--max-vel 0.25 0.25 0.78,
    # --max-accel 0.15 0.15 0.5, --rail-max-vel 0.1); the Flow Base client defaults are 0.5 m/s, pi/2 rad/s,
    # 0.25 m/s^2, 0.79 rad/s^2, rail 0.5 m/s. Linear limits are applied to the x-y speed norm (conservative).
    # Smoothstep peaks: speed 1.5 d/T, acceleration 6 d/T^2.
    BASE_LIMITS = dict(linear_speed=0.25, yaw_speed=0.78, linear_acceleration=0.15, yaw_acceleration=0.5,
                       rail_speed=0.1)

    # User 2026-12-23: simulation keeps the old v2 timing (no teleop caps) by default; the real robot sets its own
    # velocity. CES_REAL_ROBOT_LIMITS=1 applies the teleop limits above.
    REAL_LIMITS = os.environ.get("CES_REAL_ROBOT_LIMITS", "0") == "1"

    def limited_seconds(self, ids, start, end, seconds):
        if not self.REAL_LIMITS:
            return seconds
        L = self.BASE_LIMITS
        ids = [int(i) for i in np.atleast_1d(ids)]
        base = [int(i) for i in getattr(self, "base_ids", [])]
        if base and all(b in ids for b in base):
            k = [ids.index(b) for b in base]
            d = float(np.linalg.norm(np.asarray(end)[k[:2]] - start[k[:2]]))
            r = float(abs(np.asarray(end)[k[2]] - start[k[2]]))
            seconds = max(seconds, 1.5 * d / L["linear_speed"], 1.5 * r / L["yaw_speed"],
                          np.sqrt(6 * d / L["linear_acceleration"]), np.sqrt(6 * r / L["yaw_acceleration"]))
        try:
            lift = self.m.actuator(NS + "lift_joint_act").id
        except Exception:
            lift = None
        if lift is not None and lift in ids:
            seconds = max(seconds, 1.5 * float(abs(np.asarray(end)[ids.index(lift)] - start[ids.index(lift)])) / L["rail_speed"])
        return seconds

    def interpolate(self, ids, end, seconds):
        start = self.targets[ids].copy()
        seconds = self.limited_seconds(ids, start, end, seconds)
        for u in np.linspace(0, 1, max(2, round(seconds * 50)))[1:]:
            self.targets[ids] = start + (end - start) * (u * u * (3 - 2 * u))
            self.step()

    def ik(self, side, position):
        scratch = self.scratch
        scratch.qpos[:] = self.d.qpos
        idx = self.joints[side]
        jointids = self.m.actuator_trnid[self.aids[side], 0]
        lo, hi = self.m.jnt_range[jointids].T
        start = np.clip(self.d.qpos[idx], lo + 0.0001, hi - 0.0001)
        site = self.sites[side]

        def residual(q):
            scratch.qpos[idx] = q
            mj.mj_kinematics(self.m, scratch)
            axis = scratch.site_xmat[site].reshape(3, 3)[:, 2]
            r = np.r_[scratch.site_xpos[site] - position, 0.19 * (axis - [0, 0, -1]), 0.0004 * (q - start)]
            return r

        for seed in (start, [0, 1.2, 1.8, 0, 0.2, 0], [1, 1.7, 1, 0, 1, 0], [-1, 1.7, 1, 0, 1, 0]):
            sol = least_squares(residual, seed, bounds=(lo, hi), max_nfev=90)
            err = residual(sol.x)
            if np.linalg.norm(err[:3]) < 0.010 and np.linalg.norm(err[3:6]) < 0.018:
                return sol.x
        raise RuntimeError(f"{side} IK unreachable at {np.round(position, 3)} (errors {np.round(err[:6], 3)})")

    def move(self, targets):
        ids = np.concatenate([self.aids[s] for s in targets])
        qs = np.concatenate([self.ik(s, np.asarray(p)) for s, p in targets.items()])
        self.interpolate(ids, qs, max(0.38, np.max(abs(self.targets[ids] - qs)) / 1.45))
        for _ in range(230):
            if max(np.linalg.norm(self.tcp(s) - p) for s, p in targets.items()) < 0.006:
                break
            self.step()
            self.waits["arm_tracking"] = self.waits.get("arm_tracking", 0) + 0.02

    def fingers_touch(self, item, side):
        if item in ("box", "rack"):
            # Verify a pinch across the thickness of this hand's short rim.
            rim = self.m.geom(f"{item}_rim_{side}").id
            normal = self.d.geom_xmat[rim].reshape(3, 3)[:, 0]
            pads = {self.m.body(NS + f"tip_{jaw}_{SIDES[side]}").id: set() for jaw in ("left", "right")}
            for c in self.d.contact:
                if rim not in (c.geom1, c.geom2):
                    continue
                other = c.geom2 if c.geom1 == rim else c.geom1
                pad = self.m.geom_bodyid[other]
                if pad in pads:
                    distance = (c.pos - self.d.geom_xpos[rim]) @ normal
                    if abs(distance) > self.m.geom_size[rim, 0] / 2:
                        pads[pad].add(np.sign(distance))
            first, second = pads.values()
            return any(-face in second for face in first)
        bodies = self.m.body_rootid
        root = self.m.body(item).id
        pair = set()
        for c in self.d.contact:
            a, b = self.m.geom_bodyid[[c.geom1, c.geom2]]
            for obj, pad in ((a, b), (b, a)):
                if obj == root or bodies[obj] == root or self.descendant(obj, root):
                    pair.add(self.m.body(pad).name)
        return all(NS + f"tip_{f}_{SIDES[side]}" in pair for f in ("left", "right"))

    def descendant(self, i, parent):
        while i and i != parent:
            i = self.m.body_parentid[i]
        return i == parent

    def contacts(self, a, b):
        ai = self.m.body(a).id
        bi = self.m.body(b).id
        for c in self.d.contact:
            x, y = self.m.geom_bodyid[[c.geom1, c.geom2]]
            if (self.descendant(x, ai) and self.descendant(y, bi)) or (
                self.descendant(y, ai) and self.descendant(x, bi)
            ):
                return True
        return False

    @timed_skill
    def navigate(self, station):
        self.event("navigate", station=station)
        aid = self.m.actuator(NS + "base_x_act").id
        x = self.stations[station]
        if abs(x - self.targets[aid]) > 0.005:
            start = len(self.frames)
            if "rack" in self.held.values():
                ids = [aid, self.m.actuator(NS + "base_y_act").id, self.m.actuator(NS + "base_theta_act").id]
                # Back out from the dining counter, turn in the aisle, approach the return counter.
                for goal in ([0.18, 0.28, 0.32], [x - 0.22, 0.28, -0.32], [x, 0.0, 0.0]):
                    delta = np.abs(goal - self.targets[ids])
                    self.interpolate(ids, np.array(goal), max(0.6, delta[:2].max() / 0.30, delta[2] / 0.50))
            elif self.task == "exchange_used_items" or self.needs_aisle(x):
                # Clear tall drinkware on both counters before travelling sideways.
                y = self.m.actuator(NS + "base_y_act").id
                self.interpolate([y], np.array([0.22]), 0.80)
                self.interpolate([aid], np.array([x]), abs(x - self.targets[aid]) / 0.35)
                self.interpolate([y], np.array([0.0]), 0.80)
            else:
                self.interpolate([aid], np.array([x]), abs(x - self.targets[aid]) / 0.35)
            for item in sorted(set(self.held.values())):
                j = self.m.body(item).jntadr[0]
                adr = self.m.jnt_qposadr[j]
                quat = np.array(self.frames[start:])[:, adr + 3 : adr + 7]
                tilt = np.degrees(np.arccos(np.clip(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1, 1)))
                self.carry_evidence.append(dict(item=item, station=station, max_tilt_deg=round(float(tilt.max()), 2)))
        self.finish_navigation()
        self.verify_held()

    def needs_aisle(self, x):
        return False

    def finish_navigation(self):
        pass

    def verify_held(self):
        for side, item in self.held.items():
            if not self.fingers_touch(item, side):
                if os.environ.get("CES_DEBUG_DIR"):
                    base = [round(float(self.d.joint(NS + "base_" + k).qpos[0]), 3) for k in ("x", "y", "theta")]
                    print("lost grip debug", dict(base=base, item=self.xyz(item).round(3).tolist(),
                          tcp={s: self.tcp(s).round(3).tolist() for s in self.held}, t=round(float(self.d.time), 2)), flush=True)
                    self.debug_grip(item, side)
                    root = self.m.body_rootid[self.m.body(item).id]
                    print("  item touches", sorted({self.m.body(int(self.m.body_rootid[self.m.geom_bodyid[g]])).name + ":" + (self.m.geom(g).name or str(g))
                          for c in self.d.contact for g in (c.geom1, c.geom2)
                          if root in self.m.body_rootid[self.m.geom_bodyid[[c.geom1, c.geom2]]]
                          and self.m.body_rootid[self.m.geom_bodyid[g]] != root}), flush=True)
                raise RuntimeError(f"{side} lost bilateral contact with {item}")

    def debug_grip(self, item, side):
        """CES_DEBUG_DIR: what each fingertip of one hand touches, and the finger opening."""
        root = self.m.body_rootid[self.m.body(item).id]
        for f in ("left", "right"):
            tip = self.m.body(NS + f"tip_{f}_{SIDES[side]}").id
            cs = [c for c in self.d.contact if tip in self.m.geom_bodyid[[c.geom1, c.geom2]]]
            on_item = [c for c in cs if root in self.m.body_rootid[self.m.geom_bodyid[[c.geom1, c.geom2]]]]
            other = sorted({self.m.body(int(self.m.body_rootid[self.m.geom_bodyid[g]])).name
                            for c in cs for g in (c.geom1, c.geom2) if self.m.geom_bodyid[g] != tip})
            print("  tip", f, side, "item contacts", len(on_item),
                  "at", [np.round(c.pos, 3).tolist() for c in on_item[:3]],
                  "normals", [np.round(c.frame[:3], 2).tolist() for c in on_item[:3]], "touches", other, flush=True)
        q = [round(float(self.d.joint(NS + f"joint{j}_{SIDES[side]}").qpos[0]), 4) for j in (7, 8)]
        print("  fingers", side, q, "tcp", self.tcp(side).round(3).tolist(), "item", self.xyz(item).round(3).tolist(), flush=True)

    def pinch(self, item, sides):
        if not sides:
            return
        for side in sides:
            self.targets[self.fingers[side]] = OPEN
        offset = self.handles[item]
        if len(sides) == 2 and not {"left", "right"} <= offset.keys():
            raise ValueError(f"{item} has no pair of independent grasp points")
        p = self.xyz(item)
        rot = self.d.body(item).xmat.reshape(3, 3)
        at = {
            s: p + rot @ np.array(offset["any"] if len(sides) == 1 and "any" in offset else offset[s]) - [0, 0, 0.026]
            for s in sides
        }
        self.move({s: v + [0, 0, 0.108] for s, v in at.items()})
        self.move(at)
        for s in sides:
            self.targets[self.fingers[s]] = 0
        stable = 0
        for _ in range(50):
            self.step()
            self.waits["confirm_grasp"] = self.waits.get("confirm_grasp", 0) + 0.02
            stable = stable + 1 if all(self.fingers_touch(item, s) for s in sides) else 0
            if stable >= 5:
                break
        if stable < 5:
            raise RuntimeError(
                f"Grasp failed on {item}: TCPs {[self.tcp(s).round(3) for s in sides]}, object {self.xyz(item).round(3)}"
            )
        for s in sides:
            self.held[s] = item
            self.offsets[s] = self.tcp(s) - self.xyz(item)

    @timed_skill
    def steady(self, item, *, hand):
        self.event("steady", item=item, hand=hand)
        sides = arms(hand)
        if any(s in self.held for s in sides):
            raise ValueError("Selected gripper is occupied")
        self.pinch(item, sides)
        self.verify_held()

    @timed_skill
    def pick(self, item, *, hand, lift_distance=0.12):
        self.event("pick", item=item, hand=hand)
        sides = arms(hand)
        if any(self.held.get(s) not in (None, item) for s in sides):
            raise ValueError("Selected gripper is occupied")
        p = self.xyz(item)
        self.verify_held()
        self.pinch(item, [s for s in sides if s not in self.held])
        self.move({s: self.tcp(s) + [0, 0, lift_distance] for s in sides})
        for s in sides:
            self.held[s] = item
            self.offsets[s] = self.tcp(s) - self.xyz(item)
        self.verify_held()
        if self.xyz(item)[2] - p[2] < 0.075:
            raise RuntimeError(f"{item} did not lift")

    def target(self, item, destination):
        if destination == "blender":
            p = self.d.geom("skill_blender_reg_int").xpos.copy()
            p[2] = self.goals["lid_seat"][2] + 0.09
        elif destination == "bin":
            local = [-0.034, -0.016 if item == "egg" else 0.025, BIN_HEIGHT + 0.065]
            p = self.xyz("bin") + self.d.body("bin").xmat.reshape(3, 3) @ local
        elif destination == "rack":
            p = self.xyz("rack") + self.goals["rack_loading_offset"]
        else:
            p = np.array(self.goals[destination]) + [0, 0, 0.006]
        return p

    @timed_skill
    def hold(self, item, target, *, hand):
        self.event("hold", item=item, target=target, hand=hand)
        if any(self.held.get(s) != item for s in arms(hand)):
            raise ValueError(f"{hand} does not hold {item}")
        p = self.target(item, target)
        for _ in range(3):
            self.move({s: self.tcp(s) + (p - self.xyz(item)) for s in arms(hand)})
            if np.linalg.norm(self.xyz(item) - p) < 0.015:
                break
        self.verify_held()

    @timed_skill
    def place(self, item, destination, *, hand):
        self.event("place", item=item, destination=destination, hand=hand)
        sides = arms(hand)
        if any(self.held.get(s) != item for s in sides):
            raise ValueError(f"{hand} does not hold {item}")
        self.verify_held()
        p = self.target(item, destination)
        at = {s: p + self.offsets[s] for s in sides}
        self.approach_release(item, destination, sides, at)
        for s in sides:
            self.targets[self.fingers[s]] = OPEN
            del self.held[s]
        for _ in range(50):
            self.step()
            self.waits["finger_opening"] = self.waits.get("finger_opening", 0) + 0.02
            if all(
                all(self.d.joint(NS + f"joint{i}_{SIDES[s]}").qpos[0] < OPEN + 0.002 for i in (7, 8)) for s in sides
            ):
                break
        self.retreat_after_release(item, destination, at)
        for _ in range(50):
            root = self.m.body(item).id
            if np.linalg.norm(self.d.cvel[root]) < 0.025 and (
                destination != "storage_shelf" or self.contacts(item, "storage_table")
            ):
                break
            self.step()
            self.waits["release_settling"] = self.waits.get("release_settling", 0) + 0.02
        pos = self.xyz(item)
        support = self.support_for(destination)
        supported = self.contacts(item, support)
        if destination == "blender":
            ok = supported and np.linalg.norm(pos[:2] - p[:2]) < 0.061 and pos[2] < self.goals["lid_seat"][2] - 0.015
        elif destination == "bin":
            ok = self.in_bin(item)
        elif destination == "rack":
            local = self.d.body("rack").xmat.reshape(3, 3).T @ (pos - self.xyz("rack"))
            ok = supported and abs(local[0]) < 0.18 and abs(local[1]) < 0.078
        elif destination in ("vacated_spot", "case_seat", "lid_seat"):
            ok = supported and np.linalg.norm(pos[:2] - p[:2]) < 0.08
        else:
            ok = supported
        evidence = dict(item=item, physical_support=supported, success=bool(ok))
        self.events[-1]["release"] = evidence
        self.release_evidence[destination] = evidence
        if not ok:
            raise RuntimeError(
                f"Release {item} to {destination}: object {pos.round(3)}, target {p.round(3)}, support={supported}"
            )

    def retreat_after_release(self, item, destination, at):
        # Clear the space above the pitcher before the other arm reseats the lid.
        retreat = [-0.23, 0.06, 0.09] if destination == "blender" else [0, 0, 0.095]
        self.move({s: v + retreat for s, v in at.items()})

    def approach_release(self, item, destination, sides, at):
        self.move({s: v + [0, 0, 0.025 if destination == "blender" else 0.07] for s, v in at.items()})
        if self.land_on_support(destination):
            support = self.support_for(destination)
            if not self.contacts(item, support):
                self.move(at)
            if not self.contacts(item, support):
                self.verify_held()
        else:
            self.move(at)
            self.verify_held()

    def land_on_support(self, destination):
        return destination == "storage_shelf"

    def support_for(self, destination):
        return {
            "blender": "skill_blender_main",
            "rack": "rack",
            "bin": "bin",
            "lid_seat": "skill_blender_main",
            "case_seat": "case",
            "return_counter": "kitchen_table",
            "delivery_shelf": "delivery_table",
            "drying_area": "kitchen_table",
            "return_area": "supply_table",
            "vacated_spot": "exchange_table",
            "storage_shelf": "storage_table",
            "activity_table": "activity_table",
        }[destination]

    @timed_skill
    def open(self, fixture, *, hand):
        lid = {"blender": LID, "storage_case": "case_lid"}[fixture]
        self.event("open", fixture=fixture, hand=hand)
        self.pick(lid, hand=hand)
        if fixture == "blender":
            self.move({s: self.tcp(s) + [0.15 if s == "left" else -0.15, 0, 0.012] for s in arms(hand)})
        self.verify_held()

    @timed_skill
    def close(self, fixture, *, hand):
        lid, seat = {"blender": (LID, "lid_seat"), "storage_case": ("case_lid", "case_seat")}[fixture]
        self.event("close", fixture=fixture, hand=hand)
        self.place(lid, seat, hand=hand)

    def in_bin(self, item):
        local = self.d.body("bin").xmat.reshape(3, 3).T @ (self.xyz(item) - self.xyz("bin"))
        return (
            np.linalg.norm(local[:2]) < BIN_RADIUS - 0.008
            and 0.01 < local[2] < BIN_HEIGHT
            and self.contacts(item, "bin")
        )

    def score(self):
        if self.held:
            return False
        if self.task == "run_dish_return":
            level = any(e["item"] == "rack" and e["max_tilt_deg"] <= 10 for e in self.carry_evidence)
            return level and self.contacts("cup", "kitchen_table") and self.contacts("rack", "kitchen_table")
        if self.task == "clear_activity_table":
            return all(self.in_bin(n) for n in ("egg", "apple")) and self.contacts("bin", "storage_table")
        if self.task == "make_smoothie":
            inside = self.d.geom("skill_blender_reg_int").xpos
            upright = self.d.body(LID).xmat.reshape(3, 3)[2, 2] > np.cos(np.deg2rad(7))
            return (
                self.contacts("apple", "skill_blender_main")
                and self.contacts(LID, "skill_blender_main")
                and np.linalg.norm(self.xyz("apple")[:2] - inside[:2]) < 0.061
                and self.xyz("apple")[2] < self.goals["lid_seat"][2] - 0.015
                and upright
                and np.linalg.norm(self.xyz(LID) - self.goals["lid_seat"]) < 0.022
            )
        if self.task == "exchange_used_items":
            return (
                self.contacts("used_item", "supply_table")
                and self.contacts("replacement", "exchange_table")
                and np.linalg.norm(self.xyz("replacement")[:2] - self.goals["vacated_spot"][:2]) < 0.08
            )
        if self.task == "carry_stockpot":
            return self.contacts("stockpot", "delivery_table")
        if self.task == "move_heavy_storage_box":
            return self.contacts("box", "delivery_table")
        if self.task == "case_lid_check":
            return (
                self.contacts("case_lid", "case")
                and np.linalg.norm(self.xyz("case_lid") - self.goals["case_seat"]) < 0.025
                and self.d.body("case_lid").xmat.reshape(3, 3)[2, 2] > np.cos(np.deg2rad(7))
            )
        raise ValueError(self.task)

    def visual_options(self):
        option = mj.MjvOption()
        option.sitegroup[:] = 0
        option.geomgroup[3:] = 0
        for g in range(self.m.ngeom):
            if self.m.geom_group[g] == 0 and self.m.body(self.m.geom_bodyid[g]).name.startswith(NS):
                self.m.geom_group[g] = 2
        option.geomgroup[0] = 0
        return option

    def video(self, output):
        from cross_episode_sim.recording.onboard_streams import render_streams
        from .rendering import render_options
        qpos=np.vstack([self.initial_qpos,self.frames])
        return render_streams(self.m,np.arange(len(qpos))/50,qpos,output,**render_options(self.m))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=[*RECIPES, "case_lid_check"])
    p.add_argument("--robot-dir", default=os.environ.get("CES_LINEARBOT_DIR"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video", action="store_true")
    p.add_argument("--box-hand", choices=["left", "right", "both"], default="both", help="Heavy-box control trial")
    p.add_argument("--check-hand", choices=["left", "right", "both"], default="both", help="Hand for case_lid_check")
    args = p.parse_args()
    if not args.robot_dir:
        # CES_LINEARBOT_DIR, else the pinned v8 model from Hugging Face (robot/linearbot_assets.py)
        from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
        args.robot_dir = linearbot_asset_dir()
    demo = LinearBotSkillInterface(args.task, args.robot_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    error = None
    try:
        if args.task == "case_lid_check":
            demo.open("storage_case", hand=args.check_hand)
            demo.close("storage_case", hand=args.check_hand)
        elif args.task == "move_heavy_storage_box" and args.box_hand != "both":
            demo.navigate("storage")
            demo.pick("box", hand=args.box_hand)
            demo.navigate("delivery")
            demo.place("box", "delivery_shelf", hand=args.box_hand)
        else:
            RECIPES[args.task](demo)
        if not demo.score():
            raise RuntimeError("Final scene goal failed")
    except (ValueError, RuntimeError) as exc:
        error = str(exc)
    for i, e in enumerate(demo.events):
        end = demo.events[i + 1]["start_s"] if i + 1 < len(demo.events) else demo.d.time
        e["seconds_until_next_event"] = round(end - e["start_s"], 3)
    report = dict(
        task=args.task,
        embodiment="LinearBot",
        success=error is None,
        error=error,
        simulated_seconds=round(demo.d.time, 3),
        skills=demo.events,
        releases=demo.release_evidence,
        carry=demo.carry_evidence,
    )
    print(json.dumps(report), flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output / "episode.npz",
        initial_qpos=demo.initial_qpos,
        qpos=demo.frames,
        action=demo.actions,
        step_end_seconds=np.arange(1, len(demo.frames) + 1) / 50,
        hz=50,
    )
    if args.video and report["success"]:
        demo.video(args.output)
    raise SystemExit(int(error is not None))


if __name__ == "__main__":
    main()
