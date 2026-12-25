"""Oracle LinearBot pilots on saved two-room Set Table and Warm Two Pots houses."""

import argparse
import copy
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cross_episode_sim.evaluation.composite_goals import CompositeEvaluator
from cross_episode_sim.tasks.room_doors import install_room_doors

from .demo import NS, OPEN, LinearBotSkillInterface, timed_skill
from .scene import robot_xml

# House datagen thresholds, in kg and metres.
TWO_HAND_MASS_KG = 1.0
TWO_HAND_SPAN_M = 0.25


def read(path):
    return json.loads(path.read_text())


def local_bounds(model, body):
    """Collision-geometry bounds in the object's body frame, for assets without metadata."""
    from .navigation import _corners

    data = mj.MjData(model)
    mj.mj_forward(model, data)
    root = model.body_rootid[model.body(body).id]
    pts = [
        _corners(model, data, g)
        for g in range(model.ngeom)
        if model.body_rootid[model.geom_bodyid[g]] == root and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    local = (np.concatenate(pts) - data.body(body).xpos) @ data.body(body).xmat.reshape(3, 3)
    return [local.min(0).tolist(), local.max(0).tolist()]


def house_model(episode, robot_dir, *, baked=False):
    spec = mj.MjSpec.from_file(str(episode / "scene.xml"))
    install_room_doors(spec, read(episode / "room_doors.json"))
    bot = mj.MjSpec.from_string(ET.tostring(robot_xml(robot_dir), encoding="unicode"))
    spec.attach(bot, prefix="", frame=spec.worldbody.add_frame(pos=[0, 0, 0.127]))
    model = spec.compile()
    info = {}
    if baked:
        from cross_episode_sim.visuals.baked import apply_baked_visuals, sync_baked_colors

        info = apply_baked_visuals(spec, model)
        if info.get("applied"):
            model = spec.compile()
            sync_baked_colors(model)
    return model, info


class HouseSkills(LinearBotSkillInterface):
    def __init__(self, episode, model, out, *, bowl_hand="auto"):
        from cross_episode_sim.control.action_recording import ActionRecording

        self.bowl_hand = bowl_hand
        self.rec = ActionRecording(out)
        self.profile = SimpleNamespace(name="linearbot", namespace=NS, gripper_actuator="joint7_R_act")
        self.embodiment = SimpleNamespace(is_finger=lambda name: name.startswith(NS + "tip_"))
        self.args = SimpleNamespace()
        self.report = {}
        self.model = model
        self.cfg = read(episode / "config.json")
        self.manifest = read(episode / "task_manifest.json")
        self.items = read(episode / "adapter.json")["selected_objects"]
        self.next_hand = ("right", "left")[self.cfg["scene"]["seed"] % 2]
        self.hand_trials = []
        self.load_specs = {}
        self.pot_rims = {}
        self.cookware = {i["body"] for i in self.items if i["category"] == "pot"}
        self.by_role = {i["role"]: i for i in self.items}
        self.table = "dining_table_dining_room_main"
        graph = read(episode / "room_graph.json")
        if any(c["initial_state"] != "open" for c in graph["connections"]):
            raise ValueError("LinearBot house datagen requires open room doors")
        self.graph = graph
        self.heat = {i["role"]: {} for i in self.items if i["category"] == "pot"}
        self.knobs = self.manifest.get("fixture_bindings", {})
        self.init_state = read(episode / "initial_snapshot.json")
        handles = {}
        for item in self.items:
            # Pinch the rim of a wide vessel. Positions are in the asset frame.
            meta = Path(item["setup"]["model_xml"]).with_name("metadata.json")
            bounds = read(meta)["bounds"] if meta.exists() else local_bounds(model, item["body"])
            # Use the instantiated bounding box when available (including scene scaling).
            box_name = item["body"].removesuffix("_main") + "_reg_bbox"
            box = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, box_name)
            span = 2 * model.geom_size[box] if box >= 0 else np.subtract(bounds[1], bounds[0])
            self.load_specs[item["body"]] = (
                float(model.body_subtreemass[model.body(item["body"]).id]),
                float(np.max(span)),
            )
            xoff = bounds[0][0] + 0.008
            handles[item["body"]] = {
                "any": (xoff, 0, bounds[1][2] + 0.016),
                "left": (xoff, 0, bounds[1][2] - 0.012),
                "right": (bounds[1][0] - 0.008, 0, bounds[1][2] - 0.012),
            }
            if item["category"] == "pot":
                # Pinch opposite sides of the vessel wall, inside the projecting handles.
                radius = (bounds[1][1] - bounds[0][1]) / 2
                rim_z = bounds[1][2] + 0.00154
                self.pot_rims[item["body"]] = (0.89 * radius, rim_z)
        super().__init__(
            self.cfg["task"], None, prepared=(model, {}, {}, handles), base_pose=self.manifest["robot_spawn"]
        )
        self.base_ids = [self.m.actuator(NS + "base_" + k + "_act").id for k in ("x", "y", "theta")]

    @property
    def data(self):
        return self.d

    def advance_control_interval(self):
        for _ in range(round(0.02 / self.m.opt.timestep)):
            self.rec.sample(self)
            mj.mj_step(self.m, self.d)

    def event(self, skill, **args):
        self.stage = skill
        super().event(skill, **args)

    def burner(self, role):
        body = self.by_role[role]["body"]
        for binding in self.knobs.values():
            if binding.get("kind") != "stove-knob":
                continue
            pos = self.d.site(binding["burner_site"]).xpos
            if np.linalg.norm(self.xyz(body)[:2] - pos[:2]) < 0.13 and self.contacts(body, binding["support"]):
                return binding
        return None

    def step(self):
        super().step()
        for role, seconds in self.heat.items():
            b = self.burner(role)
            if b and abs(self.d.joint(b["joint"]).qpos[0]) > 0.35:
                seconds[b["burner"]] = seconds.get(b["burner"], 0.0) + 0.02

    def state(self):
        objects = {}
        for i in self.items:
            body = i["body"]
            support = None
            if self.contacts(body, self.table) and self.xyz(body)[2] > self.xyz(self.table)[2]:
                support = "dining_table"
            elif self.contacts(body, "counter_main_main_group_main"):
                support = "kitchen_counter"
            elif i["role"] in self.heat and (b := self.burner(i["role"])):
                support = b["burner"]
            objects[i["role"]] = dict(category=i["category"], support=support)
        fixtures = {
            b["burner"]: dict(category="burner", active=bool(abs(self.d.joint(b["joint"]).qpos[0]) > 0.35))
            for b in self.knobs.values()
            if b.get("kind") == "stove-knob"
        }
        return dict(
            objects=objects,
            fixtures=fixtures,
            held=next(iter(self.held.values()), None),
            evaluation=dict(
                heated_seconds={k: sum(v.values()) for k, v in self.heat.items()}, heated_seconds_by_support=self.heat
            ),
        )

    def drive(self, x, y, yaw):
        start = self.targets[self.base_ids]
        end = np.array([x, y, start[2] + ((yaw - start[2] + np.pi) % (2 * np.pi) - np.pi)])
        length = np.linalg.norm(end[:2] - start[:2])
        if length < 0.004 and abs(end[2] - start[2]) < 0.01:
            return
        # Carry payloads gently: pinch grasps slip under base acceleration. Empty, the teleop base limits apply
        # (interpolate() enforces their peak speed and acceleration).
        L = self.BASE_LIMITS
        empty = (L["linear_speed"], L["yaw_speed"]) if self.REAL_LIMITS else (0.52, 0.75)   # v2 sim speed by default
        speed, turn = getattr(self, "carry_limits", (0.30, 0.45)) if self.held else empty
        if os.environ.get("CES_DEBUG_DRIVE") and self.held:
            print("drive debug", dict(held=dict(self.held), speed=speed, turn=turn, length=round(float(length), 3),
                  frames={k: (v or {}).get("mode") for k, v in getattr(self, "grasp_frames", {}).items()}), flush=True)
        self.interpolate(self.base_ids, end, max(0.35, length / speed, abs(end[2] - start[2]) / turn))
        for _ in range(120):
            actual = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y", "theta")])
            if np.linalg.norm(actual[:2] - end[:2]) < 0.015 and abs(actual[2] - end[2]) < 0.035:
                break
            self.step()
        else:
            hits = self.touching() if hasattr(self, "touching") else []
            raise RuntimeError(f"House route blocked at {actual.round(3)} targeting {end.round(3)} {hits}")
        self.verify_held()

    def robot_outline(self):
        """Planar collision points of the robot and held payloads, relative to the base."""
        from .navigation import _corners, _hull

        base = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
        held = {self.m.body_rootid[self.m.body(item).id] for item in self.held.values()}
        points = []
        for g in range(self.m.ngeom):
            body = self.m.geom_bodyid[g]
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                continue
            if self.m.body(body).name.startswith(NS) or self.m.body_rootid[body] in held:
                points.append(_corners(self.m, self.d, g)[:, :2] - base)
        points = np.concatenate(points)
        # Small margin around the outline for tracking error.
        center = points.mean(0)
        outline = center + (points - center) * (1 + 0.04 / max(np.linalg.norm(points - center, axis=1).max(), 0.1))
        # v3 2026-12-25: the outer boundary only. Every checked turn angle rebuilt it from all corners; with two finely
        # split cups in hand one route search ran past the 2 h limit (Studio Cleanup 1).
        return _hull(outline)

    def floor_grid(self):
        from .navigation import FloorGrid

        roots = {self.m.body_rootid[self.m.body(i["body"]).id] for i in self.items}
        return FloorGrid(self.m, self.d, {b for b in range(self.m.nbody) if self.m.body_rootid[b] in roots})

    def route_to(self, goal, yaw):
        """Drive clear floor to goal and arrive at yaw, turning where the outline fits."""
        for hand, item in self.held.items():
            # A payload that slipped out would otherwise stay in the outline wherever it fell and surface as a
            # misleading "No floor route" (demo100 Return Batches 2, 2026-12-12).
            gap = float(np.linalg.norm(self.d.xpos[self.m.body(item).id] - self.d.site_xpos[self.sites[hand]]))
            if gap > 0.45:   # loose enough for large payloads such as a basket held by its handle
                raise RuntimeError(f"{hand} dropped {item} before driving ({gap:.2f} m from the gripper)")
        grid = self.floor_grid()
        outline = self.robot_outline()
        start = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y")])
        a = self.targets[self.base_ids][2]
        yaw = a + ((yaw - a + np.pi) % (2 * np.pi) - np.pi)
        route, mode = None, None
        # demo100 (user 2026-12-13): travel facing forward -- turn in place, drive along the heading. The old
        # fixed-heading planner (sideways/backward translation) is only a logged last resort.
        planners = [("forward", grid.forward_route)]
        # v3 2026-12-16 (user: demos must not drive backward/sideways): when no forward route exists, only the two
        # ends may be short local fixed-heading shuffles (<= LOCAL_END_M, out of a tight dock / into the next one);
        # the travel between them is forward. The old whole-route fixed-heading fallback (2-4.5 m sideways or
        # backward legs in 14 v2 demos) is off unless CES_LB_SIDEWAYS_FALLBACK=1.
        planners.append(("forward+local_ends", lambda s, g, o, a0, a1: self.forward_with_local_ends(grid, s, g, o, a0, a1)))
        if os.environ.get("CES_LB_SIDEWAYS_FALLBACK", "0") == "1":
            planners.append(("fixed_heading", grid.oriented_route))
        for mode, plan in planners:
            radii = (0.0, 0.08, 0.16, 0.24)
            if mode == "forward" and not grid.config_blocked(grid.footprint_cells(outline, 0.0))[grid.cell(start)]:
                radii = (0.0,)   # the start fits: side-stepping to nearby entries would not be forward travel
            if mode == "forward+local_ends":
                radii = (0.0,)   # searches its own short exits
            for radius in radii:
                # Docked poses sit beside furniture; search a little way out.
                entries = [start] if radius == 0 else [start + radius * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
                for entry in entries:
                    route = plan(entry, goal, outline, a, yaw)
                    if route is not None:
                        route = [(entry, a), *route] if radius else route
                        break
                if route is not None:
                    break
            if route is not None:
                break
        if route is None:
            if os.environ.get("CES_DEBUG_DIR"):
                blocked = grid.config_blocked(grid.footprint_cells(outline, 0.0))
                np.savez_compressed(Path(os.environ["CES_DEBUG_DIR"]) / f"noroute_{len(self.events)}.npz", blocked=blocked,
                                    start=start, goal=np.asarray(goal), a=a, yaw=yaw, outline=np.asarray(outline),
                                    origin=np.asarray(getattr(grid, "origin", [0, 0])), res=getattr(grid, "res", 0.0),
                                    debug=json.dumps(getattr(grid, "forward_debug", {}), default=str))
            raise RuntimeError(f"No floor route for the robot outline from {start.round(2)} to {np.round(goal, 2)}")
        self.events[-1].setdefault("route_modes", []).append(mode)
        self.events[-1].setdefault("route", []).append([[*np.round(p, 3).tolist(), round(float(t), 3)] for p, t in route])
        previous = a
        for p, t in route:
            self.drive(*p, previous)
            if abs(t - previous) > 1e-6:
                self.drive(*p, t)
                previous = t

    LOCAL_END_M = 1.5

    def forward_with_local_ends(self, grid, start, goal, outline, a0, a1):
        """Forward travel between two short fixed-heading end moves (each <= LOCAL_END_M)."""
        def fits(p, rel):
            c = grid.cell(p)
            free = ~grid.config_blocked(grid.footprint_cells(outline, rel))
            return 0 <= c[0] < free.shape[0] and 0 <= c[1] < free.shape[1] and free[c]

        def ring(centre, rel):
            pts = [centre + r * np.array([np.cos(t), np.sin(t)])
                   for r in np.arange(0.15, self.LOCAL_END_M + 1e-6, 0.15) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
            return [p for p in pts if fits(p, rel)]

        rel1 = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        # out of the dock: keep the heading, shortest clear shuffle first
        if fits(start, 0.0):
            heads = [(start, [])]
        else:
            heads = []
            for p in ring(start, 0.0)[:24]:
                r = grid.oriented_route(start, p, outline, a0, a0)
                if r is None and np.linalg.norm(p - start) <= 0.25:
                    r = [(start, a0), (p, a0)]      # a docked start may itself overlap the inflated map
                if r is not None and sum(np.linalg.norm(np.subtract(r[i + 1][0], r[i][0])) for i in range(len(r) - 1)) <= self.LOCAL_END_M:
                    heads.append((p, r))
                if len(heads) >= 3:
                    break
        tails = []
        for p in sorted(ring(goal, rel1), key=lambda p: np.linalg.norm(p - goal))[:24]:
            r = grid.oriented_route(p, goal, outline, a1, a1)
            if r is not None and sum(np.linalg.norm(np.subtract(r[i + 1][0], r[i][0])) for i in range(len(r) - 1)) <= self.LOCAL_END_M:
                tails.append((p, r))
            if len(tails) >= 3:
                break
        if fits(goal, rel1):
            tails.insert(0, (goal, []))
        for s, head in heads:
            for g, tail in tails:
                mid = grid.forward_route(s, g, outline, a0, a1, max_expand=1_500_000)
                if mid is not None:
                    self.local_end_moves = [len(head) > 0, len(tail) > 0]
                    return [*head, *mid, *tail]
        return None

    def undock(self, outward, yaw, longest=0.64):
        """Back straight away from the fixture as far as the floor allows."""
        x, y, _ = self.targets[self.base_ids]
        grid = self.floor_grid()
        free = ~grid.config_blocked(grid.footprint_cells(self.robot_outline()))
        for t in (longest, 0.5, 0.4, 0.3, 0.2, 0.12):
            end = np.array([x, y]) + outward * t
            if free[grid.cell(end)]:
                self.drive(*end, yaw)
                return t
        return 0.0

    @timed_skill
    def dock_house(self, point, room, hand="right", distance=0.58, lift=0.49, lateral_shift=None, outward=None):
        self.event("navigate", room=room, hand=hand, target=np.round(point, 3).tolist())
        outward = np.asarray(self.manifest["outward"][room] if outward is None else outward, float)
        yaw = np.arctan2(-outward[1], -outward[0]) + np.pi / 2
        lateral = np.array([np.cos(yaw), np.sin(yaw)])
        shift = {"right": 0.22, "left": -0.22, "both": 0}[hand] if lateral_shift is None else lateral_shift
        target = point[:2] + distance * outward + shift * lateral
        x, y, a = self.targets[self.base_ids]
        # Undock before travelling laterally or rotating with extended arms.
        if hasattr(self, "last_outward"):
            self.undock(np.asarray(self.last_outward, float)[:2], a)
            if not self.held and (lift < 0.30 or min(self.tcp(side)[2] for side in ("left", "right")) < 1.13):
                # The dining table is lower than the kitchen counter. Retract in the
                # aisle before approaching the taller counter with empty hands.
                ids = np.concatenate(list(self.aids.values()))
                self.interpolate(ids, np.zeros(len(ids)), max(0.5, np.max(abs(self.targets[ids])) / 1.3))
        approach = target + outward * 0.62
        # v2 2026-12-13: the first sliding shift that fits can still be unroutable for forward travel (a counter
        # stop squeezed beside a tall cabinet: Dinner Service 1, Dish Refill 2, Art Supplies 0 "No floor route").
        # Try the other fitting shifts and line-up distances before giving up; unchanged when the first one routes.
        options = []
        for back in (0.62, 0.45, 0.8, 0.35, 1.0):
            for opt in self.slide_clear_of_corner(target, target + outward * back, lateral, yaw, every=True):
                if not any(np.allclose(opt[1], o[1]) for o in options):
                    options.append(opt)
        for k, (target, approach, shift) in enumerate(options):
            try:
                self.route_to(approach, yaw)
            except RuntimeError as exc:
                if "No floor route" not in str(exc) or k == len(options) - 1:
                    raise
                continue
            if shift:
                self.events[-1]["corner_shift_m"] = shift
            break
        lift_id = self.m.actuator(NS + "lift_joint_act").id
        if abs(self.targets[lift_id] - lift) > 0.003:
            self.interpolate([lift_id], np.array([lift]), max(0.5, abs(self.targets[lift_id] - lift) / 0.18))
        self.drive(*target, yaw)
        self.last_outward = outward

    def slide_clear_of_corner(self, target, approach, lateral, yaw, every=False):
        """demo100: fixtures and items near a counter corner or wall leave no room for the wide base straight in
        front. Slide the dock along the counter (up to 0.6 m) until the base fits at the dock and its approach;
        unchanged when it already fits."""
        grid = self.floor_grid()
        outline = self.robot_outline()
        a = self.targets[self.base_ids][2]
        free = ~grid.config_blocked(grid.footprint_cells(outline, yaw - a))

        def fits(xy):
            c = grid.cell(xy)
            return 0 <= c[0] < free.shape[0] and 0 <= c[1] < free.shape[1] and free[c]

        found = []
        for shift in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.6, -0.6):
            t, p = target + shift * lateral, approach + shift * lateral
            if fits(p) and fits(t):
                if not every:
                    if shift:
                        self.events[-1]["corner_shift_m"] = shift
                    return t, p
                found.append((t, p, shift))
        if every:
            if not found:
                # The final dock sits close to the counter, inside the inflated map (Dinner Service 1 corner cup):
                # accept shifts whose line-up point is clear; the last straight drive-in is physical.
                found = [(target + sh * lateral, approach + sh * lateral, sh)
                         for sh in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.6, -0.6)
                         if fits(approach + sh * lateral)]
            return found or [(target, approach, 0.0)]
        return target, approach

    def approach_release(self, item, destination, sides, at):
        if len(sides) != 2 or item not in self.cookware:
            return super().approach_release(item, destination, sides, at)
        # Keep the two wrists rigid relative to each other until the surface
        # takes the load. Use the mobile base and shared vertical slide.
        target = self.target(item, destination)
        xy = self.targets[self.base_ids][:2] + target[:2] - self.xyz(item)[:2]
        self.drive(*xy, self.targets[self.base_ids][2])
        lift = self.m.actuator(NS + "lift_joint_act").id
        support = self.support_for(destination)
        for extra in (0.0, 0.008, 0.016):
            if self.contacts(item, support):
                break
            delta = min(0.0, target[2] - self.xyz(item)[2] - extra)
            self.interpolate([lift], np.array([self.targets[lift] + delta]), max(0.25, abs(delta) / 0.09))
        if not self.contacts(item, support):
            raise RuntimeError(f"Cookware did not reach {destination}")
        for side in sides:
            at[side] = self.tcp(side)

    def retreat_after_release(self, item, destination, at):
        if destination == "dining" and item in self.cookware and len(at) == 2:
            lift = self.m.actuator(NS + "lift_joint_act").id
            self.interpolate([lift], self.targets[[lift]] + 0.095, 0.8)
        else:
            super().retreat_after_release(item, destination, at)

    def land_on_support(self, destination):
        return True

    def support_for(self, destination):
        return "stove_main_group_main" if destination.startswith("burner") else self.table

    def hand_candidates(self, item):
        mass, span = self.load_specs[item["body"]]
        if mass >= TWO_HAND_MASS_KG or span >= TWO_HAND_SPAN_M:
            return ("both",), "mass or span"
        if item["category"] == "bowl" and self.bowl_hand != "auto":
            return (self.bowl_hand,), "explicit bowl setting"
        preferred = self.next_hand
        self.next_hand = "left" if preferred == "right" else "right"
        return (preferred, self.next_hand), "single-hand load"

    def transfer(self, item, target, room, source="kitchen", slot="dining"):
        body = item["body"]
        hands, reason = self.hand_candidates(item)
        vessel = hands == ("both",) and body in self.cookware
        on_stove = vessel and self.burner(item["role"]) is not None
        mast_height = 0.40 if on_stove else 0.49
        if on_stove:
            # Approach below the overhead microwave with wrists across the
            # counter, independent of how the pan settled on its burner.
            candidates = [
                ("both", distance, shift, angle)
                for distance in (0.57, 0.53)
                for shift in (0, 0.025, -0.025)
                for angle in (0, 15, -15)
            ]
        elif vessel:
            candidates = [("both", 0.48, shift, 0) for shift in (0.035, 0, -0.035)]
        else:
            candidates = [(hand, 0.58, None, 0) for hand in hands]
            if source == "kitchen":
                # v2 2026-12-14: a counter item next to the L-corner had no straight-in dock with IK for either hand
                # (8 office demos, x 4.0-4.4 beside the corner). Fall back to docking at +-35 deg, diagonally out of
                # the corner. Straight-in stays first; failed trials are rewound like the hand alternatives.
                candidates += [(hand, 0.58, None, ang) for ang in (-35, 35) for hand in hands]
            # v2 2026-12-14: the table release missed IK by 1-1.6 cm from the 0.58 m dock at both art-table spots
            # (Painting Station 1, classroom 3). Last resort: the same trial with the destination dock 6 cm closer.
            candidates += [(hand, 0.58, None, 0, 0.52) for hand in hands]
        # An oracle demonstration contains one continuous successful physical path.
        # Failed alternatives and their reasons remain in hand_trials.
        saved_data = copy.copy(self.d) if len(candidates) > 1 else None
        fields = ("targets", "held", "offsets", "waits", "heat", "release_evidence", "goals")
        saved = {k: copy.deepcopy(getattr(self, k)) for k in fields}
        scorer = getattr(self, "scorer", None)   # demo100: heating time must rewind with the simulator
        saved_scorer = copy.deepcopy((scorer.on, scorer.duration, scorer.opened)) if scorer is not None else None
        previous_outward = getattr(self, "last_outward", None)
        steps, events = len(self.frames), len(self.events)
        for n, (hand, distance, shift, angle, *closer) in enumerate(candidates):
            mass, span = self.load_specs[body]
            trial = dict(item=item["role"], hand=hand, mass_kg=mass, span_m=span, reason=reason)
            self.hand_trials.append(trial)
            h = self.handles[body]
            if vessel:
                radius, rim_z = self.pot_rims[body]
                a = np.deg2rad(angle)
                x, y = radius * np.cos(a), radius * np.sin(a)
                if on_stove:
                    outward = self.manifest["outward"][source]
                    yaw = np.arctan2(outward[0], -outward[1]) + a
                    local = self.d.body(body).xmat.reshape(3, 3).T @ [np.cos(yaw), np.sin(yaw), 0]
                    x, y = radius * local[:2]
                h.update(left=(-x, -y, rim_z), right=(x, y, rim_z))
                trial.update(rim_angle_deg=angle, dock_distance_m=distance, lateral_shift_m=shift)
            if closer:
                trial.update(place_dock_distance_m=closer[0])
            elif hand != "both":
                if item["category"] == "bowl":
                    h["any"] = h[hand]
                    shift = 0.12 if hand == "right" else -0.12
                else:
                    x = h["left" if hand == "right" else "right"][0]
                    h["any"] = (x, 0, h["any"][2])
            try:
                tilt = None
                if angle and not vessel:
                    o = np.asarray(self.manifest["outward"][source], float)[:2]
                    c, s_ = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                    tilt = np.array([c * o[0] - s_ * o[1], s_ * o[0] + c * o[1]])
                    trial.update(dock_angle_deg=angle)
                self.dock_house(self.xyz(body), source, hand, distance=distance, lateral_shift=shift, lift=mast_height,
                                outward=tilt)
                lift = 0.15 if item["category"] == "bowl" and hand == "left" else 0.12
                self.pick(body, hand=hand, lift_distance=lift)
                trial["picked"] = True
                if hand != "both" and hasattr(self, "stow"):
                    # v3 2026-12-16: carry the load in close; left at the pick reach the outline is ~0.7 m long and
                    # the robot finds no forward route (it drove backward/sideways in v2: family_dinner_0).
                    self.stow(hand, self.d.site_xmat[self.sites[hand]].reshape(3, 3).copy())
                self.dock_house(
                    target,
                    room,
                    hand,
                    distance=0.54 if on_stove else (closer[0] if closer else distance),
                    lateral_shift=shift if vessel else None,
                    lift=mast_height,
                )
                for side in self.held:
                    self.offsets[side] = self.tcp(side) - self.xyz(body)
                self.goals[slot] = target
                self.place(body, slot, hand=hand)
                trial["placed"] = True
                return
            except RuntimeError as exc:
                trial["error"] = str(exc)
                print(f"Rejected {item['role']} {hand} transfer: {exc}", flush=True)
                if n + 1 == len(candidates):
                    raise
                self.d = copy.copy(saved_data)
                for key, value in saved.items():
                    setattr(self, key, copy.deepcopy(value))
                if saved_scorer is not None:
                    scorer.on, scorer.duration, scorer.opened = copy.deepcopy(saved_scorer)
                if previous_outward is None:
                    self.__dict__.pop("last_outward", None)
                else:
                    self.last_outward = previous_outward
                del self.frames[steps:], self.actions[steps:], self.events[events:]
                # ActionRecording trims the rejected samples at the next physics step.

    def run(self):
        if self.task == "set_table":
            for i in self.items:
                if i["task_object"]:
                    self.transfer(i, np.asarray(i["destination_position"]), "dining")
        elif self.task == "warm_two_pots":
            for index, i in enumerate(self.items, 1):
                b = self.knobs[f"burner_{index}_knob"]
                center = self.d.site(b["burner_site"]).xpos.copy()
                center[2] += self.xyz(i["body"])[2] - 0.92
                self.transfer(i, center, "kitchen", slot=b["burner"])
                self.turn_knob(b, True)
            self.event("wait", seconds=30)
            self.advance(30)
            for index in (1, 2):
                self.turn_knob(self.knobs[f"burner_{index}_knob"], False)
            for i in self.items:
                self.transfer(i, np.asarray(i["destination_position"]), "dining")
        else:
            raise ValueError(self.task)

    def orient(self, p, R, hand="right"):
        site = self.sites[hand]
        idx = self.joints[hand]
        aid = self.aids[hand]
        lo, hi = self.m.jnt_range[self.m.actuator_trnid[aid, 0]].T
        scratch = self.scratch
        scratch.qpos[:] = self.d.qpos

        def residual(q):
            scratch.qpos[idx] = q
            mj.mj_kinematics(self.m, scratch)
            v = Rotation.from_matrix(R.T @ scratch.site_xmat[site].reshape(3, 3)).as_rotvec()
            return np.r_[scratch.site_xpos[site] - p, 0.15 * v]

        start = np.clip(self.d.qpos[idx], lo + 0.0001, hi - 0.0001)
        for seed in (
            start,
            [0, 1.2, 1.8, 0, 0.2, 0],
            [0, 1.5, -1.2, 0, 1, 0],
            *np.random.default_rng(3).uniform(lo, hi, (12, 6)),
        ):
            sol = least_squares(residual, np.clip(seed, lo + 0.0001, hi - 0.0001), bounds=(lo, hi), max_nfev=180)
            if np.linalg.norm(residual(sol.x)) < 0.006:
                self.interpolate(aid, sol.x, max(0.24, max(abs(self.targets[aid] - sol.x)) / 1.3))
                for _ in range(65):
                    if np.linalg.norm(self.tcp(hand) - p) < 0.003:
                        break
                    self.step()
                return
        raise RuntimeError(f"Frontal knob IK at {p.round(3)}: {residual(sol.x).round(3)}")

    @timed_skill
    def twist(self, b, on):
        hand = "right"
        axis = self.d.xaxis[self.m.joint(b["joint"]).id].copy()
        center = self.d.geom(b["handle_geom"]).xpos.copy()
        angle = lambda: float(self.d.joint(b["joint"]).qpos[0])
        self.event("rotate_knob", target=b["burner"], state="on" if on else "off", hand=hand)
        # Site Y is the jaw separation axis. Pinch the narrow sides of the indicator bar.
        vert = self.d.geom(b["handle_geom"]).xmat.reshape(3, 3)[:, 2]
        joint_rotation = Rotation.from_rotvec(axis * angle()).as_matrix()
        vert = joint_rotation.T @ vert
        roll_frame = np.column_stack((-vert, -np.cross(-axis, vert), -axis))
        R = (
            joint_rotation
            @ Rotation.from_rotvec(np.radians(20) * np.cross(axis, [0.0, 0.0, 1.0])).as_matrix()
            @ roll_frame
        )
        self.targets[self.fingers[hand]] = OPEN
        self.orient(center + 0.20 * axis + np.array([0.0, 0.0, 0.07]), R)
        self.orient(center + 0.105 * axis, R)
        tcp = center - 0.014 * axis
        for depth_offset, height_offset in [(0, 0), (0.008, 0.005), (-0.006, 0.009), (0.012, -0.004)]:
            self.targets[self.fingers[hand]] = OPEN
            approach = tcp + axis * depth_offset + np.array([0, 0, height_offset])
            for standoff in (0.045, 0.018, 0.0):
                self.orient(approach + axis * standoff, R)
            self.targets[self.fingers[hand]] = 0
            for _ in range(35):
                self.step()
                if self.fingers_touch(b["body"], hand):
                    break
            if self.fingers_touch(b["body"], hand):
                tcp = approach
                break
            self.targets[self.fingers[hand]] = OPEN
            self.orient(tcp + 0.08 * axis, R)
        if not self.fingers_touch(b["body"], hand):
            raise RuntimeError(f"Knob pinch missed {b['burner']} TCP={self.tcp(hand).round(3)}, knob={center.round(3)}")
        start = angle()
        direction = 1 if on else -1
        for delta in np.arange(0.13, 1.75, 0.13):
            rot = Rotation.from_rotvec(axis * direction * delta).as_matrix()
            self.orient(tcp, rot @ R)
            if (on and angle() > 0.48) or (not on and angle() < 0.15):
                break
        self.targets[self.fingers[hand]] = OPEN
        self.advance(0.18)
        self.orient(tcp + 0.105 * axis, rot @ R)
        if (angle() > 0.35) != on:
            raise RuntimeError(f"Knob {b['burner']} started {start:.2f} ended {angle():.2f}")
        self.events[-1]["angle_rad"] = angle()

    def turn_knob(self, b, on):
        self.dock_house(
            self.d.geom(b["handle_geom"]).xpos.copy(), "kitchen", distance=0.64, lift=0.22, lateral_shift=0.27
        )
        self.twist(b, on)


def validate_layout(model, layout):
    for key in ("nq", "nv", "nu", "na", "nmocap", "neq"):
        if layout[key] != getattr(model, key):
            raise ValueError(f"Rebuilt LinearBot {key} differs")
    if layout["joints"] != [model.joint(i).name for i in range(model.njnt)] or layout["actuators"] != [
        model.actuator(i).name for i in range(model.nu)
    ]:
        raise ValueError("Rebuilt LinearBot joint or actuator order differs")


def save_skill_boundaries(out, report, times, positions):
    """Index calls against executed physics samples, including the explicit heating wait."""
    metadata_file = out / "action_recording/metadata.json"
    metadata = read(metadata_file)
    metadata["gripper_actuators"] = {
        side: [f"joint7_{suffix}_act", f"joint8_{suffix}_act"] for side, suffix in (("left", "L"), ("right", "R"))
    }
    metadata["calls"] = []
    times = np.asarray(times)
    steps = report["skills"]
    for i, step in enumerate(steps):
        next_time = steps[i + 1]["start_s"] if i + 1 < len(steps) else report["simulated_seconds"]
        end = step["start_s"] + step.get("simulated_seconds", next_time - step["start_s"])
        index = min(np.searchsorted(times, end - 1.0e-8), len(times) - 1)
        metadata["calls"].append(
            dict(
                skill=step["skill"],
                arguments={
                    k: v
                    for k, v in step.items()
                    if k not in ("skill", "start_s", "simulated_seconds", "readiness_seconds", "angle_rad")
                },
                start_time=step["start_s"],
                end_time=end,
                qpos=np.asarray(positions[index]).tolist(),
                success=i + 1 < len(steps) or report["error"] is None,
            )
        )
    metadata_file.write_text(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-dir", type=Path, default=os.getenv("CES_LINEARBOT_DIR"))
    parser.add_argument("--no-video", action="store_true", help="Physics-only development run")
    parser.add_argument(
        "--bowl-hand",
        choices=("auto", "left", "right", "both"),
        default="auto",
        help="Hand assignment for Set Table bowl transfers",
    )
    args = parser.parse_args()
    if not args.robot_dir:
        # CES_LINEARBOT_DIR, else the pinned v8 model from Hugging Face (robot/linearbot_assets.py)
        from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
        args.robot_dir = linearbot_asset_dir()
    args.output.mkdir(parents=True, exist_ok=False)
    model, _ = house_model(args.episode, args.robot_dir)
    raise SystemExit(
        0
        if run_house(args.episode, model, args.output, not args.no_video, args.robot_dir, bowl_hand=args.bowl_hand)
        else 1
    )


def run_house(episode, model, out, video, robot_dir, *, bowl_hand="auto"):
    for name in (
        "scene.xml",
        "room_doors.json",
        "room_graph.json",
        "adapter.json",
        "config.json",
        "instruction.txt",
        "initial_snapshot.json",
    ):
        shutil.copyfile(episode / name, out / name)
    manifest = read(episode / "task_manifest.json")
    manifest["robot"] = "linearbot"
    (out / "task_manifest.json").write_text(json.dumps(manifest, indent=2))
    s = HouseSkills(episode, model, out, bowl_hand=bowl_hand)
    error = None
    try:
        s.run()
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    state = s.state()
    checks = CompositeEvaluator(s.cfg, s.init_state).evaluate(state)
    passed = error is None and all(checks.values())
    report = dict(
        success=passed,
        episode=str(episode.resolve()),
        error=error,
        checks=checks,
        state=state,
        simulated_seconds=s.d.time,
        skills=s.events,
        hand_trials=s.hand_trials,
    )
    s.report = report
    s.rec.sample(s)
    s.rec.save(s)
    save_skill_boundaries(out, report, s.rec.times, s.rec.positions)
    if passed and video:
        from cross_episode_sim.recording.onboard_streams import render_episode_streams

        baked, info = house_model(out, robot_dir, baked=True)
        layout = read(out / "action_recording/layout.json")
        validate_layout(baked, layout)
        from .rendering import render_options

        render_episode_streams(
            baked,
            out,
            **render_options(baked),
            visuals=info.get("mode"),
            baked_visuals=info,
            scene="scene.xml + LinearBot asset",
        )
        report["video"] = "nav_rgb.mp4"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    return passed


if __name__ == "__main__":
    main()
