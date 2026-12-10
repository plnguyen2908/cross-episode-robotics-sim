"""Oracle LinearBot pilots on saved two-room Set Table and Warm Two Pots houses."""

import argparse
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


def read(path):
    return json.loads(path.read_text())


def house_model(episode, robot_dir, *, baked=False):
    spec = mj.MjSpec.from_file(str(episode / "scene.xml"))
    objects = {x["body"] for x in read(episode / "task_manifest.json")["bindings"]}
    install_room_doors(spec, read(episode / "room_doors.json"))
    for body in spec.bodies:
        if body.name not in objects:
            for joint in list(body.joints):
                if joint.type == mj.mjtJoint.mjJNT_FREE:
                    spec.delete(joint)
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
    def __init__(self, episode, model, out, *, bowl_hand="both"):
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
        self.by_role = {i["role"]: i for i in self.items}
        self.table = "dining_table_dining_room_main"
        graph = read(episode / "room_graph.json")
        if (
            len(graph["rooms"]) != 2
            or len(graph["connections"]) != 1
            or graph["connections"][0]["initial_state"] != "open"
        ):
            raise ValueError("This pilot requires a two-room house with an open kitchen–dining doorway")
        self.portal = np.asarray(graph["connections"][0]["center"])
        self.heat = {i["role"]: {} for i in self.items if i["category"] == "pot"}
        self.knobs = self.manifest.get("fixture_bindings", {})
        self.init_state = read(episode / "initial_snapshot.json")
        handles = {}
        for item in self.items:
            # Pinch the rim of a wide vessel. Positions are in the asset frame.
            bounds = read(Path(item["setup"]["model_xml"]).with_name("metadata.json"))["bounds"]
            xoff = bounds[0][0] + 0.008
            handles[item["body"]] = {
                "any": (xoff, 0, bounds[1][2] + 0.016),
                "left": (xoff, 0, bounds[1][2] - 0.012),
                "right": (bounds[1][0] - 0.008, 0, bounds[1][2] - 0.012),
            }
            if item["category"] == "bowl" and bowl_hand == "right":
                handles[item["body"]]["any"] = handles[item["body"]]["right"]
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
        self.interpolate(self.base_ids, end, max(0.35, length / 0.52, abs(end[2] - start[2]) / 0.75))
        for _ in range(120):
            actual = np.array([self.d.joint(NS + "base_" + k).qpos[0] for k in ("x", "y", "theta")])
            if np.linalg.norm(actual[:2] - end[:2]) < 0.015 and abs(actual[2] - end[2]) < 0.035:
                break
            self.step()
        else:
            raise RuntimeError(f"House route blocked at {actual.round(3)} targeting {end.round(3)}")
        self.verify_held()

    @timed_skill
    def dock_house(self, point, room, hand="right", distance=0.58, lift=0.49, lateral_shift=None):
        self.event("navigate", room=room, hand=hand, target=np.round(point, 3).tolist())
        outward = np.asarray(self.manifest["outward"][room])
        yaw = np.arctan2(-outward[1], -outward[0]) + np.pi / 2
        lateral = np.array([np.cos(yaw), np.sin(yaw)])
        shift = {"right": 0.22, "left": -0.22, "both": 0}[hand] if lateral_shift is None else lateral_shift
        target = point[:2] + distance * outward + shift * lateral
        x, y, a = self.targets[self.base_ids]
        # Undock before travelling laterally or rotating with extended arms.
        if hasattr(self, "last_outward"):
            back = np.array([x, y]) + self.last_outward * 0.64
            self.drive(*back, a)
            if not self.held and (lift < 0.30 or min(self.tcp(side)[2] for side in ("left", "right")) < 1.13):
                # The dining table is lower than the kitchen counter. Retract in the
                # aisle before approaching the taller counter with empty hands.
                ids = np.concatenate(list(self.aids.values()))
                self.interpolate(ids, np.zeros(len(ids)), max(0.5, np.max(abs(self.targets[ids])) / 1.3))
        if (y - self.portal[1]) * (target[1] - self.portal[1]) < 0:
            sign = np.sign(y - self.portal[1])
            self.drive(self.portal[0], self.portal[1] + sign * 1.20, a)
            self.drive(self.portal[0], self.portal[1] - sign * 1.20, a)
        approach = target + outward * 0.62
        self.drive(*approach, a)
        self.drive(*approach, yaw)
        lift_id = self.m.actuator(NS + "lift_joint_act").id
        if abs(self.targets[lift_id] - lift) > 0.003:
            self.interpolate([lift_id], np.array([lift]), max(0.5, abs(self.targets[lift_id] - lift) / 0.18))
        self.drive(*target, yaw)
        self.last_outward = outward

    def land_on_support(self, destination):
        return True

    def support_for(self, destination):
        return "stove_main_group_main" if destination.startswith("burner") else self.table

    def transfer(self, i, target, room, source="kitchen", slot="dining"):
        body = i["body"]
        hand = self.bowl_hand if i["category"] == "bowl" else "right"
        # Line up the right shoulder with the outside rim before the single-arm pick.
        shift = 0.12 if i["category"] == "bowl" and hand == "right" else None
        self.dock_house(self.xyz(body), source, hand, lateral_shift=shift)
        self.pick(body, hand=hand)
        self.dock_house(target, room, hand)
        for side, held in self.held.items():
            if held == body:
                self.offsets[side] = self.tcp(side) - self.xyz(body)
        self.goals[slot] = target
        self.place(body, slot, hand=hand)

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
        "--bowl-hand", choices=("right", "both"), default="both", help="Hand assignment for Set Table bowl transfers"
    )
    args = parser.parse_args()
    if not args.robot_dir:
        parser.error("Supply --robot-dir or CES_LINEARBOT_DIR")
    args.output.mkdir(parents=True, exist_ok=False)
    model, _ = house_model(args.episode, args.robot_dir)
    raise SystemExit(
        0
        if run_house(args.episode, model, args.output, not args.no_video, args.robot_dir, bowl_hand=args.bowl_hand)
        else 1
    )


def run_house(episode, model, out, video, robot_dir, *, bowl_hand="both"):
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
