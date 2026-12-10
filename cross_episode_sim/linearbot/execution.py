"""Hand-aware oracle skills and final-state scoring for LinearBot datagen."""

from dataclasses import dataclass
from inspect import signature
from typing import Callable

import mujoco as mj
import numpy as np

from cross_episode_sim.skills.sequence import SkillSequence

from .demo import NS, LinearBotSkillInterface, arms, timed_skill
from .stations import CRUMBS, SURFACE


@dataclass(frozen=True)
class BoundSkill:
    name: str
    run: Callable

    def validate_arguments(self, **arguments):
        signature(self.run).bind(**arguments)
        if "hand" in arguments and arguments["hand"] not in ("left", "right", "both"):
            raise ValueError(f"Invalid hand for {self.name}")


class StationSkills(LinearBotSkillInterface):
    def __init__(self, episode, robot_dir, scene_path=None):
        self.episode = episode
        self.powered = False
        self.heated_seconds = 0.0
        self.continuous_heat = 0.0
        self.brushed = set()
        self.reference = None
        super().__init__(episode.family, robot_dir, episode=episode, scene_path=scene_path)
        self.data = self.d
        self.report = {}
        self.initial_locations = self.locations()
        if self.task != "cleaning" and self.initial_locations != {
            item: spec[1] for item, spec in episode.objects.items()
        }:
            raise RuntimeError(f"Objects not supported at reset: {self.initial_locations}")
        self.initial_counts = self.counts()
        if self.task == "reset":
            self.reference = self.d.qpos.copy()
            for item, home in self.episode.destinations.items():
                joint = self.m.body(item).jntadr[0]
                src = self.initial_locations[item]
                self.reference[self.m.jnt_qposadr[joint]] += self.stations[home] - self.stations[src]

            reference_data = mj.MjData(self.m)
            reference_data.qpos[:] = self.reference
            mj.mj_forward(self.m, reference_data)
            self.reference_locations = self.locations(reference_data)
            if self.reference_locations != self.episode.destinations:
                raise RuntimeError(f"Unsupported reference arrangement: {self.reference_locations}")

    def save_reference_views(self, directory):
        # Render the undisturbed reference with the same native onboard camera at each station.
        from PIL import Image

        option = self.visual_options()
        data = mj.MjData(self.m)
        data.qpos[:] = self.reference
        with mj.Renderer(self.m, height=300, width=400) as renderer:
            for station in self.episode.stations:
                data.joint(NS + "base_x").qpos[0] = self.stations[station]
                mj.mj_forward(self.m, data)
                renderer.update_scene(data, camera=NS + "top_cam", scene_option=option)
                Image.fromarray(renderer.render()).save(directory / f"reference_{station}.png")

    def support_for(self, destination):
        if destination == "burner":
            return "hotplate"
        if destination == "brush_rest":
            return "worktop_table"
        return destination.split("/")[0] + "_table"

    def step(self):
        super().step()
        if self.task == "cooking":
            for label in ("on", "off"):
                if self.d.joint("switch_" + label).qpos[0] > 0.009:
                    self.powered = label == "on"
            if self.powered and self.contacts("stockpot", "hotplate"):
                self.continuous_heat += 0.02
                self.heated_seconds = max(self.heated_seconds, self.continuous_heat)
            else:
                self.continuous_heat = 0.0
        if self.task == "cleaning":
            for crumb in CRUMBS:
                if self.contacts(crumb, "brush"):
                    self.brushed.add(crumb)

    def locations(self, data=None):
        # Require physical contact on the top surface; touching a shelf leg is insufficient.
        data = self.d if data is None else data
        tops = {self.m.body(s + "_table").geomadr[0]: s for s in self.episode.stations}
        roots = {self.m.body(n).id: n for n in self.episode.objects}
        result = dict.fromkeys(self.episode.objects)
        for c in data.contact:
            for board, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if board not in tops or abs(c.pos[2] - SURFACE) > 0.008 or abs(c.frame[2]) < 0.7:
                    continue
                body = self.m.geom_bodyid[other]
                while body and body not in roots:
                    body = self.m.body_parentid[body]
                if body in roots:
                    result[roots[body]] = tops[board]
        return result

    def counts(self):
        locations = self.locations()
        return {s: sum(loc == s for loc in locations.values()) for s in self.episode.stock}

    def needs_aisle(self, x):
        if self.task in ("cooking", "cleaning"):
            return False
        base = self.d.joint(NS + "base_x").qpos[0]
        lo, hi = sorted((base, x))
        return any(
            lo - 0.38 <= self.xyz(n)[0] <= hi + 0.38 for n in self.episode.objects if n not in self.held.values()
        )

    def finish_navigation(self):
        axes = ("base_x", "base_y")
        for _ in range(150):
            if all(
                abs(self.d.joint(NS + axis).qpos[0] - self.targets[self.m.actuator(NS + axis + "_act").id]) < 0.008
                and abs(self.d.joint(NS + axis).qvel[0]) < 0.015
                for axis in axes
            ):
                return
            self.step()
            self.waits["base_settling"] = self.waits.get("base_settling", 0) + 0.02
        raise RuntimeError("Base did not settle at station")

    def dock(self, station, x, hand):
        # Park so the selected wrist faces its target on its own side of the base.
        offset = {"left": 0.22, "right": -0.27, "both": 0}[hand]
        if not self.held:
            # Raise a low, empty gripper before translating it through standing drinkware.
            for side in arms(hand):
                if self.tcp(side)[2] < SURFACE + 0.23:
                    self.clear_for_travel(hand=side)
        label = f"{station}@{x - offset:.3f}"
        self.stations[label] = x - offset
        self.navigate(label)

    @timed_skill
    def clear_for_travel(self, *, hand):
        self.event("raise_for_clearance", hand=hand, reason="standing objects along base travel")
        p = self.tcp(hand)
        p[2] = SURFACE + 0.26
        self.move({hand: p})

    def vacant_slot(self, station):
        for i in range(4):
            key = f"{station}/{i}"
            p = np.array(self.goals[key])
            if all(np.linalg.norm(self.xyz(item)[:2] - p[:2]) > 0.14 for item in self.episode.objects):
                return key
        raise RuntimeError(f"No free placement at {station}")

    def transfer(self, item, destination, hand):
        source = self.locations()[item]
        if source is None:
            raise RuntimeError(f"Missing initial support for {item}")
        # Bounds of the mesh vary; transport the measured standing height.
        height = self.xyz(item)[2] - SURFACE
        self.dock(source, self.xyz(item)[0], hand)
        self.pick(item, hand=hand)
        slot = self.vacant_slot(destination)
        x, y, _ = self.goals[slot]
        self.goals[slot] = (x, y, SURFACE + height)
        self.dock(destination, x, hand)
        self.place(item, slot, hand=hand)

    @timed_skill
    def push_button(self, label, *, hand):
        if label not in ("on", "off") or hand not in ("left", "right") or hand in self.held:
            raise ValueError("Select a hotplate button and a free hand")
        self.event("push_button", button=label, hand=hand)
        p = self.xyz("button_" + label)
        self.move({hand: p + [0, 0, 0.10]})
        self.targets[self.fingers[hand]] = 0
        self.move({hand: p + [0, 0, 0.025]})
        for dz in (0.010, 0.0, -0.010, -0.020):
            self.move({hand: p + [0, 0, dz]})
            if self.powered == (label == "on"):
                break
        if self.powered != (label == "on"):
            raise RuntimeError(f"Hotplate button {label} did not actuate")
        self.move({hand: p + [0, 0, 0.12]})

    @timed_skill
    def wait(self, seconds):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("wait requires a positive finite duration")
        self.event("wait", requested_seconds=seconds)
        self.advance(seconds)

    @timed_skill
    def sweep(self, *, hand):
        if self.held.get(hand) != "brush":
            raise ValueError(f"{hand} must grasp the brush before sweeping")
        self.event("sweep", item="brush", hand=hand)
        self.verify_held()
        offset = self.tcp(hand) - self.xyz("brush")
        # Lower the brush behind the debris, then move the blade beyond the front lip.
        x = self.xyz("catch_bin")[0]
        for y, z in ((-0.59, 0.075), (-0.59, 0.002), (-0.52, 0.002), (-0.46, 0.002), (-0.402, 0.002), (-0.397, 0.09)):
            self.move({hand: np.array((x, y, SURFACE + z)) + offset})
        self.verify_held()

    def plan(self):
        """Ground a family into serializable calls in the initial physical scene."""
        e = self.episode
        steps = []

        def call(operation, **arguments):
            steps.append(dict(operation=operation, arguments=arguments))

        if self.task == "cleaning":
            call("navigate", station="worktop")
            call("pick", item="brush", hand="right")
            call("sweep", hand="right")
            call("place", item="brush", destination="brush_rest", hand="right")
        elif self.task == "cooking":
            call("navigate", station="prep")
            call("pick", item="stockpot", hand="both")
            call("navigate", station="hob")
            call("place", item="stockpot", destination="burner", hand="both")
            for label in ("on", "off"):
                call("dock", station="hob", x=float(self.xyz("button_" + label)[0]), hand="right")
                call("push_button", label=label, hand="right")
                if label == "on":
                    call("wait", seconds=e.heating_seconds)
        elif self.task in ("distribution", "restocking"):
            supply = iter(n for n, loc in self.locations().items() if loc == "supply")
            counts = self.counts()
            for station, quantity in e.stock.items():
                needed = quantity if self.task == "distribution" else max(0, quantity - counts[station])
                for _ in range(needed):
                    item = next(supply, None)
                    if item is None:
                        raise RuntimeError(f"Supply exhausted before fulfilling {station}")
                    call("transfer", item=item, destination=station, hand=e.hand)
        else:
            destinations = self.reference_locations if self.task == "reset" else e.destinations
            for item, destination in destinations.items():
                call("transfer", item=item, destination=destination, hand=e.hand)
        return steps

    def execute(self, steps=None):
        """Run a composed program through the same SkillSequence used by Franka."""
        methods = (
            self.navigate,
            self.pick,
            self.place,
            self.dock,
            self.hold,
            self.steady,
            self.open,
            self.close,
            self.transfer,
            self.sweep,
            self.push_button,
            self.wait,
        )
        skills = {fn.__name__: BoundSkill(fn.__name__, fn) for fn in methods}
        steps = self.plan() if steps is None else steps
        sequence = [(skills[step["operation"]], step["arguments"]) for step in steps]
        SkillSequence(self, self.task, sequence).run()

    def checks(self):
        result = {"empty_hands": not self.held}
        if self.task == "cleaning":
            for crumb in CRUMBS:
                local = self.xyz(crumb) - self.xyz("catch_bin")
                result[crumb] = bool(
                    crumb in self.brushed
                    and self.contacts(crumb, "catch_bin")
                    and np.all(np.abs(local[:2]) < [0.17, 0.125])
                    and local[2] > 0
                )
            result["brush_supported"] = self.contacts("brush", "worktop_table")
        elif self.task == "cooking":
            result.update(
                power_off=not self.powered,
                pot_on_hob=self.contacts("stockpot", "hotplate"),
                heated=self.heated_seconds + 1e-6 >= self.episode.heating_seconds,
            )
        elif self.task in ("distribution", "restocking"):
            counts = self.counts()
            for station, target in self.episode.stock.items():
                if self.task == "distribution":
                    target += self.initial_counts[station]
                result[station] = counts[station] == target
            result["all_cups_supported"] = all(self.locations().values())
        else:
            actual = self.locations()
            expected = self.reference_locations if self.task == "reset" else self.episode.destinations
            result.update({item: actual[item] == station for item, station in expected.items()})
        if self.task in ("setup", "serving", "restocking"):
            for item, (asset, _) in self.episode.objects.items():
                if asset.startswith(("Mug_", "Cup_")):
                    result[item + "_upright"] = bool(self.d.body(item).xmat.reshape(3, 3)[2, 2] > 0.95)
        return result

    def score(self):
        return all(self.checks().values())
