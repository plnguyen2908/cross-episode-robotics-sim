"""Small two-station lab for the LinearBot skill demonstrations (meters)."""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOP = 0.78
SPAN = 1.6
Y = -0.57
BIN_RADIUS = 0.10
BIN_HEIGHT = 0.19
BLUE = ".10 .36 .57 1"
WOOD = ".67 .43 .25 1"
GOLD = ".96 .57 .14 1"


def vec(x):
    return " ".join(str(float(v)) for v in x)


def geom(parent, kind, pos, size, color, mass, **attrs):
    return ET.SubElement(
        parent, "geom", type=kind, pos=vec(pos), size=vec(size), rgba=color, mass=str(mass), group="2", **attrs
    )


def robot_xml(robot_dir):
    robot = Path(robot_dir)
    xml = ET.parse(robot / "linearbot_holobase.xml").getroot()
    xml.find("compiler").set("meshdir", str((robot / "assets").resolve()))
    # Mesh paths resolve consistently even when other models are merged.
    for mesh in xml.findall("asset/mesh"):
        mesh.set("file", str((robot / "assets" / mesh.get("file")).resolve()))
    # MolmoSpaces LinearBot._tune_grasp_physics (d03a259). Apply before
    # compilation so the saved scene reproduces the generation dynamics.
    for tip in xml.iter("body"):
        if tip.get("name", "").startswith("robot_0/tip_"):
            for g in tip.findall("geom"):
                g.attrib.update(friction="4 .30 .02", priority="1", condim="6")
    for side in ("L", "R"):
        for joint in (7, 8):
            actuator = xml.find(f"actuator/general[@name='robot_0/joint{joint}_{side}_act']")
            bias = actuator.get("biasprm").split()
            bias[1] = "-4000"
            actuator.attrib.update(gainprm="4000", biasprm=" ".join(bias), forcerange="-20 20", forcelimited="true")
    xml.find("option").attrib.update(cone="elliptic", impratio="10")
    return xml


def build(task, robot_dir, episode=None, scene_path=None):
    xml = robot_xml(robot_dir)
    world = xml.find("worldbody")
    assets = xml.find("asset")
    ET.SubElement(world, "light", pos="0 -1 4", dir="0 0 -1", directional="true")
    geom(world, "plane", (0, 0, -0.127), (5, 5, 0.1), ".53 .56 .57 1", 0)
    stations, goals, handles = {}, {}, {}

    def table(name, x, z=TOP, front=-0.43, *, center_x=None, half_width=0.65, color=WOOD):
        stations[name] = x
        b = ET.SubElement(
            world, "body", name=name + "_table", pos=vec((x if center_x is None else center_x, front - 0.26, z - 0.025))
        )
        geom(b, "box", (0, 0, 0), (half_width, 0.26, 0.025), color, 1)
        leg_offset = round(half_width - 0.08, 4)
        for dx in (-leg_offset, leg_offset):
            for dy in (-0.20, 0.20):
                geom(b, "box", (dx, dy, -z / 2), (0.025, 0.025, z / 2), ".18 .23 .25 1", 1)

        return b

    def moving(name, p):
        b = ET.SubElement(world, "body", name=name, pos=vec(p))
        ET.SubElement(b, "freejoint")
        return b

    def household_object(name, asset, x, y, surface_z, grasp):
        directory = Path(os.environ.get("CES_DATA_DIR", str(ROOT / "data"))) / "molmo_objects" / asset
        model = ET.parse(directory / "model.xml").getroot()
        bounds = json.loads((directory / "metadata.json").read_text())["bounds"]
        for element in model.iter():
            for key in ("name", "texture", "material", "mesh"):
                if key in element.attrib:
                    element.set(key, f"{name}_{element.get(key)}")
        assets.extend(model.find("asset"))
        body = moving(name, (x, y, surface_z - bounds[0][2] + 0.002))
        body.append(model.find(f".//body[@name='{name}_{asset}']"))
        handles[name] = {"any": grasp}
        return body

    def bin_body(name, x, y, z, hx, hy, h, weight, dual, color=BLUE):
        b = moving(name, (x, y, z))
        geom(b, "box", (0, 0, 0.008), (hx, hy, 0.008), color, weight)
        handles[name] = {}
        for sign in (-1, 1):
            geom(b, "box", (0, sign * (hy - 0.004), h / 2), (hx, 0.004, h / 2), color, 0.02)
            x = sign * (hx - 0.004)
            if dual:
                # Continuous thickened lip across each short end. The two jaws
                # straddle the edge, with one finger inside the container.
                lip_height = 0.03
                wall_height = h - lip_height
                geom(b, "box", (x, 0, wall_height / 2), (0.004, hy, wall_height / 2), color, 0.02)
                side = "left" if sign > 0 else "right"
                grasp = (x, 0, h - lip_height / 2)
                geom(b, "box", grasp, (0.013, hy, lip_height / 2), color, 0.022, name=f"{name}_rim_{side}")
                handles[name][side] = grasp
            else:
                geom(b, "box", (x, 0, h / 2), (0.004, hy, h / 2), color, 0.02)
        if not dual:
            px = hx + 0.023
            geom(b, "box", (px, 0, h - 0.01), (0.025, 0.02, 0.01), color, 0.01)
            geom(b, "cylinder", (px, 0, h + 0.015), (0.018, 0.025), GOLD, 0.012)
            geom(b, "cylinder", (px, 0, h + 0.046), (0.030, 0.006), GOLD, 0.008)
            handles[name]["any"] = (px, 0, h + 0.026)

    if episode is not None:
        from .stations import build_stations

        build_stations(episode, world, table, moving, household_object, handles, goals)
    elif task in ("run_dish_return", "move_heavy_storage_box"):
        rack = task == "run_dish_return"
        table("dining" if rack else "storage", 0)
        table("kitchen" if rack else "delivery", SPAN)
        name = "rack" if rack else "box"
        bin_body(
            name,
            0,
            Y,
            TOP + 0.002,
            0.185,
            0.082,
            0.072 if rack else 0.105,
            0.20 if rack else 3.2,
            True,
            BLUE if rack else ".36 .44 .37 1",
        )
        goals["return_counter" if rack else "delivery_shelf"] = (SPAN, Y, TOP)
        if rack:
            cup = household_object("cup", "Mug_2", -0.32, Y, TOP, (0, 0, 0.028))
            # The mesh origin is halfway up the cup. Use its standing height
            # on the dining table to set it down on the level drying counter.
            standing_z = float(cup.get("pos").split()[2])
            goals["drying_area"] = (SPAN - 0.38, Y, standing_z)
            goals["rack_loading_offset"] = (-0.04, 0, standing_z - TOP + 0.020)
    elif task == "carry_stockpot":
        table("storage", 0, z=0.69)
        table("delivery", SPAN, z=0.69)
        household_object("stockpot", "Pot_10", 0, Y, 0.69, (0, 0, 0))
        handles["stockpot"] = {"left": (0.19, 0, 0.022), "right": (-0.19, 0, 0.022)}
        goals["delivery_shelf"] = (SPAN, Y, 0.69 + 0.103)
    elif task == "exchange_used_items":
        table("supply", 0, z=0.69)
        table("exchange", SPAN, z=0.69)
        casa = Path(os.environ.get("ROBOCASA_DIR", ROOT / "external/robocasa/robocasa"))
        directory = casa / "models/assets/objects/lightwheel/basket/Basket037"
        basket = ET.parse(directory / "model.xml").getroot()
        for asset in basket.find("asset"):
            if "file" in asset.attrib:
                asset.set("file", str((directory / asset.get("file")).resolve()))
        basket.find("asset/material").set("rgba", ".16 .46 .95 1")
        assets.extend(basket.find("asset"))
        storage = basket.find("worldbody/body/body")
        storage.set("name", "clean_cup_basket")
        storage.set("pos", vec((0.19, Y, 0.693)))
        # Keep the basket's authored contact meshes and visual texture. Its
        # default class names would otherwise collide with the robot's classes.
        for default in basket.findall("default/default"):
            name = default.get("class")
            default.set("class", "storage_" + name)
            for element in storage.findall(f".//*[@class='{name}']"):
                element.set("class", "storage_" + name)
            xml.find("default").append(default)
        ET.SubElement(storage, "freejoint")
        world.append(storage)
        # The floor of Basket037 is 19 mm above its mesh origin.
        household_object("replacement", "Cup_10", 0.19, Y + 0.035, 0.693 + 0.019, (0, 0, 0.025))
        household_object("used_item", "Cup_24", SPAN - 0.06, Y, 0.69, (0, 0, 0.040))
        goals.update(vacated_spot=(SPAN - 0.06, Y, 0.69 + 0.075), return_area=(-0.21, Y, 0.69 + 0.105))
    elif task == "clear_activity_table":
        table("activity", 0, z=TOP, center_x=-0.40)
        stations["activity_edge"] = 0.29
        table("storage", SPAN, z=0.59)
        # A thin cylindrical wastepaper bin with an open mouth. Each convex
        # annular sector is physical so objects can fall into the empty interior.
        bin = moving("bin", (0.13, Y + 0.02, TOP + 0.002))
        gray = ".66 .68 .68 1"
        geom(bin, "cylinder", (0, 0, 0.005), (BIN_RADIUS, 0.005), gray, 0.065)
        segments = 40
        for section, low, high, outer, inner in (
            ("wall", 0, BIN_HEIGHT - 0.026, BIN_RADIUS, BIN_RADIUS - 0.006),
            ("lip", BIN_HEIGHT - 0.026, BIN_HEIGHT, BIN_RADIUS + 0.012, BIN_RADIUS - 0.006),
        ):
            vertices = []
            for z in (low, high):
                for radius in (inner, outer):
                    for angle in (-np.pi / segments, np.pi / segments):
                        vertices.extend([radius * np.cos(angle), radius * np.sin(angle), z])
            mesh = f"bin_{section}"
            ET.SubElement(assets, "mesh", name=mesh, vertex=vec(vertices))
            for i in range(segments):
                ET.SubElement(
                    bin,
                    "geom",
                    type="mesh",
                    mesh=mesh,
                    name=f"{mesh}_{i}",
                    group="2",
                    euler=vec((0, 0, 2 * np.pi * i / segments)),
                    rgba=gray,
                    mass=".0005",
                )
        handles["bin"] = {
            side: (sign * (BIN_RADIUS + 0.003), 0, BIN_HEIGHT - 0.014) for side, sign in (("left", 1), ("right", -1))
        }
        egg = household_object("egg", "Egg_14", -0.13, -0.60, TOP, (0, -0.018, 0))
        egg.set("pos", vec((-0.13, -0.60, TOP + 0.029)))
        egg.set("quat", vec((0.7071067812, -0.7071067812, 0, 0)))
        household_object("apple", "Apple_29", -0.025, -0.49, TOP, (0, 0, 0.008))
        # Drive sideways with the raised bin; lower it only after clearing the table.
        goals["activity_table_edge"] = (stations["activity_edge"] + 0.13, Y + 0.02, TOP - BIN_HEIGHT)
        goals["loaded_bin_carry"] = (goals["activity_table_edge"][0], Y + 0.02, 0.67)
        goals["storage_shelf"] = (SPAN + 0.13, Y, 0.59)
    elif task == "case_lid_check":
        table("case_station", 0)
        case = ET.SubElement(world, "body", name="case", pos=vec((0, Y, TOP)))
        hx, hy, height = 0.18, 0.10, 0.054
        geom(case, "box", (0, 0, 0.008), (hx, hy, 0.008), BLUE, 1)
        for sign in (-1, 1):
            geom(case, "box", (sign * (hx - 0.004), 0, height / 2), (0.004, hy, height / 2), BLUE, 0.02)
            geom(case, "box", (0, sign * (hy - 0.004), height / 2), (hx, 0.004, height / 2), BLUE, 0.02)
        cover = moving("case_lid", (0, Y, TOP + height + 0.002))
        geom(cover, "box", (0, 0, 0.006), (hx, hy, 0.006), WOOD, 0.09)
        handles["case_lid"] = {}
        for side, x in (("left", 0.15), ("right", -0.15), ("any", 0)):
            geom(cover, "cylinder", (x, 0, 0.048), (0.026, 0.036), GOLD, 0.018)
            handles["case_lid"][side] = (x, 0, 0.053)
        goals["case_seat"] = (0, Y, TOP + height)
    elif task == "make_smoothie":
        # Contact-test the wrist camera housings during the two-arm handoff.
        for side in ("right", "left"):
            housing = world.find(f".//body[@name='robot_0/{side}_camera_d405']/geom[@mesh='camera_d405']")
            housing.attrib.update(contype="1", conaffinity="1")
        table("fruit_station", 0)
        table("blender_station", SPAN, z=0.54)
        casa = os.environ.get("ROBOCASA_DIR", str(ROOT / "external/robocasa/robocasa"))
        fixture = ROOT / "cross_episode_sim/assets/fixtures/blender_lid.xml"
        blender = ET.fromstring(fixture.read_text().replace("${ROBOCASA_DIR}", casa))
        assets.extend(blender.find("asset"))
        meta = json.loads(fixture.with_suffix(".json").read_text())
        center = np.array([SPAN + 0.018, Y, 0.54 - meta["blender_bottom_offset"][2]])
        anchor = center + meta["anchor_offset"]
        base, lid = blender.findall("worldbody/body")
        base.set("pos", vec(center))
        lid.set("pos", vec(anchor))
        world.extend((base, lid))
        handles["skill_blender_lid_main"] = {"any": (0.0178, -0.0151, 0.038)}
        goals["lid_seat"] = anchor
        directory = Path(os.environ.get("CES_DATA_DIR", str(ROOT / "data")))
        apple = ET.parse(directory / "molmo_objects/Apple_29/model.xml").getroot()
        assets.extend(apple.find("asset"))
        fruit = moving("apple", (-0.21, Y, TOP + 0.045))
        fruit.append(apple.find(".//body[@name='Apple_29']"))
        handles["apple"] = {"any": (0, 0, 0.008)}
    else:
        raise ValueError(task)
    source = ET.tostring(xml, encoding="unicode")
    if scene_path is not None:
        Path(scene_path).write_text(source)
    model = mujoco.MjModel.from_xml_string(source)
    if task == "make_smoothie":
        # MuJoCo expresses znear as a fraction of the scene extent.
        model.vis.map.znear = 0.002 / model.stat.extent
    return model, stations, goals, handles
