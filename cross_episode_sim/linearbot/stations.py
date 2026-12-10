"""Build physical fixtures for the parameterized LinearBot station episodes."""

import random
import xml.etree.ElementTree as ET

from .scene import BLUE, GOLD, SPAN, WOOD, Y, geom, vec

SURFACE = 0.69
SLOTS = (-0.36, -0.12, 0.12, 0.36)
GRIPS = {"Apple_29": (0, 0, 0.008), "Cup_10": (0, 0, 0.060), "Mug_2": (0, 0, 0.069), "Pot_10": (0, 0, 0)}
CRUMBS = ("crumb_0", "crumb_1", "crumb_2")


def build_stations(e, world, table, moving, household_object, handles, goals):
    rng = random.Random(e.seed)
    for index, station in enumerate(e.stations):
        colors = {"fruit_group": ".63 .31 .12 1", "cup_group": BLUE}
        surface = table(station, SPAN * index, z=SURFACE, color=colors.get(station, WOOD))
        if station.endswith("_shelf") or station == "shelf":
            # Open shelving with the upper board as the accessible destination.
            geom(surface, "box", (0, 0, -0.28), (0.65, 0.26, 0.018), WOOD, 0.5)
            for x in (-0.63, 0.63):
                geom(surface, "box", (x, 0, -0.15), (0.018, 0.26, 0.14), WOOD, 0.5)
    if e.family == "cleaning":
        # Brush has a raised pinch grip and a horizontal blade spanning the sweep.
        x = -0.18
        brush = moving("brush", (-0.38, Y, SURFACE + 0.002))
        geom(brush, "box", (0, 0, 0.014), (0.074, 0.012, 0.014), BLUE, 0.065)
        geom(brush, "cylinder", (0, 0, 0.055), (0.019, 0.03), GOLD, 0.03)
        handles["brush"] = {"any": (0, 0, 0.062)}
        for i, name in enumerate(CRUMBS):
            crumb = moving(name, (x + (i - 1) * 0.032 + rng.uniform(-0.003, 0.003), -0.505, SURFACE + 0.009))
            geom(crumb, "box", (0, 0, 0), (0.009, 0.008, 0.008), ".62 .35 .11 1", 0.004)
        bin_body = ET.SubElement(world, "body", name="catch_bin", pos=vec((x, -0.305, SURFACE - 0.085)))
        geom(bin_body, "box", (0, 0, 0), (0.17, 0.125, 0.009), BLUE, 1)
        for sign in (-1, 1):
            geom(bin_body, "box", (sign * 0.17, 0, 0.034), (0.006, 0.125, 0.034), BLUE, 0.2)
            geom(bin_body, "box", (0, sign * 0.125, 0.034), (0.17, 0.006, 0.034), BLUE, 0.2)
        goals["brush_rest"] = (-0.38, Y, SURFACE)
        return

    slots = {}
    for i, station in enumerate(e.stations):
        order = list(SLOTS)
        rng.shuffle(order)
        slots[station] = iter(order)
        for j, dx in enumerate(order):
            goals[f"{station}/{j}"] = (SPAN * i + dx, Y, SURFACE)
    for item, (asset, station) in e.objects.items():
        dx = next(slots[station])
        x = SPAN * e.stations.index(station) + (0 if e.family == "cooking" else dx)
        household_object(item, asset, x, Y, SURFACE, GRIPS[asset])
    if e.family == "cooking":
        handles["stockpot"] = {"left": (0.19, 0, 0.022), "right": (-0.19, 0, 0.022)}
        hob = ET.SubElement(world, "body", name="hotplate", pos=vec((SPAN, Y, SURFACE)))
        geom(hob, "cylinder", (0, 0, 0.013), (0.165, 0.013), ".20 .21 .21 1", 1)
        goals["burner"] = (SPAN, Y, SURFACE + 0.026 + 0.103)
        for label, dx, color in (("on", -0.34, ".1 .65 .2 1"), ("off", -0.45, ".76 .16 .1 1")):
            button = ET.SubElement(world, "body", name="button_" + label, pos=vec((SPAN + dx, Y, SURFACE + 0.035)))
            ET.SubElement(
                button,
                "joint",
                name="switch_" + label,
                type="slide",
                axis="0 0 -1",
                range="0 .016",
                stiffness="85",
                damping="1",
            )
            geom(button, "cylinder", (0, 0, 0), (0.045, 0.014), color, 0.04)
