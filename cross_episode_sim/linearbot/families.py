"""Semantic episode specifications for the LinearBot station benchmark."""

from dataclasses import dataclass, field
from random import Random

FAMILIES = (
    "setup",
    "reset",
    "cooking",
    "serving",
    "sorting",
    "storage",
    "distribution",
    "restocking",
    "collection",
    "cleaning",
)


@dataclass
class Episode:
    family: str
    seed: int
    prompt: str
    stations: tuple[str, ...]
    # Object name -> (asset, initial station). Slot assignment is made by the scene builder.
    objects: dict[str, tuple[str, str]] = field(default_factory=dict)
    destinations: dict[str, str] = field(default_factory=dict)
    stock: dict[str, int] = field(default_factory=dict)
    heating_seconds: float = 0
    hand: str = "right"


def make_episode(family: str, seed: int, quantity: int | None = None) -> Episode:
    if family not in FAMILIES:
        raise ValueError(f"Unknown LinearBot family {family!r}")
    if quantity is not None and (family not in ("distribution", "restocking") or quantity not in (1, 2)):
        raise ValueError("quantity must be 1 or 2 for distribution or restocking")
    rng = Random(seed)
    e = Episode(family, seed, "", ())
    e.hand = rng.choice(("left", "right"))

    def add(name, asset, source, destination):
        e.objects[name] = (asset, source)
        e.destinations[name] = destination

    if family == "cooking":
        e.stations = ("prep", "hob")
        e.heating_seconds = rng.choice((5, 8, 10))
        e.prompt = f"Warm the pot on the hotplate for {e.heating_seconds} seconds and switch it off."
        add("stockpot", "Pot_10", "prep", "hob")
    elif family == "cleaning":
        e.stations = ("worktop",)
        e.prompt = "Sweep all crumbs off the worktop into the catch bin and put down the brush."
    elif family in ("setup", "serving"):
        e.stations = ("kitchen", "dining")
        e.prompt = (
            "Set the dining station with a mug and a drinking cup."
            if family == "setup"
            else "Serve the ready apple and drinking cup at the dining station."
        )
        add("mug" if family == "setup" else "apple", "Mug_2" if family == "setup" else "Apple_29", *e.stations)
        add("cup", "Cup_10", *e.stations)
    elif family == "reset":
        e.stations = ("desk", "shelf")
        homes = list(e.stations)
        rng.shuffle(homes)
        add("mug", "Mug_2", homes[1], homes[0])
        add("cup", "Cup_10", homes[0], homes[1])
        e.prompt = "Return the mug and cup to the stations shown in the saved reference arrangement."
    elif family == "sorting":
        e.stations = ("mixed", "fruit_group", "cup_group")
        for i in range(2):
            add(f"apple_{i}", "Apple_29", "mixed", "fruit_group")
            add(f"cup_{i}", "Cup_10", "mixed", "cup_group")
        e.prompt = "Separate the mixed items. Group fruit on the orange surface and drinkware on the blue surface."
    elif family == "storage":
        e.stations = ("counter", "cup_shelf", "fruit_shelf")
        add("apple", "Apple_29", "counter", "fruit_shelf")
        add("mug", "Mug_2", "counter", "cup_shelf")
        e.prompt = "Put the mug on the cup shelf and the apple on the fruit shelf."
    elif family in ("distribution", "restocking"):
        e.stations = ("supply", "desk_a", "desk_b")
        amount = 1 if quantity is None else quantity
        e.stock = {"desk_a": amount, "desk_b": amount}
        stocked = rng.choice(e.stations[1:])
        e.objects["existing_cup"] = ("Cup_10", stocked)
        for i in range(amount * 2):
            e.objects[f"supply_cup_{i}"] = ("Cup_10", "supply")
        e.prompt = (
            f"Deliver {amount} additional cup(s) to each desk."
            if family == "distribution"
            else f"Top up each desk to {amount} cup(s). Leave any surplus in supply."
        )
    elif family == "collection":
        e.stations = ("desk_a", "desk_b", "returns")
        add("mug", "Mug_2", "desk_a", "returns")
        add("cup", "Cup_10", "desk_b", "returns")
        e.prompt = "Collect the drinkware from both desks at the returns counter."
    return e
