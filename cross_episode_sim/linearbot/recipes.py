"""LinearBot demonstration programs. A 'both' grasp uses two arms on one payload."""

from typing import Literal, Protocol

Hand = Literal["left", "right", "both"]


class LinearBotSkills(Protocol):
    def navigate(self, station: str): ...
    def pick(self, item: str, *, hand: Hand): ...
    def place(self, item: str, destination: str, *, hand: Hand): ...
    def open(self, fixture: str, *, hand: Hand): ...
    def close(self, fixture: str, *, hand: Hand): ...
    def hold(self, item: str, target: str, *, hand: Hand): ...
    def steady(self, item: str, *, hand: Hand): ...


def run_dish_return(s: LinearBotSkills):
    s.navigate("dining")
    s.pick("cup", hand="right")
    s.place("cup", "rack", hand="right")
    s.pick("rack", hand="both")
    s.navigate("kitchen")
    s.place("rack", "return_counter", hand="both")
    s.pick("cup", hand="right")
    s.place("cup", "drying_area", hand="right")


def move_heavy_storage_box(s: LinearBotSkills):
    s.navigate("storage")
    s.pick("box", hand="both")
    s.navigate("delivery")
    s.place("box", "delivery_shelf", hand="both")


def carry_stockpot(s: LinearBotSkills):
    s.navigate("storage")
    s.pick("stockpot", hand="both")
    s.navigate("delivery")
    s.place("stockpot", "delivery_shelf", hand="both")


def clear_activity_table(s: LinearBotSkills):
    s.navigate("activity")
    s.pick("bin", hand="left")
    s.navigate("activity_edge")
    s.hold("bin", "activity_table_edge", hand="left")
    for item in ("egg", "apple"):
        s.pick(item, hand="right")
        s.place(item, "bin", hand="right")
    s.hold("bin", "loaded_bin_carry", hand="left")
    s.navigate("storage")
    s.place("bin", "storage_shelf", hand="left")


def exchange_used_items(s: LinearBotSkills):
    s.navigate("supply")
    s.pick("replacement", hand="left")
    s.navigate("exchange")
    s.pick("used_item", hand="right")
    s.place("replacement", "vacated_spot", hand="left")
    s.navigate("supply")
    s.place("used_item", "return_area", hand="right")


def make_smoothie(s: LinearBotSkills):
    s.navigate("fruit_station")
    s.pick("apple", hand="right")
    s.navigate("blender_station")
    s.open("blender", hand="left")
    s.place("apple", "blender", hand="right")
    s.close("blender", hand="left")


RECIPES = {
    f.__name__: f
    for f in (
        run_dish_return,
        move_heavy_storage_box,
        carry_stockpot,
        clear_activity_table,
        exchange_used_items,
        make_smoothie,
    )
}
