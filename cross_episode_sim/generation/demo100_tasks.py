"""The 100-task advisor demo (docs/linearbot_franka_task_catalog.md), rewritten onto what datagen supports.

User decision 2026-12-12: keep every catalog task name and intent but use only the qualified objects and the
places datagen can resolve; try LinearBot two-hand basket carrying (fall back to single moves if it fails).

Objects: cup, mug, bowl, pot, food_container ("meal box"), drink_bottle, snack_box, basket.
Places:  counter (kitchen counter), table (the dining / lunch-room table), drawer (cup drawer), cabinet
         (kitchen cabinet), fridge, microwave, burner (stove), purple / orange (the two baskets; their start
         support is given in `baskets`).
A move is (category, start, goal[, count]). `stock` items are present at the start and must stay where they are
(surplus, fresh food, untouched dishes). `heat` lists stove or microwave steps: (place, seconds) per object,
in move order. `carry` names a basket LinearBot carries with both hands after loading (goal = carry target).
"""
from dataclasses import dataclass, field

PLACES = {'counter': 'kitchen_counter', 'table': 'dining_table', 'drawer': 'cup_drawer', 'cabinet': 'kitchen_cabinet',
          'fridge': 'fridge', 'microwave': 'microwave', 'burner': 'burner', 'purple': 'purple_basket',
          'orange': 'orange_basket', 'tray': 'serving_tray'}
CATEGORIES = ('cup', 'mug', 'bowl', 'pot', 'food_container', 'drink_bottle', 'snack_box', 'basket')
EXISTING = {'Set Table': 'set_table', 'Clear Dishes': 'clear_and_store', 'Warm Pots': 'warm_two_pots',
            'Prepare Meal': 'prepare_and_serve_meal', 'Sort Groceries': 'unpack_and_sort_groceries'}


@dataclass
class Task:
    robot: str          # 'franka' | 'linearbot'
    family: str
    name: str
    prompt: str
    moves: list
    stock: list = field(default_factory=list)
    heat: list = field(default_factory=list)
    baskets: dict = field(default_factory=dict)   # basket colour -> start support ('counter' | 'table')
    carry: dict = field(default_factory=dict)     # basket colour -> where LinearBot carries it after loading
    carry_first: bool = False                     # carry the basket before any move (then load it where it lands)

    @property
    def id(self):
        return f"{self.robot}_{self.name.lower().replace(' ', '_')}"

    @property
    def existing(self):
        return EXISTING.get(self.name) if self.robot == 'franka' else None

    @property
    def objects(self):
        # A move out of a basket that an earlier move filled re-uses those objects (load, carry, unload).
        filled = {m[2] for m in self.moves if m[2] in ('purple', 'orange')}
        return sum(m[3] if len(m) > 3 else 1 for m in self.moves if m[1] not in filled) + len(self.carry)


F, L = 'franka', 'linearbot'
B2 = {'purple': 'counter', 'orange': 'counter'}
T = Task
TASKS = [
    # 1 Setup: bring what an activity needs to the table
    T(F, 'setup', 'Set Table', 'Set the dining table for two with exactly two bowls and two cups. Add nothing else.',
      [('bowl', 'counter', 'table', 2), ('cup', 'counter', 'table', 2)]),
    T(F, 'setup', 'Coffee Corner', 'Set up a coffee corner on the table: a mug from the drawer, a mug from the counter and the meal box from the fridge.',
      [('mug', 'drawer', 'table'), ('mug', 'counter', 'table'), ('food_container', 'fridge', 'table')]),
    T(F, 'setup', 'Art Desk', 'Set up the table for painting: two cups from the counter and a mug from the drawer.',
      [('cup', 'counter', 'table', 2), ('mug', 'drawer', 'table')]),
    T(F, 'setup', 'Packing Bench', 'Bring two small boxes and a mug from the counter and a cup from the drawer to the table.',
      [('snack_box', 'counter', 'table', 2), ('mug', 'counter', 'table'), ('cup', 'drawer', 'table')]),
    T(F, 'setup', 'Reading Nook', 'Bring a mug from the drawer and the meal box from the fridge to the table.',
      [('mug', 'drawer', 'table'), ('food_container', 'fridge', 'table')]),
    T(L, 'setup', 'Lunch Station', 'Carry the purple basket to the table and put two bowls from the counter on the table.',
      [('bowl', 'counter', 'table', 2)], baskets={'purple': 'counter'}, carry={'purple': 'table'}),
    T(L, 'setup', 'Meeting Room', 'Put two drinks from the fridge and two cups from the counter on the table.',
      [('drink_bottle', 'fridge', 'table', 2), ('cup', 'counter', 'table', 2)]),
    T(L, 'setup', 'Painting Station', 'Carry the orange basket to the table, then bring two cups from the counter and a mug from the drawer.',
      [('cup', 'counter', 'table', 2), ('mug', 'drawer', 'table')], baskets={'orange': 'counter'}, carry={'orange': 'table'}),
    T(L, 'setup', 'Science Bench', 'Carry the purple basket to the table and bring a cup from the drawer and a cup from the counter to the table.',
      [('cup', 'drawer', 'table'), ('cup', 'counter', 'table')], baskets={'purple': 'counter'}, carry={'purple': 'table'}),
    T(L, 'setup', 'Game Night', 'Set out a small box and two bowls from the counter and a cup from the drawer on the table.',
      [('snack_box', 'counter', 'table'), ('bowl', 'counter', 'table', 2), ('cup', 'drawer', 'table')]),
    # 2 Reset: misplaced items go back to their usual places
    T(F, 'reset', 'Desk Reset', 'Put the cup from the table back in the drawer, the mug on the counter and the bowl from the counter on the table.',
      [('cup', 'table', 'drawer'), ('mug', 'table', 'counter'), ('bowl', 'counter', 'table')]),
    T(F, 'reset', 'Breakfast Reset', 'Return the small box to the counter, the drink to the fridge and put the bowl from the counter on the table.',
      [('snack_box', 'table', 'counter'), ('drink_bottle', 'table', 'fridge'), ('bowl', 'counter', 'table')]),
    T(F, 'reset', 'Coffee Reset', 'Return the meal box to the counter, the bowl to the cabinet and the cup to the drawer. All are on the table.',
      [('food_container', 'table', 'counter'), ('bowl', 'table', 'cabinet'), ('cup', 'table', 'drawer')]),
    T(F, 'reset', 'Studio Reset', 'Swap the two cups: the one on the counter goes to the table and the one on the table goes to the counter.',
      [('cup', 'counter', 'table'), ('cup', 'table', 'counter')]),
    T(F, 'reset', 'Guest Reset', 'Return the cup and the drink from the table to the kitchen (cup on the counter, drink in the fridge) and put the mug from the counter on the table.',
      [('cup', 'table', 'counter'), ('drink_bottle', 'table', 'fridge'), ('mug', 'counter', 'table')]),
    T(L, 'reset', 'Lab Reset', 'Carry the purple basket from the table back to the counter and put two cups from the counter on the table.',
      [('cup', 'counter', 'table', 2)], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'reset', 'Classroom Reset', 'Carry the orange basket from the table back to the counter and put three cups from the counter on the table.',
      [('cup', 'counter', 'table', 3)], baskets={'orange': 'table'}, carry={'orange': 'counter'}),
    T(L, 'reset', 'Game Reset', 'Put the two cups and the small box from the table into the purple basket, then carry the basket to the counter.',
      [('cup', 'table', 'purple', 2), ('snack_box', 'table', 'purple')], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'reset', 'Workshop Reset', 'Move the pot from the counter to the table, carry the orange basket from the table to the counter and put two cups from the counter on the table.',
      [('pot', 'counter', 'table'), ('cup', 'counter', 'table', 2)], baskets={'orange': 'table'}, carry={'orange': 'counter'}),
    T(L, 'reset', 'Lounge Reset', 'Carry the purple basket from the table to the counter and return the two drinks from the table to the fridge.',
      [('drink_bottle', 'table', 'fridge', 2)], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    # 3 Cooking: heat cookware, burners off, then the handoff
    T(F, 'cooking', 'Warm Pots', 'Heat both pots on separate burners for at least 30 seconds each. Turn both burners off, then serve both pots on the dining table. Add nothing else.',
      [('pot', 'counter', 'table', 2)], heat=[('burner', 30), ('burner', 30)]),
    T(F, 'cooking', 'Side Dish', 'Heat the pot on a burner for 20 seconds, turn the burner off and take the pot to the table.',
      [('pot', 'counter', 'table')], heat=[('burner', 20)]),
    T(F, 'cooking', 'Breakfast Pans', 'Heat two pots one after the other on the same burner for 15 seconds each, then put both on the table.',
      [('pot', 'counter', 'table', 2)], heat=[('burner_1', 15), ('burner_1', 15)]),
    T(F, 'cooking', 'Lunch Choice', 'Heat two of the three pots for 20 seconds each and take them to the table. Leave the third pot on the counter.',
      [('pot', 'counter', 'table', 2)], stock=[('pot', 'counter')], heat=[('burner', 20), ('burner', 20)]),
    T(F, 'cooking', 'Dinner Course', 'Heat the first pot for 10 seconds and serve it on the table, then heat the second for 25 seconds and serve it.',
      [('pot', 'counter', 'table', 2)], heat=[('burner_1', 10), ('burner_1', 25)]),
    T(L, 'cooking', 'Family Dinner', 'Heat both pots on separate burners for 30 seconds each, turn both off and carry both to the table.',
      [('pot', 'counter', 'table', 2)], heat=[('burner', 30), ('burner', 30)]),
    T(L, 'cooking', 'Soup Station', 'Heat the pot for 30 seconds, move it to the table and set out two bowls from the counter.',
      [('pot', 'counter', 'table'), ('bowl', 'counter', 'table', 2)], heat=[('burner', 30)]),
    T(L, 'cooking', 'Batch Cooking', 'Heat two pots one after the other on the same burner for 20 seconds each and put them on the table.',
      [('pot', 'counter', 'table', 2)], heat=[('burner_1', 20), ('burner_1', 20)]),
    T(L, 'cooking', 'Split Menu', 'Heat one pot for 20 seconds and the other for 30 seconds, then put both on the table.',
      [('pot', 'counter', 'table', 2)], heat=[('burner', 20), ('burner', 30)]),
    T(L, 'cooking', 'Stove Changeover', 'Heat the first pot for 20 seconds and move it to the table, then heat the second pot on the freed burner for 30 seconds and leave it on the counter.',
      [('pot', 'counter', 'table'), ('pot', 'counter', 'counter')], heat=[('burner_1', 20), ('burner_1', 30)]),
    # 4 Serving: deliver food and drink orders
    T(F, 'serving', 'Prepare Meal', 'Microwave one meal box for at least 30 seconds. Serve it with one cold drink from the fridge at the dining table. Leave the microwave off and both doors closed.',
      [('food_container', 'counter', 'table'), ('drink_bottle', 'fridge', 'table')], heat=[('microwave', 30)]),
    T(F, 'serving', 'Desk Lunch', 'Bring the meal box and the drink from the fridge and a small box from the counter to the table.',
      [('food_container', 'fridge', 'table'), ('drink_bottle', 'fridge', 'table'), ('snack_box', 'counter', 'table')]),
    T(F, 'serving', 'Tea Break', 'Bring a mug from the drawer, a mug and a small box from the counter to the table.',
      [('mug', 'drawer', 'table'), ('mug', 'counter', 'table'), ('snack_box', 'counter', 'table')]),
    T(F, 'serving', 'Snack Order', 'From the counter, serve two cups and one small box at the table. Leave the bowl and the mug on the counter.',
      [('cup', 'counter', 'table', 2), ('snack_box', 'counter', 'table')], stock=[('bowl', 'counter'), ('mug', 'counter')]),
    T(F, 'serving', 'Bedside Meal', 'Bring the meal box and a drink from the fridge and a cup from the counter to the table.',
      [('food_container', 'fridge', 'table'), ('drink_bottle', 'fridge', 'table'), ('cup', 'counter', 'table')]),
    T(L, 'serving', 'Group Breakfast', 'Put a small box in the purple basket, carry the basket to the table and put two cups from the counter on the table.',
      [('snack_box', 'counter', 'purple'), ('cup', 'counter', 'table', 2)], baskets={'purple': 'counter'}, carry={'purple': 'table'}),
    T(L, 'serving', 'Lunch Orders', 'Deliver the meal box and the drink from the fridge and the meal box and the drink from the counter to the table.',
      [('food_container', 'fridge', 'table'), ('drink_bottle', 'fridge', 'table'), ('food_container', 'counter', 'table'), ('drink_bottle', 'counter', 'table')]),
    T(L, 'serving', 'Coffee Service', 'Put the meal box in the orange basket, carry it to the table and put the mug from the drawer on the table.',
      [('food_container', 'counter', 'orange'), ('mug', 'drawer', 'table')], baskets={'orange': 'counter'}, carry={'orange': 'table'}),
    T(L, 'serving', 'Picnic Lunch', 'Load a meal box and a drink into the purple basket and carry it to the table.',
      [('food_container', 'counter', 'purple'), ('drink_bottle', 'table', 'purple')], baskets={'purple': 'counter'}, carry={'purple': 'table'}),
    T(L, 'serving', 'Dinner Service', 'Carry the pot from the counter to the table and put two bowls from the counter on the table.',
      [('pot', 'counter', 'table'), ('bowl', 'counter', 'table', 2)]),
    # 5 Sorting: every matching item in its group and nothing else
    T(F, 'sorting', 'Sort Groceries', 'Put two drinks in the purple basket and two small boxes in the orange basket on the kitchen counter. Keep both baskets in the kitchen with no other contents.',
      [('drink_bottle', 'table', 'purple', 2), ('snack_box', 'table', 'orange', 2)], baskets=B2),
    T(F, 'sorting', 'Color Match', 'Sort the dishes on the table: the mug into the purple basket and the cups into the orange basket.',
      [('mug', 'table', 'purple'), ('cup', 'table', 'orange', 2)], baskets=B2),
    T(F, 'sorting', 'Fruit Groups', 'Sort the food on the table: the meal box into the purple basket and the small boxes into the orange basket.',
      [('food_container', 'table', 'purple'), ('snack_box', 'table', 'orange', 2)], baskets=B2),
    T(F, 'sorting', 'Mail Groups', 'Put the two small boxes in the purple basket and the drink in the orange basket.',
      [('snack_box', 'table', 'purple', 2), ('drink_bottle', 'table', 'orange')], baskets=B2),
    T(F, 'sorting', 'Dish Groups', 'Separate the dishes on the counter: mugs go to the table and cups go in the drawer.',
      [('mug', 'counter', 'table', 2), ('cup', 'counter', 'drawer', 2)]),
    T(L, 'sorting', 'Cafeteria Sort', 'Put the two cups in the purple basket and the bowl and the drink in the orange basket.',
      [('cup', 'table', 'purple', 2), ('bowl', 'table', 'orange'), ('drink_bottle', 'table', 'orange')], baskets=B2),
    T(L, 'sorting', 'Team Colors', 'Sort the counter items into the baskets on the table: drinks in purple, small boxes in orange.',
      [('drink_bottle', 'counter', 'purple', 2), ('snack_box', 'counter', 'orange', 2)], baskets={'purple': 'table', 'orange': 'table'}),
    T(L, 'sorting', 'Produce Grades', 'Sort by size: the bowl into the purple basket and the two cups into the orange basket.',
      [('bowl', 'table', 'purple'), ('cup', 'table', 'orange', 2)], baskets=B2),
    T(L, 'sorting', 'Return Batches', 'Sort the returned dishes from the table: cups in the drawer and bowls in the cabinet.',
      [('cup', 'table', 'drawer', 2), ('bowl', 'table', 'cabinet', 2)]),
    T(L, 'sorting', 'Kit Sorting', 'Put the two cups in the drawer and the mug and the small box in the purple basket.',
      [('cup', 'table', 'drawer', 2), ('mug', 'table', 'purple'), ('snack_box', 'table', 'purple')], baskets={'purple': 'counter'}),
    # 6 Storage: put items away in long-term places
    T(F, 'storage', 'Clear Dishes', 'Clear both bowls and both cups from the dining table. Store the bowls in a kitchen cabinet and the cups in a drawer. Close both.',
      [('bowl', 'table', 'cabinet', 2), ('cup', 'table', 'drawer', 2)]),
    T(F, 'storage', 'Cold Storage', 'Put the two drinks from the table and the meal box from the counter in the fridge.',
      [('drink_bottle', 'table', 'fridge', 2), ('food_container', 'counter', 'fridge')]),
    T(F, 'storage', 'Pantry Storage', 'Put the two bowls from the table in the cabinet and the two mugs in the drawer.',
      [('bowl', 'table', 'cabinet', 2), ('mug', 'table', 'drawer', 2)]),
    T(F, 'storage', 'Office Storage', 'Put the two cups from the counter in the drawer and the bowl in the cabinet.',
      [('cup', 'counter', 'drawer', 2), ('bowl', 'counter', 'cabinet')]),
    T(F, 'storage', 'Toy Storage', 'Put the two cups from the table in the purple basket and the bowl in the cabinet.',
      [('cup', 'table', 'purple', 2), ('bowl', 'table', 'cabinet')], baskets={'purple': 'counter'}),
    T(L, 'storage', 'Cookware Storage', 'Carry the two pots from the counter to the table and put the two bowls in the cabinet.',
      [('pot', 'counter', 'table', 2), ('bowl', 'counter', 'cabinet', 2)]),
    T(L, 'storage', 'Grocery Storage', 'Load the two drinks on the table into the purple basket, carry it to the counter, then put the drinks in the fridge.',
      [('drink_bottle', 'table', 'purple', 2), ('drink_bottle', 'purple', 'fridge', 2)], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'storage', 'Bakeware Storage', 'Carry the pot to the table and put the two meal boxes from the counter in the fridge.',
      [('pot', 'counter', 'table'), ('food_container', 'counter', 'fridge', 2)]),
    T(L, 'storage', 'Archive Storage', 'Load the three small boxes from the table into the orange basket and carry it to the counter.',
      [('snack_box', 'table', 'orange', 3)], baskets={'orange': 'table'}, carry={'orange': 'counter'}),
    T(L, 'storage', 'Equipment Storage', 'Carry the empty purple basket from the table to the counter.',
      [], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    # 7 Distribution: deliver an additional quantity, regardless of what is there
    T(F, 'distribution', 'Water Round', 'Add three drinks to the table: two from the fridge and one from the counter.',
      [('drink_bottle', 'fridge', 'table', 2), ('drink_bottle', 'counter', 'table')], stock=[('drink_bottle', 'table')]),
    T(F, 'distribution', 'Snack Round', 'Add two small boxes and two meal boxes from the counter to the table.',
      [('snack_box', 'counter', 'table', 2), ('food_container', 'counter', 'table', 2)]),
    T(F, 'distribution', 'Supply Round', 'Take the cup from the drawer to the counter and two cups from the counter to the table.',
      [('cup', 'drawer', 'counter'), ('cup', 'counter', 'table', 2)]),
    T(F, 'distribution', 'Parcel Round', 'Deliver two small boxes to the purple basket and one to the orange basket, both on the table.',
      [('snack_box', 'counter', 'purple', 2), ('snack_box', 'counter', 'orange')], baskets={'purple': 'table', 'orange': 'table'}),
    T(F, 'distribution', 'Cup Round', 'Add four cups from the counter to the table.',
      [('cup', 'counter', 'table', 4)], stock=[('cup', 'table')]),
    T(L, 'distribution', 'Drink Round', 'Add four drinks to the table: two from the fridge and two from the counter.',
      [('drink_bottle', 'fridge', 'table', 2), ('drink_bottle', 'counter', 'table', 2)]),
    T(L, 'distribution', 'Lunch Round', 'Load a meal box and two small boxes into the purple basket and carry it to the table.',
      [('food_container', 'counter', 'purple'), ('snack_box', 'counter', 'purple', 2)], baskets={'purple': 'counter'}, carry={'purple': 'table'}),
    T(L, 'distribution', 'Art Supplies', 'Add two cups and two bowls from the counter to the table.',
      [('cup', 'counter', 'table', 2), ('bowl', 'counter', 'table', 2)]),
    T(L, 'distribution', 'Office Deliveries', 'Load three small boxes into the orange basket and carry it to the table.',
      [('snack_box', 'counter', 'orange', 3)], baskets={'orange': 'counter'}, carry={'orange': 'table'}),
    T(L, 'distribution', 'Lab Supplies', 'Add two cups and two mugs from the counter to the table.',
      [('cup', 'counter', 'table', 2), ('mug', 'counter', 'table', 2)]),
    # 8 Restocking: fill each shortage to its target, leave the surplus at the source
    T(F, 'restocking', 'Cup Refill', 'The table needs three cups. Top it up from the counter and leave the rest there.',
      [('cup', 'counter', 'table', 2)], stock=[('cup', 'table'), ('cup', 'counter')]),
    T(F, 'restocking', 'Fridge Refill', 'The fridge needs three drinks. Top it up from the table and leave the rest there.',
      [('drink_bottle', 'table', 'fridge', 2)], stock=[('drink_bottle', 'fridge'), ('drink_bottle', 'table')]),
    T(F, 'restocking', 'Fruit Refill', 'The table needs two meal boxes and one small box. Bring what is missing.',
      [('food_container', 'fridge', 'table'), ('snack_box', 'counter', 'table')], stock=[('food_container', 'table')]),
    T(F, 'restocking', 'Desk Refill', 'The drawer needs two cups. Top it up from the table and leave the rest there.',
      [('cup', 'table', 'drawer')], stock=[('cup', 'drawer'), ('cup', 'table')]),
    T(F, 'restocking', 'Pantry Refill', 'The counter needs three bowls. Top it up from the table and leave the rest there.',
      [('bowl', 'table', 'counter', 2)], stock=[('bowl', 'counter'), ('bowl', 'table')]),
    T(L, 'restocking', 'Dish Refill', 'The table needs two bowls and two cups. Bring what is missing from the counter.',
      [('bowl', 'counter', 'table'), ('cup', 'counter', 'table', 2)], stock=[('bowl', 'table')]),
    T(L, 'restocking', 'Cooler Refill', 'The fridge needs three drinks. Carry the missing ones in the purple basket and put them in the fridge.',
      [('drink_bottle', 'table', 'purple', 2), ('drink_bottle', 'purple', 'fridge', 2)], stock=[('drink_bottle', 'fridge')],
      baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'restocking', 'Snack Refill', 'The counter needs two small boxes and one drink. Bring what is missing from the table.',
      [('snack_box', 'table', 'counter'), ('drink_bottle', 'table', 'counter')], stock=[('snack_box', 'counter')]),
    T(L, 'restocking', 'Classroom Refill', 'The table needs three cups and one mug. Bring what is missing from the counter.',
      [('cup', 'counter', 'table', 2), ('mug', 'counter', 'table')], stock=[('cup', 'table'), ('cup', 'counter')]),
    T(L, 'restocking', 'Stock Rotation', 'The counter needs three small boxes. Top it up from the table and leave the rest there.',
      [('snack_box', 'table', 'counter', 2)], stock=[('snack_box', 'counter'), ('snack_box', 'table')]),
    # 9 Collection: gather items from several places at one point
    T(F, 'collection', 'Mug Return', 'Collect the mug on the table and the one on the counter into the drawer.',
      [('mug', 'table', 'drawer'), ('mug', 'counter', 'drawer')]),
    T(F, 'collection', 'Headphone Return', 'Gather the three small boxes from the table into the purple basket on the counter.',
      [('snack_box', 'table', 'purple', 3)], baskets={'purple': 'counter'}),
    T(F, 'collection', 'Supply Pickup', 'Gather the two cups on the table and the one on the counter into the orange basket.',
      [('cup', 'table', 'orange', 2), ('cup', 'counter', 'orange')], baskets={'orange': 'counter'}),
    T(F, 'collection', 'Bottle Return', 'Gather the drink on the table and the one on the counter into the fridge.',
      [('drink_bottle', 'table', 'fridge'), ('drink_bottle', 'counter', 'fridge')]),
    T(F, 'collection', 'Parcel Pickup', 'Gather the small box on the counter and the two on the table into the purple basket on the table.',
      [('snack_box', 'counter', 'purple'), ('snack_box', 'table', 'purple', 2)], baskets={'purple': 'table'}),
    T(L, 'collection', 'Dish Return', 'Gather the two cups and the bowl on the table into the purple basket and carry it to the counter.',
      [('cup', 'table', 'purple', 2), ('bowl', 'table', 'purple')], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'collection', 'Reading Return', 'Gather the two small boxes into the orange basket and carry it to the counter.',
      [('snack_box', 'table', 'orange', 2)], baskets={'orange': 'table'}, carry={'orange': 'counter'}),
    T(L, 'collection', 'Lab Pickup', 'Gather the three cups on the table into the purple basket and carry it to the counter.',
      [('cup', 'table', 'purple', 3)], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'collection', 'Sports Pickup', 'Gather the two cups into the orange basket and carry it to the counter.',
      [('cup', 'table', 'orange', 2)], baskets={'orange': 'table'}, carry={'orange': 'counter'}),
    T(L, 'collection', 'Game Pickup', 'Gather the bowl and the two cups into the purple basket and carry it to the counter.',
      [('bowl', 'table', 'purple'), ('cup', 'table', 'purple', 2)], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    # 10 Cleaning: remove used items to washing (counter) or recycling/waste (baskets), keep the rest
    T(F, 'cleaning', 'Lunch Cleanup', 'Take the two bowls from the table to the counter and the two small boxes to the purple basket. Leave the meal box on the table.',
      [('bowl', 'table', 'counter', 2), ('snack_box', 'table', 'purple', 2)], stock=[('food_container', 'table')], baskets={'purple': 'counter'}),
    T(F, 'cleaning', 'Desk Cleanup', 'Put the drink in the purple basket and the small box in the orange basket. Keep the cup on the table.',
      [('drink_bottle', 'table', 'purple'), ('snack_box', 'table', 'orange')], stock=[('cup', 'table')], baskets=B2),
    T(F, 'cleaning', 'Pantry Cleanup', 'Move the meal box from the fridge to the orange basket. Leave the drink in the fridge.',
      [('food_container', 'fridge', 'orange')], stock=[('drink_bottle', 'fridge')], baskets={'orange': 'counter'}),
    T(F, 'cleaning', 'Counter Cleanup', 'Take the two cups from the table to the counter and the two small boxes to the purple basket. Keep the drink on the table.',
      [('cup', 'table', 'counter', 2), ('snack_box', 'table', 'purple', 2)], stock=[('drink_bottle', 'table')], baskets={'purple': 'counter'}),
    T(F, 'cleaning', 'Breakroom Cleanup', 'Put the two cups in the orange basket and take the mug to the counter. Leave the meal box on the table.',
      [('cup', 'table', 'orange', 2), ('mug', 'table', 'counter')], stock=[('food_container', 'table')], baskets={'orange': 'counter'}),
    T(L, 'cleaning', 'Cafeteria Cleanup', 'Load the cup and the bowl into the purple basket, carry it to the counter and put the drink in the orange basket.',
      [('cup', 'table', 'purple'), ('bowl', 'table', 'purple'), ('drink_bottle', 'table', 'orange')],
      baskets={'purple': 'table', 'orange': 'counter'}, carry={'purple': 'counter'}),
    T(L, 'cleaning', 'Studio Cleanup', 'Put the two cups in the purple basket and carry it to the counter. Leave the mugs on the table.',
      [('cup', 'table', 'purple', 2)], stock=[('mug', 'table'), ('mug', 'table')], baskets={'purple': 'table'}, carry={'purple': 'counter'}),
    T(L, 'cleaning', 'Fridge Cleanup', 'Move the meal box from the fridge to the orange basket and the drinks from the fridge and the table to the purple basket.',
      [('food_container', 'fridge', 'orange'), ('drink_bottle', 'fridge', 'purple'), ('drink_bottle', 'table', 'purple')], baskets=B2),
    T(L, 'cleaning', 'Stove Cleanup', 'Carry the pot from the counter to the table and put the meal box in the orange basket.',
      [('pot', 'counter', 'table'), ('food_container', 'counter', 'orange')], baskets={'orange': 'counter'}),
    T(L, 'cleaning', 'Event Cleanup', 'Put the small box in the purple basket and the mug in the orange basket, then carry both baskets to the counter.',
      [('snack_box', 'table', 'purple'), ('mug', 'table', 'orange')], baskets={'purple': 'table', 'orange': 'table'},
      carry={'purple': 'counter', 'orange': 'counter'}),
]


def check():
    names = [(t.robot, t.name) for t in TASKS]
    assert len(TASKS) == 100 and len(set(names)) == 100, (len(TASKS), len(set(names)))
    for t in TASKS:
        for m in t.moves:
            assert m[0] in CATEGORIES and m[1] in PLACES and m[2] in PLACES, (t.name, m)
            assert 1 <= t.objects <= 4 or t.family == 'restocking', (t.name, t.objects)
    for r in (F, L):
        assert sum(t.robot == r for t in TASKS) == 50
    return True


# ----------------------------------------------------------------------------------------------- datagen hooks
CONTAINERS = {'cup_drawer': 'drawer', 'fridge': 'door', 'kitchen_cabinet': 'door', 'microwave': 'door'}
INTERIOR = {'cup_drawer', 'fridge', 'kitchen_cabinet', 'microwave', 'purple_basket', 'orange_basket', 'serving_tray'}
BY_ID = {t.id: t for t in TASKS}


def expand(task):
    """Roles, ordered transfers and heating for one task (robot-neutral)."""
    count, objects, moves = {}, {}, []

    def new(category, support, **extra):
        count[category] = count.get(category, 0) + 1
        role = f'{category}_{count[category]:02d}'
        objects[role] = dict(category=category, support=PLACES[support], **extra)
        return role

    in_basket = {}
    for m in task.moves:
        category, src, dst, n = m[0], m[1], m[2], (m[3] if len(m) > 3 else 1)
        for _ in range(n):
            if src in ('purple', 'orange', 'tray') and in_basket.get(src):
                role = in_basket[src].pop(0)          # unload what an earlier move loaded
            else:
                role = new(category, src)
            if dst in ('purple', 'orange', 'tray'):
                in_basket.setdefault(dst, []).append(role)
            moves.append((role, PLACES[dst]))
    for category, support in task.stock:
        new(category, support, stay=True)
    # Baskets last: datagen builds its grasp controller around the first (qualified) object.
    for colour, support in task.baskets.items():
        # v3 2026-12-16: 'tray' is the two-hand serving tray (a flat basket to the scorer and the carry skill).
        objects[PLACES[colour]] = (dict(category='basket', shape='tray', color='wood', support=PLACES[support], stay=colour not in task.carry)
                                   if colour == 'tray' else
                                   dict(category='basket', color=colour, support=PLACES[support], stay=colour not in task.carry))
    heat = {}
    pots = [r for r, _ in moves if objects[r]['category'] == 'pot']
    food = [r for r, _ in moves if objects[r]['category'] == 'food_container']
    for place, seconds in task.heat:
        role = (food if place == 'microwave' else pots).pop(0)
        heat[role] = (place, seconds)
    goals = {}
    for role, dst in moves:
        goals[role] = dst
    return dict(objects=objects, moves=moves, heat=heat, goals=goals,
                carry={PLACES[c]: PLACES[p] for c, p in task.carry.items()}, carry_first=task.carry_first)


def scene_specification(params):
    d = params['demo100']
    if params.get('outward'):
        # demo100 layouts whose free table edge is not the v4 default (office 3: lunch chairs on the north edge).
        # OUTWARD is shared by object-site sampling and the task manifest, so set it before either runs.
        from cross_episode_sim.tasks.breakfast.scene import OUTWARD
        OUTWARD.update({k: tuple(v) for k, v in params['outward'].items()})
    objects = {r: dict(category=o['category'], support=o['support'], task_object=True,
                       **({'color': o['color']} if 'color' in o else {}), **({'shape': o['shape']} if 'shape' in o else {}))
               for r, o in d['objects'].items()}
    used = {o['support'] for o in objects.values()} | {dst for _, dst in d['moves']}
    fixtures = sorted(used & set(CONTAINERS))
    if any(p.startswith('burner') for p, _ in d['heat'].values()):
        fixtures += ['burner_1', 'burner_2', 'burner_1_knob', 'burner_2_knob']
    if any(p == 'microwave' for p, _ in d['heat'].values()) and 'microwave' not in fixtures:
        fixtures.append('microwave')
    reserve = sorted({r for r, dst in d['moves'] if dst == 'dining_table'} | {r for r, dst in d['carry'].items() if dst == 'dining_table'})
    # The datagen controller is built around a grasp-qualified object; snack boxes and baskets are authored props.
    # Like sort_groceries, add one untouched spare cup on the counter when the task has none.
    extra = {}
    if not any(o['category'] not in ('snack_box', 'basket') for o in objects.values()):
        # The controller binds to the first task object, so the untouched spare cup goes first.
        objects = {'cup_01': dict(category='cup', support='kitchen_counter', task_object=True), **objects}
    # The controller binds to the first object: list grasp-qualified objects before authored props (stable order).
    objects = dict(sorted(objects.items(), key=lambda kv: kv[1]['category'] in ('snack_box', 'basket')))
    counter = sorted(r for r, dst in d['moves'] if dst == 'kitchen_counter' and d['objects'][r]['support'] != 'kitchen_counter')
    # Items stored into the drawer face the same height limit as drawer starts (a 15.8 cm cup blocked the close).
    drawer = sorted(r for r, dst in d['moves'] if dst == 'cup_drawer')
    return {'objects': objects, 'fixtures': fixtures, 'reserve_roles': reserve, 'extra_objects': extra, 'counter_roles': counter,
            'drawer_roles': drawer,
            # Keep task items 8 cm from appliances/walls: a container 6 cm in front of a toaster oven could not be lifted
            # and stowed (LinearBot Bakeware Storage 2, 2026-12-12).
            'task_side_clearance': 0.08,
            # The rim grasp's outer finger lands ~6 cm beyond a bowl's rim: a cup 2 cm from bowl_02 was pinched with
            # it and carried into the cabinet (LinearBot Cookware Storage 0, 2026-12-12). Keep task items 12 cm apart.
            'task_item_gap': 0.12,
            'counter_end_margin': 0.35 if str(d.get('task_id', '')).startswith('linearbot_') else 0.,
            # 12-14 v2: Team Colors 1's baskets turned 90 deg sat 16 cm deep on the meeting table and the low release
            # missed IK on every attempt; Team Colors 0 passed the same room with them unturned.
            'turn_table_baskets': not d.get('keep_basket_orientation', False),
            'regions': {k: ['interior'] for k in INTERIOR if k in used}}


def make_plan(d):
    from cross_episode_sim.tasks.composites.execution import call, fixture, transfer
    plan, is_open = [], set()
    start = {r: o['support'] for r, o in d['objects'].items()}
    moved = set()

    def need(role, dst):
        src = start[role] if role not in moved else None
        # v3 2026-12-16: an unheated item that starts in the microwave (tray tasks) opens/closes it like the fridge;
        # heated items keep the microwave sequence below.
        return {c for c in (src, dst) if c in CONTAINERS and (c != 'microwave' or (c == src and role not in d['heat']))}

    def opening(cs):
        for c in sorted(cs - is_open):
            plan.extend(fixture('open_' + CONTAINERS[c], c)); is_open.add(c)

    def closing(keep=()):
        for c in sorted(is_open - set(keep)):
            plan.extend(fixture('close_' + CONTAINERS[c], c)); is_open.discard(c)

    def move(role, dst, nxt=()):
        opening(need(role, dst))
        plan.extend(transfer(role, dst, 'interior' if dst in INTERIOR else 'default'))
        moved.add(role); start[role] = dst
        closing(nxt)

    queue = list(d['moves'])
    done = set()
    for i, (role, dst) in enumerate(queue):
        if i in done:
            continue
        nxt = need(*queue[i + 1]) if i + 1 < len(queue) else ()
        place = d['heat'].get(role, (None,))[0] if role not in moved else None
        if place == 'microwave':
            seconds = d['heat'][role][1]
            plan.extend(fixture('open_door', 'microwave'))
            move(role, 'microwave')
            plan.extend(fixture('close_door', 'microwave') + fixture('push_button', 'microwave_start'))
            plan.append(call('wait', duration_seconds=seconds))
            plan.extend(fixture('push_button', 'microwave_stop') + fixture('open_door', 'microwave'))
            move(role, dst)
            plan.extend(fixture('close_door', 'microwave'))
            closing(nxt)
        elif place == 'burner':
            # Separate burners: both on together, each off when its time is up, then serve.
            idx = [k for k in range(i, len(queue)) if d['heat'].get(queue[k][0], (None,))[0] == 'burner'][:2]
            group = [queue[k] for k in idx]
            done.update(idx)
            for k, (r, _) in enumerate(group, 1):
                move(r, f'burner_{k}')
                plan.extend(fixture('rotate_knob', f'burner_{k}_knob', state='on'))
            waited = 0
            for k, (r, _) in sorted(enumerate(group, 1), key=lambda t: d['heat'][t[1][0]][1]):
                if d['heat'][r][1] > waited:
                    plan.append(call('wait', duration_seconds=d['heat'][r][1] - waited)); waited = d['heat'][r][1]
                plan.extend(fixture('rotate_knob', f'burner_{k}_knob', state='off'))
            for r, g in group:
                move(r, g)
        elif place == 'burner_1':
            move(role, 'burner_1')
            plan.extend(fixture('rotate_knob', 'burner_1_knob', state='on'))
            plan.append(call('wait', duration_seconds=d['heat'][role][1]))
            plan.extend(fixture('rotate_knob', 'burner_1_knob', state='off'))
            move(role, dst, nxt)
        else:
            move(role, dst, nxt)
        done.add(i)
    closing()
    if d.get('carry_first'):
        # LinearBot only: carry the basket with both hands first, then load or move items.
        return [call('carry_basket', target=b, destination=dst) for b, dst in d['carry'].items()] + plan
    for basket, dst in d['carry'].items():
        # LinearBot only: carry the (loaded) basket with both hands. Inserted after the last move into it.
        last = max((k for k, s in enumerate(plan) if s['skill'] == 'place' and s['arguments']['receptacle'] == basket),
                   default=len(plan) - 1)
        plan.insert(last + 1, call('carry_basket', target=basket, destination=dst))
    return plan


GOAL_KEYS = ['objects_at_goals', 'others_unmoved', 'heated_long_enough', 'burners_off', 'storage_closed', 'empty_hand']


def placed(state, role, receptacle):
    """Semantic placement: a general cabinet/drawer goal accepts any kitchen instance of that kind (articulated
    scenes name them e.g. 'cabinet:cab_main_main_group:1'), as the shared composite scorer does."""
    from cross_episode_sim.evaluation.composite_goals import on
    if on(state, role, receptacle, 'interior' if receptacle in INTERIOR else None):
        return True
    kind = {'kitchen_cabinet': 'cabinet', 'cup_drawer': 'drawer'}.get(receptacle)
    item = state['objects'].get(role, {})
    fixture = state.get('fixtures', {}).get(item.get('support'), {})
    return (kind is not None and fixture.get('category') == kind and fixture.get('room') == 'kitchen'
            and item.get('region') in (None, 'interior'))


def goals(params, initial, state):
    from cross_episode_sim.evaluation.composite_goals import empty, heated
    d = params['demo100']
    final = dict(d['goals']); final.update(d['carry'])
    at = all(placed(state, r, s) for r, s in final.items())
    still = all(state['objects'].get(r, {}).get('support') == initial['objects'].get(r, {}).get('support')
                for r, o in d['objects'].items() if o.get('stay'))
    warm = all(heated(state, r, s) for r, (_, s) in d['heat'].items())
    fx = state.get('fixtures', {})
    burners = all(v.get('active') is not True for k, v in fx.items() if k.startswith('burner') or k == 'microwave')
    shut = all(fx.get(c, {}).get('closed', True) is True for c in CONTAINERS) and all(
        v.get('closed', True) is True for v in fx.values() if v.get('category') in ('cabinet', 'drawer'))
    return dict(objects_at_goals=at, others_unmoved=still, heated_long_enough=warm, burners_off=burners,
                storage_closed=shut, empty_hand=empty(state))


def progress(params, initial, state):
    from cross_episode_sim.evaluation.composite_goals import on
    d = params['demo100']
    final = dict(d['goals']); final.update(d['carry'])
    return {'objects at goals': (sum(placed(state, r, s) for r, s in final.items()), len(final))}


def prompt(params):
    d = params['demo100']
    return d['prompt'] if d.get('prompt') else BY_ID[d['task_id']].prompt + ' Finish with an empty gripper.'


# LinearBot basket carrying (two-hand wall pinch) dropped the basket in transit, loaded and empty (2026-12-12 tests
# lb_test/grocery_storage_0 try4-5, equipment_storage_0). As the user allowed, those tasks fall back to item moves:
# the basket already stands where it had to be carried and items are loaded into it there.
NO_CARRY = {
    'Lunch Station': ('Put two bowls from the counter on the table and a cup from the counter in the purple basket on the table.',
                      [('bowl', 'counter', 'table', 2), ('cup', 'counter', 'purple')], {'purple': 'table'}),
    'Painting Station': ('Bring two cups from the counter and a mug from the drawer to the orange basket and the table: cups on the table, mug in the basket.',
                         [('cup', 'counter', 'table', 2), ('mug', 'drawer', 'orange')], {'orange': 'table'}),
    'Science Bench': ('Put the cup from the drawer in the purple basket on the table and the cup from the counter on the table.',
                      [('cup', 'drawer', 'purple'), ('cup', 'counter', 'table')], {'purple': 'table'}),
    'Lab Reset': ('Put two cups from the counter on the table and the small box from the table in the purple basket on the counter.',
                  [('cup', 'counter', 'table', 2), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
    'Classroom Reset': ('Put three cups from the counter on the table.', [('cup', 'counter', 'table', 3)], {}),
    'Game Reset': ('Put the two cups and the small box from the table into the purple basket on the counter.',
                   [('cup', 'table', 'purple', 2), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
    'Workshop Reset': ('Move the pot from the counter to the table and put two cups from the counter in the orange basket on the table.',
                       [('pot', 'counter', 'table'), ('cup', 'counter', 'orange', 2)], {'orange': 'table'}),
    'Lounge Reset': ('Return the two drinks from the table to the fridge and put the small box from the table in the purple basket on the counter.',
                     [('drink_bottle', 'table', 'fridge', 2), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
    'Group Breakfast': ('Put a small box in the purple basket on the table and two cups from the counter on the table.',
                        [('snack_box', 'counter', 'purple'), ('cup', 'counter', 'table', 2)], {'purple': 'table'}),
    'Coffee Service': ('Put the meal box in the orange basket on the table and the mug from the drawer on the table.',
                       [('food_container', 'counter', 'orange'), ('mug', 'drawer', 'table')], {'orange': 'table'}),
    'Picnic Lunch': ('Pack a picnic: put a meal box from the counter and a drink in the purple basket on the table.',
                     [('food_container', 'counter', 'purple'), ('drink_bottle', 'table', 'purple')], {'purple': 'table'}),
    'Grocery Storage': ('Put the two drinks from the table in the fridge.', [('drink_bottle', 'table', 'fridge', 2)], {}),
    # Three boxes into a counter basket left no reachable release spot (0/3 LinearBot demos); 2026-12-13.
    'Archive Storage': ('Archive the two small boxes from the table in the orange basket on the counter.',
                        [('snack_box', 'table', 'orange', 2)], {'orange': 'counter'}),
    'Equipment Storage': ('Store the cup and the small box from the table in the purple basket on the counter.',
                          [('cup', 'table', 'purple'), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
    # A third item next to the meal box had no reachable release spot (0/3 LinearBot demos); 2026-12-13.
    'Lunch Round': ('Deliver a meal box and a small box from the counter to the purple basket on the table.',
                    [('food_container', 'counter', 'purple'), ('snack_box', 'counter', 'purple')], {'purple': 'table'}),
    'Office Deliveries': ('Deliver three small boxes from the counter to the orange basket on the table.',
                          [('snack_box', 'counter', 'orange', 3)], {'orange': 'table'}),
    'Cooler Refill': ('The fridge needs three drinks. Bring the missing ones from the table.',
                      [('drink_bottle', 'table', 'fridge', 2)], {}),
    'Dish Return': ('Return the two cups and the bowl from the table to the purple basket on the counter.',
                    [('cup', 'table', 'purple', 2), ('bowl', 'table', 'purple')], {'purple': 'counter'}),
    'Reading Return': ('Return the two small boxes from the table to the orange basket on the counter.',
                       [('snack_box', 'table', 'orange', 2)], {'orange': 'counter'}),
    'Lab Pickup': ('Gather the three cups on the table into the purple basket on the counter.',
                   [('cup', 'table', 'purple', 3)], {'purple': 'counter'}),
    'Sports Pickup': ('Gather the two cups on the table into the orange basket on the counter.',
                      [('cup', 'table', 'orange', 2)], {'orange': 'counter'}),
    'Game Pickup': ('Gather the bowl and the two cups on the table into the purple basket on the counter.',
                    [('bowl', 'table', 'purple'), ('cup', 'table', 'purple', 2)], {'purple': 'counter'}),
    'Cafeteria Cleanup': ('Put the cup and the bowl in the purple basket and the drink in the orange basket, both on the counter.',
                          [('cup', 'table', 'purple'), ('bowl', 'table', 'purple'), ('drink_bottle', 'table', 'orange')], B2),
    'Studio Cleanup': ('Put the two cups in the purple basket on the counter. Leave the mugs on the table.',
                       [('cup', 'table', 'purple', 2)], {'purple': 'counter'}),
    'Event Cleanup': ('Put the small box in the purple basket and the mug in the orange basket, both on the counter.',
                      [('snack_box', 'table', 'purple'), ('mug', 'table', 'orange')], B2),
}
for _t in TASKS:
    if _t.robot == L and _t.name in NO_CARRY:
        _t.prompt, _t.moves, _t.baskets = NO_CARRY[_t.name]
        _t.carry = {}


# LinearBot could not carry pots (two-hand pinch lost Pot057/064/24/22 in pick-up or transit) or reach the fridge shelf
# (no arm IK at ~1.16 m), 2026-12-12 tests in /nobackup3/le/demo100/lb_test. As the user allowed, those tasks become
# one-hand moves without the fridge; heating needs a carried pot, so the LinearBot cooking tasks drop it.
EASIER = {
    'Workshop Reset': ('Move the bowl from the counter to the table and put two cups from the counter in the orange basket on the table.',
                       [('bowl', 'counter', 'table'), ('cup', 'counter', 'orange', 2)], {'orange': 'table'}),
    'Family Dinner': ('Set the table for a family dinner: two bowls and a meal box from the counter.',
                      [('bowl', 'counter', 'table', 2), ('food_container', 'counter', 'table')], {}),
    'Soup Station': ('Set up a soup station: two bowls and a cup from the counter on the table.',
                     [('bowl', 'counter', 'table', 2), ('cup', 'counter', 'table')], {}),
    'Batch Cooking': ('Bring the two meal boxes from the counter to the table.', [('food_container', 'counter', 'table', 2)], {}),
    'Split Menu': ('Serve a split menu: a bowl and a meal box from the counter on the table.',
                   [('bowl', 'counter', 'table'), ('food_container', 'counter', 'table')], {}),
    'Stove Changeover': ('Put the bowl from the counter on the table and the other bowl in the cabinet.',
                         [('bowl', 'counter', 'table'), ('bowl', 'counter', 'cabinet')], {}),
    'Dinner Service': ('Put two bowls and a cup from the counter on the table.',
                       [('bowl', 'counter', 'table', 2), ('cup', 'counter', 'table')], {}),
    # The cup ended at the counter's stove end, which LinearBot could not reach (no floor route); 2026-12-12.
    'Cookware Storage': ('Put the two bowls from the counter away in the cabinet.',
                         [('bowl', 'counter', 'cabinet', 2)], {}),
    'Bakeware Storage': ('Bring the meal box from the counter to the table and put the bowl in the cabinet.',
                         [('food_container', 'counter', 'table'), ('bowl', 'counter', 'cabinet')], {}),
    'Stove Cleanup': ('Put the bowl from the counter on the table and the meal box in the orange basket.',
                      [('bowl', 'counter', 'table'), ('food_container', 'counter', 'orange')], {'orange': 'counter'}),
    'Meeting Room': ('Set up the meeting room: two drinks and two cups from the counter on the table.',
                     [('drink_bottle', 'counter', 'table', 2), ('cup', 'counter', 'table', 2)], {}),
    'Lounge Reset': ('Return the two drinks from the table to the counter and put the small box from the table in the purple basket on the counter.',
                     [('drink_bottle', 'table', 'counter', 2), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
    'Lunch Orders': ('Bring two meal boxes and two drinks from the counter to the table.',
                     [('food_container', 'counter', 'table', 2), ('drink_bottle', 'counter', 'table', 2)], {}),
    'Grocery Storage': ('Put the two drinks from the table in the purple basket on the counter.',
                        [('drink_bottle', 'table', 'purple', 2)], {'purple': 'counter'}),
    'Drink Round': ('Bring two drinks and a cup from the counter to the table.',
                    [('drink_bottle', 'counter', 'table', 2), ('cup', 'counter', 'table')], {}),
    'Cooler Refill': ('Put the two drinks from the table in the orange basket on the counter.',
                      [('drink_bottle', 'table', 'orange', 2)], {'orange': 'counter'}),
    'Fridge Cleanup': ('Put the meal box from the counter in the orange basket and the two drinks from the table in the purple basket.',
                       [('food_container', 'counter', 'orange'), ('drink_bottle', 'table', 'purple', 2)], B2),
}
for _t in TASKS:
    if _t.robot == L and _t.name in EASIER:
        _t.prompt, _t.moves, _t.baskets = EASIER[_t.name]
        _t.heat, _t.stock, _t.carry = [], [], {}


# Franka never placed into the fridge (0/27 attempts, 'Compartment placement search budget exhausted'; fridge
# insertion was never qualified, only taking out) and glass cups cannot start in the drawer (taller than 10.5 cm).
# 2026-12-12, /nobackup3/le/demo100/franka*/batch.txt. Fridge destinations become the purple basket on the counter.
FRANKA_EASIER = {
    'Breakfast Reset': ('Reset breakfast: return the small box from the table to the counter, put the drink from the table in the purple basket on the counter and set a bowl from the counter on the table.',
                        [('snack_box', 'table', 'counter'), ('drink_bottle', 'table', 'purple'), ('bowl', 'counter', 'table')], {'purple': 'counter'}),
    'Guest Reset': ('Return the cup from the table to the counter, put the drink from the table in the purple basket on the counter and set the mug from the counter on the table.',
                    [('cup', 'table', 'counter'), ('drink_bottle', 'table', 'purple'), ('mug', 'counter', 'table')], {'purple': 'counter'}),
    # 2026-12-13: two drinks plus the meal box never fit the basket (meal box: 'No clear supported placement', 6/6).
    'Cold Storage': ('Put the drink from the table and the meal box from the counter in the purple basket on the counter.',
                     [('drink_bottle', 'table', 'purple'), ('food_container', 'counter', 'purple')], {'purple': 'counter'}),
    'Fridge Refill': ('Put the two drinks from the table in the purple basket on the counter.',
                      [('drink_bottle', 'table', 'purple', 2)], {'purple': 'counter'}),
    'Bottle Return': ('Return the drinks from the table and the counter to the purple basket on the counter.',
                      [('drink_bottle', 'table', 'purple'), ('drink_bottle', 'counter', 'purple')], {'purple': 'counter'}),
    # 2026-12-13: three cups never fit the orange basket (0/9; the second cup already found no clear site).
    'Supply Pickup': ('Gather the cup on the table and the one on the counter into the orange basket.',
                      [('cup', 'table', 'orange'), ('cup', 'counter', 'orange')], {'orange': 'counter'}),
    # 2026-12-13: in classroom 5 the counter bowl sat beside the opened cabinet door with no loaded turn (Office
    # Storage 0/2); the table-to-cabinet carry passes in Clear Dishes.
    'Office Storage': ('Put the two cups from the counter in the drawer and the bowl from the table in the cabinet.',
                       [('cup', 'counter', 'drawer', 2), ('bowl', 'table', 'cabinet')], {}),
    # 2026-12-13: classroom 2's counter basket stood beside the stove and the base hit it on the raised approach
    # (Lunch Cleanup 2, 3/3); no stove-clear counter site fits the basket there. The basket goes on the table.
    'Lunch Cleanup': ('Take the two bowls from the table to the counter and the two small boxes to the purple basket on the table. Leave the meal box on the table.',
                      [('bowl', 'table', 'counter', 2), ('snack_box', 'table', 'purple', 2)], {'purple': 'table'}),
    'Packing Bench': ('Set up the packing bench: two small boxes and a cup from the counter and a mug from the drawer on the table.',
                      [('snack_box', 'counter', 'table', 2), ('mug', 'drawer', 'table'), ('cup', 'counter', 'table')], {}),
}
for _t in TASKS:
    if _t.robot == 'franka' and _t.name in FRANKA_EASIER:
        _t.prompt, _t.moves, _t.baskets = FRANKA_EASIER[_t.name]
        if _t.name != 'Lunch Cleanup':   # its prompt keeps the meal box on the table
            _t.stock = []


# LinearBot could not take cups/mugs out of the open drawer (rim grasp unreachable, rim/top pinch dropped them while
# lifting out; coffee_service_0, 2026-12-12) but puts them in (user's hh_cs05). Drawer sources become drawer
# destinations so these tasks still open and close the drawer.
INTO_DRAWER = {
    'Painting Station': ('Put two cups from the counter on the table and put the mug from the counter away in the drawer.',
                         [('cup', 'counter', 'table', 2), ('mug', 'counter', 'drawer')], {}),
    'Science Bench': ('Put one cup from the counter away in the drawer and the other on the table.',
                      [('cup', 'counter', 'drawer'), ('cup', 'counter', 'table')], {}),
    'Game Night': ('Set out the small box and two bowls from the counter on the table and put the cup away in the drawer.',
                   [('snack_box', 'counter', 'table'), ('bowl', 'counter', 'table', 2), ('cup', 'counter', 'drawer')], {}),
    'Coffee Service': ('Put the meal box in the orange basket on the counter and put the mug from the counter away in the drawer.',
                       [('food_container', 'counter', 'orange'), ('mug', 'counter', 'drawer')], {'orange': 'counter'}),
    # The mug's drop into the basket shoved it 21 cm back onto the wall (isolated test, 2026-12-12): no mug.
    'Kit Sorting': ('Put the two cups in the drawer and the small box in the purple basket.',
                    [('cup', 'table', 'drawer', 2), ('snack_box', 'table', 'purple')], {'purple': 'counter'}),
}
for _t in TASKS:
    if _t.robot == L and _t.name in INTO_DRAWER:
        _t.prompt, _t.moves, _t.baskets = INTO_DRAWER[_t.name]

# demo100, 2026-12-13: LinearBot passed 18/63 demos with a basket on the counter (reaching over the deep counter, its
# arm and loads knocked the basket; rear spots out of reach) vs 47/66 without a basket. Tasks with no passing demo
# keep their objects and moves but the basket starts on the lunch table; the prompt says so.
TABLE_BASKETS = {
    'Archive Storage': 'Put the two small boxes on the table into the orange basket.',
    'Cafeteria Cleanup': 'Put the cup and the bowl in the purple basket and the drink in the orange basket.',
    'Cafeteria Sort': 'Put the two cups in the purple basket and the bowl and the drink in the orange basket.',
    'Cooler Refill': 'Put the two drinks on the table in the orange basket.',
    'Dish Return': 'Collect the two cups and the bowl on the table in the purple basket.',
    'Event Cleanup': 'Put the small box in the purple basket and the mug in the orange basket.',
    'Fridge Cleanup': 'Put the meal box from the counter in the orange basket on the table and the two drinks in the purple basket.',
    'Game Pickup': 'Gather the bowl and the two cups on the table into the purple basket.',
    'Game Reset': 'Put the two cups and the small box from the table into the purple basket.',
    'Grocery Storage': 'Put the two drinks on the table in the purple basket.',
    'Lab Pickup': 'Gather the two cups on the table into the purple basket.',
    'Produce Grades': 'Sort by size: the bowl into the purple basket and the two cups into the orange basket.',
    'Sports Pickup': 'Gather the two cups on the table into the orange basket.',
}
# 2026-12-13: once a bowl is in a table basket LinearBot reaches no free spot for a second item (Cafeteria Cleanup 0:
# bowl first, then the cup had no dock; cup first, then the bowl). Each bowl gets a basket of its own; Cafeteria
# Cleanup keeps bowl + cup in one basket because demo 2 passed that way.
BOWL_OWN_BASKET = {
    'Cafeteria Sort': ('Put the two cups in the purple basket and the bowl in the orange basket.',
                       [('bowl', 'table', 'orange'), ('cup', 'table', 'purple', 2)]),
    # 14:00: a second cup beside the first tipped over the basket's near wall (Dish Return 1, iso/pack1): one item
    # per basket for tasks with no passed demo.
    'Dish Return': ('Collect the bowl on the table in the purple basket and the cup in the orange basket.',
                    [('bowl', 'table', 'purple'), ('cup', 'table', 'orange')]),
    'Game Pickup': ('Gather the bowl into the orange basket and the cup into the purple basket.',
                    [('bowl', 'table', 'orange'), ('cup', 'table', 'purple')]),
    'Lab Pickup': ('Put one cup from the table in the purple basket and the other in the orange basket.',
                   [('cup', 'table', 'purple'), ('cup', 'table', 'orange')]),
    # 16:10: with two cups in a counter basket, LinearBot found no dock for the box (Game Reset 1/2, house 5 and
    # classroom 5); in house kitchens the held arm also met the wall cabinet. Table baskets, at most two items each.
    'Game Reset': ('Put one cup from the table in the purple basket and the other cup and the small box in the orange basket.',
                   [('cup', 'table', 'purple'), ('snack_box', 'table', 'orange'), ('cup', 'table', 'orange')]),
}
for _t in TASKS:
    if _t.robot == L and _t.name in TABLE_BASKETS:
        _t.prompt = TABLE_BASKETS[_t.name]
        _t.baskets = {colour: 'table' for colour in _t.baskets}
        # 2026-12-13: a bowl going into a basket that already held cups found no reachable spot (Cafeteria Cleanup
        # 0-2); bowls go in first. Three cups never fit one basket (Lab Pickup; Franka Supply Pickup too): two cups.
        _t.moves = sorted(_t.moves, key=lambda m: m[0] != 'bowl')
        if _t.name in BOWL_OWN_BASKET:
            _t.prompt, _t.moves = BOWL_OWN_BASKET[_t.name]
            _t.baskets = {'purple': 'table', 'orange': 'table'}


# ----------------------------------------------------------------------------------------------- rooms (v2)
# User, 2026-12-13: a task named for a room happens at that room's table (Art Desk in the art room, not the lunch
# room), and every prompt names the rooms the robot has to go to. Room-themed tasks run only in office / classroom
# layouts that have that room (layouts v2); the others keep the dining room (houses) or lunch room (workplaces).
THEMES = {
    'art_room': ['Art Desk', 'Studio Reset', 'Painting Station', 'Art Supplies', 'Studio Cleanup'],
    'meeting_room': ['Coffee Corner', 'Meeting Room', 'Team Colors', 'Event Cleanup'],
    'classroom': ['Science Bench', 'Classroom Reset', 'Lab Reset', 'Lab Supplies', 'Classroom Refill', 'Lab Pickup'],
    'library': ['Reading Nook', 'Archive Storage', 'Reading Return', 'Headphone Return'],
    'open_office': ['Desk Reset', 'Desk Lunch', 'Office Storage', 'Mail Groups', 'Desk Refill', 'Desk Cleanup',
                    'Office Deliveries'],
    'supply_room': ['Packing Bench', 'Supply Round', 'Parcel Round', 'Supply Pickup', 'Parcel Pickup',
                    'Equipment Storage', 'Workshop Reset', 'Kit Sorting'],
    'lounge': ['Game Night', 'Game Reset', 'Lounge Reset', 'Game Pickup', 'Sports Pickup', 'Toy Storage', 'Lounge Meal'],
}
# Which layout family hosts each room program.
THEME_KIND = {'art_room': 'classroom', 'classroom': 'classroom', 'library': 'classroom',
              'meeting_room': 'office', 'open_office': 'office', 'supply_room': 'office', 'lounge': 'office'}
ROOM_LABEL = {'art_room': 'art room', 'meeting_room': 'meeting room', 'classroom': 'classroom', 'library': 'library',
              'open_office': 'office', 'supply_room': 'supply room', 'lounge': 'lounge', 'lunch_room': 'lunch room',
              'dining': 'dining room'}
# 2026-12-13 (user): themed rooms use a room-native surface (workplace_layout.NATIVE_SURFACE), not a big table.
SURFACE_NOUN = {'art_room': 'work table', 'classroom': "teacher's desk", 'library': 'reading table',
                'open_office': 'spare desk', 'supply_room': 'packing bench', 'lounge': 'side table'}
RENAME = {'Bedside Meal': 'Lounge Meal'}   # there is no bedroom table; the meal goes to the lounge
for _t in TASKS:
    _t.name = RENAME.get(_t.name, _t.name)
THEME_OF = {name: room for room, names in THEMES.items() for name in names}

# {T} = the destination table ("the table in the art room"), {R} = its room. Kitchen places are named explicitly.
PROMPTS = {
    # setup
    'Set Table': 'Set the table in the {R} for two with exactly two bowls and two cups from the kitchen counter. Add nothing else.',
    'Coffee Corner': 'Set up a coffee corner in the meeting room: bring a mug from the kitchen drawer, a mug from the kitchen counter and the meal box from the kitchen fridge to {T}.',
    'Art Desk': 'Set up the art room for painting: bring two cups from the kitchen counter and a mug from the kitchen drawer to {T}.',
    'Packing Bench': 'Set up the packing bench in the supply room: bring two small boxes and a cup from the kitchen counter and a mug from the kitchen drawer to {T}.',
    'Reading Nook': 'Bring a mug from the kitchen drawer and the meal box from the kitchen fridge to {T}.',
    'Lunch Station': 'Bring two bowls from the kitchen counter to {T}, and put a cup from the kitchen counter in the purple basket on {T}.',
    'Meeting Room': 'Set up the meeting room: bring two drinks and two cups from the kitchen counter to {T}.',
    'Painting Station': 'Bring two cups from the kitchen counter to {T}, then put the mug on the kitchen counter away in the kitchen drawer.',
    'Science Bench': 'Put one cup from the kitchen counter away in the kitchen drawer and bring the other cup to {T}.',
    'Game Night': 'Set up game night in the lounge: bring the small box and two bowls from the kitchen counter to {T}, then put the cup on the kitchen counter away in the kitchen drawer.',
    # reset
    'Desk Reset': 'Take the cup from {T} back to the kitchen drawer and the mug from {T} to the kitchen counter, then bring the bowl from the kitchen counter to {T}.',
    'Breakfast Reset': 'Reset breakfast: take the small box from {T} to the kitchen counter and the drink from {T} to the purple basket on the kitchen counter, then bring a bowl from the kitchen counter to {T}.',
    'Coffee Reset': 'Everything is on {T}. Return the meal box to the kitchen counter, the bowl to a kitchen cabinet and the cup to the kitchen drawer.',
    'Studio Reset': 'Swap the two cups: bring the cup on the kitchen counter to {T} and take the cup on {T} to the kitchen counter.',
    'Guest Reset': 'Take the cup from {T} to the kitchen counter and the drink from {T} to the purple basket on the kitchen counter, then bring the mug from the kitchen counter to {T}.',
    'Lab Reset': 'Bring two cups from the kitchen counter to {T} and take the small box from {T} to the purple basket on the kitchen counter.',
    'Classroom Reset': 'Bring three cups from the kitchen counter to {T}.',
    'Game Reset': 'Tidy {T}: put one cup in the purple basket and the other cup and the small box in the orange basket. Both baskets are on that table.',
    'Workshop Reset': 'Bring the bowl from the kitchen counter to {T}, and put two cups from the kitchen counter in the orange basket on {T}.',
    'Lounge Reset': 'Take the two drinks from {T} to the kitchen counter and the small box from {T} to the purple basket on the kitchen counter.',
    # cooking
    'Warm Pots': 'Heat both pots from the kitchen counter on separate stove burners for at least 30 seconds each. Turn both burners off, then bring both pots to {T}. Add nothing else.',
    'Side Dish': 'Heat the pot from the kitchen counter on a stove burner for 20 seconds, turn the burner off and bring the pot to {T}.',
    'Breakfast Pans': 'Heat the two pots from the kitchen counter one after the other on the same stove burner for 15 seconds each, then bring both to {T}.',
    'Lunch Choice': 'Heat two of the three pots on the kitchen counter for 20 seconds each on the stove and bring them to {T}. Leave the third pot on the kitchen counter.',
    'Dinner Course': 'Heat the first pot from the kitchen counter on the stove for 10 seconds and bring it to {T}, then heat the second for 25 seconds and bring it to {T}.',
    'Family Dinner': 'Set {T} for a family dinner: bring two bowls and a meal box from the kitchen counter.',
    'Soup Station': 'Set up a soup station on {T}: bring two bowls and a cup from the kitchen counter.',
    'Batch Cooking': 'Bring the two meal boxes from the kitchen counter to {T}.',
    'Split Menu': 'Serve a split menu: bring a bowl and a meal box from the kitchen counter to {T}.',
    'Stove Changeover': 'Bring one bowl from the kitchen counter to {T} and put the other bowl in a kitchen cabinet.',
    # serving
    'Prepare Meal': 'Microwave the meal box from the kitchen counter for at least 30 seconds. Serve it with one cold drink from the kitchen fridge on {T}. Leave the microwave off and both doors closed.',
    'Desk Lunch': 'Bring the meal box and the drink from the kitchen fridge and a small box from the kitchen counter to {T}.',
    'Tea Break': 'Bring a mug from the kitchen drawer, and a mug and a small box from the kitchen counter, to {T}.',
    'Snack Order': 'Serve two cups and one small box from the kitchen counter on {T}. Leave the bowl and the mug on the kitchen counter.',
    'Lounge Meal': 'Bring the meal box and a drink from the kitchen fridge and a cup from the kitchen counter to {T}.',
    'Group Breakfast': 'Put a small box from the kitchen counter in the purple basket on {T}, and bring two cups from the kitchen counter to {T}.',
    'Lunch Orders': 'Bring two meal boxes and two drinks from the kitchen counter to {T}.',
    'Coffee Service': 'In the kitchen, put the meal box from the counter in the orange basket on the counter and put the mug from the counter away in the drawer.',
    'Picnic Lunch': 'Pack a picnic on {T}: put a meal box from the kitchen counter and the drink on {T} in the purple basket on {T}.',
    'Dinner Service': 'Bring two bowls and a cup from the kitchen counter to {T}.',
    # sorting
    'Sort Groceries': 'Take the groceries from {T} to the kitchen: two drinks in the purple basket and two small boxes in the orange basket, both on the kitchen counter. Keep both baskets in the kitchen with no other contents.',
    'Color Match': 'Sort the dishes on {T} into the baskets on the kitchen counter: the mug into the purple basket and the cups into the orange basket.',
    'Fruit Groups': 'Sort the food on {T} into the baskets on the kitchen counter: the meal box into the purple basket and the small boxes into the orange basket.',
    'Mail Groups': 'Sort the items on {T} into the baskets on the kitchen counter: the two small boxes into the purple basket and the drink into the orange basket.',
    'Dish Groups': 'Separate the dishes on the kitchen counter: bring the mugs to {T} and put the cups in the kitchen drawer.',
    'Cafeteria Sort': 'Sort the dishes on {T} into the baskets on that table: the two cups into the purple basket and the bowl into the orange basket.',
    'Team Colors': 'Sort the items on the kitchen counter into the baskets on {T}: drinks into the purple basket, small boxes into the orange basket.',
    'Produce Grades': 'Sort the dishes on {T} by size into the baskets on that table: the bowl into the purple basket and the two cups into the orange basket.',
    'Return Batches': 'Take the returned dishes from {T} to the kitchen: cups in the kitchen drawer and bowls in a kitchen cabinet.',
    'Kit Sorting': 'Take the two cups from {T} to the kitchen drawer and the small box from {T} to the purple basket on the kitchen counter.',
    # storage
    'Clear Dishes': 'Clear both bowls and both cups from {T}. Store the bowls in a kitchen cabinet and the cups in the kitchen drawer. Close both.',
    'Cold Storage': 'Put the drink from {T} and the meal box from the kitchen counter in the purple basket on the kitchen counter.',
    'Pantry Storage': 'Take the two bowls from {T} to a kitchen cabinet and the two mugs from {T} to the kitchen drawer.',
    'Office Storage': 'Put the two cups from the kitchen counter in the kitchen drawer and take the bowl from {T} to a kitchen cabinet.',
    'Toy Storage': 'Take the two cups from {T} to the purple basket on the kitchen counter and the bowl from {T} to a kitchen cabinet.',
    'Cookware Storage': 'In the kitchen, put the two bowls from the counter away in a cabinet.',
    'Grocery Storage': 'Put the two drinks on {T} in the purple basket on that table.',
    'Bakeware Storage': 'Bring the meal box from the kitchen counter to {T} and put the bowl from the kitchen counter in a kitchen cabinet.',
    'Archive Storage': 'Put the two small boxes on {T} into the orange basket on that table.',
    'Equipment Storage': 'Take the cup and the small box from {T} to the purple basket on the kitchen counter.',
    # distribution
    'Water Round': 'Add three drinks to {T}: two from the kitchen fridge and one from the kitchen counter.',
    'Snack Round': 'Bring two small boxes and two meal boxes from the kitchen counter to {T}.',
    'Supply Round': 'Move the cup in the kitchen drawer to the kitchen counter, and bring two cups from the kitchen counter to {T}.',
    'Parcel Round': 'Deliver small boxes from the kitchen counter to the baskets on {T}: two to the purple basket and one to the orange basket.',
    'Cup Round': 'Add four cups from the kitchen counter to {T}.',
    'Drink Round': 'Bring two drinks and a cup from the kitchen counter to {T}.',
    'Lunch Round': 'Deliver a meal box and a small box from the kitchen counter to the purple basket on {T}.',
    'Art Supplies': 'Bring two cups and two bowls from the kitchen counter to {T}.',
    'Office Deliveries': 'Deliver three small boxes from the kitchen counter to the orange basket on {T}.',
    'Lab Supplies': 'Bring two cups and two mugs from the kitchen counter to {T}.',
    # restocking
    'Cup Refill': '{T} needs three cups. Top it up from the kitchen counter and leave the rest there.',
    'Fridge Refill': 'Take the two drinks from {T} to the purple basket on the kitchen counter.',
    'Fruit Refill': '{T} needs two meal boxes and one small box. Bring what is missing from the kitchen fridge and counter.',
    'Desk Refill': 'The kitchen drawer needs two cups. Top it up from {T} and leave the rest there.',
    'Pantry Refill': 'The kitchen counter needs three bowls. Top it up from {T} and leave the rest there.',
    'Dish Refill': '{T} needs two bowls and two cups. Bring what is missing from the kitchen counter.',
    'Cooler Refill': 'Put the two drinks on {T} in the orange basket on that table.',
    'Snack Refill': 'The kitchen counter needs two small boxes and one drink. Bring what is missing from {T}.',
    'Classroom Refill': '{T} needs three cups and one mug. Bring what is missing from the kitchen counter.',
    'Stock Rotation': 'The kitchen counter needs three small boxes. Top it up from {T} and leave the rest there.',
    # collection
    'Mug Return': 'Collect the mug on {T} and the mug on the kitchen counter into the kitchen drawer.',
    'Headphone Return': 'Gather the three small boxes from {T} into the purple basket on the kitchen counter.',
    'Supply Pickup': 'Gather the cup on {T} and the cup on the kitchen counter into the orange basket on the kitchen counter.',
    'Bottle Return': 'Gather the drink on {T} and the drink on the kitchen counter into the purple basket on the kitchen counter.',
    'Parcel Pickup': 'Gather the small box on the kitchen counter and the two small boxes on {T} into the purple basket on {T}.',
    'Dish Return': 'On {T}, put the bowl in the purple basket and the cup in the orange basket.',
    'Reading Return': 'Return the two small boxes from {T} to the orange basket on the kitchen counter.',
    'Lab Pickup': 'On {T}, put one cup in the purple basket and the other cup in the orange basket.',
    'Sports Pickup': 'Gather the two cups on {T} into the orange basket on that table.',
    'Game Pickup': 'On {T}, put the bowl in the orange basket and the cup in the purple basket.',
    # cleaning
    'Lunch Cleanup': 'Take the two bowls from {T} to the kitchen counter and put the two small boxes from {T} in the purple basket on that table. Leave the meal box on {T}.',
    'Desk Cleanup': 'Take the drink from {T} to the purple basket on the kitchen counter and the small box from {T} to the orange basket on the kitchen counter. Keep the cup on {T}.',
    'Pantry Cleanup': 'In the kitchen, move the meal box from the fridge to the orange basket on the counter. Leave the drink in the fridge.',
    'Counter Cleanup': 'Take the two cups from {T} to the kitchen counter and the two small boxes from {T} to the purple basket on the kitchen counter. Keep the drink on {T}.',
    'Breakroom Cleanup': 'Take the two cups from {T} to the orange basket on the kitchen counter and the mug from {T} to the kitchen counter. Leave the meal box on {T}.',
    'Cafeteria Cleanup': 'On {T}, put the cup and the bowl in the purple basket and the drink in the orange basket.',
    'Studio Cleanup': 'Take the two cups from {T} to the purple basket on the kitchen counter. Leave the mugs on {T}.',
    'Fridge Cleanup': 'Put the meal box from the kitchen counter in the orange basket on {T}, and the two drinks on {T} in the purple basket on that table.',
    'Stove Cleanup': 'Bring the bowl from the kitchen counter to {T} and put the meal box from the kitchen counter in the orange basket on the kitchen counter.',
    'Event Cleanup': 'On {T}, put the small box in the purple basket and the mug in the orange basket.',
}

# 2026-12-14 (user): bring two-arm basket carrying back in 10 LinearBot tasks. The two hands now grip the basket's
# exterior handle tabs from above and the mast lift raises/lowers it (household.py carry_basket); the old side-wall
# pinch dropped it in transit. At most two items per basket. Name: (prompt, moves, baskets, carry, carry_first).
CARRY_TASKS = {
    # A cup stays on the bench: datagen builds its grasp controller around a graspable first object.
    'Equipment Storage': ('Carry the empty purple basket from {T} to the kitchen counter. Leave the cup on {T}.',
                          [], {'purple': 'table'}, {'purple': 'counter'}, True),
    'Lab Reset': ('Carry the purple basket from {T} back to the kitchen counter, then bring two cups from the kitchen counter to {T}.',
                  [('cup', 'counter', 'table', 2)], {'purple': 'table'}, {'purple': 'counter'}, True),
    'Classroom Reset': ('Carry the orange basket from {T} back to the kitchen counter, then bring two cups from the kitchen counter to {T}.',
                        [('cup', 'counter', 'table', 2)], {'orange': 'table'}, {'orange': 'counter'}, True),
    # A basket plus two bowls left no counter site for bowl 2 in the classroom-5 kitchen (pilot, 23:07): bowl + cup.
    'Lunch Station': ('Carry the purple basket from the kitchen counter to {T}, then bring a bowl and a cup from the kitchen counter to {T}.',
                      [('bowl', 'counter', 'table'), ('cup', 'counter', 'table')], {'purple': 'counter'}, {'purple': 'table'}, True),
    'Science Bench': ('Carry the purple basket from the kitchen counter to {T}, then put a cup from the kitchen counter in it.',
                      [('cup', 'counter', 'purple')], {'purple': 'counter'}, {'purple': 'table'}, True),
    'Group Breakfast': ('Carry the purple basket from the kitchen counter to {T}, put a small box from the kitchen counter in it and bring a cup from the kitchen counter to {T}.',
                        [('snack_box', 'counter', 'purple'), ('cup', 'counter', 'table')], {'purple': 'counter'}, {'purple': 'table'}, True),
    'Picnic Lunch': ('Carry the purple basket from the kitchen counter to {T}, then pack it with the meal box from the kitchen counter and the drink on {T}.',
                     [('food_container', 'counter', 'purple'), ('drink_bottle', 'table', 'purple')], {'purple': 'counter'}, {'purple': 'table'}, True),
    'Office Deliveries': ('Carry the orange basket from the kitchen counter to {T}, then put two small boxes from the kitchen counter in it.',
                          [('snack_box', 'counter', 'orange', 2)], {'orange': 'counter'}, {'orange': 'table'}, True),
    'Reading Return': ('Put the two small boxes on {T} in the orange basket on that table, then carry the basket to the kitchen counter.',
                       [('snack_box', 'table', 'orange', 2)], {'orange': 'table'}, {'orange': 'counter'}, False),
    'Sports Pickup': ('Put the cup and the small box on {T} in the orange basket on that table, then carry the basket to the kitchen counter.',
                      [('cup', 'table', 'orange'), ('snack_box', 'table', 'orange')], {'orange': 'table'}, {'orange': 'counter'}, False),
}
for _t in TASKS:
    if _t.robot == L and _t.name in CARRY_TASKS:
        PROMPTS[_t.name], _t.moves, _t.baskets, _t.carry, _t.carry_first = CARRY_TASKS[_t.name]
        _t.stock = [('cup', 'table')] if _t.name == 'Equipment Storage' else []


def destination_room(task, kind):
    """Room program whose table is this task's 'table': the theme room, else dining (house) / lunch room."""
    return THEME_OF.get(task.name) or ('dining' if kind == 'house' else 'lunch_room')


def room_prompt(task, kind):
    room = destination_room(task, kind); label = ROOM_LABEL[room]; surface = SURFACE_NOUN.get(room, 'table')
    text = (PROMPTS[task.name].replace('{T}', f'the {surface} in the {label}').replace('{R}', label)
            .replace('on that table', f'on that {surface.split()[-1]}'))
    if '{T}' in PROMPTS[task.name] or '{R}' in PROMPTS[task.name]:
        # 2026-12-14 (user): every room has tables or desks; say explicitly that only the task room's one counts.
        text += f' Use only the {surface} in the {label}; ignore tables and desks in other rooms.'
    return text[0].upper() + text[1:] + ' Finish with an empty gripper.'


def _check_rooms():
    assert set(PROMPTS) == {t.name for t in TASKS}, set(PROMPTS) ^ {t.name for t in TASKS}
    for t in TASKS:
        uses_table = any('table' in (m[1], m[2]) for m in t.moves) or any(s == 'table' for _, s in t.stock) \
            or 'table' in t.baskets.values() or 'table' in t.carry.values()
        assert uses_table == ('{T}' in PROMPTS[t.name] or '{R}' in PROMPTS[t.name]), t.name
        assert (t.name in THEME_OF) <= uses_table, t.name


_check_rooms()
