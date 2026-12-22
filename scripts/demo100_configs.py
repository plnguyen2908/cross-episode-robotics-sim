"""Write the 300 demo100 configs: 100 tasks x 3 demos (house, office, classroom), room counts 2-5 rotated.

  python scripts/demo100_configs.py OUT_DIR
Each config is a v4 composite config with task 'demo100' and the spec in scene.demo100. LinearBot tasks get
setup_only (datagen builds the scene, initial state and plan; LinearBot executes it).
"""
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_episode_sim.generation.demo100_tasks import (GOAL_KEYS, TASKS, THEME_KIND, check, destination_room,  # noqa: E402
                                                         expand, room_prompt)

from cross_episode_sim.paths import V4_HOUSES_DIR, V4_TEMPLATES_DIR, WORKPLACE_LAYOUTS_DIR  # noqa: E402

# Installed by scripts/prepare_eval_data.py --datagen (<data>/datagen). The templates are the config.json of these
# v4 fine-tuning episodes (all_open_fixed_v4/fine_tuning/batches/round_continuous/<name>/config.json).
TEMPLATE = V4_TEMPLATES_DIR/'set_table_000063.json'
BASE = {2: 'clear_and_store_000048', 3: 'clear_and_store_000046', 4: 'clear_and_store_000044', 5: 'clear_and_store_000054'}
HOUSES = {'house': V4_HOUSES_DIR/'fine_tuning'}
# Layouts v2 (user, 2026-12-13): office/classroom variants per task room, built by scripts/demo100_layouts_v2.py.
V2 = WORKPLACE_LAYOUTS_DIR
# v2 per-demo room counts for themed tasks. 19:16: Art Supplies 0 (2 bowls + 2 cups on the classroom-5 kitchen
# counter): 'No separated supported accessible site' for bowl_02 on every seed (counter sites do not move with the
# seed); the v1 classroom pass was in classroom 4.
THEME_ROOMS = {'franka_toy_storage_2': 4,   # 05:46 office 2: kitchen cabinet close/approach failed 3x; Toy Storage 0 passed office 4
               'linearbot_team_colors_1': 4,   # 04:43 office 3: IK, bottle tip, box missed the basket (3x); 03:30 office 5: bottle 1 drops with the high grip, bottle 2 tips out with the low one (4x + iso)
               'linearbot_studio_cleanup_2': 5,   # 03:24 classroom 4: counter basket near the corner, 2nd cup no IK (4x)
               'linearbot_meeting_room_0': 3,   # 02:16 office 4: one meeting-table spot missed right IK by 1 cm (3x)
               'linearbot_painting_station_1': 3,   # 12-14 classroom-2 art room: cup slips 2x, 1 cm IK misses 2x; 12-14 v2 classroom 4: 2nd table spot (x 4.69) 3 cm out of right-arm reach (4x, spots fixed)
               'linearbot_kit_sorting_0': 4,   # 12-14 office 3: cup at the deep bench spot x 5.91, gripper 7 cm short (2x)
               'linearbot_game_night_2': 3,   # 12-14: office-5 lounge counter-corner spot had no dock with right IK (3x)
               'linearbot_game_pickup_1': 3,   # office-4 lounge: no free site for the orange basket (scene setup 3x)
               'linearbot_game_reset_1': 3,   # same office-4 lounge basket site failure (00:48)
               'linearbot_equipment_storage_0': 3, 'linearbot_equipment_storage_1': 4,   # 12-14: cup on the supply-bench basket's near wall (office 5 / office 2, 4x each)
               'linearbot_art_supplies_0': 4, 'linearbot_art_supplies_2': 4, 'linearbot_classroom_refill_0': 3}   # refill 0: classroom 4, right cup slip after the counter pick 4x   # 2: classroom 3, same bowl_02 error 2x
THEMES = ('cool_daylight', 'warm_home', 'sage_neutral')


# Per-demo asset pins. 2026-12-13: Breakroom Cleanup 1 (classroom 5) failed the loaded tuck with Mug_1 and
# Mug_3 on every attempt; demos 0 and 2 passed with Mug_2.
# Per-demo room counts. 2026-12-13: the house-4 counter is full (sink faucet, coffee machine, paper towels); its only
# free spot beside the faucet had no arm plan (Breakfast Reset 1, Lunch Cleanup 0: 0/12). House 5 passed 4/4 counter places.
ROOM_OVERRIDES = {'franka_breakfast_reset_1': 5, 'franka_lunch_cleanup_0': 5,
                  'franka_counter_cleanup_1': 3, 'franka_color_match_2': 2, 'franka_lunch_choice_0': 4, 'franka_lunch_choice_2': 5, 'franka_snack_order_2': 4,   # 04:05 classroom 3: no swept-clear loaded departure from the counter (2x)
                    # 02:00 classroom 3: no counter site for the 3rd pot (setup 2x); Lunch Choice 1 passed house 4
                    # 01:36 classroom/office: base clipped the dishwasher door on the basket approach (2x, 46-52 min each)   # 12-14 office 2: base clipped the stove on the basket approach (3x)
                  # 13:45: classroom-3 table: north-edge baskets had no dock, the west side no route to north-edge items
                  'linearbot_cafeteria_sort_2': 2, 'linearbot_cafeteria_cleanup_0': 2,
                  'linearbot_cafeteria_sort_0': 2, 'linearbot_cafeteria_sort_1': 2,
                  'linearbot_cafeteria_cleanup_2': 2,   # v2 21:49: office-5 lunch table basket spot had no dock with left IK (6x, layout-fixed)   # 2 cups in one basket failed 9x in house 5; sorts 1/2 passed in 2-room layouts
                  'linearbot_dinner_service_2': 2,   # classroom 5: no route back to the kitchen after the bowls (5x)
                  'linearbot_fridge_cleanup_2': 4,   # house 3: meal box into the table basket missed IK at one fixed spot (2x)
                  'linearbot_game_pickup_0': 2,   # basket at the classroom-5 table's north end: no dock with IK
                  'linearbot_game_reset_1': 5,   # house 4: arm hit the wall cabinet; Game Reset 0 passed in classroom 5   # house 2: the table cup slipped at pick 4x (Cup_6 and Cup_1)
                  'linearbot_lab_reset_2': 2, 'linearbot_studio_cleanup_1': 2,   # classroom/office counter basket gets pushed back; Studio Cleanup 0 passed house 2 + Cup_6
                   'linearbot_team_colors_1': 4,   # Team Colors 0 passed in office 4   # classroom 5: no route back from the table's west side
                  'linearbot_game_reset_2': 5,   # office 2 + Cup_9: basket releases fell short   # office 3: the table cup slipped at pick 5x (Cup_5 and Cup_1)
                  'linearbot_soup_station_0': 2,   # classroom 4: no floor route from the table back to the kitchen (2x)
                  'linearbot_stove_cleanup_0': 5,   # classroom 4: meal box at the counter end, no dock with IK (2x)
                  'linearbot_workshop_reset_1': 2,   # office 5: no floor route from the table back to the kitchen
                  'linearbot_drink_round_0': 2,
                  # 12-14 v2 end-of-pass moves (each 4x on r17/r18/r19):
                  'linearbot_cooler_refill_2': 2, 'linearbot_grocery_storage_1': 2,   # 2nd bottle out of the basket (forearm over the rim)
                  'linearbot_dish_return_0': 2,   # office 5: cup fell short of the basket
                  'linearbot_drink_round_2': 2,   # office 3: counter-corner route, then 1 cm IK miss at one table spot
                  'linearbot_dinner_service_1': 2,   # office 4: cup in the counter corner, no IK after sliding out
                  'linearbot_cafeteria_cleanup_1': 2,   # house 4: basket release + no dock with IK
                  'linearbot_produce_grades_1': 3,
                  # 02:25: office/classroom counter too crowded for the 12 cm gap; the bowl_02 pick knocked the cup to the floor (2x)
                  'linearbot_soup_station_0': 2, 'linearbot_soup_station_2': 3,
                  'linearbot_lunch_orders_1': 4,   # 02:25 office 3: bottle_02 at the counter corner lost before carry (3x)
                  'linearbot_return_batches_0': 2}   # 02:25 house 3: cabinet door stuck at -0.51 rad (2x) ->   # house 2: 2nd bowl stops on the cabinet edge (5x on r17-r20)   # house 4: released items did not stay in the baskets   # classroom 5 table spot (4.49, -14.24) missed IK by 1 cm, as Dinner Service 2
PINNED_ASSETS = {'franka_breakroom_cleanup_1': {'mug_01': 'molmo__Mug_2'},
                 # 13:30: two Cup_18 did not fit the orange basket (2nd cup: no clear placement); passes used Cup_6/Cup_3
                 'franka_supply_pickup_1': {'cup_01': 'molmo__Cup_3', 'cup_02': 'molmo__Cup_3'},
                 # 04:17: same 'No clear supported placement inside orange_basket' for the 2nd cup
                 'franka_supply_pickup_0': {'cup_01': 'molmo__Cup_3', 'cup_02': 'molmo__Cup_3'},
                 'franka_supply_pickup_2': {'cup_01': 'molmo__Cup_3', 'cup_02': 'molmo__Cup_3'},
                 # 04:37: Toy Storage 1 (Cup_27): same 2nd-cup basket fit. 04:50: pin only 1 (Toy Storage 2 fit two Cup_1, failed with Cup_3)
                 # 05:33: Cup_3 still had no basket placement (TS1) / failed support (TS2); Toy Storage 0 passed with two Cup_6
                 'franka_toy_storage_1': {'cup_01': 'molmo__Cup_6', 'cup_02': 'molmo__Cup_6'}, 'franka_toy_storage_2': {'cup_01': 'molmo__Cup_6', 'cup_02': 'molmo__Cup_6'},
                 # 13:35: Bowl_13 stayed on the basket rim at release twice; Bowl_27 passed 15 basket demos
                 'linearbot_cafeteria_sort_2': {'bowl_01': 'molmo__Bowl_27'},
                 'linearbot_cafeteria_cleanup_0': {'bowl_01': 'molmo__Bowl_27'},
                 'linearbot_cafeteria_sort_0': {'bowl_01': 'molmo__Bowl_27'},
                 'linearbot_game_pickup_0': {'bowl_01': 'molmo__Bowl_27'},
                 # 14:20: cup slips (Cup_5/Cup_6, then Cup_1); Cup_18 fails the 15 cm cup check; Cup_9 0 slips
                 'linearbot_game_reset_1': {'cup_01': 'molmo__Cup_6', 'cup_02': 'molmo__Cup_6'},   # Cup_9 never passed two cups in a basket
                 'linearbot_game_reset_2': {'cup_01': 'molmo__Cup_6', 'cup_02': 'molmo__Cup_6'},   # Cup_5 slipped; Cup_18 fails the pin fit check
                 'linearbot_studio_cleanup_1': {'cup_01': 'molmo__Cup_6', 'cup_02': 'molmo__Cup_6'},   # Cup_9: second cup knocked the first out; Cup_5 slipped   # cup slipped 3x
                 'linearbot_soup_station_0': {'cup_01': 'molmo__Cup_9'},
                 'linearbot_equipment_storage_0': {'cup_01': 'molmo__Cup_9'}}   # 12-14: Cup_5 dropped after the pick in office 3 (2/2 isolated)   # 0 slips / 3 passes (GlassCup011 fails the cup fit checks)   # Bowl_28 on the rim, 13:35


# 14:50: the meal box released 10 cm short of a basket at the back of the counter (Stove Cleanup 0, 4x in two
# layouts); the prompt does not say where the basket is, so this demo's basket starts on the table.
# 14:55: Team Colors 1 failed 4x in classroom 2 (2nd drink fell out of the basket, the arm then dragged the basket); office 2
# passed 12/12 LinearBot demos.
# 12-14 carry: lunch_station_0's cup landed in front of the classroom-5 toaster oven on both seeds (no grasp, 2x).
KIND_OVERRIDES = {'linearbot_lunch_station_0': 'house', 'franka_snack_order_2': 'house', 'linearbot_return_batches_0': 'office', 'linearbot_lunch_orders_1': 'classroom', 'linearbot_soup_station_0': 'house', 'linearbot_soup_station_2': 'house', 'franka_counter_cleanup_1': 'house', 'franka_color_match_2': 'house', 'franka_lunch_choice_0': 'house', 'franka_lunch_choice_2': 'house', 'linearbot_cooler_refill_2': 'office', 'linearbot_grocery_storage_1': 'classroom', 'linearbot_drink_round_2': 'classroom',
                  'linearbot_dish_return_0': 'office', 'linearbot_dinner_service_1': 'office', 'linearbot_cafeteria_cleanup_1': 'classroom',   # 01:30 house 2: fixed basket spot, no dock with IK (3x)
                  'linearbot_produce_grades_1': 'house',
                  'linearbot_cafeteria_sort_1': 'classroom',   # v2 22:00: office-2 lunch table, left IK unreachable at one fixed basket spot (3x)
                  'linearbot_studio_cleanup_1': 'house', 'linearbot_game_reset_2': 'house', 'linearbot_game_reset_1': 'house', 'linearbot_team_colors_1': 'office', 'linearbot_stove_cleanup_0': 'house'}   # stove 0: house 5 (Stove Cleanup 1 passed there); game resets: classroom/office counter basket gave no dock for the 3rd item
# 12-14 v2: keep the authored table-basket orientation (turned baskets missed release IK 4x in office 4).
KEEP_BASKET_ORIENTATION = {'linearbot_team_colors_1'}
BASKET_OVERRIDES = {}   # 15:00: stove_cleanup_0 table basket landed 35 cm deep (no IK); moved to office 2 instead


def config(task, k, index):
    program = destination_room(task, 'office')
    if program in THEME_KIND:
        # room-themed task: only layouts that have this room; three of the four room counts
        kind, rooms = THEME_KIND[program], THEME_ROOMS.get(f'{task.id}_{k}', 2 + (index + k) % 4)
    else:
        kind = KIND_OVERRIDES.get(f'{task.id}_{k}', ('house', 'office', 'classroom')[(index + k) % 3])
        rooms = ROOM_OVERRIDES.get(f'{task.id}_{k}', 2 + (3 * index + k) % 4)
        program = destination_room(task, kind)
    rng = random.Random(f'demo100:{task.id}:{k}')
    house = HOUSES[kind]/f'rooms_{rooms}' if kind == 'house' else V2/kind/f'rooms_{rooms}'/program
    names = json.loads((house/'accepted.json').read_text())['room_names']
    c = json.loads(TEMPLATE.read_text())
    base = json.loads((V4_TEMPLATES_DIR/f'{BASE[rooms]}.json').read_text())['scene']['base_layout']
    if f'{task.id}_{k}' in BASKET_OVERRIDES:
        task = copy.deepcopy(task)
        task.baskets = dict(task.baskets, **BASKET_OVERRIDES[f'{task.id}_{k}'])
    d = expand(task); d['task_id'] = task.id
    if f'{task.id}_{k}' in KEEP_BASKET_ORIENTATION:
        d['keep_basket_orientation'] = True
    counts = {}
    for o in d['objects'].values():
        counts[o['category']] = counts.get(o['category'], 0) + 1
    s = c['scene']
    s.update(seed=rng.randrange(2**31), people=None, object_counts=counts, base_layout=copy.deepcopy(base),
             fixed_house=str(house), start_room_index=rng.randrange(len(names)), start_pose_seed=rng.randrange(2**31),
             demo100=d, minimum_heating_seconds=max([v[1] for v in d['heat'].values()], default=None))
    # v3 2026-12-16 (user): no flat colour presets; every surface gets a real texture sampled per scene
    # (appearance.realistic_finish + house details), one floor and one wall finish per building.
    look = rng.randrange(2**31)
    if int(os.environ.get('LOOK_ROUND', '0')):
        # LOOK_ROUND=n: same tasks, objects and starts, but a fresh look (floor/wall/kitchen finishes, furniture
        # models) and fresh added furniture for every config
        look = random.Random(f"look:{task.id}:{k}:{os.environ['LOOK_ROUND']}").randrange(2**31)
    appearance = {k: v for k, v in s['appearance'].items() if k not in ('preset', 'object_rgb')}
    # task objects: approved realistic looks (appearance.realistic_objects, 2026-12-19), no flat object_rgb tint
    s['appearance'] = dict(appearance, realistic=look)
    s['ground_furniture'] = True
    s['furnish'] = look       # added real furniture for every layout type (houses, offices, classrooms)
    if kind != 'house':
        # v2: the open long side of the task table, saved by demo100_layouts_v2.py (chairs stand on the other side)
        s['outward'] = {'dining': json.loads((house/'base_layout.json').read_text())['dining_outward']}
    if kind != 'house':   # approved layouts already put the lunch room farthest from the kitchen (user, 2026-12-12)
        s['base_layout']['dining_policy'] = dict(minimum_distance_m=0.0, farthest=False)
    if 'mug' in counts and task.robot != 'linearbot':
        # cups and mugs must look different; LinearBot's pinch drops glass cups in transit (2026-12-12 survey)
        s['asset_categories'] = {'cup': 'glass_cup'}
    if f'{task.id}_{k}' in PINNED_ASSETS:
        s['asset_keys'] = dict(PINNED_ASSETS[f'{task.id}_{k}'])
    c.update(episode_id=f'{task.id}_{k}', task='demo100', procedure='as_listed', variant='sampled',
             goal_keys=list(GOAL_KEYS), requirements=['multi_object_transfer'], dataset_role='demo100',
             demo100=dict(robot=task.robot, family=task.family, name=task.name, layout_type=kind, rooms=rooms, demo=k,
                          task_room=program))
    c['instruction'] = room_prompt(task, kind)
    s['demo100']['prompt'] = c['instruction']
    c['sampling'] = dict(c['sampling'], protocol='demo100', fixed_house=str(house), scene_seed=s['seed'])
    c['dataset_sampling'] = dict(requested_room_count=rooms, start_room_index=s['start_room_index'])
    c['dataset_protocol'] = 'all_open_fixed_v4'   # keeps the v4 route/start resolution and all-open checks
    c['dataset_split'] = 'demo100'
    c.pop('mixed_scene_id', None)
    if task.robot == 'linearbot':
        c['setup_only'] = True
    c['scene_spec_sha256'] = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
    return c


def main():
    check()
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, task in enumerate(TASKS):
        for k in range(3):
            c = config(task, k, index)
            (out/f"{c['episode_id']}.json").write_text(json.dumps(c, indent=1))
            rows.append(dict(id=c['episode_id'], **c['demo100']))
    (out/'index.json').write_text(json.dumps(rows, indent=1))
    from collections import Counter
    print(len(rows), Counter((r['layout_type'], r['rooms']) for r in rows))


if __name__ == '__main__':
    main()
