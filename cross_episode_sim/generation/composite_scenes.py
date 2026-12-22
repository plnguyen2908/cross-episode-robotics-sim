"""Datagen-owned task scene specifications; policies never build environments."""
from cross_episode_sim.tasks.composites.execution import roles


def set_table(params):
    n = params['people']
    objects = {r: {'category': category, 'support': 'kitchen_counter'}
               for category in ('bowl', 'cup') for r in roles(category, n)}
    return {'objects': objects, 'fixtures': [],
        'regions': {'dining_table': [f'setting_{i+1:02d}_{c}'
            for i in range(n) for c in ('bowl', 'cup')]},
        'extra_objects': {'cup': 1, 'bowl': 1}}


def clear_and_store(params):
    return {'objects': {r: {'category': c, 'support': 'dining_table'}
        for c in ('bowl', 'cup') for r in roles(c, params['object_counts'][c])},
        'fixtures': ['kitchen_cabinet', 'cup_drawer'],
        'initial_fixture_states': {'kitchen_cabinet': 'closed', 'cup_drawer': 'closed'},
        'regions': {'kitchen_cabinet': ['interior'], 'cup_drawer': ['interior']}}


def prepare_meal(params):
    return {'objects': {
        'food_container_01': {'category': 'food_container', 'support': 'kitchen_counter'},
        'drink_bottle_01': {'category': 'drink_bottle', 'support': 'fridge'}},
        'fixtures': ['fridge', 'microwave', 'microwave_start', 'microwave_stop'],
        'initial_fixture_states': {'fridge': 'closed', 'microwave': 'closed_off'},
        'minimum_heating_seconds': params['minimum_heating_seconds']}


def sort_groceries(params):
    from .task_revisions import serves_dining
    revised = serves_dining(params)
    objects = {r: {'category': c, 'support': 'dining_table' if revised else 'kitchen_counter'}
               for c in ('drink_bottle', 'snack_box')
               for r in roles(c, params['object_counts'][c])}
    supports = params.get('basket_supports', {})
    if revised and any(s != 'kitchen_counter' for s in supports.values()):
        raise ValueError('Dining-to-kitchen groceries requires both baskets on the kitchen counter')
    if set(supports) - {'purple_basket', 'orange_basket'}:
        raise ValueError('Unknown basket in basket_supports')
    if any(s not in ('kitchen_counter', 'dining_table') for s in supports.values()):
        raise ValueError('basket_supports must use kitchen_counter or dining_table')
    models = params.get('snack_models')
    if models:
        from .household_props import SNACK_BAR_MODELS
        if set(models) - set(SNACK_BAR_MODELS):
            raise ValueError(f'snack_models must be among {SNACK_BAR_MODELS}')
        snacks = sorted(r for r, o in objects.items() if o['category'] == 'snack_box')
        for i, role in enumerate(snacks):
            objects[role]['snack_model'] = models[(params['seed'] + i) % len(models)]
    objects.update({f'{color}_basket': {'category': 'basket', 'color': color,
        'support': supports.get(f'{color}_basket', 'kitchen_counter')}
        for color in ('purple', 'orange')})
    return {'objects': objects, 'fixtures': [],
        'regions': {'purple_basket': ['interior'], 'orange_basket': ['interior']},
        'extra_objects': {'cup': 1}}


def warm_pots(params):
    from .task_revisions import serves_dining
    if params['object_counts']['pot'] != 2:
        raise ValueError('WarmTwoPots requires exactly two pots')
    return {'objects': {f'pot_{i:02d}': {'category': 'pot',
        'support': 'kitchen_counter'} for i in (1, 2)},
        'fixtures': ['burner_1', 'burner_2', 'burner_1_knob', 'burner_2_knob'],
        'reserve_dining_destinations': serves_dining(params),
        'initial_fixture_states': {'burner_1': 'off', 'burner_2': 'off'},
        'minimum_heating_seconds': params['minimum_heating_seconds']}


# v4 start-location rules (user decision, 2026-11-15). The location is chosen
# per object before objects are distributed. No cabinet starts.
START_LOCATION_RULES = {
    # Bowls fit neither the drawer nor a reachable fridge grasp (user, 2026-11-15): counter only.
    'set_table': {'cup': ('kitchen_counter', 'cup_drawer')},
    'prepare_and_serve_meal': {'food_container': ('kitchen_counter', 'fridge')},
    # Pots stay on the open counter (user, 2026-11-15: fridge pots were unreachable).
    'unpack_and_sort_groceries': {'drink_bottle': ('dining_table', 'fridge')},
}
CONTAINER_KIND = {'cup_drawer': 'drawer', 'fridge': 'door'}
MAX_PER_CONTAINER = 2
# Wide objects: two side by side on a fridge shelf leave no reachable grasp
# (both pots and two bowls failed pregrasp IK on 2026-11-15).
MAX_PER_CATEGORY_IN = {('fridge', 'bowl'): 1}
# Start-rule revision 2 (user, 2026-11-16): at most one cup starts in the drawer.
# Two cups sit side by side and the far one cannot be lifted clear of the drawer
# front within arm reach. Configs without start_rules_rev keep revision 1.
REV2_CAPS = {('cup_drawer', 'cup'): 1}


def start_locations(task, params, objects):
    """Return {role: support} for objects governed by the v4 rules."""
    if params.get('start_location_policy') != 'v4':
        return {}
    import random
    rules = START_LOCATION_RULES.get(task, {})
    rng = random.Random(f"start-locations:{task}:{params['seed']}")
    chosen = {}
    # Objects that always start in a container (the meal's drink) count too.
    used = {}
    for o in objects.values():
        if o['support'] in CONTAINER_KIND and not rules.get(o['category']):
            used[o['support']] = used.get(o['support'], 0) + 1
    for role in sorted(objects):
        options = rules.get(objects[role]['category'])
        if not options:
            continue
        category = objects[role]['category']
        support = rng.choice(options)
        same = sum(1 for r, s in chosen.items() if s == support and objects[r]['category'] == category)
        caps = {**MAX_PER_CATEGORY_IN, **(REV2_CAPS if params.get('start_rules_rev', 1) >= 2 else {})}
        if support in CONTAINER_KIND and (used.get(support, 0) >= MAX_PER_CONTAINER or
                                          same >= caps.get((support, category), MAX_PER_CONTAINER)):
            support = options[0]
        if support in CONTAINER_KIND:
            used[support] = used.get(support, 0) + 1
        chosen[role] = support
    return chosen


def apply_start_locations(task, params, spec):
    chosen = start_locations(task, params, spec['objects'])
    if not chosen:
        return spec
    for role, support in chosen.items():
        spec['objects'][role]['support'] = support
        if support in CONTAINER_KIND:
            spec.setdefault('fixtures', [])
            if support not in spec['fixtures']:
                spec['fixtures'].append(support)
            spec.setdefault('initial_fixture_states', {}).setdefault(support, 'closed')
    spec['start_locations'] = chosen
    return spec


def demo100(params):
    from .demo100_tasks import scene_specification as spec
    return spec(params)


SPECIFICATIONS = {
    'demo100': demo100,
    'set_table': set_table, 'clear_and_store': clear_and_store,
    'prepare_and_serve_meal': prepare_meal,
    'unpack_and_sort_groceries': sort_groceries, 'warm_two_pots': warm_pots,
}


def scene_specification(config):
    from copy import deepcopy
    if config['task'] in ('warm_two_pots', 'prepare_and_serve_meal'):
        import math
        duration = config['scene'].get('minimum_heating_seconds')
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 600:
            raise ValueError('minimum_heating_seconds must be finite and in (0, 600]')
    params = deepcopy(config['scene'])
    return apply_start_locations(config['task'], params, SPECIFICATIONS[config['task']](params))
