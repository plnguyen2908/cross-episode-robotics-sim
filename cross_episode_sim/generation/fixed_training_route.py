"""Resolve optional oracle demonstration routes; never prescribe evaluation routes."""
import json
from pathlib import Path


def resolve_training_route(config, manifest, output):
    from .base_layout import paths_between
    from .composite_scenes import scene_specification
    graph = manifest['room_graph']
    paths = sorted(paths_between(graph['connections'], 'kitchen', 'dining'), key=lambda p: (len(p), p))
    requested = config.get('execution_variation', {}).get('detour_requested', False)
    enabled = config.get('dataset_split') == 'fine_tuning' and requested and len(paths) > 1
    route = paths[1] if enabled else []
    specification = scene_specification(config)
    support_rooms = {'kitchen_counter': 'kitchen', 'dining_table': 'dining'}
    support_rooms.update({name: 'kitchen' for name in specification.get('fixtures', [])})
    for name, item in specification['objects'].items():
        if item['category'] == 'basket':
            support_rooms[name] = support_rooms[item['support']]
    object_rooms = {name: support_rooms[item['support']] for name, item in specification['objects'].items()}
    result = dict(training_route_rooms=route, semantic_support_rooms=support_rooms,
                  semantic_object_rooms=object_rooms,
                  initial_robot_room=graph['rooms'][config['scene']['start_room_index']]['name'])
    audit = dict(requested=requested, applied=bool(enabled), rooms=route,
                 reason='alternate_open_path' if enabled else
                        'model_selects_route' if config['dataset_split'] != 'fine_tuning' else
                        'no_alternate_room_path' if requested else 'direct_demonstration')
    (Path(output)/'route_variation.json').write_text(json.dumps(audit, indent=2))
    return result
