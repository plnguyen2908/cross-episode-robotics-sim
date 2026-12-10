from .base import HouseholdCompositeTask
from .execution import call, fixture, transfer
from .room_route import route_plan


class WarmTwoPots(HouseholdCompositeTask):
    task_name = 'warm_two_pots'
    procedures = ('start_first_before_placing_second', 'place_both_then_start')


    def make_prompt(self):
        from cross_episode_sim.generation.task_revisions import serves_dining
        if serves_dining(self.params):
            return (f"Heat both cookware items on separate switched-on stove burners for at least "
                    f"{self.params['minimum_heating_seconds']:g} seconds each. Turn both burners off, "
                    'then bring both heated items to the dining table. Do not add other items to the '
                    'dining table. Finish with an empty gripper.')
        return (f"Keep the two cookware items on separate switched-on burners for at least {self.params['minimum_heating_seconds']:g} seconds. Finish with "
                'both burners off and both items remaining on the stove. Finish with an empty gripper.')

    def make_plan(self):
        place = [transfer(f'pot_{i:02d}', f'burner_{i}') for i in (1, 2)]
        start = [fixture('rotate_knob', f'burner_{i}_knob', state='on') for i in (1, 2)]
        plan = (place[0] + start[0] + place[1] + start[1]
                if self.procedure == 'start_first_before_placing_second'
                else place[0] + place[1] + start[0] + start[1])
        plan += [call('wait', duration_seconds=self.params['minimum_heating_seconds'])]
        for i in (1, 2):
            plan += fixture('rotate_knob', f'burner_{i}_knob', state='off')
        from cross_episode_sim.generation.task_revisions import serves_dining
        if serves_dining(self.params):
            for i in (1, 2):
                plan += transfer(f'pot_{i:02d}', 'dining_table')
        return route_plan(self.config, self.planned(plan))
