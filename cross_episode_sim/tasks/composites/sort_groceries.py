from .base import HouseholdCompositeTask
from .execution import roles, transfer
from .room_route import route_plan


class UnpackAndSortGroceries(HouseholdCompositeTask):
    task_name = 'unpack_and_sort_groceries'
    procedures = ('drinks_first', 'snacks_first')

    def make_prompt(self):
        from cross_episode_sim.generation.task_revisions import serves_dining
        in_fridge = sum(s == 'fridge' for s in self.container_sources().values())
        # v4 names the snack by what it looks like: the authored orange box prop
        # (user, 2026-11-16: "rewrite the prompt as cube or small box").
        label = self.params.get('snack_label')
        if serves_dining(self.params) and label:
            drinks = self.params['object_counts']['drink_bottle']
            where = ('the fridge' if in_fridge == drinks else
                     'the dining table and the fridge' if in_fridge else 'the dining table')
            return (f'Bring all packaged drinks from {where} and all {label} from the dining table '
                    'to the kitchen. Put the drinks in the purple basket on the kitchen counter and the '
                    f'{label} in the orange basket on the kitchen counter. Leave both baskets in the kitchen. '
                    'Do not put other items in either basket. Finish with an empty gripper.')
        if serves_dining(self.params) and in_fridge:
            drinks = self.params['object_counts']['drink_bottle']
            where = 'the fridge' if in_fridge == drinks else 'the dining table and the fridge'
            return (f'Bring all packaged drinks from {where} and all packaged snacks from the dining table '
                    'to the kitchen. Put the drinks in the purple basket on the kitchen counter and the '
                    'snacks in the orange basket on the kitchen counter. Leave both baskets in the kitchen. '
                    'Do not put other items in either basket. Finish with an empty gripper.')
        if serves_dining(self.params):
            return ('Bring all packaged drinks and packaged snacks from the dining table to the kitchen. '
                    'Put the drinks in the purple basket on the kitchen counter and the snacks in the '
                    'orange basket on the kitchen counter. Leave both baskets in the kitchen. '
                    'Do not put other items in either basket. Finish with an empty gripper.')
        return ('Put all packaged drinks in the purple basket and all packaged snacks '
                'in the orange basket. Do not put other items in either basket. '
                'Finish with an empty gripper.')

    def make_plan(self):
        groups = [('drink_bottle', 'purple_basket'), ('snack_box', 'orange_basket')]
        if self.procedure == 'snacks_first':
            groups.reverse()
        plan = [step for category, basket in groups
                for role in roles(category, self.params['object_counts'][category])
                for step in transfer(role, basket, 'interior')]
        return route_plan(self.config, self.planned(plan))
