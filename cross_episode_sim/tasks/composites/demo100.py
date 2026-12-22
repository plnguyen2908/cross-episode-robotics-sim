from .base import HouseholdCompositeTask
from .room_route import route_plan


class Demo100(HouseholdCompositeTask):
    """Generic demo100 task (generation/demo100_tasks.py): the plan comes from the spec in config scene.demo100."""
    task_name = 'demo100'
    procedures = ('as_listed',)

    def container_sources(self):
        return {}   # open/close steps are already in the spec plan

    def make_prompt(self):
        from cross_episode_sim.generation.demo100_tasks import prompt
        return prompt(self.params)

    def make_plan(self):
        from cross_episode_sim.generation.demo100_tasks import make_plan
        return route_plan(self.config, make_plan(self.params['demo100']))
