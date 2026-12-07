"""Simulator adapters. Goal evidence stays on the evaluator side of the API."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from cross_episode_sim.skills.catalog import require_fixed_catalog

from .grounding import TargetRegistry, grounded_observation
from .kinematics import RobotKinematics, camera_calibration

ACTION_SPEC = dict(shape=[11], type='absolute_position_targets',
                   fields=['base_x_m', 'base_y_m', 'base_yaw_rad',
                           *[f'arm_joint_{i}_rad' for i in range(1, 8)], 'gripper_0_open_1_closed'],
                   control_dt_seconds=.04)


class TaskSession:
    """The registered TaskEnv tasks, with a shared world for all backends.

    Breakfast exposes the same public atomic interface as its demonstration.
    VLA/direct execution uses TaskEnv.step; it never invokes oracle skill motion.
    """
    supports_actions = True

    def __init__(self, task='breakfast', *, output_root='runs/evaluation_scenes', seed=17,
                 options=None, cameras=('robot_0/navigation_cam', 'robot_0/wrist_cam'), image_size=(224, 224), max_steps=25000, visual_grounding=False):
        from cross_episode_sim.env.task_env import TaskEnv
        if task not in ('breakfast', 'tidy_up'):
            raise ValueError('TaskSession supports breakfast and tidy_up; coffee needs an independent policy task adapter')
        self.env = TaskEnv(task, output_root=output_root, cameras=cameras, image_size=image_size, max_steps=max_steps)
        self.env.reset(seed=seed, options=options)
        c = self.env.controller
        self.kinematics = RobotKinematics(c.model, c.data, c.profile)
        self.interface = None
        if task == 'breakfast':
            from cross_episode_sim.skills.gather_interface import gather_skill_interface
            self.interface = gather_skill_interface(self.env.controller)
        if visual_grounding:
            self.grounding = TargetRegistry(c.model, c.manifest['bindings'])
        self.instruction = self.env.controller.manifest['instruction']

    def catalog(self):
        entries = [] if self.interface is None else self.interface.list_skills()
        require_fixed_catalog(entries)
        return self.grounding.catalog(entries) if hasattr(self, 'grounding') else entries

    def _resolve_skill(self, name, arguments):
        if hasattr(self, 'grounding'):
            return self.grounding.resolve(name, arguments, self.interface)
        self.interface.validate(name, arguments)
        return arguments

    def validate_skill(self, name, arguments):
        if self.interface is None:
            raise ValueError('This task has no registered skill catalog')
        self._resolve_skill(name, arguments)

    def oracle_skill(self, name, arguments):
        result = self.interface.execute_skill(name, self._resolve_skill(name, arguments))
        # The same environment event (human filling) is available in every mode.
        if result['success']:
            self.env.spec_.after_step(self.env.controller)
        return result

    def observe(self):
        raw = self.env._observation()
        c = self.env.controller
        views = grounded_observation(self.grounding, self.env.renderer, c, self.env.cameras,
                                     {name: raw[name] for name in self.env.cameras}) if hasattr(self, 'grounding') else dict(images={name: raw[name] for name in self.env.cameras})
        return dict(state=raw['state'], **views, sim_time=self.sim_time(),
                    calibration=camera_calibration(c.model, c.data, self.env.cameras, self.env.image_size))

    def verify_skill(self, name, arguments):
        arguments = self._resolve_skill(name, arguments)
        try:
            return bool(self.interface.bindings[name].skill.verify(**arguments))
        except (RuntimeError, ValueError):
            return False

    def robot_state(self):
        return self.env.state()

    def step(self, action):
        _, terminated, truncated, info = self.env.advance(action)
        return dict(terminated=bool(terminated), truncated=bool(truncated), failure=info.get('failure'))

    def score(self):
        return {key: bool(value) for key, value in self.env.spec_.goals(self.env.controller).items()}

    def sim_time(self):
        return float(self.env.controller.data.time)

    def action_spec(self):
        return dict(deepcopy(ACTION_SPEC), control_dt_seconds=self.env.control_dt)

    def close(self):
        self.env.close()


class ControllerSession:
    """Bind an already initialized task controller and its public skill interface.

    Works with coffee/current and fixture skill interfaces for oracle execution.
    Low-level execution is enabled only when an independent action adapter is
    explicitly provided. A demonstrator's phase flags are not a valid VLA scorer.
    """
    def __init__(self, controller, interface, verify_goal, *, cameras=('robot_0/navigation_cam', 'robot_0/wrist_cam'),
                 image_size=(224, 224), action_adapter=None, visual_grounding=False, any_vessel=False):
        import mujoco
        if any_vessel:
            if visual_grounding or action_adapter is not None:
                raise ValueError('Any-vessel oracle mode cannot be combined with ID grounding or low-level execution')
            from .any_vessel import AnyVesselInterface
            interface = AnyVesselInterface(controller, interface)
        self.any_vessel = any_vessel
        self._c, self.interface, self._goals = controller, interface, verify_goal
        self._actions = action_adapter
        self.supports_actions = action_adapter is not None
        from cross_episode_sim.robot.cameras import validate_onboard_cameras
        validate_onboard_cameras(cameras)
        self._cameras = cameras
        self._image_size = image_size
        self.kinematics = RobotKinematics(controller.model, controller.data, controller.profile)
        from cross_episode_sim.robot.cameras import set_onboard_near_clip
        set_onboard_near_clip(controller.model)  # wrist view must not see through the gripper housing
        self._renderer = mujoco.Renderer(controller.model, height=image_size[0], width=image_size[1]) if cameras else None
        if visual_grounding:
            self.grounding = TargetRegistry(controller.model, controller.manifest['bindings'])
        self.instruction = controller.manifest.get('instruction', '')
        if any_vessel:
            self.interface.visible_bodies = self._visible_pick_bodies

    def _visible_pick_bodies(self):
        from .visibility import visible_bodies
        bodies = set(self.interface.objects.records)
        return visible_bodies(self._c.model, self._renderer, self._c.data, self._cameras,
                              bodies, getattr(self._c, 'render_scene_option', None))

    def catalog(self):
        entries = require_fixed_catalog(self.interface.list_skills())
        return self.grounding.catalog(entries) if hasattr(self, 'grounding') else entries

    def _resolve_skill(self, name, arguments):
        if hasattr(self, 'grounding'):
            return self.grounding.resolve(name, arguments, self.interface)
        self.interface.validate(name, arguments)
        return arguments

    def validate_skill(self, name, arguments):
        self._resolve_skill(name, arguments)

    def oracle_skill(self, name, arguments):
        return self.interface.execute_skill(name, self._resolve_skill(name, arguments))

    def verify_skill(self, name, arguments):
        arguments = self._resolve_skill(name, arguments)
        try:
            return bool(self.interface.bindings[name].skill.verify(**arguments))
        except (RuntimeError, ValueError):
            return False

    def robot_state(self):
        c = self._c; p = c.profile; ns = p.namespace
        state = [float(c.data.joint(ns+n).qpos[0]) for n in (*p.base_joints, *p.arm_joints)]
        grip = (float(c.data.actuator(ns+p.gripper_actuator).ctrl[0])-p.gripper_open)/(p.gripper_close-p.gripper_open)
        return np.asarray([*state, grip], dtype=np.float32)

    def observe(self):
        c = self._c
        if hasattr(c, 'update_machine_visuals'):
            c.update_machine_visuals(float(c.data.time))
        images = {}
        for camera in self._cameras:
            self._renderer.update_scene(c.data, camera=camera,
                                        scene_option=getattr(c, 'render_scene_option', None))
            images[camera] = self._renderer.render().copy()
        views = grounded_observation(self.grounding, self._renderer, c, self._cameras, images) if self._renderer and hasattr(self, 'grounding') else dict(images=images)
        return dict(state=self.robot_state(), **views, sim_time=self.sim_time(),
                    calibration=camera_calibration(c.model, c.data, self._cameras, self._image_size))

    def step(self, action):
        if self._actions is None:
            raise RuntimeError('No independent low-level action adapter for this task')
        return self._actions.step(action)

    def score(self):
        return self._actions.score() if self._actions is not None else self._goals()

    def sim_time(self):
        return float(self._c.data.time)

    def action_spec(self):
        return deepcopy(ACTION_SPEC)

    def finalize_video(self, result, output):
        """Render this model's recorded trajectory only after goal scoring ends."""
        c = self._c
        if not hasattr(c, 'finish_run_outputs'):
            return dict(status='unsupported')
        c.report.update(evaluation_result=deepcopy(result),
                        composite_goal_evidence=result.get('goals', {}),
                        error=result.get('error') or result.get('termination'))
        c.args.video_speedup = 1
        c.trim_video_pauses = False
        try:
            c.finish_run_outputs(bool(result.get('success', False)))
        finally:
            # finish_run_outputs owns and closes these, including on render failure.
            for name in ('writer', 'head_writer', 'renderer'):
                setattr(c, name, None)
        status = c.report.get('video_status', 'unknown')
        info = dict(status=status, scope='model-executed accepted trajectory; rejected oracle trials remain separate',
                    report=str(c.output / 'report.json'), trace=str(c.output / 'trace.json'))
        if status == 'complete':
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            from cross_episode_sim.generation.library import _link_or_copy
            _link_or_copy(c.output / c.video_filename, output / 'rollout.mp4')
            info['path'] = 'rollout.mp4'
        return info

    def close(self):
        if self._renderer is not None:
            self._renderer.close(); self._renderer = None
        for name in ('writer', 'head_writer', 'renderer'):
            resource = getattr(self._c, name, None)
            if resource is not None:
                resource.close()
                setattr(self._c, name, None)
