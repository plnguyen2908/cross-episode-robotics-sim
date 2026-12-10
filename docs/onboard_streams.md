# Episode recordings without model.mjb (December 9, 2026)

User decision: an episode is its scene description plus what the robot recorded. Saved v4 episodes keep

- `scene.xml`, `task_manifest.json` (and the shared assets): the house, furniture, objects and every joint;
- `action_recording/actions.npz` (time, joints, commands every 2 ms) and `initial_state.npz`;
- the onboard camera streams, one file per stream, rendered from the recorded states with baked visuals
  (`scripts/rerender_onboard_videos.py`):

| file | content |
|---|---|
| `nav_rgb.mp4` | navigation (base mast) camera RGB, 640x480, 25 fps, H.264; frame i at t = i/25 s of `actions.npz` |
| `wrist_rgb.mp4` | wrist camera RGB, same timing |
| `nav_depth.mkv` | navigation metric depth, 640x480, **5 fps**, lossless FFV1 gray16, uint16 millimetres (0 = no return); depth frame j = RGB frame 5j |
| `wrist_depth.mkv` | wrist metric depth, same format |
| `onboard_streams.json` | frame counts (verified), timing, cameras, formats |

`composite.mp4` (2x2 grid), `head_camera.mp4` (wrist RGB) and both copies of the compiled scene
(`action_recording/model.mjb` and the folder's `model.mjb`, usually hard links, ~550 MB) were deleted after each episode's streams were written and their frame counts verified. The 2x2
panel is assembled on demand from the four files (`tasks/history_views.compose_panels`; the agent-policy
history tool `agent_policy/history.stream_panel` serves it). Read depth with
`scripts/rerender_onboard_videos.read_depth`.

## Loading without model.mjb

- **Recorded layout** (replay, re-render): `visuals/saved.saved_layout_model` compiles `scene.xml` keeping the
  joints the v4 datagen kept: the manifest's bound objects, `dynamic_fixtures` and room doors (checked: exactly
  the joints of `model.mjb` in all 850 episodes), so `actions.npz` and `initial_state.npz` index it directly.
  Rendered frames matched `model.mjb` renders on 50 episodes (depth identical, RGB within 1/255).
- **Evaluation** (`evaluation/articulated_scene.load_saved_scene`): the recorded layout at its initial state,
  then rebuilt with all fixture joints as before. The run-time robot settings the datagen controller applied
  (base servo gains x2, soft finger pads, 10 N grip range, noslip 5, headlight 0.5) come from
  `controller/runtime_settings.V4`. Checked on all 350 test/dev episodes: identical model and state, 500
  physics steps bit-identical to loading `model.mjb`.
- `model.mjb` is still used where present; `CES_SCENE_SOURCE=scene` ignores it, `=mjb` requires it.

## Datagen writes this format directly

The v4 generator is on main (merged 2026-12-09 from the user's uncommitted datagen work):
`scripts/generate_v4_all.sh` or `python -m cross_episode_sim.generation.fixed_layout_dataset_v4 --output DIR --split SPLIT`
(protocol `configs/dataset_protocols/all_open_fixed_v4.yaml`; set `CES_DATAGEN_GPUS`, `CES_BAKED_DIR`, `ROBOCASA_DIR`,
`MLSPACES_ASSETS_DIR`; python `/home/leos/.venvs/sim/bin/python`). Checked: a dev new-layout batch from main passed
set table 16/16 and groceries 16/16 + 20/20 with baked visuals, 5 mm wrist near clip and only the streams (~345 MB/episode).

`env/household.py` (composite datagen) writes no `composite.mp4`, `head_camera.mp4` or `model.mjb` any more.
After a successful episode it renders the four streams + `onboard_streams.json` from its own running model and
`action_recording/actions.npz` (`recording/onboard_streams.render_episode_streams`, the same writer the re-render
script uses); `report.json` names `nav_rgb.mp4` as the episode video. Failed attempts get no video.
`action_recording/layout.json` records the running model's joint and actuator order, sizes and the run-time
controller settings (base servo scale, soft finger pads, grip force, noslip, headlight), so
`visuals/saved.saved_layout_model` rebuilds exactly that model from `scene.xml` (it checks names and sizes and
raises on any difference). Episodes without `layout.json` (v4) use the v4 joint rule and `runtime_settings.V4`.
Resume and duration counting accept `nav_rgb.mp4` when `report.json` still names the deleted `composite.mp4`
(`recording/onboard_streams.episode_video`).

Checkouts older than this change need `model.mjb` and cannot load the v4 episodes; the loader was ported
(2026-12-09) to the eval trees `cross-episode-qwenmem-eval15` and `cross-episode-gptmem-eval9`.

## LinearBot house episodes

The LinearBot oracle pilots use the same recording and stream encoders. The native lift camera maps to
`nav`, and the two physical wrist cameras map to `left_wrist` and `right_wrist`. Each prefix has its own
`_rgb.mp4` and `_depth.mkv` with the timing above. See [the house datagen commands](../examples/linearbot/README.md#two-room-house-datagen).
The LinearBot asset and the episode's XML, door states, manifest and recorded layout suffice to rebuild
the simulation. Recordings sample every 2 ms, including between the robot's 50 Hz control updates.
