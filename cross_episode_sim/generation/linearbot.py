"""Generate physical, hand-specific LinearBot demonstrations in the station lab."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cross_episode_sim.linearbot.families import FAMILIES, make_episode


def generate(family, seed, output, robot_dir, video=False, quantity=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    from cross_episode_sim.linearbot.execution import StationSkills

    episode = make_episode(family, seed, quantity)
    destination = Path(output) / family / f"seed_{seed:06d}"
    destination.mkdir(parents=True, exist_ok=False)
    spec = asdict(episode)
    (destination / "episode.json").write_text(json.dumps(spec, indent=2) + "\n")
    report = {"embodiment": "LinearBot", "family": family, "seed": seed, "success": False}
    try:
        sim = StationSkills(episode, robot_dir, scene_path=destination / "scene.xml")
        if sim.reference is not None:
            np.save(destination / "reference_qpos.npy", sim.reference)
            sim.save_reference_views(destination)
        try:
            steps = sim.plan()
            (destination / "composite_plan.json").write_text(json.dumps(steps, indent=2) + "\n")
            sim.execute(steps)
        finally:
            report.update(
                checks=sim.checks(),
                skills=sim.events,
                operations=sim.report.get("skill_execution", []),
                simulated_seconds=round(sim.d.time, 3),
                readiness_seconds=sim.waits,
                initial_counts=sim.initial_counts,
                final_counts=sim.counts(),
                heated_seconds=round(sim.heated_seconds, 3),
            )
            np.savez_compressed(
                destination / "episode.npz",
                initial_qpos=sim.initial_qpos,
                qpos=sim.frames,
                action=sim.actions,
                hz=50,
                step_end_seconds=np.arange(1, len(sim.frames) + 1) / 50,
            )
        report["success"] = all(report["checks"].values())
        if video and report["success"]:
            sim.video(destination)
            report["video"] = "nav_rgb.mp4"
    except (ValueError, RuntimeError, OSError) as error:
        report["error"] = str(error)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{destination} success={report['success']} {report.get('error', '')}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=(*FAMILIES, "all"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1, help="Number of consecutive seeds per family")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-dir", default=os.getenv("CES_LINEARBOT_DIR"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--quantity", type=int, choices=(1, 2), help="Per-desk delivery or stock target")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("Supply at least one episode")
    if not args.robot_dir:
        # CES_LINEARBOT_DIR, else the pinned v8 model from Hugging Face (robot/linearbot_assets.py)
        from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
        args.robot_dir = linearbot_asset_dir()
    if args.quantity and args.family not in ("restocking", "distribution"):
        parser.error("--quantity applies to distribution and restocking")
    failures = 0
    for family in FAMILIES if args.family == "all" else (args.family,):
        for seed in range(args.seed, args.seed + args.episodes):
            result = generate(family, seed, args.output, args.robot_dir, args.video, args.quantity)
            failures += int(not result["success"])
    raise SystemExit(int(failures > 0))


if __name__ == "__main__":
    main()
