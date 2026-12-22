#!/usr/bin/env python3
"""Download and prepare the v4 test episodes for the household evaluation.

    .venv-sift/bin/python scripts/prepare_eval_data.py --root /path/to/data/v4
    # then: scripts/eval_households.py --dataset /path/to/data/v4 --split test ...

From the Hugging Face dataset plnguyen2908/cross-episodic-sim it downloads only
what the evaluation needs: the test_same_map / test_new_map episode shards
(~110 GB compressed), their manifests, and eval/eval_scene_assets.tar.zst
(40 MB: the 2,426 mesh/texture files the 300 test scenes reference). Shards are
unpacked into --root so that <root>/<split>/<manifest folder> resolves; videos
and rejected-trial folders are skipped (~not used by the evaluation). The saved
scene.xml files refer to assets by absolute paths on the machine that generated
them; those paths are rewritten to <root>/assets. A sample of scenes is then
compiled in MuJoCo as a check. Re-running skips finished steps.

--memory also downloads the memory of the memory setting (~15 GB of archives, ~21 GB
unpacked) into <root>/memory and <root>/fine_tuning (the history episodes' skill logs;
for the 70 tracked history episodes, their navigation streams and recorded wrist
RGB-D frames; no history simulator scenes): memory/{episode_memory.json,
index.json, FROZEN.json, README.md, lists/} as files and memory/archives/*.tar.zst
(checked against memory/archives/MANIFEST.json, then unpacked into <root>). It
recreates the memory/visual_tour_root links and checks that every file the memory
lists name is there. It never downloads the fine-tuning episode shards.
--revision selects the dataset revision (default main) for everything.

Baked visuals (2026-12-09): eval/baked_visuals.tar.zst (the Blender-bake cache for every v4 scene, ~130 MB) is
unpacked into <root>/baked_visuals, and <repo>/data/baked_visuals is linked to it when that path is free, so the
scene loader finds it by default (cross_episode_sim/visuals/baked.py; CES_BAKED_DIR overrides, CES_VISUALS=plain
turns the look off). --no-baked-visuals skips it.

Datagen (2026-12-21): --datagen installs what the realistic-look data generation reads by default:
datagen/datagen.tar.zst (~110 MB: approved task-object looks, office/classroom layouts, furniture prefab index,
the four v4 fine-tuning houses and config templates) into <root>/datagen, linked from <repo>/data/datagen
(CES_DATAGEN_DIR overrides), with ${TOKEN} paths localized for this machine; and datagen/baked_visuals_datagen.tar.zst
(the Blender light/AO bakes of those scenes) merged into <root>/baked_visuals. --datagen-only skips the test
episodes. Needs the robocasa, robosuite and MolmoSpaces installs of scripts/setup_eval_env.sh. The v8 LinearBot
model is fetched separately on first use (cross_episode_sim/robot/linearbot_assets.py).

Disk: ~110 GB of downloads (deleted after unpacking with --delete-shards) plus
~120-150 GB unpacked. Needs `zstd` and `tar` on PATH.
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = 'plnguyen2908/cross-episodic-sim'
SPLITS = ('test_same_map', 'test_new_map')
# Where the generating machine kept the assets -> folder inside the asset archive.
PATH_MAP = (('/home/leos/.cache/molmo-spaces-resources', 'assets/molmo-spaces-resources'),
            ('/home/leos/.cache/molmospaces/assets', 'assets/molmospaces-assets'),
            ('/nobackup/le/cross-episode-robotics-sim/external/robocasa', 'assets/robocasa'),
            ('/nobackup/le/cross-episode-robotics-sim/external/robosuite', 'assets/robosuite'),
            ('/nobackup/le/cross-episode-robotics-sim/runs/all_open_fixed_v4', '.'))
SKIP_IN_SHARDS = ('*.mp4', '*/rejected_trials/*', '*/rejected_trials')


def run(command):
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, check=True)


def download(root, splits, revision='main'):
    from huggingface_hub import snapshot_download
    patterns = ['eval/eval_scene_assets.tar.zst', 'eval/baked_visuals.tar.zst', 'episode_index.json',
                'dataset_config.json', 'all_open_fixed_v4.yaml']
    for split in splits:
        patterns += [f'{split}/manifest.json', f'{split}/objects.json', f'{split}/batches/*/batch_configs.json',
                     f'episodes/{split}/*.tar.zst']
    snapshot_download(REPO, repo_type='dataset', revision=revision, local_dir=str(root), allow_patterns=patterns, max_workers=8)


MEMORY_FILES = ['memory/episode_memory.json', 'memory/index.json', 'memory/FROZEN.json', 'memory/README.md',
                'memory/lists/*.json', 'memory/archives/*']
TOUR_LINKS = {'episodes': '../visual/episodes', 'merged': '../visual/merged_tour'}


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):h.update(block)
    return h.hexdigest()


def download_memory(root, revision='main'):
    """Small memory files and MANIFEST.json first, then only the archives not yet unpacked at their current sha256
    (an archive re-published on Hugging Face, e.g. the 2026-12-06 wrist memory, is fetched and unpacked again)."""
    from huggingface_hub import snapshot_download
    small = [x for x in MEMORY_FILES if x != 'memory/archives/*'] + ['memory/archives/MANIFEST.json']
    snapshot_download(REPO, repo_type='dataset', revision=revision, local_dir=str(root), allow_patterns=small, max_workers=8)
    archives = root / 'memory' / 'archives'
    manifest = json.loads((archives / 'MANIFEST.json').read_text())
    need = [f'memory/archives/{name}' for name, info in sorted(manifest.items()) if not unpacked(archives, name, info)]
    if need:
        snapshot_download(REPO, repo_type='dataset', revision=revision, local_dir=str(root), allow_patterns=need, max_workers=8)


def unpacked(archives, name, info):
    """True when this archive was unpacked at the sha256 MANIFEST.json lists now."""
    done = archives / (name + '.unpacked')
    return done.exists() and done.read_text().strip() == info['sha256']


def unpack_memory(root, delete_archives):
    archives = root / 'memory' / 'archives'
    manifest = json.loads((archives / 'MANIFEST.json').read_text())
    for name, info in sorted(manifest.items()):
        archive = archives / name;done = archives / (name + '.unpacked')
        if unpacked(archives, name, info):continue
        if not archive.exists():raise SystemExit(f'missing {archive}; re-run with --memory to download it')
        if archive.stat().st_size != info['bytes'] or sha256(archive) != info['sha256']:
            raise SystemExit(f'{archive}: size or sha256 differs from MANIFEST.json; delete it and re-run')
        run(['bash', '-c', f"zstd -dcf '{archive}' | tar -xf - -C '{root}'"])
        done.write_text(info['sha256'] + '\n')
        if delete_archives:archive.unlink()
    tour = root / 'memory' / 'visual_tour_root';tour.mkdir(exist_ok=True)
    for name, target in TOUR_LINKS.items():
        link = tour / name
        if link.is_symlink() and os.readlink(link) == target:continue
        if link.is_symlink() or link.exists():
            if not link.is_symlink():raise SystemExit(f'{link} exists and is not a link')
            link.unlink()
        link.symlink_to(target)


def check_memory(root):
    """Every file the memory metadata names is on disk (the history logs, maps, index, commands, streams, wrist frames)."""
    memory = root / 'memory';missing = []
    def need(path):
        if not Path(path).exists():missing.append(str(path))
    need(memory / 'text' / 'trees')
    ids = set()
    for path in sorted((memory / 'lists').glob('*.json')):
        for e in json.loads(path.read_text())['history_episodes']:
            ids.add(e['id']);need(root / e['skill_calls'])
            folder = root / (e.get('folder') or Path(e['skill_calls']).parent)
            need(folder / 'instruction.txt')
    for i in sorted(ids):need(memory / 'actions' / i / 'commands.npz')
    entries = json.loads((memory / 'episode_memory.json').read_text())['episodes'].values()
    houses = set()
    for e in entries:
        need(root / e['history']['list']);need(root / e['visual_memory']['map'] / 'graph.json')
        houses.add(e['house_id'][:12])
    for house in sorted(houses):need(memory / 'visual' / 'memory_index_dev2' / f'{house}.json')
    plan = memory / 'history_streams' / 'plan.json';need(plan)
    if plan.exists():
        for e in json.loads(plan.read_text())['episodes']:
            need(memory / 'history_streams' / 'streams' / e['id'] / 'sensors.h5')
            need(memory / 'history_streams' / 'episodes' / e['id'] / 'trajectory.npz')
            need(memory / 'wrist_memory' / f"{e['id']}.h5")
        need(memory / 'wrist_memory' / 'past_holds.json')
    print(f'memory check: {len(ids)} history episodes, {len(houses)} houses, {len(missing)} missing files', flush=True)
    for row in missing[:10]:print('   missing', row)
    if missing:raise SystemExit('memory check failed; re-run with --memory')


def unpack(root, splits, delete_shards):
    for split in splits:
        for shard in sorted((root / 'episodes' / split).glob('*.tar.zst')):
            done = shard.with_suffix('.unpacked')
            if done.exists():continue
            excludes = ' '.join(f"--exclude='{p}'" for p in SKIP_IN_SHARDS)
            run(['bash', '-c', f"zstd -dcf '{shard}' | tar -xf - -C '{root}' {excludes}"])
            done.write_text('ok\n')
            if delete_shards:shard.unlink()
    assets = root / 'eval' / 'eval_scene_assets.tar.zst'
    if not (root / 'assets' / 'MANIFEST.tsv').exists():
        run(['bash', '-c', f"zstd -dcf '{assets}' | tar -xf - -C '{root}'"])


def unpack_baked_visuals(root):
    """<root>/baked_visuals from eval/baked_visuals.tar.zst; link <repo>/data/baked_visuals to it when free."""
    archive = root / 'eval' / 'baked_visuals.tar.zst'; target = root / 'baked_visuals'
    if not archive.exists():
        print('no eval/baked_visuals.tar.zst: scenes render plain', flush=True); return
    done = archive.with_suffix('.unpacked')
    if not done.exists() or done.read_text().strip() != str(archive.stat().st_size):
        target.mkdir(exist_ok=True)
        run(['bash', '-c', f"zstd -dcf '{archive}' | tar -xf - -C '{target}'"])
        done.write_text(f'{archive.stat().st_size}\n')
    link_baked_visuals(target)


def link_baked_visuals(target):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cross_episode_sim.visuals.baked import cache_dir
    default = cache_dir()
    if os.environ.get('CES_BAKED_DIR'):
        print(f'baked visuals in {target}; CES_BAKED_DIR={default} is set, so that one is used', flush=True)
    elif not default.exists() and not default.is_symlink():
        default.parent.mkdir(parents=True, exist_ok=True); default.symlink_to(target.resolve())
        print(f'baked visuals: {default} -> {target}', flush=True)
    elif default.resolve() != target.resolve():
        print(f'baked visuals in {target}; {default} already exists and is used (set CES_BAKED_DIR to choose)', flush=True)


def download_datagen(root, revision='main'):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type='dataset', revision=revision, local_dir=str(root), max_workers=8,
                      allow_patterns=['datagen/datagen.tar.zst', 'datagen/baked_visuals_datagen.tar.zst'])


def install_datagen(root):
    """<root>/datagen from datagen/datagen.tar.zst, paths localized; its bakes merged into <root>/baked_visuals."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    archive = root / 'datagen' / 'datagen.tar.zst'; target = root / 'datagen' / 'datagen'
    done = archive.with_suffix('.unpacked')
    if not done.exists() or done.read_text().strip() != str(archive.stat().st_size):
        run(['bash', '-c', f"zstd -dcf '{archive}' | tar -xf - -C '{archive.parent}'"])
        done.write_text(f'{archive.stat().st_size}\n')
    from cross_episode_sim import paths
    default = paths.DATAGEN_DIR
    if os.environ.get('CES_DATAGEN_DIR'):
        print(f'datagen bundle in {target}; CES_DATAGEN_DIR={default} is set, so that one is used', flush=True)
    elif not default.exists() and not default.is_symlink():
        default.parent.mkdir(parents=True, exist_ok=True); default.symlink_to(target.resolve())
        print(f'datagen bundle: {default} -> {target}', flush=True)
    elif default.resolve() != target.resolve():
        print(f'datagen bundle in {target}; {default} already exists and is used (set CES_DATAGEN_DIR to choose)', flush=True)
    paths.DATAGEN_DIR = default.resolve()   # resolved at import, before the link existed
    # ${TOKEN} -> this machine's roots (paths.token_roots). Idempotent: localized files have no tokens left.
    roots = {token: str(path) for token, path in paths.token_roots().items()}
    roots['${CES_DATAGEN}'] = str(target.resolve())
    localized = 0
    for f in target.rglob('*'):
        if f.suffix in ('.xml', '.json', '.mtl', '.txt') and f.is_file():
            text = f.read_text()
            if '${' not in text:continue
            new = text
            for token, path in sorted(roots.items(), key=lambda item: -len(item[0])):new = new.replace(token, path)
            if new != text:
                f.write_text(new);localized += 1
    print(f'datagen bundle: localized {localized} files', flush=True)
    bakes = root / 'datagen' / 'baked_visuals_datagen.tar.zst'
    if bakes.exists():
        mark = bakes.with_suffix('.unpacked')
        if not mark.exists() or mark.read_text().strip() != str(bakes.stat().st_size):
            (root / 'baked_visuals').mkdir(exist_ok=True)
            run(['bash', '-c', f"zstd -dcf '{bakes}' | tar -xf - -C '{root / 'baked_visuals'}'"])
            mark.write_text(f'{bakes.stat().st_size}\n')
        link_baked_visuals(root / 'baked_visuals')


def check_datagen():
    """Every bundled fixed house passes ensure_house's check; one layout and one house scene compile."""
    import mujoco
    from cross_episode_sim import paths
    from cross_episode_sim.generation.fixed_houses import digest, portable_digest
    bad, scenes = [], []
    for acc in sorted(paths.DATAGEN_DIR.rglob('accepted.json')):
        ready = json.loads(acc.read_text())
        if 'file_sha256' not in ready:continue
        raw = all(digest(acc.parent / n) == h for n, h in ready['file_sha256'].items())
        moved = all(portable_digest(acc.parent / n) == h for n, h in ready.get('portable_sha256', {}).items())
        if not (raw or moved and 'portable_sha256' in ready):bad.append(str(acc.parent))
        if (acc.parent / 'static_native_scene.xml').exists():scenes.append(acc.parent / 'static_native_scene.xml')
    for scene in (scenes[0], scenes[-1]) if scenes else ():
        try:mujoco.MjModel.from_xml_path(str(scene))
        except Exception as exc:bad.append(f'{scene}: {str(exc)[:160]}')
    print(f'datagen check: {len(scenes)} fixed houses/layouts, {len(bad)} problems', flush=True)
    for row in bad[:10]:print('  ', row)
    if bad:raise SystemExit('datagen check failed')


def episodes(root, splits):
    for split in splits:
        manifest = json.loads((root / split / 'manifest.json').read_text())
        for row in manifest['episodes'] if isinstance(manifest, dict) else manifest:
            yield root / split / row['folder']


def relocate(root, splits):
    """Rewrite the generating machine's absolute paths in scene.xml / config.json."""
    rewritten = missing = 0
    for folder in episodes(root, splits):
        if not (folder / 'scene.xml').exists():
            missing += 1;continue
        for name in ('scene.xml', 'config.json'):
            path = folder / name
            if not path.exists():continue
            text = path.read_text()
            new = text
            for old, sub in PATH_MAP:new = new.replace(old, str((root / sub).resolve()))
            if new != text:
                path.write_text(new);rewritten += 1
    print(f'rewrote {rewritten} files; {missing} manifest episodes missing scene.xml', flush=True)
    if missing:raise SystemExit('Some episodes were not unpacked; re-run the script')


def check(root, splits, sample):
    """Compile a random sample of scenes; every referenced file must exist under root."""
    import mujoco
    folders = list(episodes(root, splits));random.seed(0)
    bad = []
    for folder in random.sample(folders, min(sample, len(folders))):
        text = (folder / 'scene.xml').read_text()
        stray = [f for f in re.findall(r'file="(/[^"]+)"', text) if not os.path.exists(f)]
        try:mujoco.MjModel.from_xml_path(str(folder / 'scene.xml'))
        except Exception as exc:bad.append((folder.name, str(exc)[:160]))
        if stray:bad.append((folder.name, f'{len(stray)} missing files, e.g. {stray[0]}'))
    print(f'compiled {min(sample, len(folders))} of {len(folders)} test scenes: {len(bad)} problems', flush=True)
    for row in bad[:10]:print('  ', *row)
    if bad:raise SystemExit('scene check failed')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='data folder (pass it to eval_households.py --dataset)')
    p.add_argument('--splits', default=','.join(SPLITS))
    p.add_argument('--delete-shards', action='store_true', help='delete each .tar.zst after unpacking it')
    p.add_argument('--check-sample', type=int, default=20, help='scenes to compile as a check (0 = none)')
    p.add_argument('--skip-download', action='store_true')
    p.add_argument('--memory', action='store_true', help='also download and unpack the memory (memory/ and the history logs)')
    p.add_argument('--memory-only', action='store_true', help='only the memory steps (the test splits are already prepared)')
    p.add_argument('--revision', default='main', help='Hugging Face dataset revision (branch, tag or commit; default main)')
    p.add_argument('--no-baked-visuals', action='store_true', help='do not install the Blender-bake cache')
    p.add_argument('--datagen', action='store_true', help='also install the realistic-look datagen bundle')
    p.add_argument('--datagen-only', action='store_true', help='only the datagen bundle (no test episodes)')
    a = p.parse_args()
    if not shutil.which('zstd'):sys.exit('zstd is required (e.g. conda install zstd, or apt install zstd)')
    root = a.root.resolve();root.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in a.splits.split(',') if s.strip()]
    if not a.memory_only and not a.datagen_only:
        if not a.skip_download:download(root, splits, a.revision)
        unpack(root, splits, a.delete_shards)
        relocate(root, splits)
        if not a.no_baked_visuals:unpack_baked_visuals(root)
        if a.check_sample:check(root, splits, a.check_sample)
    if a.memory or a.memory_only:
        if not a.skip_download:download_memory(root, a.revision)
        unpack_memory(root, a.delete_shards)
        check_memory(root)
    if a.datagen or a.datagen_only:
        if not a.skip_download:download_datagen(root, a.revision)
        install_datagen(root)
        check_datagen()
    print(f'ready: --dataset {root}' + (' (with memory)' if a.memory or a.memory_only else '')
          + (' (with datagen bundle)' if a.datagen or a.datagen_only else ''))


if __name__ == '__main__':
    main()
