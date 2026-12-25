"""Explicit in-memory stage handoffs for an active episode.

Legacy standalone tools can still read/write files. Nothing monkey-patches
NumPy, pathlib, or MuJoCo. Paths are logical artifact keys during an episode.
"""
from pathlib import Path
import numpy as np


def owner(path):
    from .episode import current_runtime
    runtime=current_runtime()
    if runtime is None or runtime.artifact_root is None:return None
    try:Path(path).resolve().relative_to(runtime.artifact_root)
    except (ValueError,TypeError):return None
    return runtime


def key(path):return str(Path(path).resolve())


def exists(path):
    runtime=owner(path)
    return (runtime is not None and key(path) in runtime.artifacts) or Path(path).exists()


def read_text(path,*args,**kwargs):
    runtime=owner(path)
    if runtime is not None and key(path) in runtime.artifacts:return runtime.artifacts[key(path)]
    return Path(path).read_text(*args,**kwargs)


def write_text(path,text,*args,**kwargs):
    runtime=owner(path)
    if runtime is None:return Path(path).write_text(text,*args,**kwargs)
    runtime.artifacts[key(path)]=text
    return len(text)


def load_array(path,*args,**kwargs):
    runtime=owner(path)
    if runtime is not None and key(path) in runtime.artifacts:
        value=runtime.artifacts[key(path)]
        return {k:v.copy() for k,v in value.items()} if isinstance(value,dict) else value.copy()
    return np.load(path,*args,**kwargs)


def save_array(path,array,*args,**kwargs):
    runtime=owner(path)
    if runtime is None:return np.save(path,array,*args,**kwargs)
    runtime.artifacts[key(path)]=np.array(array,copy=True)


def save_archive(path,*args,**kwargs):
    runtime=owner(path)
    if runtime is None:return np.savez_compressed(path,*args,**kwargs)
    runtime.artifacts[key(path)]={**{f'arr_{i}':np.array(v,copy=True) for i,v in enumerate(args)},**{k:np.array(v,copy=True) for k,v in kwargs.items()}}


def save_model(model,path,buffer=None):
    runtime=owner(path)
    if runtime is not None:
        runtime.artifacts[key(path)]='live episode model'
        return
    import mujoco
    if path is None:return mujoco.mj_saveModel(model,path,buffer)
    save_shared_model(model,path)


def save_shared_model(model,path):
    """Save a compiled model, sharing disk space with an identical earlier one.

    Stages launched separately each save the same 0.6-1.8 GB model. When this
    stage (<run>/<stage>/<folder>/model.mjb) or a neighbouring stage of the run
    already holds the same bytes, the new file is a hard link to it. Every path
    stays valid, also after other stages are deleted.
    """
    import mujoco,os
    path=Path(path);buffer=np.empty(mujoco.mj_sizeModel(model),np.uint8)
    mujoco.mj_saveModel(model,None,buffer)
    # Never write through an existing link: that would change the other stages.
    path.unlink(missing_ok=True)
    stage=path.absolute().parent.parent;found={}
    for other in [*stage.glob('*/model.mjb'),*stage.parent.glob('*/private_checkpoint/model.mjb'),
                  *stage.parent.glob('*/state_recording/model.mjb')]:
        try:info=other.stat()
        except OSError:continue
        if info.st_size==len(buffer):found[info.st_dev,info.st_ino]=(info.st_mtime,other)
    for _,other in sorted(found.values(),reverse=True)[:3]:
        try:
            if same_bytes(other,buffer):os.link(other,path);return
        except OSError:continue
    buffer.tofile(path)


def same_bytes(path,buffer,chunk=1<<26):
    with open(path,'rb') as file:
        for start in range(0,len(buffer),chunk):
            part=np.fromfile(file,np.uint8,chunk)
            if not np.array_equal(part,buffer[start:start+chunk]):return False
        return not file.read(1)


def save_image(image,path):
    if owner(path) is None:image.save(path)


def export_final_diagnostics(runtime):
    """After execution only: reports and M2T2 inputs needed for final videos.

    Checkpoints and navigation-map handoffs are never exported.
    """
    for name,value in runtime.artifacts.items():
        path=Path(name)
        if path.name not in {'report.json','chosen.json','input.npz'}:continue
        path.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(value,str):path.write_text(value)
        elif isinstance(value,dict):np.savez_compressed(path,**value)


def persist_under(runtime, roots, model=None, data=None, model_link=None):
    """Diagnostic only: write in-memory artifacts below `roots` to disk.

    Pipeline handoffs live in memory during a run, so a failed stage cannot be
    replayed afterwards. Arrays become .npy/.npz, text stays text, and a
    'live episode model' marker becomes the live model (with the live state
    next to it) when given. Never read back by the policy.
    """
    import mujoco
    roots=[str(Path(r).resolve()) for r in roots]
    written=0
    for path,value in list(getattr(runtime,'artifacts',{}).items()):
        if not any(path==r or path.startswith(r+'/') for r in roots):continue
        target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
        try:
            if isinstance(value,dict):np.savez_compressed(target if target.suffix=='.npz' else str(target)+'.npz',**value)
            elif isinstance(value,np.ndarray):np.save(target,value)
            elif value=='live episode model' and (model is not None or model_link is not None):
                # One model file per episode is already on disk for the state
                # recordings: link to it. Writing the 570 MB model once per
                # hand-off put 8-11 GB into every failed run and filled the
                # shared disk on 2026-11-18.
                if model_link is not None and Path(model_link).exists():
                    if not target.exists():
                        import os
                        os.link(model_link,target)
                elif model is not None:mujoco.mj_saveModel(model,str(target),None)
                else:continue
                if data is not None:
                    state=np.empty(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_INTEGRATION))
                    mujoco.mj_getState(model,data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
                    np.save(target.with_name('state_at_failure.npy'),state)
            elif isinstance(value,str):target.write_text(value)
            else:continue
            written+=1
        except (OSError,ValueError,TypeError):continue
    return written
