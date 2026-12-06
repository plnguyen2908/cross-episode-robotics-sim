"""RGB-only pointing proposals (fine-tuned Qwen3-VL by default, Molmo2); points never authorize robot motion."""
import json
import re
import time


def parse_points(text, width, height):
    """Molmo2 image points use integer coordinates normalized to 0..1000."""
    result=[]
    for group in re.findall(r'<points?\b[^>]*coords="([0-9\s.,;]+)"',text):
        for _,x,y in re.findall(r'(\d+)\s+(\d{3,4})\s+(\d{3,4})',group):
            x,y=int(x),int(y)
            if 0<=x<1000 and 0<=y<1000:result.append((x*width/1000,y*height/1000))
    return result


_ROUTES=set()


class MolmoPointer:
    """Pointing entry point. Default (POINTING_MODEL=qwen): the fine-tuned Qwen3-VL pointer (qwen_pointing.py, service
    kind qwen_point) for its trained vocabulary, Molmo2 for every other prompt. POINTING_MODEL=molmo: Molmo2 everywhere;
    qwen_all: every prompt to Qwen."""
    def __init__(self, model='allenai/Molmo2-4B', device='cuda:0'):
        import os
        from .rpc import configured_client
        self.mode=os.environ.get('POINTING_MODEL','qwen')
        if self.mode not in ('qwen','qwen_all','molmo'):raise ValueError(f'POINTING_MODEL must be qwen, qwen_all or molmo, not {self.mode!r}')
        self.qwen=None
        if self.mode!='molmo':
            self.qwen=configured_client('qwen_point')
            if self.qwen is None:
                raise RuntimeError('POINTING_MODEL=%s needs a qwen_point endpoint in SENSOR_MODEL_ENDPOINTS '
                                   '(scripts/serve_sensor_model.py --kind qwen_point); set POINTING_MODEL=molmo for Molmo2'%self.mode)
        self.remote=configured_client('molmo')
        if self.remote is not None:return
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(model,trust_remote_code=True)
        self.model=AutoModelForImageTextToText.from_pretrained(model,trust_remote_code=True,torch_dtype=torch.bfloat16).to(device).eval()

    def point(self,image,target):
        from .target_language import visual_target_text
        if getattr(self,'qwen',None) is not None:
            from .qwen_pointing import qwen_query
            label=qwen_query(target)
            if label is None and self.mode=='qwen_all':label=visual_target_text(target)
            if label is not None:
                import numpy as np
                key=(label,str(target)[:80])
                if key not in _ROUTES:_ROUTES.add(key);print(f'POINT_ROUTE qwen {label!r} <- {str(target)[:80]!r}',flush=True)
                return self.qwen.call(image=np.asarray(image),label=label)
            key=('molmo',str(target)[:80])
            if key not in _ROUTES:_ROUTES.add(key);print(f'POINT_ROUTE molmo <- {str(target)[:80]!r}',flush=True)
        target=visual_target_text(target)
        if self.remote is not None:
            import numpy as np
            return self.remote.call(image=np.asarray(image),target=target)
        messages=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=f'Point to the {target}.')])]
        inputs=self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
        inputs={k:v.to(self.model.device) for k,v in inputs.items()}
        self.torch.cuda.synchronize();start=time.monotonic()
        with self.torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=128,do_sample=False)
        self.torch.cuda.synchronize()
        raw=self.processor.tokenizer.decode(out[0,inputs['input_ids'].size(1):],skip_special_tokens=True)
        return dict(raw=raw,points=parse_points(raw,*image.size),wall_seconds=time.monotonic()-start)


class PointingSupervisor:
    """Fresh RGB pointing + instance masks + measured depth, with two-frame consent."""
    def __init__(self,pointer,segmenter,label,period=.8):
        from .visual_targets import VisualTargetMap
        self.pointer=pointer;self.segmenter=segmenter;self.label=label;self.period=period
        self.targets=VisualTargetMap();self.last=-float('inf');self.events=[]

    def refine_mask(self, camera, mask):
        return mask

    # A detection this close (m, horizontal) to where the robot itself put an
    # object of this description down is that same object, not another one.
    OWN_PLACEMENT_RADIUS=.20

    def drop_own_placements(self):
        """Forget targets at spots the runner says this robot placed this description (its own memory)."""
        import os,json
        import numpy as np
        try:spots=json.loads(os.environ.get('HOUSEHOLD_PLACED_EXCLUSIONS','{}')).get(self.label)
        except ValueError:spots=None
        if not spots:return []
        spots=np.asarray(spots,float)
        keep=[];dropped=[]
        for t in self.targets.targets:
            near=np.min(np.linalg.norm(spots[:,:2]-np.asarray(t.position)[:2],axis=1))<self.OWN_PLACEMENT_RADIUS
            (dropped if near else keep).append(t)
        if dropped:self.targets.targets[:]=keep
        return [t.position.tolist() for t in dropped]

    def verify_mask(self, camera, mask, tracking):
        """Optional category check of a pointed mask: None, or evidence with `accepted`."""
        return None

    def pointed_mask(self,camera,masks,u,v,tracking):
        """Smallest object-sized mask under the point, else an adjacent one that measured depth supports.

        A point on a small distant object can miss its mask by a few pixels and
        land on the surface behind it. That surface mask is not the object, so
        take the nearest object-sized mask within 1% of the image width that
        locates as this category. Without one, behavior is unchanged.
        """
        import numpy as np
        from ..sensors.onboard import without_robot_points
        from .visual_targets import Detection,locate_detection
        def located(mask):
            yy,xx=np.where(mask)
            box=(float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1))
            return locate_detection(camera,Detection(self.label,1.,box,mask=mask),tracking.T_map_base)
        def robot(point):
            # Calibrated robot volumes and encoders only: an arm link beside the point is not the object.
            T=tracking.T_map_base;return not len(without_robot_points((T[:3,:3].T@(point-T[:3,3]))[None],camera))
        sized=[m for m in masks if m.shape==camera.depth_m.shape and 30<=m.sum()<.15*m.size]
        choices=[m for m in sized if m[v,u]]
        mask=self.refine_mask(camera,min(choices,key=lambda m:m.sum())) if choices else None
        if mask is not None and located(mask) is not None:return mask
        radius=max(4,round(.01*camera.depth_m.shape[1]));near=[]
        for index,other in enumerate(sized):
            if other[v,u]:continue
            y0,x0=max(0,v-radius),max(0,u-radius)
            yy,xx=np.where(other[y0:v+radius+1,x0:u+radius+1])
            if not len(yy):continue
            distance=float(np.min(np.hypot(xx+x0-u,yy+y0-v)))
            if distance<=radius:near.append((distance,index,other))
        for _,_,other in sorted(near,key=lambda item:item[:2]):
            other=self.refine_mask(camera,other)
            if other is None:continue
            point=located(other)
            if point is not None and not robot(point):return other
        return mask

    def observe(self,packet,tracking):
        import numpy as np
        from PIL import Image
        from .visual_targets import Detection
        if not tracking.accepted or packet.timestamp-self.last<self.period:return
        self.last=packet.timestamp
        cameras=[packet.cameras['navigation']]
        if any(np.linalg.norm(t.position[:2]-tracking.T_map_base[:2,3])<1.1 for t in self.targets.targets):
            cameras.append(packet.cameras['wrist'])
        for camera in cameras:
            result=self.pointer.point(Image.fromarray(camera.rgb),self.label+'s')
            detections=[];handled=[];checked=[]
            if result['points']:
                _,masks=self.segmenter.segment(camera.rgb[:,:,::-1].copy())
                masks=[np.asarray(m,bool) for m in masks]
                for x,y in result['points']:
                    u,v=int(x),int(y)
                    mask=self.pointed_mask(camera,masks,u,v,tracking)
                    if mask is None:continue
                    if any(np.array_equal(mask,other) for other in handled):continue
                    handled.append(mask)
                    verdict=self.verify_mask(camera,mask,tracking)
                    if verdict is not None:
                        checked.append(dict(verdict,point=[float(x),float(y)]))
                        if not verdict['accepted']:continue
                    yy,xx=np.where(mask)
                    detections.append(Detection(self.label,1.,(float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1)),mask=mask))
            self.targets.update(camera,detections,tracking,packet.timestamp)
            ignored=self.drop_own_placements()
            self.events.append(dict(timestamp=packet.timestamp,camera=camera.frame_id,raw=result['raw'],wall_seconds=result['wall_seconds'],category_verification=result.get('category_verification',[])+checked,masks=len(detections),ignored_own_placements=ignored,targets=[dict(id=t.track_id,position=t.position.tolist(),last_seen=t.last_seen,observations=t.observations) for t in self.targets.targets]))


def point_cookware_on_burner(pointer, image, label):
    """Pointing for 'cookware on front left/right stove burner' that does not hinge on Molmo reading the burner row.
    2026-11-24 warm_two_pots_000033: from the pick stand the pot on the front-right burner looks like it sits on the far
    row; the full label found it in one render and nothing in another render 1 mm away. When the full label returns no
    point: point 'cookware'; one point is taken; several are told apart by the named side in the robot's view (the
    rightmost in the image for 'right', the leftmost for 'left'). Other labels: the plain pointer."""
    result = pointer.point(image, label)
    text = str(label).lower()
    if result.get('points') or not (text.startswith('cookware on') and 'stove burner' in text and ('left' in text or 'right' in text)):
        return result
    plain = pointer.point(image, 'cookware')
    points = [p for p in plain.get('points', []) if len(p) == 2]
    if not points:return result
    pick = max(points, key=lambda p: p[0]) if 'right' in text else min(points, key=lambda p: p[0])
    print('COOKWARE_BURNER_SIDE_FALLBACK', json.dumps(dict(label=label, candidates=len(points), chosen=[round(float(v), 1) for v in pick])), flush=True)
    return dict(plain, points=[pick], fallback='cookware by named side')
