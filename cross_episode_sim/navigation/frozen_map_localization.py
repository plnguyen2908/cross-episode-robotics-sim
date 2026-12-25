"""SE(2) depth scan registration against a frozen observed wall map.

Consumes calibrated depth and an estimated pose only. It never changes the map
or reads simulator state. It supplements the existing tracker during frozen-map
execution; full-pipeline physical validation is separate from pose diagnostics.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from .shaped_docking import rotation,wrap


class FrozenMapLocalizer:
    def __init__(self,grid,min_height=1.4,max_height=2.2):
        self.min_height=min_height;self.max_height=max_height
        ij=np.argwhere(grid.evidence>=2)
        z=grid.config.min_obstacle_height+(ij[:,2]+.5)*grid.config.height_resolution
        ij=ij[(z>=min_height)&(z<=max_height)]
        self.points=np.unique(np.c_[grid.origin[0]+(ij[:,1]+.5)*grid.config.resolution,
                                    grid.origin[1]+(ij[:,0]+.5)*grid.config.resolution],axis=0)
        self.tree=cKDTree(self.points)
        if len(self.points)<7:
            self.normals=np.empty((0,2));self.planar=np.empty(0,bool);return
        _,neighbors=self.tree.query(self.points,k=min(7,len(self.points)))
        patches=self.points[neighbors];centered=patches-patches.mean(axis=1,keepdims=True)
        values,vectors=np.linalg.eigh(np.einsum('nki,nkj->nij',centered,centered))
        self.normals=vectors[:,:,0];self.planar=values[:,0]<.15*np.maximum(values[:,1],1e-8)

    def depth_points(self,camera,stride=4):
        v,u=np.mgrid[0:camera.depth_m.shape[0]:stride,0:camera.depth_m.shape[1]:stride]
        z=camera.depth_m[::stride,::stride]
        valid=camera.valid_depth[::stride,::stride]&np.isfinite(z)&(z>.15)&(z<6.)
        if camera.robot_mask is not None:valid &= ~camera.robot_mask[::stride,::stride]
        z=z[valid];u=u[valid];v=v[valid];K=camera.K
        points=np.c_[(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z]
        T=camera.T_base_optical;points=points@T[:3,:3].T+T[:3,3]
        from cross_episode_sim.sensors.onboard import without_robot_points
        points=without_robot_points(points,camera)
        return points[(points[:,2]>=self.min_height)&(points[:,2]<=self.max_height),:2]

    def correct(self,camera,pose):
        started=time.perf_counter();source=self.depth_points(camera);initial=np.asarray(pose).copy();result=initial.copy()
        detail=dict(accepted=False,source_points=len(source),wall_seconds=0.)
        if len(source)<30 or len(self.points)<7:
            detail.update(reason='insufficient_observed_walls',wall_seconds=time.perf_counter()-started)
            return initial,detail
        for iteration in range(12):
            relative=source@rotation(result[2]).T;world=relative+result[:2]
            distance,indices=self.tree.query(world)
            keep=(distance<.4)&self.planar[indices]
            if keep.sum()<30:break
            n=self.normals[indices[keep]];residual=np.sum(n*(world[keep]-self.points[indices[keep]]),axis=1)
            weight=np.minimum(1.,.07/np.maximum(abs(residual),1e-8))
            J=np.c_[n,np.sum(n*np.c_[-relative[keep,1],relative[keep,0]],axis=1)]
            H=(J*weight[:,None]).T@J;gradient=J.T@(weight*residual)
            values,vectors=np.linalg.eigh(H)
            observable=values>max(.1,.02*values[-1])
            # Parallel walls constrain their normal and yaw, but not motion
            # along the wall. Do not let noisy voxel normals invent that shift.
            delta=-vectors[:,observable]@((vectors[:,observable].T@gradient)/(values[observable]+.1))
            delta[:2]*=min(1.,.08/max(np.linalg.norm(delta[:2]),1e-9));delta[2]=np.clip(delta[2],-.04,.04)
            result+=delta;result[2]=wrap(result[2])
            detail.update(iterations=iteration+1,inliers=int(keep.sum()),rmse=float(np.sqrt(np.mean(residual**2))),observable_dimensions=int(observable.sum()))
            if np.linalg.norm(delta)<1e-4:break
        correction=result-initial;correction[2]=wrap(correction[2])
        fraction=detail.get('inliers',0)/len(source)
        # A small residual from a tiny visible sliver is not a reliable map
        # match. Conversely, a well-supported correction can recover a larger
        # keyframe drift instead of rejecting it solely for exceeding 50 cm.
        limit=1.0 if fraction>=.6 and detail.get('rmse',1.)<.03 else .35
        accepted=bool(fraction>=.25 and detail.get('rmse',1.)<.06 and np.linalg.norm(correction[:2])<limit and abs(correction[2])<.25)
        detail.update(accepted=accepted,inlier_fraction=fraction,correction=correction.tolist(),wall_seconds=time.perf_counter()-started)
        return (result if accepted else initial),detail


class ObservedMapRelocalizer(FrozenMapLocalizer):
    """Repeated relocalization of a drifting transit pose on the frozen observed map (2026-12-24, soup-station t6).

    FrozenMapLocalizer never found a planar point on carried maps: their walls are several 5 cm cells thick, and seven
    neighbours of such a cell form a blob. Normals here come from a wider patch, association runs coarse to fine from
    several headings, and a result is used only when clearly more of the live depth lands on the map than before.
    Depth, the observed map and the estimated pose only; the map is never changed.
    """
    def __init__(self,points,min_height=.3,max_height=2.2,patch=.35):
        """points: Nx3 occupied cell centres in the map frame."""
        self.min_height=min_height;self.max_height=max_height
        points=np.asarray(points,float).reshape(-1,3);xy=points[(points[:,2]>=min_height)&(points[:,2]<=max_height),:2]
        self.points=xy[np.unique(np.round(xy/.03).astype(int),axis=0,return_index=True)[1]] if len(xy) else np.empty((0,2))
        self.tree=cKDTree(self.points) if len(self.points) else None
        self.normals=np.zeros((len(self.points),2));self.planar=np.zeros(len(self.points),bool)
        for i,near in enumerate(self.tree.query_ball_point(self.points,patch) if self.tree is not None else ()):
            if len(near)<8:continue
            c=self.points[near]-self.points[near].mean(0);v,e=np.linalg.eigh(c.T@c)
            self.normals[i]=e[:,0];self.planar[i]=v[0]<.3*v[1]

    def fit(self,source,pose,within=.08):
        return float((self.tree.query(source@rotation(pose[2]).T+pose[:2])[0]<within).mean())

    def solve(self,source,initial):
        x=np.asarray(initial,float).copy();dims=0
        for reach in (.6,)*8+(.35,)*8+(.15,)*10:
            rel=source@rotation(x[2]).T;w=rel+x[:2];dist,idx=self.tree.query(w,distance_upper_bound=reach)
            ok=np.isfinite(dist);ok[ok]&=self.planar[idx[ok]]
            if ok.sum()<30:return x,0
            n=self.normals[idx[ok]];r=np.sum(n*(w[ok]-self.points[idx[ok]]),axis=1)
            weight=1./(1.+(r/.08)**2)
            J=np.c_[n,np.sum(n*np.c_[-rel[ok,1],rel[ok,0]],axis=1)]
            values,vectors=np.linalg.eigh((J*weight[:,None]).T@J);seen=values>max(.1,.02*values[-1]);dims=int(seen.sum())
            # along a single wall the position stays as it was (no invented shift)
            step=-vectors[:,seen]@((vectors[:,seen].T@(J.T@(weight*r)))/values[seen])
            step[:2]*=min(1.,.15/max(np.linalg.norm(step[:2]),1e-9));step[2]=np.clip(step[2],-.08,.08)
            x+=step;x[2]=wrap(x[2])
            if reach<.2 and np.linalg.norm(step)<1e-4:break
        return x,dims

    def correct(self,camera,pose,min_fit=.7,min_gain=.03,max_shift=1.,max_turn=.3):
        return self.correct_points(self.depth_points(camera),pose,min_fit,min_gain,max_shift,max_turn)

    def correct_points(self,source,pose,min_fit=.7,min_gain=.03,max_shift=1.,max_turn=.3):
        started=time.perf_counter();initial=np.asarray(pose,float).copy()
        # one point per 5 cm: a close surface must not outvote the rest of the view
        source=source[np.unique(np.round(source/.05).astype(int),axis=0,return_index=True)[1]] if len(source) else source
        detail=dict(accepted=False,source_points=len(source))
        if len(source)<40 or len(self.points)<50:
            detail.update(reason='insufficient_observed_structure',wall_seconds=time.perf_counter()-started);return initial,detail
        before=self.fit(source,initial);best=None
        for turn in (0.,.12,-.12,.22,-.22):
            x,dims=self.solve(source,initial+np.array([0.,0.,turn]))
            if dims:
                f=self.fit(source,x)
                if best is None or f>best[0]+.01:best=(f,x,dims)
            if turn==0. and best is not None and best[0]>=.92:break
        if best is None:
            detail.update(reason='no_planar_structure',fit_before=before,wall_seconds=time.perf_counter()-started);return initial,detail
        after,x,dims=best;c=x-initial;c[2]=wrap(c[2])
        spread=lambda q:float(np.minimum(self.tree.query(source@rotation(q[2]).T+q[:2])[0],.1).mean())
        tighter=dims==3 and after>=max(.85,before-.005) and spread(x)<=.85*spread(initial)
        # one wall fixes fewer directions; the others are left as they were, so a clear gain there is still safe to take
        accepted=bool((dims>=2 or after>=before+.2) and after>=min_fit and (after>=before+min_gain or tighter) and np.linalg.norm(c[:2])<=max_shift and abs(c[2])<=max_turn)
        detail.update(accepted=accepted,inlier_fraction=after,fit_before=before,observable_dimensions=dims,correction=c.tolist(),wall_seconds=time.perf_counter()-started)
        return (x if accepted else initial),detail


def exploration_points(directory):
    """Occupied cell centres of the EXPLORATION map, in the frame restore_observed_map(directory) gives the next call.

    Points added by later drives are left out: they carry those drives' pose errors, and matching to them locked the
    error in (soup-station t8 started 0.42 m off with a perfect score on its own additions).
    """
    from pathlib import Path
    d=Path(directory);saved=d/'localization_points.npy'
    points=np.load(saved) if saved.exists() else np.load(d/'occupied_sources.npz')['vertices'].mean(axis=1)
    poses=np.load(d/'slam/estimated_base_poses.npy');inverse=np.linalg.inv(poses[np.isfinite(poses).all(axis=(1,2))][-1])
    return points@inverse[:3,:3].T+inverse[:3,3]


class MapCorrectedTracker:
    """An RGB-D tracker whose poses are re-aligned to the frozen observed map every `period` seconds (2026-12-24).

    odom = continuous tracker pose; alignment = odom frame -> map frame. The last `window` seconds of views, joined by the
    tracker's own motion, are matched together: one view of a single wall does not fix a pose.
    When the tracker loses tracking (blank walls while turning) it is restarted at the pose carried forward by the base
    motion recorded since the last frame, and must be confirmed by the map within `confirm` seconds; otherwise the loss
    is reported as before.
    """
    SETTINGS=('max_relocalization_offset','relocalization_offset_per_meter','bridge_yaw_from_command','bridge_translation_from_command')
    def __init__(self,mapper,points,factory,period=.5,window=3.,confirm=4.,good_fit=.7):
        self.mapper=mapper;self.factory=factory;self.localizer=ObservedMapRelocalizer(points)
        self.period=period;self.window=window;self.confirm=confirm;self.good_fit=good_fit
        self.alignment=np.eye(4);self.offset=np.eye(4);self.odom=np.eye(4);self.moved=np.eye(4)
        self.views=[];self.checked=None;self.unconfirmed_since=None;self.last_timestamp=None
        self.corrected=[];self.timestamps=[];self.events=[];self.path=0.;self.raw=None
    @staticmethod
    def se(x,y,a):
        T=np.eye(4);T[:2,:2]=rotation(a);T[:2,3]=x,y;return T
    @staticmethod
    def flat(T):return np.r_[T[:2,3],np.arctan2(T[1,0],T[0,0])]
    def record_control(self,forward,yaw,dt,lateral=0.):
        self.moved=self.moved@self.se(forward*dt,lateral*dt,yaw*dt);self.mapper.record_control(forward,yaw,dt,lateral)
    def update(self,camera,timestamp):
        from dataclasses import replace
        self.last_timestamp=timestamp;self.last_raw=self.raw;result=self.mapper.update(camera,timestamp)
        if not result.accepted:
            reason=result.status;fresh=self.factory()
            for k in self.SETTINGS:
                if hasattr(self.mapper,k):setattr(fresh,k,getattr(self.mapper,k))
            restarted=fresh.update(camera,timestamp)
            if self.unconfirmed_since is None:self.unconfirmed_since=timestamp
            expired=timestamp-self.unconfirmed_since>self.confirm
            self.events.append(dict(timestamp=float(timestamp),event='tracker_restarted' if restarted.accepted else 'tracker_restart_failed',reason=reason,expired=expired))
            if expired:return result   # self.moved keeps accumulating
            here=self.odom@self.moved
            if restarted.accepted:self.offset=here@np.linalg.inv(restarted.T_map_base);self.mapper=fresh;result=restarted
            # no visual features (blank wall): carry the pose on the recorded base motion; the depth is still matched to
            # the map below, and `confirm` seconds without a match end it
            else:result=replace(result,accepted=True,status='base motion only')
            self.raw=None
        elif self.last_raw is None and not self.timestamps:self.raw=here=self.offset@result.T_map_base
        else:
            # Distance from the issued base motion (wheel odometry stand-in, as for bridged steps), turning from the camera.
            # Beside a blank wall the camera tracker reads an in-place turn as up to 4 cm/s of sliding (truth and command: 0),
            # 10-20 cm in all, and the carry stopped as 'too close to a wall' (soup169replay4 t12). The map checks below
            # take out what the wheels get wrong. Recorded failing carries: worst error 49 -> 12 cm and 33 -> 15 cm
            # (10 cm with 5 % wheel error).
            self.raw=self.offset@result.T_map_base;step=self.flat(self.moved)
            if self.last_raw is not None:
                seen=self.flat(np.linalg.inv(self.last_raw)@self.raw)[2]
                if abs(seen-step[2])<.03:step[2]=seen
            here=self.odom@self.se(*step)
        step=self.flat(np.linalg.inv(self.odom)@here);self.path+=float(np.linalg.norm(step[:2])+.3*abs(step[2]))
        self.moved=np.eye(4);self.odom=here;T=self.alignment@self.odom
        if self.checked is None or timestamp-self.checked>=self.period-1e-6:
            self.checked=timestamp;points=self.localizer.depth_points(camera)
            self.views=[v for v in self.views if timestamp-v[0]<=self.window+1e-6]+[(timestamp,self.odom.copy(),points)]
            back=np.linalg.inv(self.odom);joined=[]
            for _,Q,q in self.views:
                R=back@Q;joined.append(q@R[:2,:2].T+R[:2,3])
            pose,detail=self.localizer.correct_points(np.concatenate(joined),self.flat(T))
            # A pose that matched the map a moment ago cannot be far off: bound a correction by the driving since the last
            # good match, and take no weak match (soup167chain1 t12: 68 -> 72 % of the depth on the map moved the pose 40 cm
            # and 15 deg, and the carry was lost). Not at the first check of a call or after a tracker restart.
            # 41 recorded drives: corrections that add > 10 cm error 20 -> 5, that remove > 10 cm 20 -> 13.
            if detail['accepted'] and len(self.views)>1 and self.unconfirmed_since is None:
                c=detail['correction']
                if detail['inlier_fraction']<.8 or np.hypot(c[0],c[1])>.08+.1*self.path or abs(c[2])>.05+.05*self.path:
                    detail.update(accepted=False,reason='beyond the drift since the last good match',driven=self.path)
            if detail.get('fit_before',0.)>=.9 or (detail['accepted'] and detail['inlier_fraction']>=.9):self.path=0.
            if detail['accepted']:
                T=self.se(*pose);self.alignment=T@np.linalg.inv(self.odom)
            if max(detail.get('fit_before',0.),detail.get('inlier_fraction',0.) if detail['accepted'] else 0.)>=self.good_fit:self.unconfirmed_since=None
            self.events.append(dict(timestamp=float(timestamp),event='map_check',views=len(self.views),**detail))
        if self.unconfirmed_since is not None and timestamp-self.unconfirmed_since>self.confirm:
            return replace(result,accepted=False,status='restarted tracker not confirmed by the map',T_map_base=None)
        self.corrected.append(T.copy());self.timestamps.append(timestamp)
        return replace(result,T_map_base=T)
    def save(self,directory):
        import json
        from pathlib import Path
        self.mapper.save(directory);out=Path(directory)
        np.save(out/'estimated_base_poses.npy',np.asarray(self.corrected));np.save(out/'estimated_timestamps.npy',np.asarray(self.timestamps))
        (out/'map_localization.json').write_text(json.dumps(self.events,default=float))
