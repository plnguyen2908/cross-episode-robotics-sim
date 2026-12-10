"""Franka Cartesian operational-space torque control; no cuRobo or scene oracle."""
import numpy as np
import mujoco
from cross_episode_sim.data.action_representations import rotvec


def rotation(vector):
    vector = np.asarray(vector, dtype=float)
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    skew = np.array([[0,-axis[2],axis[1]], [axis[2],0,-axis[0]], [-axis[1],axis[0],0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)


class FrankaOSC:
    def __init__(self, model, data, layout, kp=1600., kr=800., null_gain=40., control_dt=.02, null_posture='fixed'):
        if not np.isfinite(control_dt) or control_dt <= 0:
            raise ValueError('control_dt must be positive')
        self.control_dt = control_dt
        if null_posture not in ('fixed','current','payload'):raise ValueError('Unknown nullspace posture strategy')
        self.null_posture=null_posture
        self.model, self.data, self.layout = model, data, layout
        self.site = model.site('robot_0/gripper/grasp_site').id
        self.root = model.body('robot_0/fr3_link0').id
        self.dofs = np.array([model.jnt_dofadr[model.actuator_trnid[a,0]] for a in layout.arm_act])
        self.home = np.array([0., -.6, 0., -1.8, 0., 1.2, 0.])
        self.fixed_home=self.home.copy()
        self.payload_grasped=False
        self.gripper_bodies={i for i in range(model.nbody) if (model.body(i).name or '').startswith('robot_0/gripper/')}
        self.free_object_bodies=set()
        for i in range(1,model.nbody):
            if (model.body(i).name or '').startswith('robot_0/'):continue
            ancestor=i
            while ancestor:
                a=model.body_jntadr[ancestor];n=model.body_jntnum[ancestor]
                if any(model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE for j in range(a,a+n)):
                    self.free_object_bodies.add(i);break
                ancestor=int(model.body_parentid[ancestor])
        self.joint_ranges = model.jnt_range[[model.actuator_trnid[a,0] for a in layout.arm_act]].copy()
        self.kp = np.array([kp]*3 + [kr]*3)
        self.kd = 2*np.sqrt(self.kp)
        self.null_gain = null_gain
        self.torque_limits = np.array([87.,87.,87.,87.,12.,12.,12.])
        self.saturations = 0
        self.max_position_error = 0.
        self._mass = np.zeros((model.nv,model.nv))
        self._jp = np.zeros((3,model.nv)); self._jr = np.zeros((3,model.nv))
        for i,a in enumerate(layout.arm_act):
            if model.actuator_gear[a,0] != 1 or model.actuator_trntype[a] != 0:
                raise ValueError('Expected direct unit-gear arm joint actuator')
            # Replace only arm position servos with torque motors. Contacts remain.
            model.actuator_gainprm[a,:] = 0; model.actuator_gainprm[a,0] = 1
            model.actuator_biasprm[a,:] = 0
            model.actuator_ctrlrange[a] = [-self.torque_limits[i],self.torque_limits[i]]
            model.actuator_ctrllimited[a] = True
        self.position, self.orientation = self.pose()
        self.target_twist = np.zeros(6)
        self.segment_start = self.position.copy(), self.orientation.copy()
        self.segment_delta = np.zeros(6)
        self.segment_elapsed = self.control_dt
        self.interpolate = False

    def pose(self):
        r = self.data.xmat[self.root].reshape(3,3)
        return (r.T@(self.data.site_xpos[self.site]-self.data.xpos[self.root]),
                r.T@self.data.site_xmat[self.site].reshape(3,3))

    def set_delta(self, delta, reference='measured'):
        delta = np.asarray(delta,dtype=float)
        if delta.shape != (6,) or not np.isfinite(delta).all():
            raise ValueError('Expected finite 6D Cartesian delta')
        mode=getattr(self,'null_posture','fixed')
        if mode=='payload':
            lo,hi=self.layout.grip_range
            closed=(self.data.ctrl[self.layout.grip_act]-lo)/(hi-lo)>.5
            if not closed:self.payload_grasped=False
            elif not self.payload_grasped:
                for contact in self.data.contact:
                    a,b=self.model.geom_bodyid[[contact.geom1,contact.geom2]]
                    if contact.dist<=.002 and ((a in self.gripper_bodies and b in self.free_object_bodies) or
                                               (b in self.gripper_bodies and a in self.free_object_bodies)):
                        self.payload_grasped=True;break
            self.home=self.fixed_home.copy()
        if mode=='current' or (mode=='payload' and self.payload_grasped):
            self.home=self.data.qpos[self.layout.arm_qpos].copy()
        if reference == 'measured':
            p,r = self.pose()
        elif reference == 'previous_target':
            p,r = self.position,self.orientation
        else:
            raise ValueError(reference)
        self.target_twist = delta / self.control_dt if reference == 'previous_target' else np.zeros(6)
        self.segment_start = p.copy(), r.copy()
        self.segment_delta = delta.copy()
        self.segment_elapsed = 0.
        self.interpolate = reference == 'previous_target'
        self.position = p + delta[:3]
        self.orientation = rotation(delta[3:]) @ r

    def reference_pose(self):
        """Root-frame reference for the next physics step of this action."""
        # Target increments describe motion across one control interval, not an
        # instantaneous endpoint jump plus a full interval of feed-forward.
        fraction = min(1., (self.segment_elapsed + self.model.opt.timestep)/self.control_dt)
        if self.interpolate:
            p = self.segment_start[0] + fraction*self.segment_delta[:3]
            r = rotation(fraction*self.segment_delta[3:])@self.segment_start[1]
        else:
            p,r = self.position,self.orientation
        return p,r

    def update(self):
        m,d = self.model,self.data
        root_r = d.xmat[self.root].reshape(3,3)
        p,r = self.reference_pose()
        p_target = d.xpos[self.root] + root_r@p
        r_target = root_r@r
        error = np.r_[p_target-d.site_xpos[self.site],
                      rotvec(r_target@d.site_xmat[self.site].reshape(3,3).T)]
        self.max_position_error = max(self.max_position_error,float(np.linalg.norm(error[:3])))
        mujoco.mj_jacSite(m,d,self._jp,self._jr,self.site)
        J = np.vstack((self._jp[:,self.dofs],self._jr[:,self.dofs]))
        mujoco.mj_fullM(m,self._mass,d.qM)
        mass = self._mass[np.ix_(self.dofs,self.dofs)]
        inv_m_jt = np.linalg.solve(mass,J.T)
        lam = np.linalg.inv(J@inv_m_jt + 1e-3*np.eye(6))
        v = d.qvel[self.dofs]
        task_torque = J.T@lam@(self.kp*error+self.kd*(np.r_[root_r@self.target_twist[:3],root_r@self.target_twist[3:]]-J@v))
        projector = np.eye(7)-J.T@lam@inv_m_jt.T
        q = d.qpos[self.layout.arm_qpos]
        margin = .15
        repel = 80.*(np.maximum(self.joint_ranges[:,0]+margin-q,0)
                      - np.maximum(q-(self.joint_ranges[:,1]-margin),0))
        null = mass@(self.null_gain*(self.home-d.qpos[self.layout.arm_qpos])-2*np.sqrt(self.null_gain)*v + repel)
        # Saved model already supplies body gravity compensation. Do not double it.
        bias = d.qfrc_bias[self.dofs]-d.qfrc_gravcomp[self.dofs]
        torque = task_torque + projector@null + bias
        self.saturations += int(np.count_nonzero(np.abs(torque)>self.torque_limits))
        d.ctrl[self.layout.arm_act] = np.clip(torque,-self.torque_limits,self.torque_limits)
        self.segment_elapsed += m.opt.timestep
        if self.segment_elapsed >= self.control_dt - 1e-12:
            self.target_twist[:] = 0.
