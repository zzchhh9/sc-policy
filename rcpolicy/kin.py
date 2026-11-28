from __future__ import annotations
import math
import os
import mujoco
import numpy as np
ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
BASE_Z = 0.187
TABLE_Z = -BASE_Z
MAX_STEP = 0.05
SAFE_J1 = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
SAFE_J3 = (math.radians(-160.0), math.radians(-30.0))
SAFE_PLANES = {'bottom': (2, -0.2, 1), 'left': (1, 0.45, -1), 'right': (1, -0.6, 1), 'back': (0, -0.5, 1), 'front': (0, 0.95, -1)}
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
JOINT_MARGIN = math.radians(3.0)
BOX_MARGIN = 0.02
FLANGE_STEP = float(os.environ.get('RC_FLANGE_STEP', '0.020'))
JOINT_LO = np.array([-2 * math.pi, -2 * math.pi, -2.792526803190927, -2 * math.pi, -2 * math.pi, -2 * math.pi])
JOINT_HI = -JOINT_LO
_PAD_CMD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_PAD_GAP = np.array([0.0, 0.0107, 0.0265, 0.0421, 0.0574, 0.0725, 0.1011, 0.1272])
_PAD_Z = np.array([0.1056, 0.1054, 0.1046, 0.1031, 0.101, 0.0983, 0.0911, 0.0817])
PAD_HALF_LEN = 0.0325
PAD_HALF_W = 0.0135

def pad_z_for_gap(gap: float) -> float:
    return float(np.interp(gap, _PAD_GAP, _PAD_Z))

def cmd_for_gap(gap: float) -> float:
    return float(np.clip(np.interp(gap, _PAD_GAP, _PAD_CMD), 0.0, 1.0))
FIXTURE_BOXES = (((-0.026, 0.125), (-0.115, 0.115), (0.0, 0.115)), ((-0.125, -0.026), (-0.115, 0.115), (0.0, 0.004)), ((-0.125, -0.121), (-0.115, 0.115), (0.0, 0.022)), ((-0.125, -0.026), (0.111, 0.115), (0.0, 0.022)), ((-0.125, -0.026), (-0.115, -0.111), (0.0, 0.022)))

def build_robot_model(scene: bool=True) -> mujoco.MjModel:
    try:
        from rc_engine.embodiment import robot_spec
    except ImportError:
        from .robot.embodiment import robot_spec
    spec = robot_spec()
    if scene:
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        table = spec.worldbody.add_body(name='scene_table', pos=[0.6, 0.0, TABLE_Z - 0.01])
        table.add_geom(name='scene_table', type=box, size=[1.2, 1.2, 0.01], contype=1, conaffinity=1, group=4)
        fx = spec.worldbody.add_body(name='scene_fixture', mocap=True, pos=[3.0, 0.0, TABLE_Z])
        for i, (bx, by, bz) in enumerate(FIXTURE_BOXES):
            c = [0.5 * (bx[0] + bx[1]), 0.5 * (by[0] + by[1]), 0.5 * (bz[0] + bz[1])]
            h = [0.5 * (bx[1] - bx[0]), 0.5 * (by[1] - by[0]), 0.5 * (bz[1] - bz[0])]
            fx.add_geom(name=f'scene_fixture_{i}', type=box, pos=c, size=h, contype=1, conaffinity=1, group=4, margin=0.004)
    return spec.compile()

def rot_err(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    Re = R_des @ R_cur.T
    c = (np.trace(Re) - 1.0) / 2.0
    ang = math.acos(max(-1.0, min(1.0, c)))
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    if ang < 1e-06:
        return 0.5 * v
    s = math.sin(ang)
    if s > 0.001:
        return v * (ang / (2.0 * s))
    w, vec = np.linalg.eigh(0.5 * (Re + Re.T))
    axis = vec[:, int(np.argmax(w))]
    if np.dot(axis, v) < 0:
        axis = -axis
    return axis * ang

def tool_frame(z_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    y = np.asarray(y_hint, float) - np.dot(y_hint, z) * z
    n = np.linalg.norm(y)
    if n < 1e-06:
        y = np.cross(z, [1.0, 0.0, 0.0])
        if np.linalg.norm(y) < 1e-06:
            y = np.cross(z, [0.0, 1.0, 0.0])
        n = np.linalg.norm(y)
    y = y / n
    x = np.cross(y, z)
    return np.column_stack([x, y, z])

class Kin:

    def __init__(self, model: mujoco.MjModel | None=None) -> None:
        self.m = model if model is not None else build_robot_model()
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.dadr = np.array([self.m.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.tip = self.m.site('gripperframe').id
        self._scene_body = {i for i in range(self.m.nbody) if (self.m.body(i).name or '').startswith('scene_')}
        self._pad_geoms = {i for i in range(self.m.ngeom) if 'pad' in (self.m.geom(i).name or '')}
        self._table_geom = self.m.geom('scene_table').id if 'scene_table' in [self.m.geom(i).name for i in range(self.m.ngeom)] else -1
        self._fixture_mocap = self.m.body('scene_fixture').mocapid[0] if any((self.m.body(i).name == 'scene_fixture' for i in range(self.m.nbody))) else -1
        self.cam = self.m.camera('wrist').id
        names = {self.m.body(i).name for i in range(self.m.nbody)}
        self._box_bodies = np.array([self.m.body(b).id for b in BOX_BODIES if b in names])
        self._flange = self.m.body('tool0').id if 'tool0' in names else self.m.body(BOX_BODIES[-2]).id
        self._base = self.m.body('base_link').id if 'base_link' in names else 0
        self._jp = np.zeros((3, self.m.nv))
        self._jr = np.zeros((3, self.m.nv))

    def _set(self, q: np.ndarray) -> None:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        return (self.d.site_xpos[self.tip].copy(), self.d.site_xmat[self.tip].reshape(3, 3).copy())

    def wrist_camera(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        mujoco.mj_camlight(self.m, self.d)
        return (self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy())

    def set_fixture(self, x: float, y: float, yaw: float) -> None:
        if self._fixture_mocap >= 0:
            self.d.mocap_pos[self._fixture_mocap] = [x, y, TABLE_Z]
            self.d.mocap_quat[self._fixture_mocap] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]

    def _contacts(self, q: np.ndarray) -> tuple[bool, bool]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        selfc = scenec = False
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = (self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2])
            s1, s2 = (b1 in self._scene_body, b2 in self._scene_body)
            if s1 and s2:
                continue
            if s1 or s2:
                g = c.geom2 if s1 else c.geom1
                other = c.geom1 if s1 else c.geom2
                if other == self._table_geom and g in self._pad_geoms:
                    continue
                scenec = True
            else:
                selfc = True
        return (selfc, scenec)

    def self_collision(self, q: np.ndarray) -> bool:
        return self._contacts(q)[0]

    def safety_violation(self, q: np.ndarray, margin_j: float=JOINT_MARGIN, margin_box: float=BOX_MARGIN) -> str | None:
        if not SAFE_J1[0] + margin_j <= q[0] <= SAFE_J1[1] - margin_j:
            return 'J1'
        if not SAFE_J3[0] + margin_j <= q[2] <= SAFE_J3[1] - margin_j:
            return 'J3'
        self._set(q)
        pts = self.d.xpos[self._box_bodies] - self.d.xpos[self._base]
        for name, (axis, bound, sign) in SAFE_PLANES.items():
            v = pts[:, axis]
            worst = float(v.min() if sign > 0 else v.max())
            if sign * (worst - bound) < margin_box:
                return name
        return None

    def flange(self, q: np.ndarray) -> np.ndarray:
        self._set(q)
        return self.d.xpos[self._flange] - self.d.xpos[self._base]

    def collides(self, q: np.ndarray) -> bool:
        if self.safety_violation(q) is not None:
            return True
        a, b = self._contacts(q)
        return a or b

    def held_hits(self, q: np.ndarray, pts_tool: list[np.ndarray], margin: float=0.012) -> bool:
        p, R = self.fk(q)
        fx = self.d.mocap_pos[self._fixture_mocap] if self._fixture_mocap >= 0 else None
        if fx is not None:
            qw = self.d.mocap_quat[self._fixture_mocap]
            yaw = 2.0 * math.atan2(qw[3], qw[0])
            c, s_ = (math.cos(yaw), math.sin(yaw))
        for v in pts_tool:
            w = R @ v + p
            if w[2] < TABLE_Z + 0.003:
                return True
            if fx is None:
                continue
            dx, dy = (w[0] - fx[0], w[1] - fx[1])
            lx, ly, lz = (c * dx + s_ * dy, -s_ * dx + c * dy, w[2] - TABLE_Z)
            for bx, by, bz in FIXTURE_BOXES:
                if bx[0] - margin <= lx <= bx[1] + margin and by[0] - margin <= ly <= by[1] + margin and (lz <= bz[1] + margin):
                    return True
        return False

    def path_collides(self, path: list[np.ndarray], every: int=2, held_pts: list[np.ndarray] | None=None) -> bool:
        if held_pts:
            for i in range(0, len(path), every):
                if self.held_hits(path[i], held_pts):
                    return True
        for i in range(0, len(path), every):
            if self.collides(path[i]):
                return True
        return bool(path) and self.collides(path[-1])

    def path_self_collision(self, path: list[np.ndarray], every: int=3) -> bool:
        for i in range(0, len(path), every):
            if self.self_collision(path[i]):
                return True
        return bool(path) and self.self_collision(path[-1])

    def body_pos(self, q: np.ndarray, names: tuple[str, ...]) -> dict[str, np.ndarray]:
        self._set(q)
        return {n: self.d.xpos[self.m.body(n).id].copy() for n in names}

    def body_z(self, q: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
        self._set(q)
        return {n: float(self.d.xpos[self.m.body(n).id][2]) for n in names}

    def ik(self, q0: np.ndarray, pos: np.ndarray, R: np.ndarray | None=None, *, iters: int=80, tol_p: float=0.0002, tol_r: float=0.002, damping: float=0.0001, w_rot: float=0.5) -> tuple[np.ndarray, bool]:
        q, ok = self._ik(q0, pos, R, iters=iters, tol_p=tol_p, tol_r=tol_r, damping=damping, w_rot=w_rot)
        if ok and self.safety_violation(q) is None:
            return (q, True)
        best = (np.inf, q)
        for dw in (math.pi / 2, -math.pi / 2, math.pi, -math.pi):
            seed = np.array(q0, float)
            seed[5] += dw
            qs, oks = self._ik(seed, pos, R, iters=iters, tol_p=tol_p, tol_r=tol_r, damping=damping, w_rot=w_rot)
            if oks and self.safety_violation(qs) is None:
                c = float(np.max(np.abs(qs - q0)))
                if c < best[0]:
                    best = (c, qs)
        if best[0] < np.inf:
            return (best[1], True)
        return (q, False)

    def _ik(self, q0: np.ndarray, pos: np.ndarray, R: np.ndarray | None=None, *, iters: int=80, tol_p: float=0.0002, tol_r: float=0.002, damping: float=0.0001, w_rot: float=0.5) -> tuple[np.ndarray, bool]:
        q = np.array(q0, dtype=float)
        best_q, best_e = (q.copy(), np.inf)
        for _ in range(iters):
            self._set(q)
            p = self.d.site_xpos[self.tip]
            Rc = self.d.site_xmat[self.tip].reshape(3, 3)
            ep = np.asarray(pos) - p
            er = rot_err(Rc, R) if R is not None else np.zeros(3)
            e_norm = np.linalg.norm(ep) + 0.05 * np.linalg.norm(er)
            if e_norm < best_e:
                best_e, best_q = (e_norm, q.copy())
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return (q, True)
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.tip)
            if R is not None:
                J = np.vstack([self._jp[:, self.dadr], w_rot * self._jr[:, self.dadr]])
                e = np.concatenate([ep, w_rot * er])
            else:
                J, e = (self._jp[:, self.dadr], ep)
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), e)
            n = np.max(np.abs(dq))
            if n > 0.4:
                dq *= 0.4 / n
            q = np.clip(q + dq, JOINT_LO, JOINT_HI)
        return (best_q, False)

    def tcp_speed_ok(self, path: list[np.ndarray], q_start: np.ndarray, limit: float=0.07) -> bool:
        prev, _ = self.fk(q_start)
        for q in path:
            p, _ = self.fk(q)
            if np.linalg.norm(p - prev) > limit:
                return False
            prev = p
        return True
