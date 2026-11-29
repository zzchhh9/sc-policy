from __future__ import annotations
import math
import os
from dataclasses import dataclass, field
import numpy as np
from .executor import Call, Fine, Grip, Path, ResetOffset, Servo, Settle, Wait
from .kin import PAD_HALF_LEN, PAD_HALF_W, TABLE_Z, Kin, cmd_for_gap, pad_z_for_gap, tool_frame
from .motion import cart_path, joint_path
from .world import PartState, SeatState
DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])
FIXTURE_TOP = TABLE_Z + 0.115
CLEAR = 0.04
PRE = 0.06
PINCH_Y_BIAS = 0.0007
PINCH_Z_BIAS = 0.0012
MISS_GRIP = 0.09
LOOSE_GAP = float(os.environ.get('RC_LOOSE_GAP', '0.002'))
LOOSE_MAX_D = float(os.environ.get('RC_LOOSE_MAX_D', '0.0165'))
PRECISE_MAX_D = float(os.environ.get('RC_PRECISE_MAX_D', '0.0165'))
LOOSE_WAIT = int(os.environ.get('RC_LOOSE_WAIT', '3'))
RECOVER = os.environ.get('RC_RECOVER', 'hidden')
RECOVER_ROUNDS = 2
RECOVER_WAIT = 24
RECOVER_LAST_STEP = 950
MOUTH_OFF = 0.0025
PRECISE_WASHER = os.environ.get('RC_PRECISE_WASHER', '0') == '1'
PRECISE = os.environ.get('RC_PRECISE', '1') != '0'
WASHER_SETTLE = os.environ.get('RC_WASHER_SETTLE', '1') != '0'
CENTRE = os.environ.get('RC_CENTRE', '0') != '0'
CENTRE_MIN_D = float(os.environ.get('RC_CENTRE_MIN_D', '0.0165'))
CENTRE_SQUEEZE = float(os.environ.get('RC_CENTRE_SQUEEZE', '0.003'))
HEAD_PINCH = os.environ.get('RC_HEAD_PINCH', '1') != '0'
HEAD_MIN_D = float(os.environ.get('RC_HEAD_MIN_D', '0.025'))
HEAD_THROUGH_MIN_D = 0.025
HEAD_EDGE = float(os.environ.get('RC_HEAD_EDGE', '0.003'))
HEAD_ABOVE = float(os.environ.get('RC_HEAD_ABOVE', '0.001'))
HEAD_Z_BIAS = float(os.environ.get('RC_HEAD_Z_BIAS', '0.0013'))
HEAD_THROUGH = os.environ.get('RC_HEAD_THROUGH', '1') != '0'
HEAD_STEP = float(os.environ.get('RC_HEAD_STEP', '0.005'))
SEAT_RETRY = (-0.0018, 0.0018, 0.0036) if os.environ.get('RC_SEAT_RETRY', '1') != '0' else ()
HEAD_PRESS = float(os.environ.get('RC_HEAD_PRESS', '0.003'))
_DBG = os.environ.get('RC_DEBUG_HOLE', '0') == '1'
WASHER_SETTLE_UNDER = os.environ.get('RC_WASHER_SETTLE_UNDER', '0') != '0'
DEEP = os.environ.get('RC_DEEP', '0') != '0'
DEEP_MIN_D = 0.0165
DEEP_CLEAR = float(os.environ.get('RC_DEEP_CLEAR', '0.0065'))

def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-06:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2 * np.outer(perp, perp) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

@dataclass
class GraspPlan:
    tcp: np.ndarray
    R: np.ndarray
    gap: float
    gap_pre: float
    q: np.ndarray
    q_pre: np.ndarray

@dataclass
class Held:
    part: PartState
    pts: dict = field(default_factory=dict)
    axis: np.ndarray | None = None
    Rp: np.ndarray | None = None
    head_pinch: bool = False

    @classmethod
    def capture(cls, part: PartState, tcp: np.ndarray, R: np.ndarray) -> 'Held':
        h = cls(part)
        pts = {'centre': part.pos}
        if part.kind == 'bolt':
            pts.update(head=part.head, tip=part.tip, under_head=part.under_head)
        for k, p in pts.items():
            h.pts[k] = R.T @ (np.asarray(p) - tcp)
        h.axis = R.T @ part.axis
        h.Rp = R.T @ part.R
        return h

    def part_R(self, R: np.ndarray) -> np.ndarray:
        return R @ self.Rp

    @classmethod
    def capture_model(cls, part: PartState, tcp: np.ndarray, R: np.ndarray) -> 'Held':
        h = cls._capture_model_core(part, tcp, R)
        if part.kind in ('bolt', 'nut'):
            for k in h.pts:
                h.pts[k] = h.pts[k] + np.array([0.0, PINCH_Y_BIAS, 0.0])
        if part.kind == 'bolt' and 'under_head' in h.pts and (h.axis is not None):
            along = float(np.dot(np.array([0.0, 0.0, pad_z_for_gap(part.across_flats)]) - h.pts['under_head'], h.axis))
            h.head_pinch = bool(HEAD_PINCH and part.diameter > HEAD_MIN_D + 1e-06 and (along > 0.006))
            if h.head_pinch and HEAD_Z_BIAS:
                for k in h.pts:
                    h.pts[k] = h.pts[k] + np.array([0.0, 0.0, HEAD_Z_BIAS])
        if part.kind == 'bolt' and part.tilt > math.radians(55) and (part.diameter <= PRECISE_MAX_D) and PRECISE:
            for k in h.pts:
                h.pts[k] = h.pts[k] + np.array([0.0, 0.0, PINCH_Z_BIAS])
        return h

    @classmethod
    def _capture_model_core(cls, part: PartState, tcp: np.ndarray, R: np.ndarray) -> 'Held':
        h = cls.capture(part, tcp, R)
        if part.kind == 'bolt':
            a = h.axis.copy()
            a[1] = 0.0
            a /= max(1e-09, np.linalg.norm(a))
            mid = h.pts['centre'].copy()
            p0, d0 = (h.pts['under_head'], h.pts['tip'] - h.pts['under_head'])
            t = float(np.clip(-np.dot(p0[[0, 2]], d0[[0, 2]]) / max(1e-12, np.dot(d0[[0, 2]], d0[[0, 2]])), 0.0, 1.0))
            grip_pt = p0 + t * d0
            shift = np.array([0.0, -grip_pt[1], 0.0])
            Rfix = rot_between(h.axis, a)
            for k in h.pts:
                h.pts[k] = Rfix @ (h.pts[k] - grip_pt) + grip_pt + shift
            h.axis = a
            h.Rp = Rfix @ h.Rp
            del mid
        elif part.kind == 'washer':
            c = h.pts['centre']
            if abs(c[1]) > 0.012:
                h.pts['centre'] = np.array([0.0, math.copysign(ring_pinch(part)[1], c[1]), c[2]])
            else:
                h.pts['centre'] = np.array([0.0, 0.0, c[2]])
        elif part.kind == 'nut':
            c = h.pts['centre']
            h.pts['centre'] = np.array([c[0], 0.0, c[2]])
            if abs(float(h.Rp[2, 2])) < 0.7:
                return h
            xp = h.Rp[:, 0]
            best = None
            for k in range(6):
                ang = k * math.pi / 3
                v = math.cos(ang) * h.Rp[:, 0] + math.sin(ang) * h.Rp[:, 1]
                d = abs(float(v[1]))
                if best is None or d > best[0]:
                    best = (d, v)
            v = best[1]
            target = np.array([0.0, math.copysign(1.0, v[1]), 0.0])
            Rfix = rot_between(np.array([v[0], v[1], 0.0]) / max(1e-09, np.linalg.norm(v[:2])), target)
            h.Rp = Rfix @ h.Rp
            del xp
        return h

    def world(self, tcp: np.ndarray, R: np.ndarray) -> dict:
        return {k: R @ v + tcp for k, v in self.pts.items()}

    def axis_world(self, R: np.ndarray) -> np.ndarray:
        return R @ self.axis

    def lowest(self, tcp: np.ndarray, R: np.ndarray) -> float:
        p = self.part
        w = self.world(tcp, R)
        if p.kind == 'bolt':
            r_head = 0.5 * p.across_flats / math.cos(math.pi / 6)
            return float(min(w['head'][2] - r_head, w['tip'][2] - 0.5 * p.diameter))
        a = self.axis_world(R)
        tilt = math.acos(min(1.0, abs(float(a[2]))))
        r = 0.5 * (p.outer_diameter if p.kind == 'washer' else p.across_flats / math.cos(math.pi / 6))
        return float(w['centre'][2] - r * math.sin(tilt) - 0.5 * p.thickness * math.cos(tilt))

class Skills:

    def __init__(self, kin: Kin) -> None:
        self.kin = kin
        self.last_landing: np.ndarray | None = None
        self.last_fallen: PartState | None = None
        self.last_stood: np.ndarray | None = None

    def _best_ik(self, q0: np.ndarray, tcp: np.ndarray, Rs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, bool]:
        best = None
        for R in Rs:
            q, ok = self.kin.ik(q0, tcp, R)
            cost = float(np.max(np.abs(q - q0))) + (0.0 if ok else 10.0)
            if best is None or cost < best[0]:
                best = (cost, q, R, ok)
        return (best[1], best[2], best[3])

    def safe_move(self, q_from: np.ndarray, q_to: np.ndarray, label: str, grip: float | None=None, held: 'Held | None'=None) -> list:
        pts = None
        if held is not None:
            pts = [v for k, v in held.pts.items() if k in ('head', 'tip', 'centre')]
        direct = joint_path(q_from, q_to, kin=self.kin)
        if not self.kin.path_collides(direct, every=2, held_pts=pts):
            return [Path(direct, grip=grip, label=label)]
        p0, R0 = self.kin.fk(q_from)
        p1, R1 = self.kin.fk(q_to)
        z_safe = max(FIXTURE_TOP + 0.2, p0[2], p1[2])
        up, _ = cart_path(self.kin, q_from, np.array([p0[0], p0[1], z_safe]), R0, step=0.025)
        q_up = up[-1] if up else q_from
        q_over, ok = self.kin.ik(q_to, np.array([p1[0], p1[1], z_safe]), R1)
        if not ok:
            q_over, ok = self.kin.ik(q_up, np.array([p1[0], p1[1], z_safe]), R1)
        across = joint_path(q_up, q_over, kin=self.kin)
        down, _ = cart_path(self.kin, q_over, p1, R1, step=0.025)
        return [Path(up, grip=grip, label=f'{label}_up'), Path(across, grip=grip, label=f'{label}_over'), Path(down, grip=grip, label=f'{label}_down')]

    def grasp_plan(self, part: PartState, q0: np.ndarray, purpose: str='tray', square: bool=True, head: bool=True) -> GraspPlan:
        z_axis = DOWN
        squared = False
        if part.kind == 'bolt':
            a = part.axis
            if part.tilt > math.radians(55):
                frac = {'hole': 0.3, 'stand': 0.75}.get(purpose, 0.45)
                centre = part.under_head + frac * (part.tip - part.under_head)
                by_head = bool(HEAD_PINCH and PRECISE and head and (purpose == 'hole') and (part.diameter > HEAD_MIN_D + 1e-06))
                if by_head:
                    centre = part.under_head + a / max(1e-09, float(np.linalg.norm(a))) * (HEAD_EDGE + PAD_HALF_W)
                ys = [np.cross(UP, a)]
                if purpose == 'hole' and PRECISE and square and (part.diameter <= PRECISE_MAX_D or by_head):
                    sq = DOWN - float(np.dot(DOWN, a)) * a
                    if float(np.linalg.norm(sq)) > 0.9:
                        z_axis, squared = (sq / float(np.linalg.norm(sq)), True)
                gap = part.across_flats / math.cos(math.pi / 6) if by_head else part.diameter
                tip_z = max(TABLE_Z + 0.003, float(centre[2]) - 0.01)
                pad_c = np.array([centre[0], centre[1], tip_z + PAD_HALF_LEN])
            else:
                return self._upright_bolt_grasp(part, q0)
            gap_pre = gap + 0.03
        elif part.kind == 'washer' and purpose == 'on_bolt':
            gap, gap_pre = (part.outer_diameter, part.outer_diameter + 0.03)
            _, Rnow = self.kin.fk(q0)
            ys = [Rnow[:, 1] * np.array([1.0, 1.0, 0.0])]
            pad_c = np.array([part.pos[0], part.pos[1], TABLE_Z + 0.001 + PAD_HALF_LEN])
        elif part.kind == 'washer':
            s_in, s_out = (0.004, 0.5 * part.outer_diameter + 0.006)
            gap, gap_pre = (0.5 * (part.outer_diameter - part.hole), s_out - s_in)
            _, Rnow = self.kin.fk(q0)
            u0 = Rnow[:, 1].copy()
            u0[2] = 0.0
            u0 = u0 / max(1e-09, np.linalg.norm(u0))
            cands = []
            for u in (u0, -u0, np.array([u0[1], -u0[0], 0.0]), np.array([-u0[1], u0[0], 0.0])):
                c = part.pos + u * 0.5 * (s_in + s_out)
                cands.append((u, np.array([c[0], c[1], TABLE_Z + 0.001 + PAD_HALF_LEN])))
            best = None
            for u, pc in cands:
                R = tool_frame(DOWN, u)
                tcp = pc - DOWN * pad_z_for_gap(gap)
                q, ok = self.kin.ik(q0, tcp, R)
                cost = float(np.max(np.abs(q - q0))) + (0.0 if ok else 10.0)
                if best is None or cost < best[0]:
                    best = (cost, q, R, tcp)
            _, q, R, tcp = best
            q_pre, _ = self.kin.ik(q, tcp - DOWN * PRE, R)
            return GraspPlan(tcp, R, gap, gap_pre, q, q_pre)
        elif part.kind == 'nut' and part.tilt > math.radians(45) and (purpose != 'pocket'):
            a = np.array([part.axis[0], part.axis[1], 0.0])
            a = a / max(1e-09, float(np.linalg.norm(a)))
            gap = part.thickness
            gap_pre = gap + 0.03
            ys = [a]
            pad_c = np.array([part.pos[0], part.pos[1], TABLE_Z + 0.003 + PAD_HALF_LEN])
        else:
            gap = part.across_flats
            gap_pre = gap + 0.03
            ys = [np.array([math.cos(part.yaw + k * math.pi / 3), math.sin(part.yaw + k * math.pi / 3), 0.0]) for k in range(3)]
            bottom = float(part.pos[2]) - 0.5 * part.thickness
            if purpose == 'pocket':
                tip_z = bottom + 0.015
            else:
                tip_z = max(TABLE_Z + 0.003, bottom + 0.004)
            pad_c = np.array([part.pos[0], part.pos[1], tip_z + PAD_HALF_LEN])
        tcp = pad_c - z_axis * pad_z_for_gap(gap)
        Rs = []
        for y in ys:
            Rs += [tool_frame(z_axis, y), tool_frame(z_axis, -y)]
        if part.kind == 'bolt' and purpose in ('stand', 'hole'):
            pref = [R for R in Rs if float(np.dot(R[:, 0], part.axis)) * (1 if purpose == 'stand' else -1) > 0]
            q, R, ok = self._best_ik(q0, tcp, pref) if pref else (None, None, False)
            if not ok:
                q, R, ok = self._best_ik(q0, tcp, Rs)
        else:
            q, R, ok = self._best_ik(q0, tcp, Rs)
        q_pre, ok_pre = self.kin.ik(q, tcp - z_axis * PRE, R)
        if squared and (not (ok and ok_pre)):
            return self.grasp_plan(part, q0, purpose, square=False, head=False)
        return GraspPlan(tcp, R, gap, gap_pre, q, q_pre)

    def _upright_bolt_grasp(self, part: PartState, q0: np.ndarray) -> GraspPlan:
        a = part.axis
        top, bottom = (part.tip, part.under_head) if part.tip[2] > part.head[2] else (part.head, part.tip)
        down_axis = (bottom - top) / np.linalg.norm(bottom - top)
        lean = np.array([a[0], a[1], 0.0])
        h = lean / np.linalg.norm(lean) if np.linalg.norm(lean) > 0.05 else None
        gap = part.diameter if top is part.tip else part.across_flats
        best = None
        for s_frac in (0.35, 0.5, 0.65, 0.8):
            centre = top + down_axis * s_frac * part.length
            for tilt in (0.0, 15.0, 30.0):
                if h is None:
                    z_axis, ys = (DOWN, [np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])])
                    if tilt > 0:
                        continue
                else:
                    t = math.radians(tilt)
                    z_axis = DOWN * math.cos(t) - h * math.sin(t)
                    ys = [np.cross(UP, h)]
                pad_c = centre.copy()
                pad_c[2] = max(float(centre[2]), TABLE_Z + 0.004 + PAD_HALF_LEN * math.cos(math.radians(tilt)))
                tcp = pad_c - z_axis * pad_z_for_gap(gap)
                for y in ys:
                    for R in (tool_frame(z_axis, y), tool_frame(z_axis, -y)):
                        q, ok = self.kin.ik(q0, tcp, R)
                        if not ok or self.kin.collides(q):
                            continue
                        q_pre, ok2 = self.kin.ik(q, tcp - z_axis * PRE, R)
                        if not ok2 or self.kin.collides(q_pre):
                            continue
                        cost = float(np.max(np.abs(q - q0))) + 0.3 * s_frac + 0.01 * tilt
                        if best is None or cost < best[0]:
                            best = (cost, GraspPlan(tcp, R, gap, gap + 0.03, q, q_pre))
            if best is not None and s_frac >= 0.5:
                break
        if best is None:
            centre = top + down_axis * 0.5 * part.length
            y = np.cross(UP, h) if h is not None else np.array([0.0, 1.0, 0.0])
            R = tool_frame(DOWN, y)
            tcp = centre - DOWN * pad_z_for_gap(gap)
            q, _ = self.kin.ik(q0, tcp, R)
            q_pre, _ = self.kin.ik(q, tcp - DOWN * PRE, R)
            return GraspPlan(tcp, R, gap, gap + 0.03, q, q_pre)
        return best[1]

    def tip_over(self, part: PartState, q_cmd: np.ndarray, fixture_xy: np.ndarray, turn: float=0.0) -> list:
        a = part.axis.copy()
        a[2] = 0.0
        a = a / max(1e-09, np.linalg.norm(a))
        if turn:
            c, s_ = (math.cos(turn), math.sin(turn))
            a = np.array([c * a[0] - s_ * a[1], s_ * a[0] + c * a[1], 0.0])
        away = part.pos[:2] - fixture_xy
        d = a if float(np.dot(a[:2], away)) >= 0 else -a
        land = 0.5 * part.across_flats + 0.5 * part.thickness + 0.01
        if not _in_survey_view(self.kin, part.pos[:2] + d[:2] * land) and _in_survey_view(self.kin, part.pos[:2] - d[:2] * land):
            d = -d
        self.last_landing = part.pos[:2] + d[:2] * land
        top_z = float(part.pos[2]) + 0.5 * part.across_flats
        start = part.pos - d * (0.5 * part.thickness + 0.025)
        start[2] = top_z - 0.004
        R = tool_frame(DOWN, d)
        reach = pad_z_for_gap(0.0) + PAD_HALF_LEN
        tcp0 = start + np.array([0.0, 0.0, reach])
        tcp1 = tcp0 + d * (part.thickness + 0.065) + np.array([0.0, 0.0, 0.01])
        q0, _ = self.kin.ik(q_cmd, tcp0 + np.array([0.0, 0.0, 0.06]), R)
        move = self.safe_move(q_cmd, q0, 'to_push', grip=0.0)
        down, _ = cart_path(self.kin, q0, tcp0, R, step=0.02)
        qd = down[-1] if down else q0
        push, _ = cart_path(self.kin, qd, tcp1, R, step=0.004)
        qp = push[-1] if push else qd
        up, _ = cart_path(self.kin, qp, tcp1 + np.array([0.0, 0.0, 0.08]), R, step=0.02)
        return [ResetOffset(), *move, Servo(tol=0.006, max_steps=8, label='arrive'), Path(down, label='down'), Path(push, label='push'), Path(up, label='up'), Wait(8, 'settle_part')]

    def push_over(self, part: PartState, q_cmd: np.ndarray, fixture_xy: np.ndarray, others=()) -> list:
        self.last_fallen = None
        h = part.head_height + part.length
        base = np.array(part.pos[:2], float)
        top_z = float(max(part.tip[2], part.head[2])) if part.tip is not None else TABLE_Z + h
        out = base - np.asarray(fixture_xy, float)
        out = out / max(1e-09, np.linalg.norm(out))
        cands = []
        for k in range(12):
            ang = k * math.pi / 6
            d = np.array([math.cos(ang), math.sin(ang), 0.0])
            land = base + d[:2] * 0.5 * h
            if not (_in_survey_view(self.kin, land) and _in_survey_view(self.kin, base + d[:2] * (h + 0.01))):
                continue
            crowd = min((float(np.linalg.norm(land - o.pos[:2])) for o in others), default=1.0)
            cands.append((float(np.dot(d[:2], out)) - (2.0 if crowd < 0.06 else 0.0), k, d))
        cands.sort(key=lambda c: -c[0])
        reach = pad_z_for_gap(0.0) + PAD_HALF_LEN
        for _score, _k, d in cands:
            R = tool_frame(DOWN, d)
            start = np.array([*base - d[:2] * (0.5 * part.diameter + 0.0078 + 0.012), top_z - 0.015])
            tcp0 = start + np.array([0.0, 0.0, reach])
            tcp1 = tcp0 + d * (0.012 + 0.07)
            q0, ok = self.kin.ik(q_cmd, tcp0 + np.array([0.0, 0.0, 0.06]), R)
            if not ok or self.kin.collides(q0):
                continue
            down, ok1 = cart_path(self.kin, q0, tcp0, R, step=0.02)
            qd = down[-1] if down else q0
            push, ok2 = cart_path(self.kin, qd, tcp1, R, step=0.008)
            if not (ok1 and ok2) or self.kin.path_collides(down + push, every=2):
                continue
            qp = push[-1] if push else qd
            up, _ = cart_path(self.kin, qp, tcp1 + np.array([0.0, 0.0, 0.08]), R, step=0.02)
            move = self.safe_move(q_cmd, q0, 'to_push', grip=0.0)
            self.last_fallen = lying_bolt(part, base, -d)
            return [ResetOffset(), *move, Servo(tol=0.006, max_steps=8, label='arrive'), Path(down, label='down'), Path(push, label='push'), Path(up, label='up'), Wait(10, 'settle_part')]
        return []

    def pick(self, part: PartState, q_cmd: np.ndarray, then: Call, purpose: str='tray', head: bool=True) -> list:
        g = self.grasp_plan(part, q_cmd, purpose, head=head)
        z_axis = g.R[:, 2]
        near = g.tcp - z_axis * 0.015
        descend, _ = cart_path(self.kin, g.q_pre, near, g.R, step=0.025)
        q_near = descend[-1] if descend else g.q_pre
        final, _ = cart_path(self.kin, q_near, g.tcp, g.R, step=0.0075)
        pre_cmd = cmd_for_gap(g.gap_pre)
        if part.kind == 'bolt' and part.tilt < math.radians(55):
            p_pre, _ = self.kin.fk(g.q_pre)
            q_above, ok = self.kin.ik(g.q_pre, p_pre + np.array([0.0, 0.0, 0.08]), g.R)
            if ok and (not self.kin.collides(q_above)):
                drop, _ = cart_path(self.kin, q_above, p_pre, g.R, step=0.02)
                return [ResetOffset(), *self.safe_move(q_cmd, q_above, 'approach', grip=pre_cmd), Path(drop, grip=pre_cmd, label='approach_down'), Servo(tol=0.01, max_steps=8, label='arrive'), Path(descend, grip=pre_cmd, label='descend'), Path(final, grip=pre_cmd, label='final'), Servo(tol=0.0015, max_steps=10, label='settle'), Grip(0.0, min_steps=4, max_steps=12, label='close'), then]
        return [ResetOffset(), *self.safe_move(q_cmd, g.q_pre, 'approach', grip=pre_cmd), Servo(tol=0.01, max_steps=8, label='arrive'), Path(descend, grip=pre_cmd, label='descend'), Path(final, grip=pre_cmd, label='final'), Servo(tol=0.0015, max_steps=10, label='settle'), Grip(0.0, min_steps=4, max_steps=12, label='close'), then]

    def carry(self, q_cmd: np.ndarray, held: Held, R_goal: np.ndarray, anchor_goal: np.ndarray, anchor: str='centre', z_extra: float=0.0) -> tuple[list, np.ndarray, np.ndarray]:
        p, R = self.kin.fk(q_cmd)
        hang_now = p[2] - held.lowest(p, R)
        z_lift = max(FIXTURE_TOP + CLEAR + hang_now, p[2])
        up, _ = cart_path(self.kin, q_cmd, np.array([p[0], p[1], z_lift]), R, step=0.025)
        q_up = up[-1] if up else q_cmd
        off = R_goal @ held.pts[anchor]
        tcp_xy = np.asarray(anchor_goal[:2]) - off[:2]
        hang_goal = -held.lowest(np.zeros(3), R_goal)
        z_tr = max(FIXTURE_TOP + CLEAR + hang_goal + z_extra, z_lift)
        tcp_tr = np.array([tcp_xy[0], tcp_xy[1], z_tr])
        q_tr, _ = self.kin.ik(q_up, tcp_tr, R_goal)
        return ([Path(up, label='lift'), *self.safe_move(q_up, q_tr, 'carry', held=held)], q_tr, tcp_tr)

    def lift(self, q_cmd: np.ndarray, held: Held, extra: float=0.0) -> list:
        p, R = self.kin.fk(q_cmd)
        z = max(FIXTURE_TOP + CLEAR + (p[2] - held.lowest(p, R)) + extra, p[2])
        up, _ = cart_path(self.kin, q_cmd, np.array([p[0], p[1], z]), R, step=0.025)
        return [Path(up, label='lift')]

    def to_tray(self, held: Held, tray: SeatState, q_cmd: np.ndarray) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        part = held.part
        L = tray.long_axis
        Rs = []
        if part.kind == 'bolt':
            a_now = held.axis_world(Rnow)
            tilt = math.acos(min(1.0, abs(float(a_now[2]))))
            h = np.array([a_now[0], a_now[1], 0.0])
            for sgn in (1.0, -1.0):
                if tilt > math.radians(65):
                    Rs.append(rot_between(a_now, sgn * L) @ Rnow)
                elif tilt > math.radians(12):
                    hn = h / np.linalg.norm(h)
                    ang = math.atan2(hn[0] * sgn * L[1] - hn[1] * sgn * L[0], float(np.dot(hn, sgn * L)))
                    c, s_ = (math.cos(ang), math.sin(ang))
                    Rs.append(np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ Rnow)
                else:
                    want = sgn * L * math.sin(math.radians(30)) + np.sign(a_now[2] or -1.0) * UP * math.cos(math.radians(30))
                    Rs.append(rot_between(a_now, want) @ Rnow)
        else:
            Rs.append(Rnow)
        best = None
        for Rg in Rs:
            anchor, goal_xy = ('centre', np.asarray(tray.xy, float))
            if part.kind == 'bolt':
                a = held.axis_world(Rg)
                if 0.2 < abs(float(a[2])) < 0.98:
                    hn = np.array([a[0], a[1]]) / np.linalg.norm(a[:2])
                    anchor, goal_xy = ('head', goal_xy + hn * 0.5 * (part.length + part.head_height) * 0.8)
            segs, q_tr, tcp_tr = self.carry(q_cmd, held, Rg, goal_xy, anchor)
            cost = float(np.max(np.abs(q_tr - q_cmd)))
            if best is None or cost < best[0]:
                best = (cost, segs, q_tr, tcp_tr, Rg)
        _, segs, q_tr, tcp_tr, Rg = best
        hang = tcp_tr[2] - held.lowest(tcp_tr, Rg)
        z_rel = tray.floor_z + 0.015 + hang
        down, _ = cart_path(self.kin, q_tr, np.array([tcp_tr[0], tcp_tr[1], z_rel]), Rg, step=0.025)
        q_rel = down[-1] if down else q_tr
        retreat, _ = cart_path(self.kin, q_rel, np.array([tcp_tr[0], tcp_tr[1], z_rel + 0.04]), Rg, step=0.015)
        return segs + [Path(down, label='lower'), Grip(1.0, min_steps=2, max_steps=4, label='release'), Path(retreat, label='retreat')]
    ARM_CHECK = ('forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link')

    def arm_clear(self, q: np.ndarray, fixture_xy: np.ndarray | None) -> bool:
        return not self.kin.collides(q)

    def _pose_family(self, q_cmd: np.ndarray, R0: np.ndarray, anchor_local: np.ndarray, anchor_goal: np.ndarray, fixture_xy: np.ndarray | None, n: int=12, held_pts: list[np.ndarray] | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        best = None
        for k in range(n):
            psi = 2 * math.pi * k / n
            c, s_ = (math.cos(psi), math.sin(psi))
            Rg = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R0
            tcp = anchor_goal - Rg @ anchor_local
            for dw in (0.0, math.pi / 2, -math.pi / 2):
                seed = np.array(q_cmd, float)
                seed[5] += dw
                q, ok = self.kin.ik(seed, tcp, Rg)
                if not ok or self.kin.collides(q) or (not self.arm_clear(q, fixture_xy)):
                    continue
                if self.kin.path_collides(joint_path(q_cmd, q), every=3, held_pts=held_pts):
                    continue
                cost = float(np.max(np.abs(q - q_cmd)))
                if best is None or cost < best[0]:
                    best = (cost, q, Rg, tcp)
        return None if best is None else best[1:]

    def _pose_candidates(self, q_cmd: np.ndarray, R0: np.ndarray, anchor_local: np.ndarray, anchor_goal: np.ndarray, n: int=12) -> list:
        out = []
        for k in range(n):
            psi = 2 * math.pi * k / n
            c, s_ = (math.cos(psi), math.sin(psi))
            Rg = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R0
            tcp = anchor_goal - Rg @ anchor_local
            for dw in (0.0, math.pi / 2, -math.pi / 2):
                seed = np.array(q_cmd, float)
                seed[5] += dw
                q, ok = self.kin.ik(seed, tcp, Rg)
                if ok and (not self.kin.collides(q)):
                    out.append((float(np.max(np.abs(q - q_cmd))), q, Rg, tcp))
        out.sort(key=lambda c: c[0])
        return out

    def to_hole(self, held: Held, seat: SeatState, q_cmd: np.ndarray, fixture_xy: np.ndarray, extra_depth: float=0.0, aim_xy: np.ndarray | None=None, avoid: list | None=None, on_top: float=0.0) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        R0 = rot_between(held.axis_world(Rnow), UP) @ Rnow
        ax_t = held.axis / max(1e-09, float(np.linalg.norm(held.axis)))
        by_head = bool(getattr(held, 'head_pinch', False))
        precise = PRECISE and (held.part.diameter <= PRECISE_MAX_D or by_head)
        R0_level = None
        if precise and abs(float(ax_t[0])) > math.cos(math.radians(6.0)):
            R0_level = rot_between(Rnow[:, 0] * (1.0 if ax_t[0] >= 0.0 else -1.0), UP) @ Rnow
        tip = held.pts['tip']
        pts = [held.pts[k] for k in ('head', 'tip', 'centre')]
        xy = seat.xy if aim_xy is None else np.asarray(aim_xy, float)
        sol = None
        level = False
        if precise:

            def sweeps(R_c: np.ndarray) -> bool:
                back = -np.array([R_c[0, 2], R_c[1, 2]])
                n = float(np.linalg.norm(back))
                if n < 0.5:
                    return False
                back = back / n
                for a in avoid or []:
                    v = np.asarray(a, float)[:2] - np.asarray(xy, float)[:2]
                    along = float(np.dot(v, back))
                    if -0.02 < along < 0.27 and float(np.linalg.norm(v - along * back)) < 0.105:
                        return True
                return False
            tries = [(R_try, clear) for clear in ((True, False) if avoid else (False,)) for R_try in ([R0_level, R0] if R0_level is not None else [R0])]
            for R_try, clear in tries:
                for h_up in (0.08, 0.12, 0.16):
                    goal_high = np.array([xy[0], xy[1], seat.top_z + h_up])
                    for _cost, q_c, R_c, tcp_c in self._pose_candidates(q_cmd, R_try, tip, goal_high)[:12 if not (clear or by_head) else 36]:
                        if clear and sweeps(R_c):
                            continue
                        if self.kin.path_collides(joint_path(q_cmd, q_c), every=3, held_pts=pts):
                            continue
                        t_m = tcp_c - np.array([0.0, 0.0, h_up - 0.012])
                        d_c, ok1 = cart_path(self.kin, q_c, t_m, R_c, step=0.02)
                        if by_head and R_try is R0_level:
                            ins_c = self._head_depth(held, seat, on_top)
                            p_c, ok2 = cart_path(self.kin, d_c[-1] if d_c else q_c, t_m - np.array([0.0, 0.0, ins_c]), R_c, step=0.006)
                            seat_z = ins_c - (HEAD_PRESS if self._pressed(held, seat, on_top) else -HEAD_ABOVE)
                            z_chk = float(t_m[2]) - seat_z + 0.006
                            above = [q for q in p_c if float(self.kin.fk(q)[0][2]) >= z_chk]
                            if not ok2 or len(p_c) < 3 or (not above) or self.kin.collides(above[-1]):
                                continue
                            if _DBG:
                                why = 'ik_down' if not ok1 else 'safety' if any((self.kin.safety_violation(q) is not None for q in d_c + p_c)) else 'ok'
                                print(f'[hole] level cand h_up {h_up} clear {clear} heading {[round(float(v), 2) for v in -R_c[:2, 2]]} -> {why}' + (f' {[self.kin.safety_violation(q) for q in d_c + p_c if self.kin.safety_violation(q)][:1]}' if why == 'safety' else ''), flush=True)
                        else:
                            p_c, ins_c = self._deepest(d_c[-1] if d_c else q_c, t_m, R_c, self._insert_depth(held, R_c, t_m, seat.top_z), extra_depth)
                            _p, ok2 = cart_path(self.kin, d_c[-1] if d_c else q_c, t_m - np.array([0.0, 0.0, ins_c + extra_depth]), R_c, step=0.006)
                        if ok1 and ok2 and all((self.kin.safety_violation(q) is None for q in d_c + p_c)):
                            sol, level = ((q_c, R_c, tcp_c), R_try is R0_level)
                            self.last_hole = (clear, level, h_up, [round(float(v), 3) for v in -R_c[:2, 2]], [[round(float(x), 3) for x in np.asarray(a, float)[:2] - np.asarray(xy, float)[:2]] for a in avoid or []])
                            break
                    if sol is not None:
                        break
                if sol is not None:
                    break
        if sol is None:
            for h_up in (0.08, 0.12, 0.16):
                goal_high = np.array([xy[0], xy[1], seat.top_z + h_up])
                sol = self._pose_family(q_cmd, R0, tip, goal_high, fixture_xy, held_pts=pts)
                if sol is not None:
                    break
        if sol is None:
            return []
        q_high, Rg, tcp_high = sol
        tcp_mouth = tcp_high - np.array([0.0, 0.0, h_up - 0.012])
        move = joint_path(q_cmd, q_high, kin=self.kin)
        down, _ = cart_path(self.kin, q_high, tcp_mouth, Rg, step=0.02)
        q_m = down[-1] if down else q_high
        seated = bool(by_head and precise and level)
        if seated:
            ins = self._head_depth(held, seat, on_top) - extra_depth
            push, _ = cart_path(self.kin, q_m, tcp_mouth - np.array([0.0, 0.0, ins + extra_depth]), Rg, step=HEAD_STEP)
        else:
            push, ins = self._deepest(q_m, tcp_mouth, Rg, self._insert_depth(held, Rg, tcp_mouth, seat.top_z), extra_depth)
        tcp_in = tcp_mouth - np.array([0.0, 0.0, ins + extra_depth])
        self.last_insert = round(1000 * ins, 1)
        q_in = push[-1] if push else q_m
        open_cmd = cmd_for_gap(held.part.across_flats + 0.008)
        if by_head:
            open_cmd = cmd_for_gap(held.part.across_flats / math.cos(math.pi / 6) + 0.01)
        back_pt = tcp_in - Rg[:, 2] * 0.07
        back, _ = cart_path(self.kin, q_in, back_pt, Rg, step=0.015)
        q_b = back[-1] if back else q_in
        up, _ = cart_path(self.kin, q_b, back_pt + np.array([0.0, 0.0, 0.05]), Rg, step=0.02)
        if not precise:
            return [Path(move, label='reorient'), Servo(tol=0.004, max_steps=14, label='arrive'), Path(down, label='to_mouth'), Servo(tol=0.0012, max_steps=12, label='align'), Path(push, label='insert'), Grip(open_cmd, min_steps=3, max_steps=5, label='release'), Wait(4, 'drop'), Path(back, label='back_out'), Path(up, label='retreat')]
        if seated:
            z_a = float(tcp_mouth[2]) - 0.027
            n_a = next((i + 1 for i, q in enumerate(push) if float(self.kin.fk(q)[0][2]) <= z_a + 0.0005), len(push))
            push_a, push_b = (push[:n_a], push[n_a:])
            if push_a and push_b:
                q_a = push_a[-1]
                return [Path(move, label='reorient'), Servo(tol=0.004, max_steps=14, label='arrive'), Path(down, label='to_mouth'), Fine(tol=0.0005, max_fixes=2, label='align'), Path(push_a, label='insert'), Settle(tol=0.0025, max_steps=12, label='in'), Call(lambda obs, ex, q_a=q_a, push_b=push_b, press=self._pressed(held, seat, on_top): self._seat_guard(obs, ex, q_a, push_b, 0, press), 'seat_guard'), Grip(open_cmd, min_steps=3, max_steps=5, label='release'), Wait(4, 'drop'), Call(self._leave_hole, 'leave_hole')]
        loose = cmd_for_gap(held.part.diameter + LOOSE_GAP)
        hang = [Grip(loose, min_steps=3, max_steps=4, label='loosen'), Wait(LOOSE_WAIT, 'hang')]
        if held.part.diameter > LOOSE_MAX_D + 1e-06 or not level:
            hang = []
        return [Path(move, label='reorient'), Servo(tol=0.004, max_steps=14, label='arrive'), Path(down, label='to_mouth'), Call(self._mouth_check, 'mouth_check'), Path(push, label='insert'), Fine(no_press=True, label='settle'), *hang, Grip(open_cmd, min_steps=3, max_steps=5, label='release'), Wait(4, 'drop'), Path(back, label='back_out'), Path(up, label='retreat')]

    def centre_head(self, part: PartState, seat: SeatState, q_cmd: np.ndarray, grip_now: float=1.0) -> list:
        af = float(part.across_flats)
        if af <= 0.0:
            return []
        wide = cmd_for_gap(1.1547 * af + 0.01)
        tight = cmd_for_gap(max(0.0, af - CENTRE_SQUEEZE))
        c, s_ = (math.cos(seat.yaw), math.sin(seat.yaw))
        pad_c = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.005 + PAD_HALF_LEN])
        tcp = pad_c - DOWN * pad_z_for_gap(af)
        best = None
        for u in (np.array([c, s_, 0.0]), np.array([-s_, c, 0.0]), np.array([-c, -s_, 0.0]), np.array([s_, -c, 0.0])):
            R1 = tool_frame(DOWN, u)
            q_hi, ok0 = self.kin.ik(q_cmd, tcp + np.array([0.0, 0.0, 0.06]), R1)
            if not ok0 or self.kin.collides(q_hi):
                continue
            down, ok1 = cart_path(self.kin, q_hi, tcp, R1, step=0.02)
            q1 = down[-1] if down else q_hi
            up1, ok2 = cart_path(self.kin, q1, tcp + np.array([0.0, 0.0, 0.02]), R1, step=0.02)
            q1u = up1[-1] if up1 else q1
            for turn in (math.pi / 2, -math.pi / 2):
                q2u = q1u.copy()
                q2u[5] += turn
                p2, R2 = self.kin.fk(q2u)
                if float(np.linalg.norm(p2 - (tcp + np.array([0.0, 0.0, 0.02])))) > 0.002 or self.kin.collides(q2u):
                    continue
                down2, ok3 = cart_path(self.kin, q2u, tcp, R2, step=0.02)
                q2 = down2[-1] if down2 else q2u
                up2, ok4 = cart_path(self.kin, q2, tcp + np.array([0.0, 0.0, 0.06]), R2, step=0.02)
                if not (ok1 and ok2 and ok3 and ok4):
                    continue
                if any((self.kin.safety_violation(q) is not None for q in down + down2 + up2)):
                    continue
                cost = float(np.max(np.abs(q_hi - q_cmd)))
                if best is None or cost < best[0]:
                    best = (cost, q_hi, down, up1, joint_path(q1u, q2u, kin=self.kin), down2, up2)
        if best is None:
            return []
        _cost, q_hi, down, up1, turn_path, down2, up2 = best
        return [ResetOffset(), *self.safe_move(q_cmd, q_hi, 'to_centre', grip=wide), Servo(tol=0.006, max_steps=8, label='arrive'), Path(down, grip=wide, label='over_head'), Fine(xy_only=True, max_fixes=2, label='centre'), Grip(tight, min_steps=4, max_steps=8, label='squeeze'), Grip(wide, min_steps=3, max_steps=5, label='ease'), Path(up1, grip=wide, label='clear'), Path(turn_path, grip=wide, label='quarter'), Path(down2, grip=wide, label='over_head'), Fine(xy_only=True, max_fixes=1, label='centre'), Grip(tight, min_steps=4, max_steps=8, label='squeeze'), Grip(wide, min_steps=3, max_steps=5, label='ease'), Path(up2, grip=wide, label='centred')]

    def _head_depth(self, held: Held, seat: SeatState, on_top: float=0.0) -> float:
        length = float(np.linalg.norm(held.pts['tip'] - held.pts['under_head']))
        sink = float(np.clip(0.5 * seat.diameter + seat.chamfer - held.part.across_flats / math.sqrt(3.0), 0.0, seat.chamfer))
        if on_top > 0.0:
            sink = -on_top
        elif sink > 0.0 and HEAD_PRESS > 0.0:
            return 0.012 + length + sink + HEAD_PRESS
        return 0.012 + length + sink - HEAD_ABOVE

    def _pressed(self, held: Held, seat: SeatState, on_top: float) -> bool:
        sink = 0.5 * seat.diameter + seat.chamfer - held.part.across_flats / math.sqrt(3.0)
        return bool(HEAD_PRESS > 0.0 and on_top <= 0.0 and (sink > 0.0))

    def _seat_guard(self, obs, ex, q_a: np.ndarray, push_b: list, tries: int=0, press: bool=False) -> list:
        p, _R = self.kin.fk(np.asarray(obs.joint_pos, float))
        p_des, Rd = self.kin.fk(q_a)
        high = float(p[2] - p_des[2])
        if high > 0.004 or not push_b:
            ex.log.append((0, 'seat', 'held up', round(1000 * high, 1), tries))
            if tries < len(SEAT_RETRY) and push_b:
                off = Rd[:, 2] * (SEAT_RETRY[tries] - (SEAT_RETRY[tries - 1] if tries else 0.0))
                up_pt = p_des + np.array([0.0, 0.0, 0.02])
                up, ok0 = cart_path(self.kin, ex.q_cmd, up_pt, Rd, step=0.01)
                q_u = up[-1] if up else ex.q_cmd
                side, ok1 = cart_path(self.kin, q_u, up_pt + off, Rd, step=0.002)
                q_s = side[-1] if side else q_u
                down, ok2 = cart_path(self.kin, q_s, p_des + off, Rd, step=HEAD_STEP)
                q_a2 = down[-1] if down else q_s
                p_end, _Re = self.kin.fk(push_b[-1])
                rest, ok3 = cart_path(self.kin, q_a2, p_end + off, Rd, step=HEAD_STEP)
                if ok0 and ok1 and ok2 and ok3 and down and rest:
                    return [Path(up, label='lift_off'), Path(side, label='shift'), Fine(tol=0.0005, max_fixes=1, label='align'), Path(down, label='insert'), Settle(tol=0.0025, max_steps=12, label='in'), Call(lambda obs, ex, q_a2=q_a2, rest=rest, tries=tries + 1: self._seat_guard(obs, ex, q_a2, rest, tries, press), 'seat_guard')]
            return []
        if press:
            return [Path(push_b, label='seat'), Wait(8, 'press')]
        return [Path(push_b, label='seat'), Fine(no_press=True, label='settle')]

    def _leave_hole(self, obs, ex) -> list:
        p, R = self.kin.fk(ex.q_cmd)
        back_pt = p - R[:, 2] * 0.07
        back, _ = cart_path(self.kin, ex.q_cmd, back_pt, R, step=0.015)
        q_b = back[-1] if back else ex.q_cmd
        up, _ = cart_path(self.kin, q_b, back_pt + np.array([0.0, 0.0, 0.05]), R, step=0.02)
        return [Path(back, label='back_out'), Path(up, label='retreat')]

    def _insert_depth(self, held: Held, Rg: np.ndarray, tcp_mouth: np.ndarray, top_z: float) -> float:
        if not DEEP or held.part.diameter <= DEEP_MIN_D + 1e-06:
            return 0.027
        gap = held.part.diameter
        pz = pad_z_for_gap(gap)
        low = min((float((Rg @ np.array([sx * PAD_HALF_W, sy * (0.5 * gap + 0.008), pz + sz * PAD_HALF_LEN]))[2]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)))
        return max(0.027, float(tcp_mouth[2]) + low - (top_z + DEEP_CLEAR))

    def _deepest(self, q_m: np.ndarray, tcp_mouth: np.ndarray, Rg: np.ndarray, ins: float, extra: float) -> tuple[list, float]:
        while True:
            push, ok = cart_path(self.kin, q_m, tcp_mouth - np.array([0.0, 0.0, ins + extra]), Rg, step=0.006)
            if ins <= 0.0271 or (ok and (not any((self.kin.collides(q) for q in push)))):
                return (push, ins)
            ins = max(0.027, ins - 0.008)

    def _mouth_check(self, obs, ex) -> list:
        p, _R = self.kin.fk(np.asarray(obs.joint_pos, float))
        p_des, _Rd = self.kin.fk(ex.last_wp)
        off = float(np.linalg.norm((p - p_des)[:2]))
        if off > MOUTH_OFF:
            ex.log.append((0, 'mouth', round(1000 * off, 1)))
            return [Fine(tol=0.001, max_fixes=2, label='align')]
        return []

    def to_pocket(self, held: Held, seat: SeatState, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        Rpart = held.part_R(Rnow)
        yaw = math.atan2(Rpart[1, 0], Rpart[0, 0])
        d = (seat.flat_normal_yaw - yaw) % (math.pi / 3)
        if d > math.pi / 6:
            d -= math.pi / 3
        c, s_ = (math.cos(d), math.sin(d))
        Rg = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ Rnow
        centre_goal = np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.002 + 0.5 * held.part.thickness])
        tcp_rel = centre_goal - Rg @ held.pts['centre']
        tcp_high = tcp_rel + np.array([0.0, 0.0, 0.06])
        q_high, ok = self.kin.ik(q_cmd, tcp_high, Rg)
        move = self.safe_move(q_cmd, q_high, 'to_pocket', held=held)
        near = tcp_rel + np.array([0.0, 0.0, 0.018])
        down, _ = cart_path(self.kin, q_high, near, Rg, step=0.02)
        q_n = down[-1] if down else q_high
        final, _ = cart_path(self.kin, q_n, tcp_rel, Rg, step=0.005)
        q_r = final[-1] if final else q_n
        back, _ = cart_path(self.kin, q_r, tcp_rel + np.array([0.0, 0.0, 0.05]), Rg, step=0.015)
        open_cmd = cmd_for_gap(held.part.across_flats + 0.012)
        if not PRECISE:
            return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='lower'), Servo(tol=0.0012, max_steps=12, label='align'), Path(final, label='seat'), Grip(open_cmd, min_steps=2, max_steps=4, label='release'), Path(back, label='retreat')]
        return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='lower'), Fine(label='align'), Path(final, label='seat'), Fine(xy_only=True, max_fixes=2, label='settle'), Grip(open_cmd, min_steps=3, max_steps=5, label='release'), Wait(2, 'let_go'), Path(back, label='retreat')]

    def washer_over(self, held: Held, centre_xy: np.ndarray, support_z: float, q_cmd: np.ndarray, fixture_xy: np.ndarray, label: str='washer', settle: bool=True) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        t = held.part.thickness
        goal = np.array([centre_xy[0], centre_xy[1], support_z + 0.5 * t + 0.002])
        tcp_rel = goal - Rnow @ held.pts['centre']
        q_high, _ = self.kin.ik(q_cmd, tcp_rel + np.array([0.0, 0.0, 0.06]), Rnow)
        move = self.safe_move(q_cmd, q_high, f'{label}_carry', held=held)
        down, _ = cart_path(self.kin, q_high, tcp_rel + np.array([0.0, 0.0, 0.015]), Rnow, step=0.02)
        q_n = down[-1] if down else q_high
        final, _ = cart_path(self.kin, q_n, tcp_rel, Rnow, step=0.005)
        q_r = final[-1] if final else q_n
        back, _ = cart_path(self.kin, q_r, tcp_rel + np.array([0.0, 0.0, 0.05]), Rnow, step=0.015)
        c = held.pts['centre']
        if abs(float(c[1])) > 0.012:
            release = cmd_for_gap(ring_pinch(held.part)[0] + 0.008)
        else:
            release = cmd_for_gap(held.part.outer_diameter + 0.01)
        if PRECISE_WASHER or (WASHER_SETTLE and PRECISE and settle):
            return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='lower'), Fine(label='align'), Path(final, label='seat'), Fine(xy_only=True, max_fixes=1, label='settle'), Grip(release, 2, 6, 'release'), Wait(2, 'let_go'), Path(back, label='retreat')]
        return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='lower'), Servo(tol=0.0012, max_steps=12, label='align'), Path(final, label='seat'), Grip(release, 2, 6, 'release'), Wait(2, 'let_go'), Path(back, label='retreat')]

    def washer_on_bolt(self, held: Held, bolt: PartState, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        tip = bolt.tip if bolt.tip[2] > bolt.head[2] else bolt.head
        t = held.part.thickness
        above = np.array([tip[0], tip[1], tip[2] + 0.5 * t + 0.03])
        tcp_above = above - Rnow @ held.pts['centre']
        base = bolt.head if bolt.head[2] < bolt.tip[2] else bolt.tip
        head_top = float(base[2]) + 0.5 * bolt.head_height
        on = np.array([tip[0], tip[1], head_top + 0.5 * t + 0.003])
        tcp_on = on - Rnow @ held.pts['centre']
        q_high, _ = self.kin.ik(q_cmd, tcp_above + np.array([0.0, 0.0, 0.04]), Rnow)
        move = self.safe_move(q_cmd, q_high, 'to_bolt', held=held)
        down, _ = cart_path(self.kin, q_high, tcp_above, Rnow, step=0.02)
        q_a = down[-1] if down else q_high
        thread, _ = cart_path(self.kin, q_a, tcp_on, Rnow, step=0.005)
        q_t = thread[-1] if thread else q_a
        back, _ = cart_path(self.kin, q_t, tcp_on + np.array([0.0, 0.0, 0.06]), Rnow, step=0.015)
        if PRECISE_WASHER:
            return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='above_tip'), Fine(label='align'), Path(thread, label='thread'), Fine(xy_only=True, max_fixes=1, label='settle'), Grip(cmd_for_gap(held.part.outer_diameter + 0.02), 2, 4, 'release'), Wait(4, 'slide'), Path(back, label='retreat')]
        return [*move, Servo(tol=0.006, max_steps=10, label='arrive'), Path(down, label='above_tip'), Servo(tol=0.0012, max_steps=12, label='align'), Path(thread, label='thread'), Grip(cmd_for_gap(held.part.outer_diameter + 0.02), 2, 4, 'release'), Wait(4, 'slide'), Path(back, label='retreat')]

    def stand_in_tray(self, held: Held, tray: SeatState, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        _, Rnow = self.kin.fk(q_cmd)
        R0 = rot_between(held.axis_world(Rnow), DOWN) @ Rnow
        r_head = 0.5 * held.part.across_flats / math.cos(math.pi / 6)
        head_goal = np.array([tray.xy[0], tray.xy[1], tray.floor_z + r_head * 0.0 + 0.004])
        head_goal[2] += 0.5 * held.part.head_height + 0.003
        pts = [held.pts[k] for k in ('head', 'tip', 'centre')]
        sol = None
        for lift_h in (0.08, 0.12):
            goal_high = head_goal + np.array([0.0, 0.0, lift_h])
            for drop in (0.0, 0.01, 0.02, 0.03):
                for _cost, q_h, Rg, tcp_h in self._pose_candidates(q_cmd, R0, held.pts['head'], goal_high):
                    q_l, ok = self.kin.ik(q_h, tcp_h - np.array([0.0, 0.0, lift_h - drop]), Rg)
                    if ok and (not self.kin.collides(q_l)):
                        sol = (q_h, Rg, tcp_h, drop)
                        break
                if sol is not None:
                    break
            if sol is not None:
                break
        if sol is None:
            return []
        q_high, Rg, tcp_high, drop = sol
        tcp_low = tcp_high - np.array([0.0, 0.0, lift_h - drop])
        move_segs = self.safe_move(q_cmd, q_high, 'turn_down', held=held)
        down, _ = cart_path(self.kin, q_high, tcp_low + np.array([0.0, 0.0, 0.015]), Rg, step=0.02)
        q_d = down[-1] if down else q_high
        final, _ = cart_path(self.kin, q_d, tcp_low, Rg, step=0.005)
        q_f = final[-1] if final else q_d
        back_pt = tcp_low - Rg[:, 2] * 0.07
        back, _ = cart_path(self.kin, q_f, back_pt, Rg, step=0.015)
        q_b = back[-1] if back else q_f
        up, _ = cart_path(self.kin, q_b, back_pt + np.array([0.0, 0.0, 0.05]), Rg, step=0.02)
        return [*move_segs, Servo(tol=0.004, max_steps=14, label='arrive'), Path(down, label='lower'), Servo(tol=0.0015, max_steps=10, label='align'), Path(final, label='touch'), Grip(cmd_for_gap(held.part.across_flats + 0.008), 3, 5, 'release'), Wait(3, 'stand'), Path(back, label='back_out'), Path(up, label='retreat')]

    def stand_on_table(self, held: Held, q_cmd: np.ndarray, spots: list, fixture_xy: np.ndarray) -> list:
        self.last_stood = None
        _, Rnow = self.kin.fk(q_cmd)
        R0 = rot_between(held.axis_world(Rnow), DOWN) @ Rnow
        pts = [held.pts[k] for k in ('head', 'tip', 'centre')]
        clear = 0.5 * held.part.across_flats / math.cos(math.pi / 6) + 0.015
        for spot in spots:
            spot = np.asarray(spot, float)
            if not _in_survey_view(self.kin, spot):
                continue
            head_goal = np.array([spot[0], spot[1], TABLE_Z + 0.5 * held.part.head_height + 0.003])
            for drop in (0.0, 0.01, 0.02, 0.03):
                for lift_h in (0.08, 0.12):
                    for _c, q_h, Rg, tcp_h in self._pose_candidates(q_cmd, R0, held.pts['head'], head_goal + np.array([0.0, 0.0, lift_h])):
                        q_l, ok = self.kin.ik(q_h, tcp_h - np.array([0.0, 0.0, lift_h - drop]), Rg)
                        if not ok or self.kin.collides(q_l) or self.kin.held_hits(q_l, pts, margin=clear):
                            continue
                        tcp_low = tcp_h - np.array([0.0, 0.0, lift_h - drop])
                        move = self.safe_move(q_cmd, q_h, 'to_stand', held=held)
                        down, _ = cart_path(self.kin, q_h, tcp_low + np.array([0.0, 0.0, 0.015]), Rg, step=0.02)
                        q_d = down[-1] if down else q_h
                        final, _ = cart_path(self.kin, q_d, tcp_low, Rg, step=0.005)
                        q_f = final[-1] if final else q_d
                        back_pt = tcp_low - Rg[:, 2] * 0.07
                        back, _ = cart_path(self.kin, q_f, back_pt, Rg, step=0.015)
                        q_b = back[-1] if back else q_f
                        up, _ = cart_path(self.kin, q_b, back_pt + np.array([0.0, 0.0, 0.06]), Rg, step=0.02)
                        self.last_stood = spot
                        return [*move, Servo(tol=0.004, max_steps=14, label='arrive'), Path(down, label='lower'), Servo(tol=0.0015, max_steps=10, label='align'), Path(final, label='touch'), Grip(cmd_for_gap(held.part.across_flats + 0.008), 3, 5, 'release'), Wait(4, 'stand'), Path(back, label='back_out'), Path(up, label='retreat'), Wait(4, 'settle_part')]
        return []

    def lay_down(self, held: Held, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        p, Rnow = self.kin.fk(q_cmd)
        q_start, q_seed = (q_cmd, q_cmd)
        centre = held.world(p, Rnow)['centre']
        away = np.array([centre[0] - fixture_xy[0], centre[1] - fixture_xy[1], 0.0])
        away = away / max(1e-09, np.linalg.norm(away))
        w = held.world(p, Rnow)
        if held.part.kind == 'bolt' and 'tip' in w and ('head' in w):
            lean = w['tip'] - w['head'] if w['tip'][2] > w['head'][2] else w['head'] - w['tip']
            lean[2] = 0.0
            if float(np.dot(lean, away)) < 0.0:
                c0 = held.world(p, Rnow)['centre']
                Rz = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
                R_new = Rz @ Rnow
                p_new = c0 + Rz @ (p - c0)
                q_t, ok = self.kin.ik(q_cmd, p_new, R_new)
                if ok and (not self.kin.collides(q_t)):
                    q_seed, p, Rnow = (q_t, p_new, R_new)
                    centre = held.world(p, Rnow)['centre']
        spot = centre[:2] + away[:2] * 0.08
        if not _in_survey_view(self.kin, spot):
            for k in range(1, 9):
                cand = spot - np.array([0.025 * k, 0.0])
                if _in_survey_view(self.kin, cand):
                    spot = cand
                    break
        hang = p[2] - held.lowest(p, Rnow)
        tcp = np.array([spot[0] + (p[0] - centre[0]), spot[1] + (p[1] - centre[1]), TABLE_Z + 0.015 + hang])
        q_above, _ = self.kin.ik(q_seed, tcp + np.array([0.0, 0.0, 0.05]), Rnow)
        move = self.safe_move(q_start, q_above, 'to_spot', held=held)
        down, _ = cart_path(self.kin, q_above, tcp, Rnow, step=0.015)
        q_d = down[-1] if down else q_above
        back, _ = cart_path(self.kin, q_d, tcp + np.array([0.0, 0.0, 0.08]), Rnow, step=0.02)
        return [*move, Path(down, label='lower'), Grip(1.0, 2, 4, 'drop'), Path(back, label='retreat'), Wait(6, 'settle_part')]

    def relay_down(self, held: Held, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        p, Rnow = self.kin.fk(q_cmd)
        centre = held.world(p, Rnow)['centre']
        hang = p[2] - held.lowest(p, Rnow)
        cands = []
        for r in (0.26, 0.3, 0.34):
            for ang in np.linspace(-math.pi, math.pi, 24, endpoint=False):
                spot = np.asarray(fixture_xy, float) + r * np.array([math.cos(ang), math.sin(ang)])
                if not (0.4 <= spot[0] <= 0.88 and -0.5 <= spot[1] <= 0.22) or not _in_survey_view(self.kin, spot):
                    continue
                cost = float(np.linalg.norm(spot - centre[:2])) + 0.5 * float(np.linalg.norm(spot))
                cands.append((cost, spot))
        for _cost, spot in sorted(cands, key=lambda c: c[0])[:12]:
            tcp = np.array([spot[0] + (p[0] - centre[0]), spot[1] + (p[1] - centre[1]), TABLE_Z + 0.015 + hang])
            q_above, ok = self.kin.ik(q_cmd, tcp + np.array([0.0, 0.0, 0.05]), Rnow)
            if not ok or self.kin.collides(q_above):
                continue
            down, ok_d = cart_path(self.kin, q_above, tcp, Rnow, step=0.015)
            if not down:
                continue
            move = self.safe_move(q_cmd, q_above, 'to_relay', held=held)
            back, _ = cart_path(self.kin, down[-1], tcp + np.array([0.0, 0.0, 0.08]), Rnow, step=0.02)
            self.last_relay_spot = spot
            return [*move, Path(down, label='lower'), Grip(1.0, 2, 4, 'drop'), Path(back, label='retreat'), Wait(6, 'settle_part')]
        return []
_SURVEY_CAM = None
SURVEY_Q = np.array([-3.1041, -1.5928, -1.9655, -1.1624, 1.569, 0.4431])
_WRIST_FY = 180.0 / math.tan(math.radians(61.1) / 2.0)

def _in_survey_view(kin, xy) -> bool:
    global _SURVEY_CAM
    if _SURVEY_CAM is None:
        _SURVEY_CAM = kin.wrist_camera(SURVEY_Q)
    cam_p, cam_R = _SURVEY_CAM
    v = cam_R.T @ (np.array([xy[0], xy[1], TABLE_Z + 0.015]) - cam_p)
    if v[2] >= -1e-06:
        return False
    u = 320.0 + _WRIST_FY * v[0] / -v[2]
    w = 180.0 - _WRIST_FY * v[1] / -v[2]
    return bool(40 <= u <= 600 and 30 <= w <= 300)

def ring_pinch(part: PartState) -> tuple[float, float]:
    from .kin import PAD_HALF_W
    r_out, r_in = (0.5 * part.outer_diameter, 0.5 * part.hole)
    d_in = math.sqrt(max(0.0, r_in ** 2 - PAD_HALF_W ** 2))
    return (r_out - d_in, 0.5 * (r_out + d_in))

def lying_bolt(part: PartState, head_xy: np.ndarray, axis: np.ndarray) -> PartState:
    from dataclasses import replace
    a = np.array([axis[0], axis[1], 0.0]) / max(1e-09, float(np.linalg.norm(axis[:2])))
    z = TABLE_Z + 0.5 * part.diameter
    head = np.array([head_xy[0], head_xy[1], TABLE_Z + 0.5 * part.across_flats])
    under = head - a * 0.5 * part.head_height
    tip = under - a * part.length
    tip[2] = z
    centre = 0.5 * (head + tip)
    y = np.cross([0.0, 0.0, 1.0], a)
    R = np.column_stack([a, y, np.cross(a, y)])
    return replace(part, pos=centre, R=R, head=head, under_head=under, tip=tip)

def standing_bolt(part: PartState, xy: np.ndarray) -> PartState:
    from dataclasses import replace
    a = np.array([0.0, 0.0, -1.0])
    head = np.array([xy[0], xy[1], TABLE_Z + 0.5 * part.head_height])
    under = head - a * 0.5 * part.head_height
    tip = under - a * part.length
    R = np.column_stack([a, np.array([0.0, 1.0, 0.0]), np.cross(a, [0.0, 1.0, 0.0])])
    return replace(part, pos=0.5 * (head + tip), R=R, head=head, under_head=under, tip=tip)

def shifted(part: PartState, dxy: np.ndarray) -> PartState:
    from dataclasses import replace
    d = np.array([float(dxy[0]), float(dxy[1]), 0.0])
    return replace(part, pos=part.pos + d, head=None if part.head is None else part.head + d, under_head=None if part.under_head is None else part.under_head + d, tip=None if part.tip is None else part.tip + d)

def flat_at(part: PartState, xy: np.ndarray) -> PartState:
    from dataclasses import replace
    return replace(part, pos=np.array([float(xy[0]), float(xy[1]), TABLE_Z + 0.5 * part.thickness]), R=np.eye(3))

class Planner:

    def __init__(self, kin: Kin, provider) -> None:
        self.kin = kin
        self.skills = Skills(kin)
        self.provider = provider
        self.goals: list = []
        self.attempts: dict[str, int] = {}
        self.current = None
        self.held: Held | None = None
        self._held_fresh = False
        self.need_survey = False
        self.rounds = 0

    def start(self, obs, ex) -> list:
        world = self.provider.world(obs)
        self.kin.set_fixture(*world.fixture)
        self.goals = list(world.goals)
        self.all_goals = list(world.goals)
        if not world.ordered:

            def rank(g):
                seat = world.seats.get(g.seat)
                part = world.parts.get(g.part)
                if g.on and (not g.seat):
                    return 2
                if seat is not None and seat.kind == 'hole_vertical' and (part is not None) and (part.kind == 'bolt'):
                    if CENTRE and (not g.on) and (part.diameter > CENTRE_MIN_D + 1e-06) and (len(world.goals) > 1):
                        return 0
                    return 3 if not g.on else 4
                return 1
            self.goals.sort(key=rank)
        return [Call(self.next_goal, 'next_goal')]

    def _ready(self, q_cmd: np.ndarray, fixture_xy: np.ndarray) -> list:
        p, R = self.kin.fk(q_cmd)
        if R[2, 2] < -0.9:
            return []
        up, _ = cart_path(self.kin, q_cmd, p + np.array([0.0, 0.0, 0.08]), R, step=0.02)
        q_up = up[-1] if up else q_cmd
        y = R[:, 1].copy()
        y[2] = 0.0
        target = np.array([p[0] + 0.5 * (0.55 - p[0]), p[1] * 0.5, FIXTURE_TOP + 0.2])
        best = None
        for yy in (y, -y):
            Rd = tool_frame(DOWN, yy if np.linalg.norm(yy) > 0.001 else np.array([0.0, 1.0, 0.0]))
            for dw in (0.0, math.pi / 2, -math.pi / 2):
                seed = q_up.copy()
                seed[5] += dw
                q, ok = self.kin.ik(seed, target, Rd)
                if not ok or self.kin.collides(q) or self.kin.path_collides(joint_path(q_up, q), every=3):
                    continue
                c = float(np.max(np.abs(q - q_up)))
                if best is None or c < best[0]:
                    best = (c, q)
        if best is None:
            return [Path(up, label='backoff')]
        return [Path(up, label='backoff'), Path(joint_path(q_up, best[1], kin=self.kin), label='ready')]

    def next_goal(self, obs, ex) -> list:
        if not self.goals:
            if getattr(self, 'recover_ok', False) and self.rounds < RECOVER_ROUNDS and hasattr(self.provider, 'unmet') and getattr(self, 'all_goals', None):
                return [Wait(RECOVER_WAIT, 'done_wait'), Call(self.second_round, 'second_round')]
            return []
        if self.need_survey and hasattr(self.provider, 'resurvey_segments'):
            self.need_survey = False
            return self.provider.resurvey_segments(ex) + [Call(self.next_goal, 'after_survey')]
        self.need_survey = False
        self.current = self.goals[0]
        world = self.provider.world(obs)
        key = ('ready', id(self.current), len(self.goals))
        if key not in self.attempts:
            self.attempts[key] = 1
            ready = self._ready(ex.q_cmd, np.array(world.fixture[:2]))
            if ready:
                return ready + [Call(self.next_goal, 'next_goal')]
        part = world.parts[self.current.part]
        seat = world.seats.get(self.current.seat)
        kind = seat.kind if seat is not None else ''
        self.mode = 'place'
        purpose = 'tray'
        if self.current.on and (not self.current.seat) and (part.kind == 'washer'):
            purpose = 'on_bolt'
        elif kind == 'tray' and self.current.pose == 'standing' and (part.kind == 'bolt'):
            purpose = 'stand' if part.tilt > math.radians(55) else 'tray'
        elif kind == 'hole_vertical' and part.kind == 'bolt':
            purpose = 'hole'
            if part.tilt < math.radians(20):
                n = self.attempts[part.name + '_push'] = self.attempts.get(part.name + '_push', 0) + 1
                others = [p for nm, p in world.parts.items() if nm != part.name]
                segs = self.skills.push_over(part, ex.q_cmd, np.array(world.fixture[:2]), others) if n <= 2 else []
                if segs:
                    self.need_survey = True
                    if not getattr(self.provider, 'live', True) and self.skills.last_fallen is not None:
                        world.parts[part.name] = self.skills.last_fallen
                    return segs + [Call(self.next_goal, 'after_push')]
            if part.tilt < math.radians(55):
                self.mode, purpose = ('lay', 'tray')
        elif kind == 'hex_pocket' and part.kind == 'nut':
            purpose = 'pocket'
            if part.tilt > math.radians(30):
                n = self.attempts[part.name + '_tip'] = self.attempts.get(part.name + '_tip', 0) + 1
                if n <= 3:
                    self.need_survey = True
                    segs = self.skills.tip_over(part, ex.q_cmd, np.array(world.fixture[:2]))
                    if not getattr(self.provider, 'live', True):
                        world.parts[part.name] = flat_at(part, self.skills.last_landing)
                    return segs + [Call(self.next_goal, 'after_tip')]
        return self.skills.pick(part, ex.q_cmd, Call(self.after_grasp, 'after_grasp'), purpose, head=not self.current.on or (HEAD_THROUGH and part.diameter > HEAD_THROUGH_MIN_D))

    def second_round(self, obs, ex) -> list:
        self.rounds += 1
        step = int((getattr(obs, 'raw', None) or {}).get('step', 0) or 0)
        if step > RECOVER_LAST_STEP:
            return []
        ready = self._ready(ex.q_cmd, np.array(self.provider.world(obs).fixture[:2]))
        return ready + [Call(self._look_again, 'look_again')]

    def _look_again(self, obs, ex) -> list:
        return self.provider.resurvey_segments(ex) + [Call(self._redo, 'redo')]

    def _redo(self, obs, ex) -> list:
        todo = self.provider.unmet(self.all_goals)
        if not todo:
            return []
        world = self.provider.world(obs)
        self.goals = [g for g in self.all_goals if g in todo] if world.ordered else list(todo)
        self.attempts = {}
        self.held = None
        return [Call(self.next_goal, 'next_goal')]

    def after_grasp(self, obs, ex) -> list:
        g = self.current
        self._held_fresh = False
        if float(obs.gripper) < MISS_GRIP:
            n = self.attempts[g.part] = self.attempts.get(g.part, 0) + 1
            p, R = self.kin.fk(ex.q_cmd)
            back, _ = cart_path(self.kin, ex.q_cmd, p + np.array([0, 0, 0.05]), R, step=0.02)
            if n >= 3:
                self.goals.pop(0)
            return [Grip(1.0, 2, 4, 'open'), Path(back, label='back'), Call(self.next_goal, 'retry')]
        self.held = self._capture(obs, g.part)
        self.grip_at_grasp = float(obs.gripper)
        return self.skills.lift(ex.q_cmd, self.held, extra=0.03) + [Wait(3, 'swing'), Call(self.place, 'place')]

    def _capture(self, obs, name: str) -> Held:
        world = self.provider.world(obs)
        if getattr(self.provider, 'live', True):
            tcp, R = self.kin.fk(np.asarray(obs.joint_pos, float))
            return Held.capture(world.parts[name], tcp, R)
        if self.held is not None and self.held.part.name == name and self._held_fresh:
            return self.held
        tcp, R = self.kin.fk(np.asarray(obs.joint_pos, float))
        self._held_fresh = True
        return Held.capture_model(world.parts[name], tcp, R)

    def place(self, obs, ex) -> list:
        g = self.current
        if float(obs.gripper) < MISS_GRIP <= getattr(self, 'grip_at_grasp', 0.0):
            n = self.attempts[g.part + '_slip'] = self.attempts.get(g.part + '_slip', 0) + 1
            if n >= 3:
                self.goals.pop(0)
            self.need_survey = True
            return [Grip(1.0, 2, 4, 'open'), Call(self.next_goal, 'after_slip')]
        self.held = self._capture(obs, g.part)
        world = self.provider.world(obs)
        seat = world.seats.get(g.seat)
        fxy = np.array(world.fixture[:2])
        if self.mode == 'lay':
            self.need_survey = True
            return self.skills.lay_down(self.held, ex.q_cmd, fxy) + [Call(self.next_goal, 'relay')]
        self.goals.pop(0)
        self.done = [d for d in getattr(self, 'done', []) if d.part != g.part] + [g]
        if g.on and (not g.seat):
            segs = self.skills.washer_on_bolt(self.held, world.parts[g.on], ex.q_cmd, fxy)
            return self._with_held_check(segs, g) + [Call(self.next_goal, 'next_goal')]
        if seat is None:
            raise NotImplementedError(f'goal {g} not supported yet')
        if seat.kind == 'tray' and g.pose == 'standing' and (self.held.part.kind == 'bolt'):
            segs = self.skills.stand_in_tray(self.held, seat, ex.q_cmd, fxy)
            n = self.attempts.get(g.part + '_stand_table', 0)
            if not segs and n < 2:
                self.attempts[g.part + '_stand_table'] = n + 1
                start = np.asarray(world.parts[g.part].pos[:2], float)
                away = start - fxy
                away = away / max(1e-09, float(np.linalg.norm(away)))
                side = np.array([-away[1], away[0]])
                spots = [start + away * d + side * l for d in (0.06, 0.1, 0.14) for l in (0.0, -0.05, 0.05)]
                segs = self.skills.stand_on_table(self.held, ex.q_cmd, spots, fxy)
                if segs:
                    self.goals.insert(0, g)
                    self.need_survey = True
                    if not getattr(self.provider, 'live', True) and self.skills.last_stood is not None:
                        world.parts[g.part] = standing_bolt(world.parts[g.part], self.skills.last_stood)
                    return segs + [Call(self.next_goal, 'restand')]
        elif seat.kind == 'hole_vertical' and self.held.part.kind == 'washer':
            through = [world.parts.get(o.part) for o in self.goals if o.on == g.part]
            rigid = bool(through) and all((b is not None and HEAD_PINCH and HEAD_THROUGH and (b.diameter > HEAD_THROUGH_MIN_D) for b in through))
            segs = self.skills.washer_over(self.held, seat.xy, seat.top_z, ex.q_cmd, fxy, settle=WASHER_SETTLE_UNDER or not through or rigid)
        elif seat.kind == 'tray':
            segs = self.skills.to_tray(self.held, seat, ex.q_cmd)
        elif seat.kind == 'hole_vertical':
            taken = [world.seats[d.seat].xy for d in getattr(self, 'done', []) if d.part != g.part and d.seat != g.seat and (d.seat in world.seats) and (world.seats[d.seat].kind != 'tray')]
            under = world.parts.get(g.on) if g.on else None
            segs = self.skills.to_hole(self.held, seat, ex.q_cmd, fxy, avoid=taken, on_top=float(getattr(under, 'thickness', 0.0) or 0.0) if under is not None else 0.0)
            if segs and CENTRE and self.goals and (not g.on) and (self.held.part.kind == 'bolt') and (self.held.part.diameter > CENTRE_MIN_D + 1e-06):
                part_c, seat_c = (self.held.part, seat)
                segs = segs + [Call(lambda obs, ex, part_c=part_c, seat_c=seat_c: self.skills.centre_head(part_c, seat_c, ex.q_cmd), 'centre_head')]
        elif seat.kind == 'hex_pocket':
            segs = self.skills.to_pocket(self.held, seat, ex.q_cmd, fxy)
        else:
            raise NotImplementedError(f'seat kind {seat.kind}')
        if not segs:
            n = self.attempts.get(g.part + '_relay', 0)
            relay = self.skills.relay_down(self.held, ex.q_cmd, fxy) if n < 2 else []
            if relay:
                self.attempts[g.part + '_relay'] = n + 1
                self.goals.insert(0, g)
                self.need_survey = True
                old = world.parts.get(g.part)
                if not getattr(self.provider, 'live', True) and old is not None:
                    world.parts[g.part] = shifted(old, self.skills.last_relay_spot - old.pos[:2])
                return relay + [Call(self.next_goal, 'relay')]
        return self._with_held_check(segs, g) + [Call(self.next_goal, 'next_goal')]

    def _with_held_check(self, segs: list, g) -> list:
        for i, seg in enumerate(segs):
            if isinstance(seg, Grip) and seg.value > 0.05 or (isinstance(seg, Call) and seg.label == 'loosen'):
                return segs[:i] + [Call(lambda obs, ex, g=g: self._verify_held(obs, ex, g), 'verify_held')] + segs[i:]
        return segs

    def _verify_held(self, obs, ex, g) -> list:
        if not float(obs.gripper) < MISS_GRIP <= getattr(self, 'grip_at_grasp', 0.0):
            return []
        n = self.attempts[g.part + '_drop'] = self.attempts.get(g.part + '_drop', 0) + 1
        ex.queue.clear()
        if n < 3:
            self.goals.insert(0, g)
        self.need_survey = True
        p, R = self.kin.fk(ex.q_cmd)
        up, _ = cart_path(self.kin, ex.q_cmd, p + np.array([0.0, 0.0, 0.05]), R, step=0.02)
        return [Grip(1.0, 2, 4, 'open'), Path(up, label='up'), Call(self.next_goal, 'after_drop')]
