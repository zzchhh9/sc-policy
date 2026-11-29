from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np
import math
from .kin import FLANGE_STEP, HOME_Q, JOINT_HI, JOINT_LO, MAX_STEP
CHUNK = 16

@dataclass
class Path:
    qs: list[np.ndarray]
    grip: float | None = None
    label: str = ''
    i: int = 0

@dataclass
class Grip:
    value: float
    min_steps: int = 3
    max_steps: int = 12
    label: str = ''
    n: int = 0

@dataclass
class Settle:
    tol: float = 0.004
    max_steps: int = 8
    label: str = ''
    n: int = 0

@dataclass
class Servo:
    q_des: np.ndarray | None = None
    tol: float = 0.002
    max_steps: int = 12
    gain: float = 0.8
    max_offset: float = 0.02
    label: str = ''
    n: int = 0
    best: float = 1000000000.0
    stall: int = 0

@dataclass
class Fine:
    tol: float = 0.0003
    rest: float = 0.003
    max_wait: int = 9
    fix_wait: int = 6
    max_fixes: int = 3
    max_offset: float = 0.02
    no_press: bool = False
    xy_only: bool = False
    label: str = ''
    n: int = 0
    wait: int = 0
    fixes: int = 0
    blocked: bool = False

@dataclass
class ResetOffset:
    label: str = ''

@dataclass
class Wait:
    steps: int
    label: str = ''
    n: int = 0

@dataclass
class Call:
    fn: Callable[[Any, 'Executor'], list]
    label: str = ''

@dataclass
class Executor:
    q_cmd: np.ndarray = field(default_factory=lambda: HOME_Q.copy())
    grip: float = 1.0
    queue: deque = field(default_factory=deque)
    prev_gripper: float | None = None
    log: list = field(default_factory=list)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(6))
    last_wp: np.ndarray = field(default_factory=lambda: HOME_Q.copy())
    kin: Any = None

    def _safe_dq(self, dq: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.kin is None:
            return (dq, True)
        q_new = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
        d = float(np.linalg.norm(self.kin.flange(q_new) - self.kin.flange(self.q_cmd)))
        if d > FLANGE_STEP * 1.1:
            dq = dq * (FLANGE_STEP / d)
            q_new = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
        m_j, m_b = (math.radians(0.5), 0.004)
        if self.kin.safety_violation(q_new, m_j, m_b) is not None and self.kin.safety_violation(self.q_cmd, m_j, m_b) is None:
            self.log.append(('refused', self.kin.safety_violation(q_new, m_j, m_b)))
            return (np.zeros(6), False)
        return (dq, True)

    def push(self, *segs) -> None:
        self.queue.extend(segs)

    def push_front(self, segs: list) -> None:
        self.queue.extendleft(reversed(segs))

    def _emit_path(self, seg: Path, out: list) -> None:
        if seg.grip is not None:
            self.grip = seg.grip
        while seg.i < len(seg.qs) and len(out) < CHUNK:
            self.last_wp = seg.qs[seg.i]
            target = np.clip(seg.qs[seg.i] + self.offset, JOINT_LO, JOINT_HI)
            dq = np.clip(target - self.q_cmd, -MAX_STEP, MAX_STEP)
            dq, ok = self._safe_dq(dq)
            if not ok:
                seg.i = len(seg.qs)
                out.append((dq, self.grip))
                break
            self.q_cmd = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
            out.append((dq, self.grip))
            if np.max(np.abs(target - self.q_cmd)) < 1e-09:
                seg.i += 1

    def act(self, obs: Any, step: int=0) -> list[tuple[np.ndarray, float]]:
        out: list[tuple[np.ndarray, float]] = []
        guard = 0
        while len(out) < CHUNK and guard < 64:
            guard += 1
            if not self.queue:
                break
            seg = self.queue[0]
            if isinstance(seg, Call):
                self.queue.popleft()
                self.log.append((step, 'call', seg.label))
                self.push_front(seg.fn(obs, self) or [])
                continue
            if isinstance(seg, Path):
                self._emit_path(seg, out)
                if seg.i >= len(seg.qs):
                    self.queue.popleft()
                    continue
                break
            if out:
                break
            if isinstance(seg, Grip):
                self.grip = seg.value
                seg.n += 1
                stable = self.prev_gripper is not None and abs(float(obs.gripper) - self.prev_gripper) < 0.003
                if seg.n >= seg.max_steps or (seg.n > seg.min_steps and stable):
                    self.queue.popleft()
                out.append((np.zeros(6), self.grip))
                break
            if isinstance(seg, ResetOffset):
                self.queue.popleft()
                self.offset = np.zeros(6)
                continue
            if isinstance(seg, Servo):
                q_des = self.last_wp if seg.q_des is None else seg.q_des
                e = q_des - np.asarray(obs.joint_pos, float)
                en = float(np.max(np.abs(e)))
                if en < 0.8 * seg.best:
                    seg.best, seg.stall = (en, 0)
                else:
                    seg.stall += 1
                if en < seg.tol or seg.n >= seg.max_steps or seg.stall >= 3:
                    self.queue.popleft()
                    continue
                seg.n += 1
                new = self.q_cmd + seg.gain * e
                new = np.clip(new, q_des - seg.max_offset, q_des + seg.max_offset)
                dq = np.clip(new - self.q_cmd, -MAX_STEP, MAX_STEP)
                dq, ok = self._safe_dq(dq)
                if not ok:
                    self.queue.popleft()
                    continue
                self.q_cmd = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
                self.offset = self.q_cmd - q_des
                out.append((dq, self.grip))
                break
            if isinstance(seg, Fine):
                q = np.asarray(obs.joint_pos, float)
                still = float(np.max(np.abs(np.asarray(obs.joint_vel, float)))) < seg.rest
                seg.n += 1
                if not still and seg.wait < (seg.fix_wait if seg.fixes else seg.max_wait):
                    seg.wait += 1
                    out.append((np.zeros(6), self.grip))
                    break
                q_des = self.last_wp
                p_des, R_des = self.kin.fk(q_des)
                p, _R = self.kin.fk(q)
                err = p_des - p
                if seg.xy_only or (seg.no_press and seg.fixes >= 1 and (err[2] < -0.0007)):
                    seg.blocked = True
                e_pos = float(np.linalg.norm(err[:2] if seg.blocked else err))
                if e_pos < seg.tol or seg.fixes >= seg.max_fixes:
                    self.log.append((step, 'fine', seg.label, round(1000 * e_pos, 2), seg.n, seg.blocked))
                    self.queue.popleft()
                    continue
                if seg.blocked:
                    q_goal, ok = self.kin.ik(q, np.array([p_des[0], p_des[1], p[2] + (0.0 if seg.xy_only else 0.0003)]), R_des)
                    e = q_goal - q if ok else np.zeros(6)
                else:
                    e = q_des - q
                new = np.clip(self.q_cmd + e, q_des - seg.max_offset, q_des + seg.max_offset)
                dq = np.clip(new - self.q_cmd, -MAX_STEP, MAX_STEP)
                dq, ok = self._safe_dq(dq)
                if not ok:
                    self.queue.popleft()
                    continue
                self.q_cmd = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
                self.offset = self.q_cmd - q_des
                seg.fixes += 1
                seg.wait = 0
                out.append((dq, self.grip))
                break
            if isinstance(seg, Settle):
                err = float(np.max(np.abs(np.asarray(obs.joint_pos) - self.q_cmd)))
                if err < seg.tol or seg.n >= seg.max_steps:
                    self.queue.popleft()
                    continue
                seg.n += 1
                out.append((np.zeros(6), self.grip))
                break
            if isinstance(seg, Wait):
                k = min(CHUNK, seg.steps - seg.n)
                out.extend(((np.zeros(6), self.grip) for _ in range(k)))
                seg.n += k
                if seg.n >= seg.steps:
                    self.queue.popleft()
                break
            raise TypeError(f'unknown segment {seg!r}')
        if not out:
            out.append((np.zeros(6), self.grip))
        self.prev_gripper = float(obs.gripper)
        return out
