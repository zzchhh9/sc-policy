from __future__ import annotations
import math
import numpy as np
from .kin import FLANGE_STEP, JOINT_HI, JOINT_LO, MAX_STEP, Kin
VMAX = 0.048

def _profile(dist: float, vmax: float, ramp: int) -> list[float]:
    if dist <= 1e-09:
        return []
    up = [vmax * k / (ramp + 1) for k in range(1, ramp + 1)]
    edge = sum(up)
    if 2 * edge >= dist:
        n = max(1, math.ceil(dist / (0.5 * vmax)))
        return [dist / n] * n
    cruise = dist - 2 * edge
    n_c = int(cruise // vmax)
    rest = cruise - n_c * vmax
    steps = up + [vmax] * n_c + ([rest] if rest > 1e-09 else []) + up[::-1]
    return steps

def limit_flange(kin: Kin | None, path: list[np.ndarray], q0: np.ndarray, step: float=FLANGE_STEP) -> list[np.ndarray]:
    if kin is None or not path:
        return path
    out: list[np.ndarray] = []
    prev_q = np.asarray(q0, float)
    prev_f = kin.flange(prev_q)
    for q in path:
        f = kin.flange(q)
        k = max(1, math.ceil(float(np.linalg.norm(f - prev_f)) / step))
        for j in range(1, k + 1):
            out.append(prev_q + (q - prev_q) * (j / k))
        prev_q, prev_f = (q, f)
    return out

def joint_path(q0: np.ndarray, q1: np.ndarray, *, vmax: float=VMAX, ramp: int=2, kin: Kin | None=None) -> list[np.ndarray]:
    q0 = np.asarray(q0, float)
    q1 = np.clip(np.asarray(q1, float), JOINT_LO, JOINT_HI)
    dq = q1 - q0
    dist = float(np.max(np.abs(dq)))
    for scale in (1.0, 0.8, 0.6, 0.4):
        steps = _profile(dist, vmax * scale, ramp)
        if not steps:
            return []
        s = np.cumsum(steps) / dist
        path = [q0 + dq * si for si in s]
        if kin is None or kin.tcp_speed_ok(path, q0):
            return limit_flange(kin, path, q0)
    return limit_flange(kin, path, q0)

def cart_path(kin: Kin, q0: np.ndarray, p1: np.ndarray, R1: np.ndarray, *, step: float=0.02, rot_step: float=0.08) -> tuple[list[np.ndarray], bool]:
    q0 = np.asarray(q0, float)
    p0, R0 = kin.fk(q0)
    dist = float(np.linalg.norm(np.asarray(p1) - p0))
    ang = _angle(R0, R1)
    n = max(1, math.ceil(dist / step), math.ceil(ang / rot_step))
    out: list[np.ndarray] = []
    q = q0
    ok_all = True
    for i in range(1, n + 1):
        t = i / n
        p = p0 + (np.asarray(p1) - p0) * t
        R = _slerp(R0, R1, t)
        q_new, ok = kin.ik(q, p, R, iters=40)
        ok_all &= ok
        jump = float(np.max(np.abs(q_new - q)))
        k = max(1, math.ceil(jump / VMAX))
        for j in range(1, k + 1):
            out.append(q + (q_new - q) * j / k)
        q = q_new
    return (limit_flange(kin, out, q0), ok_all)

def hold(n: int, q: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(q, float).copy() for _ in range(n)]

def _angle(R0: np.ndarray, R1: np.ndarray) -> float:
    c = (np.trace(R0.T @ R1) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, c))))

def _slerp(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    Rrel = R0.T @ R1
    ang = _angle(np.eye(3), Rrel)
    if ang < 1e-09:
        return R0.copy()
    axis = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
    nrm = np.linalg.norm(axis)
    if nrm < 1e-09:
        w, v = np.linalg.eigh(Rrel + np.eye(3))
        axis = v[:, np.argmax(w)]
    else:
        axis = axis / nrm
    a = ang * t
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)

def max_step(path: list[np.ndarray], q0: np.ndarray) -> float:
    prev, m = (np.asarray(q0, float), 0.0)
    for q in path:
        m = max(m, float(np.max(np.abs(q - prev))))
        prev = q
    return m
__all__ = ['joint_path', 'cart_path', 'limit_flange', 'hold', 'max_step', 'VMAX', 'MAX_STEP']
