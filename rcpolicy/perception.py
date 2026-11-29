from __future__ import annotations
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from .fixture_geom import FIXTURE_KP_NAMES, FIXTURE_SPEC, MM, TABLE_Z, fit_pose_2d, fixture_keypoints_local, seats_for, to_local
from .world import PartState, SeatState
W, H = (640, 360)
H_PAD = 384
STRIDE = 4
WRIST_FOVY_DEG = 61.1
FY = H / 2 / math.tan(math.radians(WRIST_FOVY_DEG) / 2)
SURVEY_Q = np.array([-3.1041, -1.5928, -1.9655, -1.1624, 1.569, 0.4431])
GOAL_ARM_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
GOAL_STACK_DW3 = 0.0
PART_CLASSES = ('bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m12', 'nut_m16', 'nut_m20', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m12', 'washer_m16', 'washer_m20', 'washer_m33')
POSE_CATS = ('lying', 'standing', 'head_up', 'leaning', 'on_edge')
N_CLS, N_KP, N_FIX = (len(PART_CLASSES), 2, len(FIXTURE_KP_NAMES))
N_HM = N_CLS + N_KP + N_FIX
C_HM = slice(0, N_HM)
C_OFF_PART = slice(N_HM, N_HM + 2)
C_OFF_KP = slice(N_HM + 2, N_HM + 6)
C_OFF_FIX = slice(N_HM + 6, N_HM + 8)
C_REG_HT = slice(N_HM + 8, N_HM + 12)
C_REG_Z = slice(N_HM + 12, N_HM + 15)
C_REG_YAW = slice(N_HM + 15, N_HM + 17)
C_CAT = slice(N_HM + 17, N_HM + 17 + len(POSE_CATS))
N_OUT = N_HM + 17 + len(POSE_CATS)
HT_SCALE, Z_SCALE = (10.0, 10.0)
CAT_MASK = {'bolt': np.array([0.0, 0.0, 0.0, 0.0, -10000.0]), 'nut': np.array([0.0, -10000.0, -10000.0, 0.0, 0.0]), 'washer': np.array([0.0, -10000.0, -10000.0, 0.0, 0.0])}
KIT = {'bolt_m16x50': dict(shape='bolt', across_flats=0.024, diameter=0.016, length=0.05, head_height=0.01), 'bolt_m24x70': dict(shape='bolt', across_flats=0.036, diameter=0.024, length=0.07, head_height=0.015), 'bolt_m30x100': dict(shape='bolt', across_flats=0.046, diameter=0.03, length=0.1, head_height=0.0187), 'nut_m12': dict(shape='nut', across_flats=0.018, thickness=0.0108, hole=0.012), 'nut_m16': dict(shape='nut', across_flats=0.024, thickness=0.0148, hole=0.016), 'nut_m20': dict(shape='nut', across_flats=0.03, thickness=0.018, hole=0.02), 'nut_m24': dict(shape='nut', across_flats=0.036, thickness=0.0215, hole=0.024), 'nut_m30': dict(shape='nut', across_flats=0.046, thickness=0.0256, hole=0.03), 'nut_m36': dict(shape='nut', across_flats=0.055, thickness=0.031, hole=0.036), 'washer_m12': dict(shape='washer', thickness=0.0025, hole=0.013, outer_diameter=0.024), 'washer_m16': dict(shape='washer', thickness=0.003, hole=0.017, outer_diameter=0.03), 'washer_m20': dict(shape='washer', thickness=0.003, hole=0.021, outer_diameter=0.037), 'washer_m33': dict(shape='washer', thickness=0.005, hole=0.034, outer_diameter=0.06)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_model(pretrained: bool=False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class KPNet(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet34(weights=weights)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.l1, self.l2, self.l3, self.l4 = (r.layer1, r.layer2, r.layer3, r.layer4)
            ch = 128
            self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in (64, 128, 256, 512)])
            self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)) for _ in range(3)])
            self.trunk = nn.Sequential(nn.Conv2d(ch + 2, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
            self.hm = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, N_HM, 1))
            self.rest = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, N_OUT - N_HM, 1))
            nn.init.constant_(self.hm[-1].bias, -2.19)
            self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0)
            self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0)

        def forward(self, x):
            x = (x - self.mean) / self.std
            c1 = self.stem(x)
            c2 = self.l1(c1)
            c3 = self.l2(c2)
            c4 = self.l3(c3)
            c5 = self.l4(c4)
            p = self.lat[3](c5)
            for i, c in ((2, c4), (1, c3), (0, c2)):
                p = F.interpolate(p, size=c.shape[-2:], mode='bilinear', align_corners=False) + self.lat[i](c)
                p = self.smooth[i](p)
            b, _, h, w = p.shape
            ys = torch.linspace(-1, 1, h, device=p.device, dtype=p.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
            xs = torch.linspace(-1, 1, w, device=p.device, dtype=p.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
            f = self.trunk(torch.cat([p, xs, ys], 1))
            return torch.cat([self.hm(f), self.rest(f)], 1)
    return KPNet()

def camera_from_q(kin, q) -> tuple[np.ndarray, np.ndarray]:
    import mujoco
    kin._set(np.asarray(q, float))
    mujoco.mj_camlight(kin.m, kin.d)
    return (kin.d.cam_xpos[kin.cam].copy(), kin.d.cam_xmat[kin.cam].reshape(3, 3).copy())

def lift(uv: np.ndarray, z_plane, cam_pos: np.ndarray, cam_R: np.ndarray) -> np.ndarray:
    uv = np.atleast_2d(np.asarray(uv, float))
    d_cam = np.stack([(uv[:, 0] - W / 2) / FY, -(uv[:, 1] - H / 2) / FY, -np.ones(len(uv))], 1)
    d = d_cam @ cam_R.T
    zp = np.broadcast_to(np.asarray(z_plane, float), (len(uv),))
    t = (zp - cam_pos[2]) / np.where(np.abs(d[:, 2]) < 1e-09, -1e-09, d[:, 2])
    return cam_pos[None, :] + t[:, None] * d

def project(P: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray) -> np.ndarray:
    v = (np.atleast_2d(P) - cam_pos) @ cam_R
    z = -v[:, 2]
    return np.stack([W / 2 + FY * v[:, 0] / z, H / 2 - FY * v[:, 1] / z], 1)

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v

def _rot_bolt(axis: np.ndarray) -> np.ndarray:
    x = _unit(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    z = _unit(ref - x * float(ref @ x))
    return np.column_stack([x, np.cross(z, x), z])

def _rot_z(yaw: float) -> np.ndarray:
    c, s = (math.cos(yaw), math.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def floor_under(pose: tuple[float, float, float], xy) -> float | None:
    loc = to_local(pose, np.asarray(xy, float)[:2]) / MM
    tr, bl = (FIXTURE_SPEC['tray'], FIXTURE_SPEC['block'])
    (ix0, ix1), (iy0, iy1) = (tr['inner_x'], tr['inner_y'])
    if ix0 + 2 <= loc[0] <= ix1 - 2 and iy0 + 2 <= loc[1] <= iy1 - 2:
        return tr['floor_z'] * MM
    fx, fy = FIXTURE_SPEC['footprint']
    if abs(loc[0]) > fx / 2 + 2 or abs(loc[1]) > fy / 2 + 2:
        return 0.0
    (bx0, bx1), (by0, by1) = (bl['x'], bl['y'])
    if bx0 + 4 <= loc[0] <= bx1 - 4 and by0 + 4 <= loc[1] <= by1 - 4:
        for seat in (*FIXTURE_SPEC['bores'], *FIXTURE_SPEC['hex_pockets']):
            if np.hypot(loc[0] - seat['xy'][0], loc[1] - seat['xy'][1]) < 32:
                return None
        return bl['top_z'] * MM
    return None
SNAP_TOL = 0.02
SNAP_LYING = os.environ.get('RC_SNAP_LYING', '1') != '0'
SNAP_LYING_MIN_D = float(os.environ.get('RC_HEAD_MIN_D', '0.025'))

@dataclass
class Detection:
    cls: str
    score: float
    uv: np.ndarray
    pos: np.ndarray
    cat: str
    cat_prob: float
    yaw: float
    head: np.ndarray | None = None
    tip: np.ndarray | None = None
    head_uv: np.ndarray | None = None
    tip_uv: np.ndarray | None = None

@dataclass
class SurveyResult:
    parts: list[PartState]
    fixture: tuple[float, float, float] | None
    seats: dict[str, SeatState]
    fixture_rms_mm: float = float('nan')
    fixture_kps: int = 0
    detections: list[Detection] = field(default_factory=list)

    @property
    def pose(self) -> tuple[float, float, float] | None:
        return self.fixture

@dataclass(frozen=True)
class GoalGuess:
    cls: str
    seat: str = ''
    on: str = ''
    pose: str = ''

class SurveyPerception:

    def __init__(self, weights_dir: str | Path, device: str | None=None, kin=None, part_thresh: float=0.35, kp_thresh: float=0.25, fix_thresh: float=0.3, snap: bool=True) -> None:
        import torch
        from safetensors.torch import load_file
        self.torch = torch
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = build_model(pretrained=False)
        state = load_file(str(Path(weights_dir) / 'kpnet.safetensors'))
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        self.half = self.device.type == 'cuda'
        if self.half:
            self.model = self.model.to(memory_format=torch.channels_last).half()
        self._kin = kin
        self.part_thresh, self.kp_thresh, self.fix_thresh = (part_thresh, kp_thresh, fix_thresh)
        self.snap = snap
        self.fix_local = fixture_keypoints_local()

    @property
    def kin(self):
        if self._kin is None:
            from .kin import Kin
            self._kin = Kin()
        return self._kin

    def infer(self, img: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.array(img, np.uint8, copy=True)).to(self.device, non_blocking=True)
        x = x.permute(2, 0, 1).unsqueeze(0).float()
        x = torch.nn.functional.pad(x, (0, 0, 0, H_PAD - H))
        if self.half:
            x = x.half().contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            out = self.model(x)[0].float()
            hm = torch.sigmoid(out[C_HM])
            peak = torch.nn.functional.max_pool2d(hm[None], 3, 1, 1)[0]
            hm = torch.where(peak == hm, hm, torch.zeros_like(hm))
            out = torch.cat([hm, out[N_HM:]], 0)
        return out.cpu().numpy()

    def decode(self, out: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, max_parts: int=24):
        hm = out[C_HM]
        fix = []
        for k in range(N_FIX):
            ch = hm[N_CLS + N_KP + k]
            i = int(ch.argmax())
            y, x = divmod(i, ch.shape[1])
            s = float(ch[y, x])
            if s >= self.fix_thresh:
                uv = (np.array([x, y]) + out[C_OFF_FIX, y, x]) * STRIDE
                fix.append((k, uv, s))
        kps = []
        for j in range(N_KP):
            ch = hm[N_CLS + j]
            ys, xs = np.nonzero(ch >= self.kp_thresh)
            off = out[C_OFF_KP][2 * j:2 * j + 2]
            kps.append([((np.array([x, y]) + off[:, y, x]) * STRIDE, float(ch[y, x])) for y, x in zip(ys, xs)])
        parts_hm = hm[:N_CLS]
        cs, ys, xs = np.nonzero(parts_hm >= self.part_thresh)
        scores = parts_hm[cs, ys, xs]
        order = np.argsort(-scores)[:max_parts * 2]
        dets: list[Detection] = []
        taken: list[np.ndarray] = []
        for o in order:
            c, y, x, s = (int(cs[o]), int(ys[o]), int(xs[o]), float(scores[o]))
            cell = np.array([x, y], float)
            if any((np.linalg.norm(cell - t) < 2.0 for t in taken)):
                continue
            taken.append(cell)
            cls = PART_CLASSES[c]
            kind = KIT[cls]['shape']
            uv = (cell + out[C_OFF_PART, y, x]) * STRIDE
            z = out[C_REG_Z, y, x] / Z_SCALE
            cat_logits = out[C_CAT, y, x] + CAT_MASK[kind]
            p = np.exp(cat_logits - cat_logits.max())
            p /= p.sum()
            ci = int(p.argmax())
            pos = lift(uv, TABLE_Z + z[0], cam_pos, cam_R)[0]
            det = Detection(cls, s, uv, pos, POSE_CATS[ci], float(p[ci]), 0.0)
            if kind == 'bolt':
                ht = out[C_REG_HT, y, x] * HT_SCALE * STRIDE
                guess = {'head': uv + ht[:2], 'tip': uv + ht[2:]}
                for j, name in enumerate(('head', 'tip')):
                    g = guess[name]
                    best, bd = (None, 6.0 * STRIDE)
                    for kuv, _ks in kps[j]:
                        dd = float(np.linalg.norm(kuv - g))
                        if dd < bd:
                            best, bd = (kuv, dd)
                    kuv = best if best is not None else g
                    zk = z[1] if name == 'head' else z[2]
                    P = lift(kuv, TABLE_Z + zk, cam_pos, cam_R)[0]
                    setattr(det, name, P)
                    setattr(det, name + '_uv', kuv)
                ax = det.head - det.tip
                det.yaw = math.atan2(ax[1], ax[0])
            if kind != 'bolt' and det.cat == 'on_edge':
                sn, cn = out[C_REG_YAW, y, x]
                det.yaw = math.atan2(sn, cn) / 2.0
            elif kind == 'nut':
                sn, cn = out[C_REG_YAW, y, x]
                det.yaw = math.atan2(sn, cn) / 6.0
            dets.append(det)
            if len(dets) >= max_parts:
                break
        return (fix, dets)

    def fit_fixture(self, fix, cam_pos, cam_R, prior: tuple[float, float, float] | None=None):
        if len(fix) < 3:
            return (None, float('nan'), len(fix))
        idx = np.array([k for k, _uv, _s in fix])
        uv = np.array([u for _k, u, _s in fix])
        w = np.array([s for _k, _u, s in fix])
        local = self.fix_local[idx]
        world = lift(uv, TABLE_Z + local[:, 2], cam_pos, cam_R)[:, :2]
        keep = np.ones(len(idx), bool)
        pose = None
        for _ in range(4):
            if keep.sum() < 3:
                break
            pose = fit_pose_2d(local[keep, :2], world[keep], w[keep])
            c, s = (math.cos(pose[2]), math.sin(pose[2]))
            pred = np.stack([pose[0] + c * local[:, 0] - s * local[:, 1], pose[1] + s * local[:, 0] + c * local[:, 1]], 1)
            res = np.linalg.norm(pred - world, axis=1)
            thr = max(0.004, 3.0 * float(np.median(res[keep])))
            new = res < thr
            if (new == keep).all():
                break
            keep = new
        if pose is None:
            return (None, float('nan'), 0)
        c, s = (math.cos(pose[2]), math.sin(pose[2]))
        pred = np.stack([pose[0] + c * local[:, 0] - s * local[:, 1], pose[1] + s * local[:, 0] + c * local[:, 1]], 1)
        res = np.linalg.norm(pred - world, axis=1)[keep]
        return (pose, float(np.sqrt(np.mean(res ** 2)) * 1000.0), int(keep.sum()))

    def perceive(self, wrist_rgb: np.ndarray, joint_pos, cam_pose: tuple[np.ndarray, np.ndarray] | None=None) -> SurveyResult:
        cam_pos, cam_R = cam_pose if cam_pose is not None else camera_from_q(self.kin, joint_pos)
        out = self.infer(wrist_rgb)
        fix, dets = self.decode(out, cam_pos, cam_R)
        pose, rms, n = self.fit_fixture(fix, cam_pos, cam_R)
        if pose is not None and self.snap:
            for d in dets:
                self.snap_standing_bolt(d, pose, cam_pos, cam_R)
                self.snap_lying_bolt(d, pose, cam_pos, cam_R)
        seats = seats_for(pose) if pose is not None else {}
        parts = [self.part_state(d, i) for i, d in enumerate(sorted(dets, key=lambda d: (d.cls, d.pos[0])))]
        return SurveyResult(parts, pose, seats, rms, n, dets)

    @staticmethod
    def snap_lying_bolt(d: Detection, pose, cam_pos, cam_R) -> None:
        k = KIT[d.cls]
        if not SNAP_LYING or k['shape'] != 'bolt' or d.cat != 'lying' or (d.tip_uv is None) or (d.head_uv is None):
            return
        if k.get('diameter', 0.0) <= SNAP_LYING_MIN_D + 1e-06:
            return
        if floor_under(pose, d.head[:2]) != 0.0 or floor_under(pose, d.tip[:2]) != 0.0:
            return
        r_tip, r_head = (0.5 * k['diameter'], 0.5 * k['across_flats'])
        z_tip = r_tip
        z_head = r_head + 0.5 * k['head_height'] * (r_head - r_tip) / k['length']
        if abs(d.tip[2] - TABLE_Z - z_tip) > SNAP_TOL or abs(d.head[2] - TABLE_Z - z_head) > SNAP_TOL:
            return
        tip = lift(d.tip_uv, TABLE_Z + z_tip, cam_pos, cam_R)[0]
        head = lift(d.head_uv, TABLE_Z + z_head, cam_pos, cam_R)[0]
        full = k['length'] + 0.5 * k['head_height']
        ax = head - tip
        n = float(np.linalg.norm(ax))
        if n > 1e-06:
            mid = 0.5 * (head + tip)
            head, tip = (mid + ax / n * 0.5 * full, mid - ax / n * 0.5 * full)
        d.tip, d.head = (tip, head)
        d.pos = lift(d.uv, TABLE_Z + 0.5 * (z_tip + z_head), cam_pos, cam_R)[0]

    @staticmethod
    def snap_standing_bolt(d: Detection, pose, cam_pos, cam_R) -> None:
        if KIT[d.cls]['shape'] != 'bolt' or d.cat != 'standing' or d.tip_uv is None:
            return
        k = KIT[d.cls]
        h = floor_under(pose, d.tip[:2])
        if h is None:
            return
        tip_z = h + k['head_height'] + k['length']
        if abs(d.tip[2] - TABLE_Z - tip_z) > SNAP_TOL:
            return
        d.tip = lift(d.tip_uv, TABLE_Z + tip_z, cam_pos, cam_R)[0]
        if d.head_uv is not None:
            d.head = lift(d.head_uv, TABLE_Z + h + 0.5 * k['head_height'], cam_pos, cam_R)[0]
        d.pos = lift(d.uv, TABLE_Z + h + 0.5 * (k['head_height'] + k['length']), cam_pos, cam_R)[0]

    @staticmethod
    def part_state(det: Detection, index: int) -> PartState:
        k = KIT[det.cls]
        kind = k['shape']
        if kind == 'bolt':
            R = _rot_bolt(det.head - det.tip)
        elif det.cat == 'on_edge':
            axis = np.array([math.cos(det.yaw), math.sin(det.yaw), 0.0])
            x = np.array([0.0, 0.0, 1.0])
            R = np.column_stack([x, np.cross(axis, x), axis])
        else:
            R = _rot_z(det.yaw)
        ps = PartState(name=f'{det.cls}#{index}', kind=kind, part_id=det.cls, pos=det.pos.copy(), R=R, diameter=k.get('diameter', 0.0), length=k.get('length', 0.0), head_height=k.get('head_height', 0.0), across_flats=k.get('across_flats', 0.0), thickness=k.get('thickness', 0.0), hole=k.get('hole', 0.0), outer_diameter=k.get('outer_diameter', 0.0))
        if kind == 'bolt':
            ps.head, ps.tip = (det.head.copy(), det.tip.copy())
            axis = _unit(det.head - det.tip)
            ps.under_head = det.head - axis * 0.5 * k['head_height']
        return ps

    def parse_goal(self, goal_wrist_rgb: np.ndarray, stacked: bool | None=None):
        out = self.infer(goal_wrist_rgb)
        cands = [False] if stacked is None else [stacked]
        best = None
        for st in cands:
            q = GOAL_ARM_Q.copy()
            if st:
                q[5] += GOAL_STACK_DW3
            cam_pos, cam_R = camera_from_q(self.kin, q)
            fix, dets = self.decode(out, cam_pos, cam_R)
            pose, rms, n = self.fit_fixture(fix, cam_pos, cam_R)
            if pose is None:
                continue
            key = rms if n >= 4 else rms + 100.0
            if best is None or key < best[0]:
                best = (key, pose, dets)
        if best is None:
            return ([], None, [])
        _key, pose, dets = best
        return (assign_goals(dets, pose), pose, dets)

def assign_goals(dets: list[Detection], pose: tuple[float, float, float]) -> list[GoalGuess]:
    seats = seats_for(pose)
    top = seats['bore_m16'].top_z
    out: list[GoalGuess] = []
    bores = {k: v for k, v in seats.items() if v.kind == 'hole_vertical'}
    pockets = {k: v for k, v in seats.items() if v.kind == 'hex_pocket'}
    tray = seats['tray']
    placed: dict[int, tuple[str, str]] = {}
    for i, d in enumerate(dets):
        kind = KIT[d.cls]['shape']
        ref = d.pos
        if kind == 'bolt' and d.head is not None:
            ref = d.head
        loc = to_local((tray.xy[0], tray.xy[1], tray.yaw), ref[:2])
        in_tray = abs(loc[0]) <= tray.half[0] + 0.01 and abs(loc[1]) <= tray.half[1] + 0.01 and (ref[2] < tray.top_z + 0.12)
        if kind == 'bolt' and d.head is not None:
            near = min(bores.items(), key=lambda kv: np.linalg.norm(kv[1].xy - d.head[:2]))
            if np.linalg.norm(near[1].xy - d.head[:2]) < 0.02 and d.head[2] > top - 0.03:
                placed[i] = ('bore', near[0])
                continue
            if in_tray:
                placed[i] = ('tray_standing' if d.cat == 'standing' else 'tray', 'tray')
            continue
        if kind == 'nut':
            near = min(pockets.items(), key=lambda kv: np.linalg.norm(kv[1].xy - d.pos[:2]))
            if np.linalg.norm(near[1].xy - d.pos[:2]) < 0.02 and d.pos[2] > top - 0.04:
                placed[i] = ('hex', near[0])
                continue
            if in_tray:
                placed[i] = ('tray', 'tray')
            continue
        near = min(bores.items(), key=lambda kv: np.linalg.norm(kv[1].xy - d.pos[:2]))
        if np.linalg.norm(near[1].xy - d.pos[:2]) < 0.02 and d.pos[2] > top - 0.03:
            placed[i] = ('bore_washer', near[0])
            continue
        if in_tray:
            placed[i] = ('tray', 'tray')
            continue
        for j, b in enumerate(dets):
            if KIT[b.cls]['shape'] == 'bolt' and b.cat == 'standing' and (np.linalg.norm(b.pos[:2] - d.pos[:2]) < 0.02):
                placed[i] = ('on_bolt', str(j))
                break
    washers_on_bore = {seat: dets[i].cls for i, (what, seat) in placed.items() if what == 'bore_washer'}
    for i, (what, seat) in placed.items():
        d = dets[i]
        if what == 'bore':
            out.append(GoalGuess(d.cls, seat, washers_on_bore.get(seat, '')))
        elif what == 'tray_standing':
            out.append(GoalGuess(d.cls, 'tray', '', 'standing'))
        elif what == 'on_bolt':
            out.append(GoalGuess(d.cls, '', dets[int(seat)].cls))
        else:
            out.append(GoalGuess(d.cls, seat))
    return out

def load_config(weights_dir: str | Path) -> dict:
    p = Path(weights_dir) / 'kpnet.json'
    return json.loads(p.read_text()) if p.is_file() else {}
