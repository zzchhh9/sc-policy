from __future__ import annotations
import math
import numpy as np
from .world import SeatState
BASE_Z = 0.187
TABLE_Z = -BASE_Z
MM = 0.001
NOMINAL_FIXTURE = (0.594, 0.009, math.radians(-90.0))
FIXTURE_SPEC: dict = {'footprint': [250.0, 230.0], 'height': 115.0, 'base_floor_z': 4.0, 'tray': {'inner_x': [-121.0, -26.0], 'inner_y': [-111.0, 111.0], 'wall': 4.0, 'wall_top_z': 22.0, 'floor_z': 4.0}, 'block': {'x': [-26.0, 125.0], 'y': [-115.0, 115.0], 'top_z': 115.0, 'edge_chamfer': 2.0}, 'bores': [{'id': 'bore_m24', 'xy': [7.2, 86.0], 'diameter': 28.0, 'depth': 75.0, 'mouth_chamfer': 8.0, 'floor_z': 40.0, 'part': 'M24x70'}, {'id': 'bore_m16', 'xy': [7.2, 3.5], 'diameter': 20.0, 'depth': 55.0, 'mouth_chamfer': 8.0, 'floor_z': 60.0, 'part': 'M16x50'}, {'id': 'bore_m30', 'xy': [7.2, -82.5], 'diameter': 35.0, 'depth': 105.0, 'mouth_chamfer': 8.0, 'floor_z': 10.0, 'part': 'M30x100'}], 'hex_pockets': [{'id': 'hex_m30', 'xy': [77.35, 77.5], 'across_flats': 51.0, 'depth': 13.0, 'mouth_chamfer': 4.0, 'floor_z': 102.0, 'part': 'M30 nut'}, {'id': 'hex_m36', 'xy': [77.35, -5.0], 'across_flats': 60.0, 'depth': 15.0, 'mouth_chamfer': 4.0, 'floor_z': 100.0, 'part': 'M36 nut'}, {'id': 'hex_m24', 'xy': [77.35, -82.5], 'across_flats': 41.0, 'depth': 10.0, 'mouth_chamfer': 4.0, 'floor_z': 105.0, 'part': 'M24 nut'}]}

def fixture_keypoints_local(spec: dict=FIXTURE_SPEC) -> np.ndarray:
    top = spec['block']['top_z']
    pts = []
    for b in spec['bores']:
        pts.append((b['xy'][0], b['xy'][1], top))
    for p in spec['hex_pockets']:
        pts.append((p['xy'][0], p['xy'][1], top))
    (bx0, bx1), (by0, by1) = (spec['block']['x'], spec['block']['y'])
    pts += [(bx0, by0, top), (bx1, by0, top), (bx1, by1, top), (bx0, by1, top)]
    tr = spec['tray']
    wall, wtop = (tr['wall'], tr['wall_top_z'])
    (ix0, _ix1), (iy0, iy1) = (tr['inner_x'], tr['inner_y'])
    pts += [(ix0 - wall, iy0 - wall, wtop), (ix0 - wall, iy1 + wall, wtop)]
    pts += [(ix0, iy0, wtop), (ix0, iy1, wtop)]
    fx, fy = spec['footprint']
    pts += [(-fx / 2, -fy / 2, 0.0), (fx / 2, -fy / 2, 0.0), (fx / 2, fy / 2, 0.0), (-fx / 2, fy / 2, 0.0)]
    return np.array(pts, float) * MM
FIXTURE_KP_NAMES = ('bore_m24', 'bore_m16', 'bore_m30', 'hex_m30', 'hex_m36', 'hex_m24', 'block_c0', 'block_c1', 'block_c2', 'block_c3', 'tray_out0', 'tray_out1', 'tray_in0', 'tray_in1', 'foot_c0', 'foot_c1', 'foot_c2', 'foot_c3')

def to_world(pose: tuple[float, float, float], local_xy) -> np.ndarray:
    x, y, yaw = pose
    c, s = (math.cos(yaw), math.sin(yaw))
    lx, ly = (float(local_xy[0]), float(local_xy[1]))
    return np.array([x + c * lx - s * ly, y + s * lx + c * ly])

def to_local(pose: tuple[float, float, float], xy) -> np.ndarray:
    x, y, yaw = pose
    c, s = (math.cos(yaw), math.sin(yaw))
    dx, dy = (float(xy[0]) - x, float(xy[1]) - y)
    return np.array([c * dx + s * dy, -s * dx + c * dy])

def seats_for(pose: tuple[float, float, float], spec: dict=FIXTURE_SPEC) -> dict[str, SeatState]:
    yaw = float(pose[2])
    top = TABLE_Z + spec['block']['top_z'] * MM
    tr = spec['tray']
    centre = to_world(pose, (0.5 * sum(tr['inner_x']) * MM, 0.5 * sum(tr['inner_y']) * MM))
    half = (0.5 * (tr['inner_x'][1] - tr['inner_x'][0]) * MM, 0.5 * (tr['inner_y'][1] - tr['inner_y'][0]) * MM)
    seats = {'tray': SeatState('tray', 'tray', centre, top_z=TABLE_Z + tr['wall_top_z'] * MM, floor_z=TABLE_Z + tr['floor_z'] * MM, yaw=yaw, half=half)}
    for b in spec['bores']:
        seats[b['id']] = SeatState(b['id'], 'hole_vertical', to_world(pose, np.array(b['xy']) * MM), top_z=top, floor_z=TABLE_Z + b['floor_z'] * MM, yaw=yaw, diameter=b['diameter'] * MM, chamfer=b['mouth_chamfer'] * MM)
    for p in spec['hex_pockets']:
        seats[p['id']] = SeatState(p['id'], 'hex_pocket', to_world(pose, np.array(p['xy']) * MM), top_z=top, floor_z=TABLE_Z + p['floor_z'] * MM, yaw=yaw, across_flats=p['across_flats'] * MM, chamfer=p['mouth_chamfer'] * MM, flat_normal_yaw=math.pi / 2 + yaw)
    return seats

def fit_pose_2d(local_xy: np.ndarray, world_xy: np.ndarray, weights: np.ndarray | None=None) -> tuple[float, float, float]:
    w = np.ones(len(local_xy)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ml = (w[:, None] * local_xy).sum(0)
    mw = (w[:, None] * world_xy).sum(0)
    a, b = (local_xy - ml, world_xy - mw)
    sxx = (w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])).sum()
    sxy = (w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum()
    yaw = math.atan2(sxy, sxx)
    c, s = (math.cos(yaw), math.sin(yaw))
    t = mw - np.array([c * ml[0] - s * ml[1], s * ml[0] + c * ml[1]])
    return (float(t[0]), float(t[1]), yaw)
