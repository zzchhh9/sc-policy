"""Locate the upper rim of a held nut from a calibrated wrist image."""

import numpy as np

from .bolt_alignment import _rim, _sample



def held_center(rgb, camera, center, axis, part):
    if rgb is None or part["hole"] < 0.01 or abs(axis[2]) < 0.995:
        return None
    upper = center + np.sign(axis[2]) * axis * (part["thickness"] / 2)
    px = camera.project(upper)[0]
    if np.any(px < 45) or np.any(px > [595, 315]):
        return None
    luma = rgb.astype(np.float32).mean(axis=2)
    grid = np.arange(-4, 4.1, 0.5)
    shifts = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    jac = camera.project(upper + np.eye(3)[:2] * 0.001) - px
    image_shifts = (shifts @ jac)[:, None, :]
    angles = np.linspace(0, 2 * np.pi, 49)
    # The shaded wall changes polarity with the illumination. Use the magnitude in each
    # angular sector and require the whole rim to constrain both translation dimensions.
    scores = []
    for radius in (0.49 * part["hole"], 0.52 * part["hole"]):
        rim, normal = _rim(upper, radius, camera, angles)
        rim = rim + image_shifts
        edge = np.abs(_sample(luma, rim + 1.4 * normal) - _sample(luma, rim - 1.4 * normal))
        sectors = np.clip(edge, 0, 80).reshape(len(shifts), 8, 6).mean(axis=2)
        scores.append(np.sort(sectors, axis=1)[:, 1:6].mean(axis=1))
    scores = np.max(scores, axis=0)
    peak = int(np.argmax(scores))
    best = shifts[peak]
    far = np.linalg.norm(shifts - best, axis=1) > 2.0
    if scores[peak] < 13 or scores[peak] < scores[far].max() + 2 or np.max(np.abs(best)) >= 4.0:
        return None
    near = np.linalg.norm(shifts - best, axis=1) < 1.6
    weights = np.maximum(0.0, scores - scores[peak] + 3) * near
    delta = np.average(shifts, axis=0, weights=weights) * 0.001
    return center[:2] + delta
