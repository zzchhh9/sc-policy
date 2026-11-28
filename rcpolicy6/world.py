from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

@dataclass
class PartState:
    name: str
    kind: str
    part_id: str
    pos: np.ndarray
    R: np.ndarray
    diameter: float = 0.0
    length: float = 0.0
    head_height: float = 0.0
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    head: np.ndarray | None = None
    under_head: np.ndarray | None = None
    tip: np.ndarray | None = None

    @property
    def axis(self) -> np.ndarray:
        return self.R[:, 0] if self.kind == 'bolt' else self.R[:, 2]

    @property
    def tilt(self) -> float:
        return math.acos(min(1.0, abs(float(self.axis[2]))))

    @property
    def yaw(self) -> float:
        return math.atan2(self.R[1, 0], self.R[0, 0])

@dataclass
class SeatState:
    seat_id: str
    kind: str
    xy: np.ndarray
    top_z: float
    floor_z: float
    yaw: float
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    half: tuple[float, float] = (0.0, 0.0)

    def to_world(self, local: np.ndarray) -> np.ndarray:
        c, s = (math.cos(self.yaw), math.sin(self.yaw))
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])

    @property
    def long_axis(self) -> np.ndarray:
        c, s = (math.cos(self.yaw), math.sin(self.yaw))
        return np.array([-s, c, 0.0]) if self.half[1] >= self.half[0] else np.array([c, s, 0.0])

@dataclass(frozen=True)
class Goal:
    part: str
    seat: str = ''
    on: str = ''
    pose: str = ''

@dataclass
class WorldState:
    parts: dict[str, PartState]
    seats: dict[str, SeatState]
    goals: list[Goal]
    ordered: bool = False
    fixture: tuple[float, float, float] = (0.0, 0.0, 0.0)
    obstacles: list[PartState] = field(default_factory=list)
