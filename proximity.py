"""Image-space body proximity: each of the nearest three people owns one share."""
from dataclasses import dataclass
import math

import numpy as np

from motion import Reading


@dataclass(frozen=True)
class TargetBox:
    """Normalized camera coordinates; independent of the preview's size."""
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self):
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in self.values):
            raise ValueError("Target coordinates must be finite and between 0 and 1")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Target must have positive width and height")

    @property
    def values(self):
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class Contribution:
    person_index: int
    share: float  # 0.1..1 of this person's own share, before smoothing
    touching: bool
    counted: bool
    measured: bool


def proximity_field(shape, box):
    """1 inside the target, falling to 0 at every frame edge.

    Normalize each gap by the distance from that side of the target to the
    corresponding frame edge. A body's closest pixel sets its contribution.
    """
    height, width = shape[:2]
    xs = np.linspace(0, 1, width, dtype=np.float32)
    ys = np.linspace(0, 1, height, dtype=np.float32)
    dx = np.maximum((box.x1 - xs) / max(box.x1, 1e-9),
                    (xs - box.x2) / max(1 - box.x2, 1e-9))
    dy = np.maximum((box.y1 - ys) / max(box.y1, 1e-9),
                    (ys - box.y2) / max(1 - box.y2, 1e-9))
    return 1 - np.clip(np.maximum(dy[:, None], dx[None, :]), 0, 1)


class ProximityMeter:
    def __init__(self, smoothing=0.6, people_max=3, edge_level=0.1):
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("Smoothing must be positive and finite")
        if not isinstance(people_max, int) or people_max < 1:
            raise ValueError("People maximum must be a positive integer")
        if not math.isfinite(edge_level) or not 0 <= edge_level <= 1:
            raise ValueError("Edge level must be between 0 and 1")
        self.smoothing = smoothing
        self.people_max = people_max
        self.edge_level = edge_level
        self.level = 0.0
        self.last_time = None
        self.field = None
        self.geometry = None

    def update(self, frame, people, now, target_box=None):
        if not math.isfinite(now) or (self.last_time is not None and now <= self.last_time):
            raise ValueError("Timestamps must be finite and increase")
        dt = 0 if self.last_time is None else now - self.last_time
        self.last_time = now
        geometry = (frame.shape[:2], target_box)
        if geometry != self.geometry:
            self.geometry = geometry
            self.field = proximity_field(frame.shape, target_box) if target_box else None
            self.level = dt = 0.0
        scores = []
        for person in people:
            mask = person.mask
            measured = (self.field is not None and mask is not None
                        and mask.shape == self.field.shape and bool(mask.any()))
            nearest = float(self.field[mask.astype(bool)].max()) if measured else 0.0
            # Missing masks can establish presence, but never establish contact.
            share = self.edge_level + (1 - self.edge_level) * nearest if target_box else 0.0
            scores.append((share, measured and nearest == 1.0, measured))
        selected = set(sorted(range(len(scores)), key=lambda i: scores[i][0], reverse=True)
                       [:self.people_max])
        contributions = tuple(Contribution(i, share, touching, i in selected, measured)
                              for i, (share, touching, measured) in enumerate(scores))
        target = min(1.0, sum(scores[i][0] for i in selected) / self.people_max)
        self.level += (target - self.level) * (1 - math.exp(-dt / self.smoothing))
        if not people or target_box is None:
            self.level = 0.0
        return Reading(len(people), 0.0, target, self.level,
                       min(1.0, len(people) / self.people_max), self.people_max, "proximity",
                       contributions, target_box.values if target_box else None)
