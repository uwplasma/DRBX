"""Perpendicular boundary grid on the owner mesh."""
from dataclasses import dataclass


@dataclass(frozen=True)
class OwnerWallGrid:
    plane_counts: tuple
    wall_per_plane: int
    deta: float
