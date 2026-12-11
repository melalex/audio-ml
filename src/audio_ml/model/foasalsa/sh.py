"""First-order real spherical harmonics, ACN channel order, SN3D normalization.

Conventions (shared with TAU-NIGENS Spatial Sound Events 2021): x points forward, y
left, z up; azimuth is counter-clockwise from +x (+90 deg = left), elevation is up
from the horizontal plane. A plane wave from unit direction `u` is encoded as

    W = 1,  Y = u_y = sin(az) cos(el),  Z = u_z = sin(el),  X = u_x = cos(az) cos(el)

so the dipoles of an SN3D first-order signal are the DOA vector times W.
"""

from __future__ import annotations

import math

import torch

ACN_CHANNELS = ("W", "Y", "Z", "X")


def unit_vector(azimuth: torch.Tensor, elevation: torch.Tensor) -> torch.Tensor:
    """(az, el) in radians, any shape `S` -> unit vectors `[*S, 3]` (x, y, z)."""
    cos_el = torch.cos(elevation)
    return torch.stack(
        [
            cos_el * torch.cos(azimuth),
            cos_el * torch.sin(azimuth),
            torch.sin(elevation),
        ],
        dim=-1,
    )


def azimuth_elevation(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectors `[*S, 3]` (x, y, z; need not be unit) -> (az, el) in radians."""
    x, y, z = vectors.unbind(-1)
    return torch.atan2(y, x), torch.atan2(z, torch.hypot(x, y))


def sn3d(directions: torch.Tensor) -> torch.Tensor:
    """Unit vectors `[*S, 3]` -> first-order SN3D gains `[*S, 4]` in ACN order."""
    x, y, z = directions.unbind(-1)
    return torch.stack([torch.ones_like(x), y, z, x], dim=-1)


def fibonacci_sphere(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """`n` near-uniformly spread unit vectors `[n, 3]` (golden-angle spiral)."""
    i = torch.arange(n, dtype=dtype) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = math.pi * (1.0 + math.sqrt(5.0)) * i
    r = torch.sqrt(1.0 - z**2)
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)
