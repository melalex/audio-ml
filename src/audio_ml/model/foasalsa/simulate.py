"""Synthetic free-field scenes for the examples and tests: microphone arrays, plane
waves (static or moving) rendered with exact fractional delays, isotropic diffuse
noise, ideal FOA encoding and a few test signals.

Conventions as in `sh.py` (x forward, y left, z up; az counter-clockwise from +x).
Angles are in radians, positions in meters, signals float64 unless cast by the caller.
"""

from __future__ import annotations

import math

import torch

from audio_ml.model.foasalsa.sh import fibonacci_sphere, sn3d, unit_vector

SPEED_OF_SOUND = 343.0

# --- arrays -------------------------------------------------------------------------


def square_array(side: float) -> torch.Tensor:
    """4 mics at the corners of a horizontal square of `side` meters, `[4, 3]`."""
    h = side / 2
    return torch.tensor(
        [[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]], dtype=torch.float64
    )


def circular_array(n: int, radius: float) -> torch.Tensor:
    """`n` mics evenly spaced on a horizontal circle, the first one on +x, `[n, 3]`."""
    phi = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    return torch.stack(
        [
            radius * torch.cos(phi),
            radius * torch.sin(phi),
            torch.zeros(n, dtype=phi.dtype),
        ],
        dim=-1,
    )


def triangle_array(side: float) -> torch.Tensor:
    """3 mics on an equilateral horizontal triangle with `side` meters edges."""
    return circular_array(3, side / math.sqrt(3))


def tetrahedral_array(radius: float = 0.042) -> torch.Tensor:
    """The (non-planar) capsule layout of TAU-NIGENS' Eigenmike subset, `[4, 3]`."""
    az = torch.deg2rad(torch.tensor([45.0, -45.0, 135.0, -135.0], dtype=torch.float64))
    el = torch.deg2rad(torch.tensor([35.0, -35.0, -35.0, 35.0], dtype=torch.float64))
    return radius * unit_vector(az, el)


def aperture(mics: torch.Tensor) -> float:
    """Largest distance between two mics, meters."""
    return float(torch.cdist(mics, mics).max())


def aliasing_frequency(mics: torch.Tensor, c: float = SPEED_OF_SOUND) -> float:
    """`c / (2 d_min)`: above it the closest mic pair is sampled at more than half a
    wavelength and the array response becomes ambiguous."""
    dist = torch.cdist(mics, mics)
    d_min = float(dist[dist > 0].min())
    return c / (2 * d_min)


# --- rendering ----------------------------------------------------------------------


def _advance(signals: torch.Tensor, advances: torch.Tensor, fs: float) -> torch.Tensor:
    """`signals` `[..., T]` advanced by `advances` seconds `[..., C]` -> `[..., C, T]`
    (exact band-limited fractional shifts, zero-padded so nothing wraps)."""
    t = signals.shape[-1]
    pad = math.ceil(float(advances.abs().max()) * fs) + 8
    n_fft = 1 << (t + 2 * pad - 1).bit_length()
    spec = torch.fft.rfft(torch.nn.functional.pad(signals, (pad, pad)), n=n_fft)
    omega = 2 * math.pi * torch.fft.rfftfreq(n_fft, 1 / fs, dtype=torch.float64)
    shift = torch.polar(
        torch.ones_like(omega), omega * advances[..., None]
    )  # [..., C, F]
    out = torch.fft.irfft(spec[..., None, :] * shift, n=n_fft)
    return out[..., pad : pad + t]


def plane_wave(
    signal: torch.Tensor,
    azimuth: float,
    elevation: float,
    mics: torch.Tensor,
    fs: float,
    c: float = SPEED_OF_SOUND,
) -> torch.Tensor:
    """Free-field plane wave of `signal` `[T]` from (az, el) at `mics` -> `[C, T]`
    (each mic gets the signal as it passes the array origin, advanced by u.r/c)."""
    u = unit_vector(torch.tensor(azimuth, dtype=torch.float64), torch.tensor(elevation))
    return _advance(signal.double(), mics.double() @ u.double() / c, fs)


def plane_waves(
    signals: torch.Tensor,
    directions: torch.Tensor,
    mics: torch.Tensor,
    fs: float,
    c: float = SPEED_OF_SOUND,
) -> torch.Tensor:
    """Sum of plane waves: `signals` `[S, T]` from unit `directions` `[S, 3]`,
    `[C, T]`."""
    advances = directions.double() @ mics.double().T / c  # [S, C]
    return _advance(signals.double(), advances, fs).sum(0)


def moving_source(
    signal: torch.Tensor,
    azimuth: torch.Tensor,
    elevation: torch.Tensor,
    mics: torch.Tensor,
    fs: float,
    block: int = 512,
    c: float = SPEED_OF_SOUND,
) -> torch.Tensor:
    """A plane wave whose direction follows per-sample `azimuth`/`elevation` `[T]`,
    rendered as Hann-windowed blocks (50 % overlap, so they sum to the signal) each
    from the direction at its centre, `[C, T]`."""
    t = signal.shape[-1]
    hop = block // 2
    n_blocks = math.ceil(t / hop) + 1
    padded = torch.nn.functional.pad(signal.double(), (hop, n_blocks * hop + hop - t))
    window = torch.hann_window(block, dtype=torch.float64)  # periodic: COLA at 50 %
    segments = padded.unfold(-1, block, hop)[:n_blocks] * window  # [B, block]
    centres = (torch.arange(n_blocks) * hop).clamp(max=t - 1)
    u = unit_vector(azimuth.double()[centres], elevation.double()[centres])  # [B, 3]
    rendered = _advance(segments, u @ mics.double().T / c, fs)  # [B, C, block]
    out = torch.zeros(mics.shape[0], padded.shape[-1], dtype=torch.float64)
    for i in range(n_blocks):
        out[:, i * hop : i * hop + block] += rendered[i]
    return out[:, hop : hop + t]


def diffuse_noise(
    mics: torch.Tensor,
    n_samples: int,
    fs: float,
    n_waves: int = 512,
    generator: torch.Generator | None = None,
    c: float = SPEED_OF_SOUND,
) -> torch.Tensor:
    """Isotropic diffuse white noise: `n_waves` independent plane waves from a uniform
    spread of directions, unit power per mic, `[C, T]`."""
    noise = torch.randn(n_waves, n_samples, generator=generator, dtype=torch.float64)
    return plane_waves(noise, fibonacci_sphere(n_waves), mics, fs, c) / math.sqrt(
        n_waves
    )


def ideal_foa(
    signal: torch.Tensor, azimuth: torch.Tensor | float, elevation: torch.Tensor | float
) -> torch.Tensor:
    """Ideal SN3D encoding of `signal` `[T]` from a (possibly per-sample) direction,
    `[4, T]` (ACN)."""
    az = torch.as_tensor(azimuth, dtype=torch.float64)
    el = torch.as_tensor(elevation, dtype=torch.float64)
    gains = sn3d(unit_vector(az, el))  # [4] or [T, 4]
    return (
        gains.T * signal.double()
        if gains.ndim == 2
        else gains[:, None] * signal.double()
    )


def ideal_diffuse_foa(
    n_samples: int, n_waves: int = 512, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Ideal SN3D encoding of isotropic diffuse white noise (unit W power), `[4, T]`."""
    noise = torch.randn(n_waves, n_samples, generator=generator, dtype=torch.float64)
    return sn3d(fibonacci_sphere(n_waves)).T @ noise / math.sqrt(n_waves)


# --- signals ------------------------------------------------------------------------


def white_noise(
    n_samples: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    return torch.randn(n_samples, generator=generator, dtype=torch.float64)


def harmonic(
    f0: float,
    n_samples: int,
    fs: float,
    n_harmonics: int = 20,
    fmax: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Harmonic complex (random phases, 1/k amplitudes) - sparse in frequency, like a
    voiced sound; harmonics above `fmax` (default Nyquist) are left out."""
    t = torch.arange(n_samples, dtype=torch.float64) / fs
    out = torch.zeros(n_samples, dtype=torch.float64)
    limit = fmax if fmax is not None else fs / 2
    phases = (
        torch.rand(n_harmonics, generator=generator, dtype=torch.float64) * 2 * math.pi
    )
    for k in range(1, n_harmonics + 1):
        if k * f0 < limit:
            out += torch.sin(2 * math.pi * k * f0 * t + phases[k - 1]) / k
    return out / out.std()


def bursts(
    signal: torch.Tensor, fs: float, on_s: float, off_s: float, offset_s: float = 0.0
) -> torch.Tensor:
    """`signal` gated on/off periodically (10 ms raised-cosine ramps)."""
    t = torch.arange(signal.shape[-1], dtype=torch.float64) / fs
    phase = torch.remainder(t - offset_s, on_s + off_s)
    gate = (phase < on_s).double()
    ramp = int(0.01 * fs)
    kernel = torch.hann_window(2 * ramp + 1, periodic=False, dtype=torch.float64)
    kernel = kernel / kernel.sum()
    gate = torch.nn.functional.conv1d(
        gate[None, None], kernel[None, None], padding=ramp
    )
    return signal * gate[0, 0]
