"""A-format (raw microphone signals) -> first-order ambisonics (B-format, ACN/SN3D).

The array is modelled as omnidirectional pressure microphones in the free field at the
given positions. A plane wave from unit direction `u` reaches microphone `c` (at `r_c`)
`u . r_c / c0` seconds before the array origin, so at frequency `f` the array response
is the steering vector

    a_c(f, u) = exp(+j 2 pi f (u . r_c) / c0).

For every frequency we look for the encoder `E(f)` (4 x C) that maps the steering
vectors of a dense grid of directions onto their SN3D gains `y(u)` (`sh.sn3d`) in the
least-squares sense, Tikhonov-regularized:

    E(f) = (1/D) Y A^H ((1/D) A A^H + beta I)^-1.

`(1/D) A A^H` is the diffuse-field coherence matrix of the array, so `beta` acts as a
white-noise-gain bound relative to a diffuse field: at low frequencies (array much
smaller than the wavelength) the dipoles are tiny pressure differences, and without
`beta` they would be amplified without limit. The regularization shrinks them instead.
Components the geometry cannot observe come out as zero: for a planar array a source
at +el and one at -el give identical signals, so Z is (exactly) zero.

`E(f)` is turned into linear-phase FIR filters (frequency sampling + Hann window) and
applied by FFT convolution; the filter delay is compensated so the output keeps the
input length.
"""

from __future__ import annotations

import math

import torch

from audio_ml.model.foasalsa.sh import fibonacci_sphere, sn3d


class FoaConverter:
    """Converts microphone-array (A-format) audio into SN3D first-order ambisonics.

    Params:
        sample_rate - sample rate of the audio passed to `convert`, Hz
        speed_of_sound - m/s
        n_taps - encoder FIR length (odd); longer gives finer low-frequency detail
        regularization - Tikhonov `beta` relative to the diffuse-field coherence
            matrix; larger is more robust to sensor noise, less selective at low
            frequencies
        n_directions - size of the (Fibonacci) direction grid the LS fit runs over
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        speed_of_sound: float = 343.0,
        n_taps: int = 511,
        regularization: float = 1e-2,
        n_directions: int = 1024,
    ) -> None:
        if n_taps < 3 or n_taps % 2 == 0:
            raise ValueError(f"n_taps must be odd and >= 3, got {n_taps}")
        if regularization <= 0:
            raise ValueError("regularization must be positive")
        self.sample_rate = sample_rate
        self.speed_of_sound = speed_of_sound
        self.n_taps = n_taps
        self.regularization = regularization
        self.n_directions = n_directions
        self._cache: dict[bytes, torch.Tensor] = {}

    def directions(self) -> torch.Tensor:
        """The LS fit's direction grid `[D, 3]`: a Fibonacci sphere plus its mirror
        image in z, so that up/down symmetric (planar) arrays get an exactly zero Z."""
        half = fibonacci_sphere(self.n_directions // 2)
        return torch.cat(
            [half, half * torch.tensor([1.0, 1.0, -1.0], dtype=half.dtype)]
        )

    def encoder_response(self, mics: torch.Tensor, n_freqs: int) -> torch.Tensor:
        """The frequency-domain encoder `E(f)` `[n_freqs, 4, C]` (complex128) on an
        `n_freqs`-point grid from 0 to Nyquist."""
        mics = mics.detach().to("cpu", torch.float64)
        freqs = torch.linspace(0.0, self.sample_rate / 2, n_freqs, dtype=torch.float64)
        dirs = self.directions()  # [D, 3]
        y = sn3d(dirs).to(torch.complex128)  # [D, 4]
        delays = dirs @ mics.T / self.speed_of_sound  # [D, C], seconds of advance
        phase = 2 * math.pi * freqs[:, None, None] * delays.T[None]  # [F, C, D]
        a = torch.polar(torch.ones_like(phase), phase)  # [F, C, D]
        d = dirs.shape[0]
        coherence = a @ a.conj().transpose(1, 2) / d  # [F, C, C]
        eye = torch.eye(mics.shape[0], dtype=torch.complex128)
        # E R = Y^T A^H / D with R Hermitian  =>  R E^H = A Y / D (Y is real).
        e_h = torch.linalg.solve(coherence + self.regularization * eye, a @ y / d)
        return e_h.conj().transpose(1, 2)  # [F, 4, C]

    def encoding_error(
        self, mics: torch.Tensor, n_freqs: int = 257
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """How well the array encodes plane waves: frequencies `[F]` (Hz) and, per ACN
        channel, the normalized squared error of the encoded gains vs the ideal SN3D
        ones over the direction grid `[F, 4]` (0 = perfect, 1 = no information; at
        low frequencies the dipole error is the regularization's shrinkage)."""
        mics = mics.detach().to("cpu", torch.float64)
        freqs = torch.linspace(0.0, self.sample_rate / 2, n_freqs, dtype=torch.float64)
        dirs = self.directions()
        y = sn3d(dirs).T  # [4, D]
        phase = 2 * math.pi * freqs[:, None, None] * (dirs @ mics.T).T[None]
        a = torch.polar(torch.ones_like(phase), phase / self.speed_of_sound)
        encoded = self.encoder_response(mics, n_freqs) @ a  # [F, 4, D]
        error = (encoded - y).abs().pow(2).mean(-1) / y.pow(2).mean(-1)
        return freqs, error

    def max_frequency(self, mics: torch.Tensor, tolerance: float = 0.3) -> float:
        """Upper edge (Hz) of the band where the array's FOA is usable: the first
        frequency, above the most accurate one, where an observable channel's
        `encoding_error` exceeds `tolerance`. Channels that never get below
        `tolerance` (Z of a planar array) are ignored. Typically a little below
        the spatial-aliasing frequency, and lower still for ring arrays, whose
        W response has a Bessel null."""
        freqs, error = self.encoding_error(mics)
        observable = error.min(0).values < tolerance
        worst = error[:, observable].max(-1).values
        best = int(worst.argmin())
        above = torch.nonzero(worst[best:] > tolerance)
        if len(above) == 0:
            return float(freqs[-1])
        return float(freqs[best + int(above[0]) - 1])

    def filters(self, mics: torch.Tensor) -> torch.Tensor:
        """Encoder FIR filters `[4, C, n_taps]` (float64) for array `mics` `[C, 3]`."""
        key = mics.detach().to("cpu", torch.float64).numpy().tobytes()
        if key not in self._cache:
            n_fft = self.n_taps + 1
            response = self.encoder_response(mics, n_fft // 2 + 1)  # [F, 4, C]
            h = torch.fft.irfft(response, n=n_fft, dim=0)  # zero-phase, circular
            h = torch.roll(h, n_fft // 2, dims=0)[1:]  # causal, centred at n_taps // 2
            h = (
                h
                * torch.hann_window(self.n_taps + 2, periodic=False, dtype=h.dtype)[
                    1:-1, None, None
                ]
            )
            self._cache[key] = h.permute(1, 2, 0).contiguous()
        return self._cache[key]

    def convert(self, audio: torch.Tensor, mics: torch.Tensor) -> torch.Tensor:
        """Converts audio from MIC format (A-format) into First-Order Ambisonics (FOA)
        a.k.a. B-format using the SN3D convention

        Params:
            audio - an input multichannel audio [N, C, T] batch
            mics - a [C, 3] tensor of relative microphone (x, y, z) coordinates, in
                meters
        Returns:
            foa - output [N, 4, T] batch in FOA format (ACN channel order W, Y, Z, X).
        """
        if audio.ndim != 3:
            raise ValueError(f"audio must be [N, C, T], got shape {tuple(audio.shape)}")
        if mics.ndim != 2 or mics.shape[1] != 3:
            raise ValueError(f"mics must be [C, 3], got shape {tuple(mics.shape)}")
        if audio.shape[1] != mics.shape[0]:
            raise ValueError(
                f"audio has {audio.shape[1]} channels but {mics.shape[0]} mics given"
            )
        if mics.shape[0] < 2:
            raise ValueError("at least two microphones are needed")
        if not audio.is_floating_point():
            raise TypeError(f"audio must be floating point, got {audio.dtype}")

        n_samples = audio.shape[-1]
        h = self.filters(mics).to(audio.device, audio.dtype)  # [4, C, K]
        n_fft = 1 << (n_samples + self.n_taps - 1 - 1).bit_length()
        spectrum = torch.fft.rfft(audio, n=n_fft)  # [N, C, F]
        response = torch.fft.rfft(h, n=n_fft)  # [4, C, F]
        out = torch.fft.irfft(torch.einsum("ncf,ocf->nof", spectrum, response), n=n_fft)
        delay = self.n_taps // 2
        return out[..., delay : delay + n_samples]
