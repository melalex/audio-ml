"""SALSA features (Nguyen et al., "SALSA: Spatial Cue-Augmented Log-Spectrogram
Features for Polyphonic Sound Event Localization and Detection", arXiv 2110.00275)
for first-order ambisonics.

Ported from the authors' reference implementation
(github.com/thomeou/SALSA, `dataset/salsa_feature_extraction.py`) and vectorized
over batch, frequency and time. Per TF bin:

- 4 log-linear power spectrograms (W, Y, Z, X), `10 log10(max(|S|^2, 1e-10))`.
  STFT bins 1..192 (47 Hz..9 kHz at 24 kHz / 512) are kept one-to-one and bins
  193..255 are averaged into 8 rows, 200 rows in total.
- 3 "eigenvector-based intensity vector" (EIV) channels: the spatial covariance
  `R = mean_t' x x^H` over the 7 frames centred on the bin (wrapped at the clip
  ends) is eigendecomposed. The principal eigenvector `u` of a single plane wave
  is proportional to the SN3D gains `[1, u_y, u_z, u_x]`, so
  `v = Re(u[1:] / u[0]) / ||.||` is its DOA unit vector (in Y, Z, X order).
  `v` is only kept where one source dominates: the bin is above a tracked noise
  floor (`snr_ratio * floor` of the W magnitude) and passes the coherence
  test `lambda_1 > cond_num * lambda_2`. Elsewhere and outside
  `[fmin_doa, fmax_doa]` the EIV is 0.

Deviations from the reference, all off by default for 24 kHz / 512-point FOA:

- The reference disables the coherence test whenever noise-floor tracking is off;
  here the two gates are independent (`cond_num=None` disables the test).
- The reference stores the EIV rows starting at `lower_bin`, which misaligns them
  with the spectrogram rows when `lower_bin > 1`; here row `i` is always bin `i + 1`.
- Per-frequency standardization of the spectrograms (fitted on the dev set in the
  reference) is left to the caller.
"""

from __future__ import annotations

import math

import torch

FOA_CHANNELS = 4
N_SIG_FRAMES = 3  # frames above the floor before it only rises slowly
FLOOR_ALPHA = 0.02
FLOOR_SLOW_SCALE = 0.1
FLOOR_MIN = 1e-6
SNR_RATIO = 1.5
N_TRACKING_FRAMES = 3  # tracked signal: RMS of |W| over this and the previous frames
AMIN = 1e-10


class FoaSalsa:
    """Computes SALSA features from first-order ambisonics (ACN W, Y, Z, X; SN3D).

    Params:
        sample_rate - Hz
        n_fft, hop_length - STFT size/hop (Hann window of `n_fft` samples)
        fmin_doa, fmax_doa - band (Hz) where the EIV channels are computed
        fmax_spectra - upper edge of the one-to-one spectrogram rows (Hz)
        compress_high_freq - average bins above `fmax_spectra` into
            `n_compressed_rows` rows (reference); otherwise keep all bins 1..n_fft/2
        n_compressed_rows - see above
        cond_num - coherence-test threshold on lambda_1 / lambda_2; None disables it
        n_hopframes - covariance over `2 * n_hopframes + 1` frames
        track_noise_floor - gate bins by the tracked noise floor of |W|
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 512,
        hop_length: int = 300,
        fmin_doa: float = 50.0,
        fmax_doa: float = 9000.0,
        fmax_spectra: float = 9000.0,
        compress_high_freq: bool = True,
        n_compressed_rows: int = 8,
        cond_num: float | None = 5.0,
        n_hopframes: int = 3,
        track_noise_floor: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.cond_num = cond_num
        self.n_hopframes = n_hopframes
        self.track_noise_floor = track_noise_floor

        n_bins = n_fft // 2 + 1
        to_bin = n_fft / sample_rate
        nyquist_bin = n_bins - 1
        self.lower_bin = max(1, math.floor(fmin_doa * to_bin))
        self.upper_bin = min(math.floor(fmax_doa * to_bin), nyquist_bin)
        if self.upper_bin <= self.lower_bin:
            raise ValueError("empty [fmin_doa, fmax_doa] band")

        # Spectrogram rows as a [F, n_bins] averaging matrix over the power spectrum.
        if compress_high_freq:
            n_linear = min(math.floor(fmax_spectra * to_bin), nyquist_bin - 1)
            rest = torch.arange(n_linear + 1, nyquist_bin)  # Nyquist dropped
            groups = torch.tensor_split(rest, n_compressed_rows)
            rows = [torch.tensor([b]) for b in range(1, n_linear + 1)]
            rows += [g for g in groups if len(g)]
        else:
            rows = [torch.tensor([b]) for b in range(1, nyquist_bin + 1)]
        weights = torch.zeros(len(rows), n_bins)
        for i, bins in enumerate(rows):
            weights[i, bins] = 1.0 / len(bins)
        self.frequency_weights = weights  # [F, n_bins]
        # EIV row i holds STFT bin i + 1 (aligned with the one-to-one rows).
        if self.upper_bin - 1 > len(rows):
            raise ValueError("fmax_doa above the spectrogram's one-to-one rows")

    @property
    def n_features(self) -> int:
        """F, the number of frequency rows of `compute`'s output."""
        return self.frequency_weights.shape[0]

    def row_frequencies(self) -> torch.Tensor:
        """Centre frequency (Hz) of each of the F output rows."""
        bin_hz = torch.arange(self.n_fft // 2 + 1) * self.sample_rate / self.n_fft
        return self.frequency_weights @ bin_hz.to(self.frequency_weights.dtype)

    def stft(self, foa: torch.Tensor) -> torch.Tensor:
        """`[N, 4, T]` -> complex STFT `[N, 4, n_fft/2 + 1, frames]`."""
        n, c, t = foa.shape
        window = torch.hann_window(self.n_fft, device=foa.device, dtype=foa.dtype)
        spec = torch.stft(
            foa.reshape(n * c, t),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return spec.reshape(n, c, *spec.shape[-2:])

    def compute(self, foa: torch.Tensor) -> torch.Tensor:
        """Computes SALSA features from a batch of FOA-encoded audio

        Params:
            foa - [N, 4, T] FOA batch (ACN W, Y, Z, X; SN3D)
        Returns:
            features - a [N, 7, F, T] tensor of features: log-power spectrograms of
                W, Y, Z, X (dB) then the EIV (Y, Z, X), F = `n_features`, T frames
                of `hop_length` samples.
        """
        if foa.ndim != 3 or foa.shape[1] != FOA_CHANNELS:
            raise ValueError(f"foa must be [N, 4, T], got shape {tuple(foa.shape)}")
        if not foa.is_floating_point():
            raise TypeError(f"foa must be floating point, got {foa.dtype}")

        spec = self.stft(foa)  # [N, 4, B, T]
        power = spec.real**2 + spec.imag**2
        weights = self.frequency_weights.to(foa.device, power.dtype)
        logspec = 10 * torch.log10(
            torch.einsum("fb,ncbt->ncft", weights, power).clamp_min(AMIN)
        )

        eiv = self.eigenvector_features(spec[:, :, self.lower_bin : self.upper_bin])
        spatial = logspec.new_zeros(foa.shape[0], 3, *logspec.shape[-2:])
        row = self.lower_bin - 1
        spatial[:, :, row : row + eiv.shape[2]] = eiv.to(logspec.dtype)
        return torch.cat([logspec, spatial], dim=1)

    def eigenvector_features(self, x: torch.Tensor) -> torch.Tensor:
        """Complex STFT `[N, 4, B, T]` (the DOA band) -> EIV `[N, 3, B, T]`."""
        x = x.to(torch.complex128)  # 4x4 eigendecompositions want the precision
        valid = self.valid_bins(x)
        n, c, b, t = x.shape
        h = self.n_hopframes
        padded = torch.cat([x[..., t - h :], x, x[..., :h]], dim=-1) if h else x
        frames = padded.unfold(-1, 2 * h + 1, 1)  # [N, 4, B, T, 2h+1]
        frames = frames.permute(0, 2, 3, 1, 4)  # [N, B, T, 4, 2h+1]
        cov = frames @ frames.conj().transpose(-1, -2) / (2 * h + 1)  # [N, B, T, 4, 4]
        eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending
        if self.cond_num is not None:
            valid &= eigvals[..., -1] > self.cond_num * eigvals[..., -2]
        u = eigvecs[..., -1]  # [N, B, T, 4]
        ratio = (u[..., 1:] / u[..., :1]).real
        norm = torch.linalg.vector_norm(ratio, dim=-1, keepdim=True)
        v = ratio / norm
        valid &= torch.isfinite(v).all(-1) & (norm[..., 0] > 0)
        v = torch.where(valid[..., None], v, torch.zeros_like(v))
        return v.permute(0, 3, 1, 2)

    def valid_bins(self, x: torch.Tensor) -> torch.Tensor:
        """Noise-floor gate `[N, B, T]` (bool) from the W channel of `x` `[N, 4, B,
        T]`: an up/down floor tracker per bin, which rises slowly once a bin has stayed
        above it for `N_SIG_FRAMES` frames. All True when tracking is off."""
        n, _, b, t = x.shape
        if not self.track_noise_floor:
            return torch.ones(n, b, t, dtype=torch.bool, device=x.device)
        w_power = x[:, 0].abs() ** 2  # [N, B, T]
        tracked = torch.stack(
            [torch.roll(w_power, k, dims=-1) for k in range(N_TRACKING_FRAMES)]
        ).sum(0)  # wraps at the start, like the reference
        tracked = torch.sqrt(tracked / N_TRACKING_FRAMES)

        floor = 0.5 * tracked[..., :5].mean(-1)  # [N, B]
        countdown = torch.full_like(floor, N_SIG_FRAMES)
        valid = torch.empty_like(tracked, dtype=torch.bool)
        for i in range(t):
            mag = tracked[..., i]
            above = mag > floor
            countdown = torch.where(
                above, countdown - 1, torch.full_like(countdown, N_SIG_FRAMES)
            )
            rate = torch.where(
                above,
                torch.where(
                    countdown < 0, 1 + FLOOR_SLOW_SCALE * FLOOR_ALPHA, 1 + FLOOR_ALPHA
                ),
                torch.full_like(floor, 1 - FLOOR_ALPHA),
            )
            floor = (floor * rate).clamp_min(FLOOR_MIN)
            valid[..., i] = mag > SNR_RATIO * floor
        return valid
