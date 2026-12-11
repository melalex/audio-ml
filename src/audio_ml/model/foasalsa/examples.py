"""Figures showing how A->B conversion and SALSA behave, mostly on synthetic scenes
recorded by planar arrays.

    python -m audio_ml.model.foasalsa.examples <output_dir>
        [--with-dataset [--data-dir DIR]] [--quick]

`--with-dataset` also renders the TAU-NIGENS 2021 comparison. It fetches one eval
clip (FOA + MIC, ~46 MB) into `--data-dir`, which defaults to the repo's
`data/external/tau-nigens-2021/`; pass it explicitly when running from an
installed (non-editable) copy. `--quick` shortens the signals and sweeps (used by
the tests).
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from audio_ml.model.foasalsa import simulate as sim  # noqa: E402
from audio_ml.model.foasalsa.converter import FoaConverter  # noqa: E402
from audio_ml.model.foasalsa.salsa import FoaSalsa  # noqa: E402
from audio_ml.model.foasalsa.sh import ACN_CHANNELS, azimuth_elevation  # noqa: E402

FS = 24000
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")  # categorical slots
INK = "#52514e"
SPEC_CMAP = "Blues"
EIV_CMAP = "RdBu_r"  # diverging, neutral (white) at 0 = rejected bin
CHANNEL_LABELS = [f"log |{c}|²" for c in ACN_CHANNELS] + ["EIV y", "EIV z", "EIV x"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.edgecolor": "#b8b7b2",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
    }
)


class Context:
    def __init__(self, out: Path, quick: bool) -> None:
        self.out = out
        self.quick = quick
        self.seconds = 1.0 if quick else 4.0
        self.generator = torch.Generator().manual_seed(1234)

    @property
    def n(self) -> int:
        return int(self.seconds * FS)

    def save(self, fig: Figure, name: str) -> Path:
        path = self.out / f"{name}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")
        return path


# --- helpers ------------------------------------------------------------------------


def encode(mics: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """`[C, T]` mic signals -> `[1, 4, T]` float32 FOA."""
    return FoaConverter(sample_rate=FS).convert(audio[None].float(), mics.float())


def usable(mics: torch.Tensor) -> float:
    """The array's usable FOA band edge, used as `fmax_doa`."""
    return FoaConverter(sample_rate=FS).max_frequency(mics.float())


def eiv_angles(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`[7, F, T]` SALSA -> (azimuth, elevation) in degrees `[F, T]` + valid mask."""
    y, z, x = features[4], features[5], features[6]
    az, el = azimuth_elevation(torch.stack([x, y, z], dim=-1))
    valid = features[4:].abs().sum(0) > 0
    return torch.rad2deg(az), torch.rad2deg(el), valid


def wrap_deg(d: torch.Tensor) -> torch.Tensor:
    return torch.remainder(d + 180.0, 360.0) - 180.0


def circular_mean_deg(a: torch.Tensor) -> float:
    r = torch.deg2rad(a)
    return math.degrees(
        math.atan2(float(torch.sin(r).mean()), float(torch.cos(r).mean()))
    )


def show_tf(
    ax, image: torch.Tensor, salsa: FoaSalsa, eiv: bool, vmax: float | None = None
):
    """A `[F, T]` SALSA channel on true time/frequency axes (rows are not evenly
    spaced: the top 8 rows each average 8 STFT bins)."""
    times = np.arange(image.shape[-1]) * salsa.hop_length / salsa.sample_rate
    freqs = salsa.row_frequencies().numpy() / 1000
    if eiv:
        kw = {"vmin": -1, "vmax": 1, "cmap": EIV_CMAP}
    else:
        top = float(image.max()) if vmax is None else vmax
        kw = {"vmin": top - 70, "vmax": top, "cmap": SPEC_CMAP}
    return ax.pcolormesh(
        times, freqs, image.numpy(), shading="nearest", rasterized=True, **kw
    )


def plot_salsa(fig, axes, features: torch.Tensor, salsa: FoaSalsa) -> None:
    """All 7 channels; the 4 spectrograms share one dB scale."""
    vmax = float(features[:4].max())
    images = []
    for i, ax in enumerate(axes):
        images.append(show_tf(ax, features[i], salsa, eiv=i >= 4, vmax=vmax))
        ax.set_title(CHANNEL_LABELS[i])
        ax.set_xlabel("time, s")
        if i in (0, 4):
            ax.set_ylabel("frequency, kHz")
    fig.colorbar(images[0], ax=axes[:4], label="dB", shrink=0.9)
    fig.colorbar(
        images[4],
        ax=axes[4:],
        label="EIV (unit vector)",
        location="bottom",
        shrink=0.5,
        aspect=40,
    )


# --- figures ------------------------------------------------------------------------


def fig_pipeline(ctx: Context) -> None:
    """Single broadband source at az 60 deg, el 0, 5 cm square array."""
    mics = sim.square_array(0.05)
    az = math.radians(60)
    source = sim.bursts(sim.white_noise(ctx.n, ctx.generator), FS, 0.6, 0.4, 0.2)
    audio = sim.plane_wave(source, az, 0.0, mics, FS)
    audio = audio + 1e-3 * torch.randn(
        audio.shape, generator=ctx.generator, dtype=audio.dtype
    )
    foa = encode(mics, audio)[0]
    ideal = sim.ideal_foa(source, az, 0.0)

    alias = sim.aliasing_frequency(mics)
    fmax = usable(mics)
    salsa = FoaSalsa(sample_rate=FS, fmax_doa=fmax)
    features = salsa.compute(foa[None])[0]

    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 2])  # type: ignore[misc]
    ax_geo, ax_wave, ax_gain = top.subplots(1, 3, width_ratios=[1, 2, 2])
    ax_geo.scatter(mics[:, 1] * 100, mics[:, 0] * 100, s=60, color=SERIES[0], zorder=3)
    for i, (x, y) in enumerate(mics[:, :2].tolist()):
        ax_geo.annotate(
            f"m{i}", (y * 100, x * 100), xytext=(6, 4), textcoords="offset points"
        )
    ax_geo.annotate(
        "",
        xy=(0, 0),
        xytext=(math.sin(az) * 4, math.cos(az) * 4),
        arrowprops={"arrowstyle": "->", "color": SERIES[1], "lw": 1.5},
    )
    ax_geo.text(
        math.sin(az) * 4.4, math.cos(az) * 4.4, "source\naz 60°", color=INK, ha="center"
    )
    ax_geo.set(
        xlim=(5, -5),
        ylim=(-5, 5),
        aspect="equal",
        xlabel="y (left), cm",
        ylabel="x (front), cm",
        title="planar array (top view)",
    )

    # a 1.5 kHz Gabor pulse from the same direction makes the arrival order visible
    t = torch.arange(96, dtype=torch.float64) / FS - 2e-3
    pulse = torch.cos(2 * math.pi * 1500 * t) * torch.exp(-((t / 4e-4) ** 2))
    pulse_mics = sim.plane_wave(pulse, az, 0.0, mics, FS)
    t_ms = t.numpy() * 1000
    for c in range(mics.shape[0]):
        ax_wave.plot(t_ms, pulse_mics[c].numpy(), color=SERIES[c], label=f"m{c}")
    ax_wave.set(
        title="A-format: a pulse from az 60° hits m0/m3 first (sub-sample delays)",
        xlabel="ms (0 = arrival at array centre)",
        ylabel="amplitude",
        xlim=(-1, 1),
    )
    ax_wave.legend(ncols=4, loc="upper right")

    # per-band gain of each converted channel relative to the ideal encoding
    spec_o = torch.fft.rfft(foa.double())
    spec_i = torch.fft.rfft(ideal)
    freqs = torch.fft.rfftfreq(foa.shape[-1], 1 / FS)
    edges = np.geomspace(60, 12000, 40)
    centres = np.sqrt(edges[:-1] * edges[1:])
    for c, name in enumerate(ACN_CHANNELS):
        if name == "Z":
            continue
        gains = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            k = (freqs >= lo) & (freqs < hi)
            num = (spec_o[c, k] * spec_i[0, k].conj()).sum().real
            gains.append(float(num / (spec_i[0, k].abs() ** 2).sum()))
        truth = float(sim.ideal_foa(torch.ones(1), az, 0.0)[c, 0])
        ax_gain.semilogx(
            centres, gains, color=SERIES[c], label=f"{name} (ideal {truth:.2f})"
        )
        ax_gain.axhline(truth, color=SERIES[c], lw=0.8, ls=":")
    ax_gain.axvline(alias, color=INK, lw=0.8, ls="--")
    ax_gain.text(alias * 1.05, 1.05, f"c/2d = {alias / 1000:.1f} kHz", color=INK)
    ax_gain.set(
        title="B-format gain vs ideal SN3D (Z ≡ 0 for planar)",
        xlabel="Hz",
        ylabel="projection on source",
        ylim=(-0.2, 1.2),
    )
    ax_gain.legend(loc="lower left")

    axes = bottom.subplots(2, 4).ravel()
    plot_salsa(bottom, list(axes[:7]), features, salsa)
    az_deg, _, valid = eiv_angles(features)
    hist_ax = axes[7]
    hist_ax.hist(az_deg[valid].numpy(), bins=np.arange(-180, 181, 5), color=SERIES[0])
    hist_ax.axvline(60, color=SERIES[1], ls="--", lw=1)
    hist_ax.set(
        title=f"EIV azimuth, valid bins ({valid.float().mean():.0%})",
        xlabel="azimuth, deg",
        ylabel="bins",
    )
    bottom.suptitle(
        f"SALSA features (EIV band 50 Hz–{fmax / 1000:.1f} kHz: the usable band)"
    )
    fig.suptitle("01 - A-format -> FOA -> SALSA, single broadband source", fontsize=12)
    ctx.save(fig, "01_pipeline")


def fig_moving_source(ctx: Context) -> None:
    """A source circling the array once; EIV y/x trace sin/cos of the azimuth."""
    mics = sim.circular_array(6, 0.03)
    n = ctx.n * 2
    t = torch.arange(n, dtype=torch.float64) / FS
    az = -math.pi + 2 * math.pi * t / t[-1]
    el = torch.zeros_like(az)
    source = sim.harmonic(220, n, FS, 30, generator=ctx.generator)
    source = source + 0.3 * sim.white_noise(n, ctx.generator)
    audio = sim.moving_source(source, az, el, mics, FS)
    salsa = FoaSalsa(sample_rate=FS, fmax_doa=usable(mics))
    features = salsa.compute(encode(mics, audio))[0]

    az_deg, _, valid = eiv_angles(features)
    frames = features.shape[-1]
    frame_t = np.arange(frames) * salsa.hop_length / FS
    estimate = [
        circular_mean_deg(az_deg[valid[:, i], i]) if valid[:, i].any() else np.nan
        for i in range(frames)
    ]
    truth = np.degrees(
        az[np.minimum(np.arange(frames) * salsa.hop_length, n - 1)].numpy()
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    for ax, ch in zip(axes[0], (4, 6), strict=True):
        im = show_tf(ax, features[ch], salsa, eiv=True)
        ax.set(
            title=CHANNEL_LABELS[ch] + (" ≈ sin(az)" if ch == 4 else " ≈ cos(az)"),
            xlabel="time, s",
            ylabel="frequency, kHz",
        )
    fig.colorbar(im, ax=axes[0, 1])
    ax = axes[1, 0]
    ax.plot(frame_t, truth, color=INK, lw=1, ls="--", label="true")
    ax.scatter(
        frame_t, estimate, s=8, color=SERIES[0], label="EIV (mean over valid bins)"
    )
    ax.set(
        xlabel="time, s",
        ylabel="azimuth, deg",
        title="per-frame azimuth",
        ylim=(-185, 185),
    )
    ax.legend(loc="upper left")
    err = np.abs(wrap_deg(torch.tensor(np.array(estimate) - truth)).numpy())
    ax = axes[1, 1]
    ax.plot(frame_t, err, color=SERIES[0])
    ax.set(
        xlabel="time, s",
        ylabel="|error|, deg",
        title=f"azimuth error (median {np.nanmedian(err):.1f}°)",
    )
    fig.suptitle(
        "02 - moving source, 6-mic circle r = 3 cm: the EIV follows the DOA",
        fontsize=12,
    )
    ctx.save(fig, "02_moving_source")


def fig_elevation_ambiguity(ctx: Context) -> None:
    """A planar array cannot tell +el from -el; its Z channel is identically zero."""
    mics = sim.square_array(0.04)
    salsa = FoaSalsa(sample_rate=FS, fmax_doa=usable(mics))
    source = sim.white_noise(ctx.n, ctx.generator)
    az = math.radians(-120)
    rows = []
    for el_deg in (40.0, -40.0):
        el = math.radians(el_deg)
        audio = sim.plane_wave(source, az, el, mics, FS)
        foa = encode(mics, audio)
        ideal = sim.ideal_foa(source, az, el)[None].float()
        rows.append(
            (el_deg, audio, foa, salsa.compute(foa)[0], salsa.compute(ideal)[0])
        )

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    diff = (rows[0][1] - rows[1][1]).abs().max() / rows[0][1].abs().max()
    for r, (el_deg, _, foa, feat, feat_ideal) in enumerate(rows):
        for col, (f, label) in enumerate(
            ((feat, "converted"), (feat_ideal, "ideal FOA"))
        ):
            ax = axes[r, col]
            _, el_est, valid = eiv_angles(f)
            ax.hist(
                el_est[valid].numpy(), bins=np.arange(-90, 91, 3), color=SERIES[col]
            )
            ax.axvline(el_deg, color=SERIES[1 - col], ls="--", lw=1)
            ax.set(
                title=f"source el {el_deg:+.0f}°: {label}",
                xlabel="EIV elevation, deg",
                ylabel="bins",
                xlim=(-90, 90),
            )
        ax = axes[r, 2]
        rms = foa[0].pow(2).mean(-1).sqrt()
        ax.bar(ACN_CHANNELS, rms.numpy(), color=SERIES[0], width=0.6)
        truth = sim.ideal_foa(torch.ones(1), az, math.radians(el_deg))[:, 0].abs()
        ax.scatter(
            ACN_CHANNELS,
            truth.numpy(),
            color=SERIES[1],
            zorder=3,
            s=30,
            label="ideal |gain|",
        )
        ax.set(title=f"converted FOA RMS, el {el_deg:+.0f}° (broadband)", ylabel="RMS")
        ax.legend()
    fig.suptitle(
        "03 - elevation ambiguity: mic signals for el ±40° differ by "
        f"{float(diff):.1e} (relative), so Z = 0 and the EIV reports el = 0",
        fontsize=12,
    )
    ctx.save(fig, "03_elevation_ambiguity")


def doa_error_vs_frequency(
    mics: torch.Tensor, salsa: FoaSalsa, ctx: Context, noise: float, n_az: int
) -> torch.Tensor:
    """Median |azimuth error| per frequency row over `n_az` source azimuths."""
    source = sim.white_noise(ctx.n // 2, ctx.generator)
    errors = []
    for az_deg in np.linspace(-180, 180, n_az, endpoint=False) + 7:
        audio = sim.plane_wave(source, math.radians(az_deg), 0.0, mics, FS)
        audio = audio + noise * torch.randn(
            audio.shape, generator=ctx.generator, dtype=audio.dtype
        )
        az, _, _ = eiv_angles(salsa.compute(encode(mics, audio))[0])
        errors.append(wrap_deg(az - az_deg).abs().median(-1).values)
    return torch.stack(errors).median(0).values


def fig_aperture(ctx: Context) -> None:
    salsa = FoaSalsa(
        sample_rate=FS,
        fmax_doa=FS / 2 - 1,
        fmax_spectra=FS / 2 - 1,
        cond_num=None,
        track_noise_floor=False,
        compress_high_freq=False,
    )
    freqs = salsa.row_frequencies().numpy()
    n_az = 4 if ctx.quick else 12
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", sharey=True)
    panels = {
        "square arrays, aperture vs aliasing (sensor SNR 20 dB)": [
            ("square 2 cm", sim.square_array(0.02)),
            ("square 5 cm", sim.square_array(0.05)),
            ("square 10 cm", sim.square_array(0.10)),
        ],
        "geometry at ~5 cm (sensor SNR 20 dB); dotted = max_frequency()": [
            ("triangle 5 cm", sim.triangle_array(0.05)),
            ("square 5 cm", sim.square_array(0.05)),
            ("circle 8 × r 2.5 cm", sim.circular_array(8, 0.025)),
        ],
    }
    for ax, (title, arrays) in zip(axes, panels.items(), strict=True):
        for i, (label, mics) in enumerate(arrays):
            err = doa_error_vs_frequency(mics, salsa, ctx, noise=1e-1, n_az=n_az)
            alias = sim.aliasing_frequency(mics)
            fmax = usable(mics)
            ax.semilogx(
                freqs,
                err.numpy(),
                color=SERIES[i],
                label=f"{label}: c/2d {alias / 1e3:.1f}, usable {fmax / 1e3:.1f} kHz",
            )
            ax.axvline(fmax, color=SERIES[i], lw=0.8, ls=":")
        ax.axvline(9000, color=INK, lw=0.8, ls="--")
        ax.text(9300, 150, "paper's\nfmax_doa", color=INK)
        ax.set(title=title, xlabel="frequency, Hz", ylim=(0, 180), xlim=(80, 12000))
        ax.legend(loc="upper left")
    axes[0].set_ylabel("median |azimuth error|, deg")
    fig.suptitle(
        "04 - where a free-field array gives usable FOA: noise-limited at low "
        "frequency, alias-limited above c / 2d",
        fontsize=12,
    )
    ctx.save(fig, "04_aperture_vs_frequency")


def fig_coherence_test(ctx: Context) -> None:
    """Two simultaneous sources: what the single-source test keeps."""
    mics = sim.square_array(0.03)
    alias = usable(mics)
    az_a, az_b = 40.0, -110.0
    n = ctx.n
    scenes = {
        "sparse: two harmonic sources (f0 180 / 247 Hz)": (
            sim.harmonic(180, n, FS, 40, generator=ctx.generator),
            sim.harmonic(247, n, FS, 40, generator=ctx.generator),
        ),
        "overlapping: two white-noise sources": (
            sim.white_noise(n, ctx.generator),
            sim.white_noise(n, ctx.generator),
        ),
    }
    thresholds = (1.0, 5.0, 20.0)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    for r, (title, (sa, sb)) in enumerate(scenes.items()):
        audio = sim.plane_wave(sa, math.radians(az_a), 0, mics, FS) + sim.plane_wave(
            sb, math.radians(az_b), 0, mics, FS
        )
        foa = encode(mics, audio)
        for c, cond in enumerate(thresholds):
            salsa = FoaSalsa(sample_rate=FS, fmax_doa=alias, cond_num=cond)
            az, _, valid = eiv_angles(salsa.compute(foa)[0])
            ax = axes[r, c]
            ax.hist(az[valid].numpy(), bins=np.arange(-180, 181, 4), color=SERIES[0])
            for a in (az_a, az_b):
                ax.axvline(a, color=SERIES[1], ls="--", lw=1)
            band = valid[: int(alias / (FS / salsa.n_fft)) - 1]
            ax.set(
                title=f"cond_num {cond:g}: {band.float().mean():.0%} of band kept",
                xlabel="EIV azimuth, deg",
                ylabel="bins",
            )
        salsa = FoaSalsa(sample_rate=FS, fmax_doa=alias, cond_num=5.0)
        features = salsa.compute(foa)[0]
        ax = axes[r, 3]
        im = show_tf(ax, features[4], salsa, eiv=True)
        ax.set(
            title="EIV y, cond_num 5",
            xlabel="time, s",
            ylabel="frequency, kHz",
            ylim=(0, alias / 1000),
        )
        axes[r, 0].annotate(
            title, (0, 1.18), xycoords="axes fraction", fontsize=10, fontweight="bold"
        )
    fig.colorbar(im, ax=axes[:, 3], shrink=0.6)
    fig.suptitle(
        f"05 - single-source (coherence) test, sources at {az_a:+.0f}° / {az_b:+.0f}°, "
        "3 cm square",
        fontsize=12,
    )
    ctx.save(fig, "05_coherence_test")


def fig_diffuse_noise(ctx: Context) -> None:
    """A source in diffuse noise, SNR sweep, with/without the noise-floor tracker."""
    mics = sim.square_array(0.03)
    alias = usable(mics)
    n = ctx.n
    az_deg = 75.0
    source = sim.bursts(sim.white_noise(n, ctx.generator), FS, 0.5, 0.5, 0.25)
    direct = sim.plane_wave(source, math.radians(az_deg), 0, mics, FS)
    diffuse = sim.diffuse_noise(
        mics, n, FS, n_waves=256 if ctx.quick else 512, generator=ctx.generator
    )
    snrs = [20, 10, 5, 0, -5, -10] if not ctx.quick else [10, 0]
    configs = {
        "coherence test + noise floor (paper)": {
            "cond_num": 5.0,
            "track_noise_floor": True,
        },
        "coherence test only": {"cond_num": 5.0, "track_noise_floor": False},
        "no gating": {"cond_num": None, "track_noise_floor": False},
    }
    results = defaultdict(lambda: ([], []))
    p_direct = direct.pow(2).mean() * 2  # bursts are on half the time
    example = None
    for snr in snrs:
        scale = math.sqrt(p_direct / 10 ** (snr / 10))
        foa = encode(mics, direct + scale * diffuse)
        for label, kw in configs.items():
            salsa = FoaSalsa(sample_rate=FS, fmax_doa=alias, **kw)
            features = salsa.compute(foa)[0]
            az, _, valid = eiv_angles(features)
            kept, err = results[label]
            kept.append(float(valid[: salsa.upper_bin - 1].float().mean()))
            err.append(
                float(wrap_deg(az[valid] - az_deg).abs().median())
                if valid.any()
                else np.nan
            )
            if snr == 0 and label.endswith("(paper)"):
                example = (salsa, features)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for i, (label, (kept, err)) in enumerate(results.items()):
        axes[0].plot(snrs, kept, marker="o", ms=4, color=SERIES[i], label=label)
        axes[1].plot(snrs, err, marker="o", ms=4, color=SERIES[i], label=label)
    axes[0].set(
        xlabel="direct-to-diffuse ratio, dB",
        ylabel="fraction of EIV bins kept",
        title="how much survives the gates",
    )
    axes[1].set(
        xlabel="direct-to-diffuse ratio, dB",
        ylabel="median |azimuth error|, deg",
        title="error of the kept bins",
    )
    axes[1].legend()
    for ax in axes[:2]:
        ax.invert_xaxis()
    assert example is not None
    salsa, features = example
    im = show_tf(axes[2], features[6], salsa, eiv=True)
    axes[2].set(
        title="EIV x at 0 dB (paper gating): only bursts survive",
        xlabel="time, s",
        ylabel="frequency, kHz",
        ylim=(0, alias / 1000),
    )
    fig.colorbar(im, ax=axes[2])
    fig.suptitle(
        f"06 - source (noise bursts, az {az_deg:.0f}°) in diffuse noise, 3 cm square",
        fontsize=12,
    )
    ctx.save(fig, "06_diffuse_noise")


def fig_tau_nigens(
    ctx: Context, data_dir: Path | None = None, clip_name: str = "mix001"
) -> None:
    """Official FOA vs our MIC->FOA conversion on one TAU-NIGENS 2021 eval clip."""
    from audio_ml.data.tau_nigens import DATASET_FOLDER, FRAME_S, TauNigens2021

    root = data_dir or DATASET_FOLDER
    foa_clip = TauNigens2021("eval", "foa", root=root).load(clip_name)
    mic_clip = TauNigens2021("eval", "mic", root=root).load(clip_name)
    seconds = 20 if ctx.quick else 60
    n = seconds * FS
    official = foa_clip.audio[None, :, :n]
    ours = FoaConverter(sample_rate=FS).convert(
        mic_clip.audio[None, :, :n], TauNigens2021.mic_positions()
    )
    alias = usable(TauNigens2021.mic_positions())
    variants = {
        "official FOA, EIV to 9 kHz": (official, FoaSalsa(sample_rate=FS)),
        "ours (free-field) to 9 kHz": (ours, FoaSalsa(sample_rate=FS)),
        f"ours to max_frequency = {alias / 1e3:.1f} kHz": (
            ours,
            FoaSalsa(sample_rate=FS, fmax_doa=alias),
        ),
    }
    gt = defaultdict(list)
    for e in foa_clip.events:
        if e.time_s < seconds:
            gt[e.frame].append(e)

    fig = plt.figure(figsize=(16, 8.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1)  # type: ignore[misc]
    axes = np.array([top.subplots(1, 3), bottom.subplots(1, 3)])
    summary = []
    for i, (label, (foa, salsa)) in enumerate(variants.items()):
        features = salsa.compute(foa)[0]
        az, el, valid = eiv_angles(features)
        frame_t = np.arange(features.shape[-1]) * salsa.hop_length / FS
        ax = axes[0, i]
        tt = np.broadcast_to(frame_t, az.shape)
        ax.scatter(
            tt[valid.numpy()],
            az[valid].numpy(),
            s=0.3,
            alpha=0.25,
            color=SERIES[0],
            rasterized=True,
        )
        times = [e.time_s for evs in gt.values() for e in evs]
        azs = [e.azimuth_deg for evs in gt.values() for e in evs]
        ax.scatter(times, azs, s=4, color=SERIES[1], label="ground truth")
        ax.set(title=label, xlabel="time, s", ylabel="azimuth, deg", ylim=(-185, 185))
        ax.legend(loc="upper right", markerscale=3)
        errs = []
        for frame, evs in gt.items():
            if len(evs) != 1:
                continue
            lo = int(frame * FRAME_S * FS / salsa.hop_length)
            hi = int((frame + 1) * FRAME_S * FS / salsa.hop_length)
            v = valid[:, lo:hi]
            if v.sum() >= 5:
                est = circular_mean_deg(az[:, lo:hi][v])
                errs.append(
                    abs(float(wrap_deg(torch.tensor(est - evs[0].azimuth_deg))))
                )
        summary.append((label, np.median(errs), float(valid.float().mean()), len(errs)))
    for i, (label, med, kept, count) in enumerate(summary):
        axes[0, i].set_title(
            f"{label}\nmedian |az err| {med:.1f}° over {count} "
            f"single-source frames, {kept:.0%} bins kept"
        )

    # magnitude-squared coherence + gain of ours vs official, per channel and band
    spec_o = torch.fft.rfft(official[0].double())
    spec_u = torch.fft.rfft(ours[0].double())
    freqs = torch.fft.rfftfreq(n, 1 / FS)
    edges = np.geomspace(80, 11500, 30)
    centres = np.sqrt(edges[:-1] * edges[1:])
    for c, name in enumerate(ACN_CHANNELS):
        coh, gain = [], []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            k = (freqs >= lo) & (freqs < hi)
            a, b = spec_o[c, k], spec_u[c, k]
            cross = (a * b.conj()).sum().abs() ** 2
            pa, pb = (a.abs() ** 2).sum(), (b.abs() ** 2).sum()
            coh.append(float(cross / (pa * pb)))
            gain.append(float(20 * torch.log10((pb / pa).sqrt())))
        axes[1, 0].semilogx(centres, coh, color=SERIES[c], label=name)
        axes[1, 1].semilogx(centres, gain, color=SERIES[c], label=name)
    for ax in axes[1, :2]:
        ax.axvline(alias, color=INK, lw=0.8, ls=":")
        ax.axvline(9000, color=INK, lw=0.8, ls="--")
        ax.legend(ncols=4)
        ax.set_xlabel("frequency, Hz")
    axes[1, 0].set(
        title="coherence of ours with official (per band)",
        ylabel="coherence",
        ylim=(0, 1.02),
    )
    axes[1, 1].set(
        title="gain of ours relative to official", ylabel="dB", ylim=(-30, 10)
    )
    ax = axes[1, 2]
    labels = [s[0].replace(", ", ",\n") for s in summary]
    ax.barh(labels, [s[1] for s in summary], color=SERIES[0], height=0.5)
    for i, s in enumerate(summary):
        ax.text(s[1] + 0.5, i, f"{s[1]:.1f}°", va="center", color=INK)
    ax.invert_yaxis()
    ax.set(xlabel="median |azimuth error|, deg", title="summary")
    fig.suptitle(
        f"07 - TAU-NIGENS 2021 eval/{clip_name} (first {seconds} s): official FOA vs "
        "our MIC -> FOA conversion (tetrahedral array on a rigid sphere)",
        fontsize=12,
    )
    ctx.save(fig, "07_tau_nigens")


FIGURES: list[Callable[[Context], None]] = [
    fig_pipeline,
    fig_moving_source,
    fig_elevation_ambiguity,
    fig_aperture,
    fig_coherence_test,
    fig_diffuse_noise,
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--with-dataset",
        action="store_true",
        help="also compare against a TAU-NIGENS 2021 eval clip (downloads)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="TAU-NIGENS cache (default: <repo>/data/external/tau-nigens-2021)",
    )
    parser.add_argument(
        "--quick", action="store_true", help="short signals, coarse sweeps"
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(args.output_dir, args.quick)
    for figure in FIGURES:
        figure(ctx)
    if args.with_dataset:
        fig_tau_nigens(ctx, args.data_dir)


if __name__ == "__main__":
    main()
