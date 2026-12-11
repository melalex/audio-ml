"""Feature-level metrics for SALSA: how well the eigenvector-based intensity vector
(EIV) channels of `audio_ml.model.foasalsa.FoaSalsa` agree with DOA labels.

SALSA is an input feature, so this does not score a SELD model. It asks whether the
spatial channels contain the labelled directions, per label frame (100 ms by default):

- Each valid EIV bin in the frame's DOA band is assigned to the nearest labelled
  event of that frame.
- **error_deg**: great-circle angle between an event's label and the mean direction
  of its assigned bins. It is defined when at least `min_bins` bins are assigned.
  For a single-event frame this is the resultant direction of all valid bins.
- **detected**: at least `min_bins` bins, and at least `min_support` of the frame's
  valid bins, lie within `match_threshold_deg` of the label. This is the
  feature-level analogue of DCASE's 20 deg location-aware recall.
- **coverage**: share of the frame's DOA-band bins that passed SALSA's gates.
- **spurious_share**: share of the valid bins farther than the threshold from every
  label: unlabelled interferers, reverberation, aliasing. In frames without labels,
  every valid bin counts as spurious.

With `horizontal=True`, bins and labels are projected onto the horizontal plane
first, which gives azimuth-only metrics. Use it for planar arrays, which cannot
observe elevation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from audio_ml.model.foasalsa.salsa import FoaSalsa
from audio_ml.model.foasalsa.sh import azimuth_elevation, unit_vector

LABEL_FRAME_S = 0.1


# --- EIV geometry -------------------------------------------------------------------


def eiv_directions(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SALSA `[7, F, T]` -> EIV as (x, y, z) vectors `[F, T, 3]` and the valid-bin
    mask `[F, T]` (bins SALSA did not zero)."""
    y, z, x = features[4], features[5], features[6]
    return torch.stack([x, y, z], dim=-1), features[4:].abs().sum(0) > 0


def eiv_angles(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SALSA `[7, F, T]` -> EIV (azimuth, elevation) in degrees `[F, T]` + valid
    mask."""
    directions, valid = eiv_directions(features)
    az, el = azimuth_elevation(directions)
    return torch.rad2deg(az), torch.rad2deg(el), valid


def wrap_deg(d: torch.Tensor) -> torch.Tensor:
    """Angles (deg) wrapped into [-180, 180)."""
    return torch.remainder(d + 180.0, 360.0) - 180.0


def angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Great-circle angle (deg) between direction vectors `[..., 3]` (need not be
    unit length)."""
    a = torch.nn.functional.normalize(a.double(), dim=-1)
    b = torch.nn.functional.normalize(b.double(), dim=-1)
    return torch.rad2deg(torch.acos((a * b).sum(-1).clamp(-1.0, 1.0)))


def horizontal(directions: torch.Tensor) -> torch.Tensor:
    """Directions `[..., 3]` projected onto the horizontal plane, renormalized."""
    flat = directions.clone()
    flat[..., 2] = 0
    return torch.nn.functional.normalize(flat, dim=-1)


# --- labels -------------------------------------------------------------------------


class EventLike(Protocol):
    """Anything shaped like `audio_ml.data.tau_nigens.Event`."""

    @property
    def frame(self) -> int: ...
    @property
    def class_index(self) -> int: ...
    @property
    def track(self) -> int: ...
    @property
    def azimuth_deg(self) -> float: ...
    @property
    def elevation_deg(self) -> float: ...


@dataclass(frozen=True)
class LabelFrames:
    """DOA labels of one clip: one row per (label frame, active event)."""

    frame: np.ndarray  # int
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    class_index: np.ndarray  # int, -1 when unknown
    track: np.ndarray  # int
    n_frames: int  # label frames in the clip, including empty ones
    frame_s: float = LABEL_FRAME_S

    @classmethod
    def from_events(
        cls, events: Iterable[EventLike], n_frames: int, frame_s: float = LABEL_FRAME_S
    ) -> LabelFrames:
        events = list(events)
        return cls(
            frame=np.array([e.frame for e in events], dtype=int),
            azimuth_deg=np.array([e.azimuth_deg for e in events], dtype=float),
            elevation_deg=np.array([e.elevation_deg for e in events], dtype=float),
            class_index=np.array([e.class_index for e in events], dtype=int),
            track=np.array([e.track for e in events], dtype=int),
            n_frames=n_frames,
            frame_s=frame_s,
        )

    @classmethod
    def from_trajectory(
        cls,
        azimuth_deg: Sequence[float] | np.ndarray,
        elevation_deg: Sequence[float] | np.ndarray,
        frame_s: float = LABEL_FRAME_S,
    ) -> LabelFrames:
        """One source, one label per frame (e.g. a synthetic scene)."""
        n = len(azimuth_deg)
        return cls(
            frame=np.arange(n),
            azimuth_deg=np.asarray(azimuth_deg, dtype=float),
            elevation_deg=np.asarray(elevation_deg, dtype=float),
            class_index=np.full(n, -1),
            track=np.zeros(n, dtype=int),
            n_frames=n,
            frame_s=frame_s,
        )

    def directions(self) -> torch.Tensor:
        """Label unit vectors `[E, 3]`."""
        return unit_vector(
            torch.deg2rad(torch.from_numpy(self.azimuth_deg)),
            torch.deg2rad(torch.from_numpy(self.elevation_deg)),
        )

    def moving(self) -> np.ndarray:
        """Per row: the same (track, class) has a different direction in an adjacent
        frame."""
        table = pd.DataFrame(
            {
                "track": self.track,
                "cls": self.class_index,
                "frame": self.frame,
                "az": self.azimuth_deg,
                "el": self.elevation_deg,
            }
        ).sort_values(["track", "cls", "frame"])
        groups = table.groupby(["track", "cls"])[["frame", "az", "el"]]
        moved = pd.Series(False, index=table.index)
        for shift in (1, -1):
            other = groups.shift(shift)
            adjacent = (table["frame"] - other["frame"]).abs() == 1
            changed = (table["az"] != other["az"]) | (table["el"] != other["el"])
            moved |= adjacent & changed
        return moved.sort_index().to_numpy()


# --- evaluation ---------------------------------------------------------------------


def evaluate(
    features: torch.Tensor,
    labels: LabelFrames,
    salsa: FoaSalsa,
    *,
    match_threshold_deg: float = 20.0,
    min_bins: int = 5,
    min_support: float = 0.1,
    horizontal_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score one clip's SALSA `features` `[7, F, T]` against its `labels`.

    Returns (events, frames):
    - events: one row per labelled event and frame, with frame, class_index, track,
      polyphony, moving, n_assigned, support, error_deg, azimuth_error_deg and
      detected
    - frames: one row per label frame (empty ones included), with frame, polyphony,
      n_valid, coverage and spurious_share
    """
    directions, valid = eiv_directions(features)
    lo_row, hi_row = salsa.lower_bin - 1, salsa.upper_bin - 1  # the DOA band
    directions, valid = directions[lo_row:hi_row], valid[lo_row:hi_row]
    label_dirs = labels.directions()
    if horizontal_only:
        directions, label_dirs = horizontal(directions), horizontal(label_dirs)
    moving = labels.moving()
    per_frame = labels.frame_s * salsa.sample_rate / salsa.hop_length
    n_feature_frames = features.shape[-1]

    event_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    rows_by_frame: dict[int, list[int]] = {}
    for i, f in enumerate(labels.frame):
        rows_by_frame.setdefault(int(f), []).append(i)

    for k in range(labels.n_frames):
        lo = min(round(k * per_frame), n_feature_frames)
        hi = min(round((k + 1) * per_frame), n_feature_frames)
        v = valid[:, lo:hi]
        bins = directions[:, lo:hi][v]  # [n, 3]
        n_band = v.numel()
        rows = rows_by_frame.get(k, [])
        spurious = float("nan")
        if rows and len(bins):
            angles = angle_between(bins[:, None], label_dirs[rows][None])  # [n, E]
            nearest = angles.argmin(-1)
            spurious = float(
                (angles.min(-1).values > match_threshold_deg).double().mean()
            )
            for j, row in enumerate(rows):
                assigned = bins[nearest == j]
                support = int((angles[:, j] <= match_threshold_deg).sum())
                error = az_error = float("nan")
                if len(assigned) >= min_bins:
                    mean_dir = assigned.double().sum(0)
                    error = float(angle_between(mean_dir, label_dirs[row]))
                    mean_az = math.degrees(
                        math.atan2(float(mean_dir[1]), float(mean_dir[0]))
                    )
                    az_error = abs(
                        float(wrap_deg(torch.tensor(mean_az - labels.azimuth_deg[row])))
                    )
                event_rows.append(
                    _event_row(
                        labels,
                        row,
                        len(rows),
                        moving[row],
                        len(assigned),
                        support,
                        error,
                        az_error,
                        support >= max(min_bins, min_support * len(bins)),
                    )
                )
        else:
            if len(bins):
                spurious = 1.0
            for row in rows:
                event_rows.append(
                    _event_row(
                        labels,
                        row,
                        len(rows),
                        moving[row],
                        0,
                        0,
                        float("nan"),
                        float("nan"),
                        False,
                    )
                )
        frame_rows.append(
            {
                "frame": k,
                "polyphony": len(rows),
                "n_valid": len(bins),
                "coverage": len(bins) / n_band if n_band else float("nan"),
                "spurious_share": spurious,
            }
        )
    return pd.DataFrame(event_rows, columns=EVENT_COLUMNS), pd.DataFrame(frame_rows)


EVENT_COLUMNS = [
    "frame",
    "class_index",
    "track",
    "polyphony",
    "moving",
    "n_assigned",
    "support",
    "error_deg",
    "azimuth_error_deg",
    "detected",
]


def _event_row(
    labels: LabelFrames,
    row: int,
    polyphony: int,
    moving: bool,
    n_assigned: int,
    support: int,
    error: float,
    az_error: float,
    detected: bool,
) -> dict[str, Any]:
    return {
        "frame": int(labels.frame[row]),
        "class_index": int(labels.class_index[row]),
        "track": int(labels.track[row]),
        "polyphony": polyphony,
        "moving": bool(moving),
        "n_assigned": n_assigned,
        "support": support,
        "error_deg": error,
        "azimuth_error_deg": az_error,
        "detected": bool(detected),
    }


# --- summaries ----------------------------------------------------------------------


def _median(x: np.ndarray) -> float:
    return float(np.median(x)) if len(x) else math.nan


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else math.nan


def _group_summary(events: pd.DataFrame, mask: np.ndarray | None = None) -> dict:
    """Summary over the rows of `events` selected by boolean `mask` (default all)."""
    if mask is None:
        mask = np.ones(len(events), dtype=bool)
    error = events["error_deg"].to_numpy(dtype=float)[mask]
    estimated = ~np.isnan(error)
    az_error = events["azimuth_error_deg"].to_numpy(dtype=float)[mask][estimated]
    return {
        "n_events": int(mask.sum()),
        "detection_rate": _mean(events["detected"].to_numpy(dtype=float)[mask]),
        "estimated_rate": _mean(estimated.astype(float)),
        "median_error_deg": _median(error[estimated]),
        "mean_error_deg": _mean(error[estimated]),
        "median_azimuth_error_deg": _median(az_error),
    }


def summarize(
    events: pd.DataFrame,
    frames: pd.DataFrame,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate `evaluate` tables (one clip or several concatenated): overall, by
    polyphony, by moving/static, and by class. `estimated_rate` is the share of events
    with an error estimate (>= `min_bins` assigned bins); errors are over those."""
    polyphony = frames["polyphony"].to_numpy()
    coverage = frames["coverage"].to_numpy(dtype=float)
    spurious = frames["spurious_share"].to_numpy(dtype=float)[polyphony > 0]
    event_polyphony = events["polyphony"].to_numpy()
    moving = events["moving"].to_numpy(dtype=bool)
    class_index = events["class_index"].to_numpy()
    out: dict[str, Any] = {
        "overall": {
            **_group_summary(events),
            "coverage": float(np.nanmean(coverage)),
            "coverage_labelled": _mean(coverage[polyphony > 0]),
            "coverage_empty": _mean(coverage[polyphony == 0]),
            "spurious_share": _mean(spurious[~np.isnan(spurious)]),
        },
        "by_polyphony": {
            str(p): _group_summary(events, event_polyphony == p)
            for p in sorted(set(event_polyphony.tolist()))
        },
        "by_motion": {
            name: _group_summary(events, moving == flag)
            for name, flag in (("static", False), ("moving", True))
            if (moving == flag).any()
        },
    }
    classes = sorted(c for c in set(class_index.tolist()) if c >= 0)
    if classes:
        out["by_class"] = {
            (class_names[c] if class_names is not None else str(c)): _group_summary(
                events, class_index == c
            )
            for c in classes
        }
    return out
