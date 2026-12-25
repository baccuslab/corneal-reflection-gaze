"""Self-calibration: find the optical axis in the image from LED agreement.

The reflection of the LED on the camera is close to, but not exactly at, the
image position of the optical axis. Each fiducial LED gives its own gaze
estimate, and those estimates agree when the axis position is right. The offset
between the two is found by minimising the disagreement.

Many frames with different pupil positions are needed. In a single frame the
LEDs also agree when the axis is placed on the pupil itself, because every
estimate is then zero.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .geometry import gaze_azimuth, gaze_elevation

FINE_STEP_PX = 0.05
MAX_CALIBRATION_FRAMES = 2000
# LEDs whose reflection is closer than this to the camera axis along either
# dimension give unstable estimates, because they divide by a tiny displacement.
MIN_MIDPOINT_DEG = 12.0


@dataclass
class Calibration:
    offset: tuple  # (x, y) in pixels
    elevation_disagreement: float  # mean absolute difference between LEDs, degrees
    azimuth_disagreement: float
    initial_elevation_disagreement: float  # the same with zero offset
    initial_azimuth_disagreement: float
    n_frames: int
    at_search_limit: bool


def _mean_disagreement(estimates):
    """Mean |difference| over LED pairs and frames, in degrees.

    `estimates` has shape (candidates, LEDs, frames). Candidates for which most
    estimates are out of range are rejected (NaN).
    """
    pairs = combinations(range(estimates.shape[1]), 2)
    differences = np.concatenate([np.abs(estimates[:, a] - estimates[:, b]) for a, b in pairs], axis=1)
    valid = np.isfinite(differences)
    count = valid.sum(axis=1)
    total = np.where(valid, differences, 0).sum(axis=1)
    mean = np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)
    return np.degrees(np.where(count >= differences.shape[1] / 2, mean, np.nan))


def _elevations(dy, pupil, leds, camera, angles):
    dy = np.atleast_1d(dy)[:, None]
    return np.stack(
        [gaze_elevation(pupil[:, 1], leds[k][:, 1], camera[k][:, 1] + dy, angles[k], clip=False) for k in leds],
        axis=1,
    )


def _azimuths(dx, elevations, pupil, leds, camera, angles):
    dx = np.atleast_1d(dx)[:, None]
    return np.stack(
        [
            gaze_azimuth(pupil[:, 0], leds[k][:, 0], camera[k][:, 0] + dx, elevations[:, i], angles[k], clip=False)
            for i, k in enumerate(leds)
        ],
        axis=1,
    )


def _search(cost, limit):
    """Minimise a 1-D cost on a whole-pixel grid, then on a sub-pixel grid around it."""
    coarse = np.arange(-limit, limit + 1, dtype=float)
    values = cost(coarse)
    if not np.isfinite(values).any():
        raise ValueError(
            "Calibration failed: the LEDs give no usable gaze estimates for any camera offset. "
            "Check the marked positions, the LED names and the geometry file."
        )
    best = coarse[np.nanargmin(values)]
    fine = np.arange(best - 1, best + 1 + FINE_STEP_PX / 2, FINE_STEP_PX)
    values = cost(fine)
    index = np.nanargmin(values)
    return float(fine[index]), float(values[index]), abs(best) >= limit


def _subsample(n):
    return np.unique(np.linspace(0, n - 1, min(n, MAX_CALIBRATION_FRAMES)).astype(int))


def calibrate(pupil, leds, camera, angles, limit=60):
    """Find the (x, y) camera offset that makes the LEDs agree best.

    pupil : (N, 2) pixel positions on the calibration frames
    leds, camera : dicts of (N, 2) arrays, the LED reflections and the camera
        reflection position expected from each LED
    angles : dict of eye-frame LED (elevation, azimuth)
    limit : largest offset searched, in pixels

    Elevation depends only on the y offset, so y is found first and x second.
    """
    if len(leds) < 2:
        raise ValueError("Self-calibration needs at least two LEDs.")
    if len(pupil) == 0:
        raise ValueError("No frames are usable for calibration: every frame is a blink or has a missing LED.")
    rows = _subsample(len(pupil))
    pupil = pupil[rows]
    leds = {k: v[rows] for k, v in leds.items()}
    camera = {k: v[rows] for k, v in camera.items()}
    data = (pupil, leds, camera, angles)

    def elevation_cost(dy):
        return _mean_disagreement(_elevations(dy, *data))

    y, el_after, y_limit = _search(elevation_cost, limit)
    elevations = _elevations(y, *data)

    def azimuth_cost(dx):
        return _mean_disagreement(_azimuths(dx, elevations, *data))

    x, az_after, x_limit = _search(azimuth_cost, limit)
    return Calibration(
        offset=(x, y),
        elevation_disagreement=el_after,
        azimuth_disagreement=az_after,
        initial_elevation_disagreement=float(elevation_cost(0.0)[0]),
        initial_azimuth_disagreement=float(_mean_disagreement(_azimuths(0.0, _elevations(0.0, *data), *data))[0]),
        n_frames=len(pupil),
        at_search_limit=bool(x_limit or y_limit),
    )


def disagreement_maps(pupil, leds, camera, angles, limit=60, step=1.0):
    """Disagreement over a 2-D grid of offsets, for plotting.

    Returns (offsets, elevation map, azimuth map); maps are indexed [y, x].
    """
    rows = _subsample(len(pupil))[:: max(1, min(len(pupil), MAX_CALIBRATION_FRAMES) // 200)]
    data = (pupil[rows], {k: v[rows] for k, v in leds.items()}, {k: v[rows] for k, v in camera.items()}, angles)
    offsets = np.arange(-limit, limit + step / 2, step)
    elevation_map = np.empty((len(offsets), len(offsets)))
    azimuth_map = np.empty_like(elevation_map)
    for i, y in enumerate(offsets):
        elevations = _elevations(y, *data)
        elevation_map[i] = _mean_disagreement(elevations)[0]
        azimuth_map[i] = _mean_disagreement(_azimuths(offsets, elevations, *data))
    return offsets, elevation_map, azimuth_map


def well_placed_leds(angles, midpoint):
    """Names of the LEDs that are far enough from the camera axis in both dimensions."""
    return [k for k, a in angles.items() if np.all(np.abs(np.degrees(midpoint(a))) >= MIN_MIDPOINT_DEG)]
