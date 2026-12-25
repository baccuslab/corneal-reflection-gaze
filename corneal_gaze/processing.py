"""Turn tracked pixel positions into gaze: blinks, occlusions, calibration, manual edits."""

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import filtfilt

from .calibration import Calibration, calibrate, well_placed_leds
from .geometry import apparent_midpoint, eye_to_world, gaze_angles

BLINK_METHODS = ("LEDs + pupil", "Lamp", "Either")
BLINK, INTERPOLATE, EXTRAPOLATE = "blink", "interpolate", "extrapolate"


@dataclass
class GazeSettings:
    """Processing settings; the defaults are the ones shown in the GUI."""

    led_threshold: float = 30  # px an LED may move from its reference position
    led_highpass: int = 0  # frames; remove slow LED drift before thresholding, 0 = off
    pupil_threshold: float = 0.7  # fractional change in pupil area
    pupil_highpass: int = 10  # frames; remove slow pupil dilation first, 0 = off
    blink_method: str = BLINK_METHODS[0]
    lamp_threshold: float = 0.5  # blink if the lamp area is below this fraction of its median
    blink_gap: int = 10  # merge blinks separated by this many frames or fewer
    blink_pad: int = 3  # frames added before each blink
    offset_limit: int = 60  # px, calibration search range

    def __post_init__(self):
        if self.blink_method not in BLINK_METHODS:
            raise ValueError(f"blink_method must be one of {BLINK_METHODS}")


@dataclass
class Edit:
    """A manual correction covering frames `start` to `stop` (inclusive array rows)."""

    kind: str
    start: int
    stop: int


@dataclass
class GazeResult:
    """Gaze per frame, in degrees, as (elevation, azimuth) columns. Blinks are NaN."""

    frame_idxs: np.ndarray
    leds: list
    eye: dict  # per LED plus "mean": gaze relative to the camera axis
    world: dict  # the same in rig coordinates
    blinks: np.ndarray
    manual_blinks: np.ndarray
    interpolated: np.ndarray
    reconstructed: dict  # per LED: frames where its position came from the other LEDs
    pupil: np.ndarray  # after interpolation over pupil artefacts
    pupil_change: np.ndarray
    led_positions: dict  # after reconstruction
    led_displacement: dict
    calibration: Calibration
    settings: GazeSettings
    edits: list = field(default_factory=list)


def default_leds(tracking, geometry):
    """LEDs to use when the user has not chosen: tracked, in the geometry, well placed."""
    angles = {k: v for k, v in geometry.led_angles.items() if k in tracking.leds}
    good = well_placed_leds(angles, apparent_midpoint)
    return good if len(good) >= 2 else list(angles)


def _highpass(signal, width):
    """|signal - moving average|, with NaNs bridged for the filter only."""
    if width <= 1:
        return np.abs(signal)
    filled = interpolate_missing(signal, np.isnan(signal))
    pad = min(3 * width, len(filled) - 1)
    low = filtfilt(np.ones(width) / width, 1, filled, padlen=pad)
    return np.where(np.isnan(signal), np.nan, np.abs(signal - low))


def interpolate_missing(signal, missing):
    """Linear interpolation over the `missing` samples of a 1-D signal."""
    missing = missing | np.isnan(signal)
    if not missing.any() or missing.all():
        return signal.copy()
    rows = np.arange(len(signal))
    result = signal.copy()
    result[missing] = np.interp(rows[missing], rows[~missing], signal[~missing])
    return result


def merge_blinks(blinks, gap, pad):
    """Join blinks separated by `gap` frames or fewer and extend each start by `pad`."""
    blinks = np.asarray(blinks, dtype=bool).copy()
    rows = np.flatnonzero(blinks)
    for a, b in zip(rows[:-1], rows[1:]):
        if 1 < b - a <= gap + 1:
            blinks[a:b] = True
    starts = np.flatnonzero(blinks & ~np.r_[False, blinks[:-1]])
    for start in starts:
        blinks[max(0, start - pad) : start] = True
    return blinks


def _reconstruct(leds, occluded, usable):
    """Fill single occluded LEDs from the visible ones using their usual spacing."""
    names = list(leds)
    fixed = {k: v.copy() for k, v in leds.items()}
    reconstructed = {k: np.zeros(len(usable), dtype=bool) for k in names}
    if not usable.any():
        return fixed, reconstructed
    n_occluded = sum(occluded[k].astype(int) for k in names)
    for name in names:
        rows = occluded[name] & (n_occluded == 1)
        if not rows.any():
            continue
        others = [k for k in names if k != name]
        spacing = [np.median(leds[name][usable] - leds[k][usable], axis=0) for k in others]
        fixed[name][rows] = np.mean([leds[k][rows] + s for k, s in zip(others, spacing)], axis=0)
        reconstructed[name] = rows
    return fixed, reconstructed


def compute_gaze(tracking, geometry, leds=None, settings=None, edits=()):
    """Compute gaze from tracked positions and the rig geometry."""
    settings = settings or GazeSettings()
    leds = list(leds) if leds else default_leds(tracking, geometry)
    for name in leds:
        if name not in tracking.leds:
            raise ValueError(f"LED '{name}' was not tracked. Tracked LEDs: {', '.join(tracking.leds)}.")
        if name not in geometry.leds:
            raise ValueError(
                f"LED '{name}' is not in the geometry file (it has: {', '.join(geometry.leds)}). "
                "LED names must be the same in both."
            )
    if len(leds) < 2:
        raise ValueError(
            "At least two LEDs must be tracked under the names used in the geometry file. "
            f"Tracked: {', '.join(tracking.leds)}. Geometry: {', '.join(geometry.leds)}."
        )

    ref = tracking.reference_index
    raw = {k: tracking.leds[k] for k in leds}
    for name, xy in {"pupil": tracking.pupil, "camera": tracking.camera, **raw}.items():
        if np.isnan(xy[ref]).any():
            raise ValueError(f"The {name} was not detected on the reference frame ({tracking.reference_frame}).")

    # Occlusion: an LED reflection that is missing or far from its reference position.
    displacement, occluded = {}, {}
    for name, xy in raw.items():
        distance = np.linalg.norm(xy - xy[ref], axis=1)
        displacement[name] = _highpass(distance, settings.led_highpass)
        occluded[name] = ~(displacement[name] <= settings.led_threshold)
    n_occluded = sum(o.astype(int) for o in occluded.values())

    pupil_change = _highpass(tracking.pupil_area / tracking.pupil_area[ref] - 1, settings.pupil_highpass)
    pupil_disturbed = ~(pupil_change <= settings.pupil_threshold)

    # Two occluded LEDs are always a blink: the remaining information is too weak.
    blinks = n_occluded >= 2
    if settings.blink_method != "Lamp":
        blinks |= (n_occluded == 1) & pupil_disturbed
    if settings.blink_method != "LEDs + pupil":
        if tracking.lamp_area is None:
            raise ValueError("This tracking file has no lamp area. Track the video again or use 'LEDs + pupil'.")
        lamp = np.nan_to_num(tracking.lamp_area)
        if not (lamp > 0).any():
            raise ValueError("No lamp reflection was detected in this video.")
        blinks |= lamp < settings.lamp_threshold * np.median(lamp[lamp > 0])
    blinks = merge_blinks(blinks, settings.blink_gap, settings.blink_pad)

    usable = ~blinks & (n_occluded == 0) & ~pupil_disturbed
    fixed, reconstructed = _reconstruct(raw, occluded, usable)
    pupil = np.column_stack([interpolate_missing(c, pupil_disturbed) for c in tracking.pupil.T])

    # Expected camera reflection: a fixed distance from each LED, measured on the reference frame.
    camera = {k: fixed[k] - (raw[k][ref] - tracking.camera[ref]) for k in leds}
    angles = {k: geometry.led_angles[k] for k in leds}
    calibration = calibrate(
        tracking.pupil[usable],
        {k: raw[k][usable] for k in leds},
        {k: camera[k][usable] for k in leds},
        angles,
        settings.offset_limit,
    )

    eye = {}
    for name in leds:
        gaze = gaze_angles(pupil, fixed[name], camera[name] + calibration.offset, angles[name])
        gaze[blinks] = np.nan
        eye[name] = np.degrees(gaze)
    eye["mean"] = np.mean([eye[k] for k in leds], axis=0)

    result = GazeResult(
        frame_idxs=tracking.frame_idxs,
        leds=leds,
        eye=eye,
        world={},
        blinks=blinks,
        manual_blinks=np.zeros(len(blinks), dtype=bool),
        interpolated=pupil_disturbed & ~blinks,
        reconstructed={k: v & ~blinks for k, v in reconstructed.items()},
        pupil=pupil,
        pupil_change=pupil_change,
        led_positions=fixed,
        led_displacement=displacement,
        calibration=calibration,
        settings=settings,
    )
    for edit in edits:
        apply_edit(result, edit)
    update_world(result, geometry)
    return result


def update_world(result, geometry):
    basis = geometry.basis
    result.world = {k: np.degrees(eye_to_world(np.radians(v), basis)) for k, v in result.eye.items()}


def _nearest_valid(gaze, row, step):
    while 0 <= row < len(gaze):
        if np.isfinite(gaze[row]).all():
            return row
        row += step
    return None


def apply_edit(result, edit):
    """Apply one manual correction to the eye-frame gaze.

    blink        set the frames to NaN
    interpolate  hold the mean of the nearest valid samples on either side; no
                 movement is invented inside the span
    extrapolate  continue the trace into the span from its edge, using the slope
                 of the two valid samples next to it (the left edge is preferred)
    """
    start, stop = sorted((edit.start, edit.stop))
    if not 0 <= start <= stop < len(result.blinks):
        raise ValueError("The edit is outside the tracked frames.")
    span = slice(start, stop + 1)
    if edit.kind == BLINK:
        for gaze in result.eye.values():
            gaze[span] = np.nan
        result.blinks[span] = result.manual_blinks[span] = True
        result.interpolated[span] = False
    elif edit.kind in (INTERPOLATE, EXTRAPOLATE):
        reference = result.eye["mean"]
        left = _nearest_valid(reference, start - 1, -1)
        right = _nearest_valid(reference, stop + 1, 1)
        if left is None and right is None:
            raise ValueError("There is no valid gaze on either side of the selected frames.")
        for gaze in result.eye.values():
            if edit.kind == INTERPOLATE:
                gaze[span] = np.mean([gaze[r] for r in (left, right) if r is not None], axis=0)
            else:
                anchor, step = (start - 1, -1) if left == start - 1 else (stop + 1, 1)
                if anchor not in (left, right):
                    raise ValueError("Extrapolation needs valid gaze right next to the selected frames.")
                previous = anchor + step
                ok = 0 <= previous < len(gaze) and np.isfinite(gaze[previous]).all()
                slope = (gaze[anchor] - gaze[previous]) * -step if ok else np.zeros(2)
                gaze[span] = gaze[anchor] + slope * (np.arange(start, stop + 1) - anchor)[:, None]
        result.blinks[span] = result.manual_blinks[span] = False
        result.interpolated[span] = True
    else:
        raise ValueError(f"Unknown edit '{edit.kind}'")
    result.edits.append(edit)
